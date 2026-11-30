# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Variables described by a live :class:`~anemoi.transform.fields.Field`.

This is the collection side of the variable pipeline: at dataset-create
time a representative field of each variable is turned into a
:class:`VariableFromField`, and :meth:`VariableFromField.as_dict`
produces the ``variable/1`` serialisation (see
:mod:`anemoi.transform.variables.components`) that is stored in the
dataset metadata and later deserialised by :meth:`Variable.from_dict`.
"""

import logging
import warnings
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any
from typing import Union

from anemoi.utils.dates import as_timedelta

from anemoi.transform.fields import metadata_key
from anemoi.transform.variables.components import SCHEMA
from anemoi.transform.variables.components import ComponentVariable
from anemoi.transform.variables.retrieval import retrieval_system
from anemoi.transform.variables.retrieval import retrieval_systems
from anemoi.transform.variables.schemas import VariableSchemaV1

if TYPE_CHECKING:
    from datetime import timedelta

LOG = logging.getLogger(__name__)

# The MARS-style GRIB keys reported by ``grib_keys``, with their component
# paths. GRIB encoding is a sanctioned legacy surface (the MARS keys are the
# output format there), so the deprecation warning is silenced while deriving.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    _GRIB_KEYS = {key: metadata_key(key) for key in ("param", "levtype", "levelist", "step", "number")}

# https://codes.ecmwf.int/grib/format/grib2/ctables/4/10/
_TYPE_OF_STATISTICAL_PROCESSING: dict[int | None, str | None] = {
    None: None,
    0: "average",
    1: "accumulation",
    2: "maximum",
    3: "minimum",
    4: "difference(end-start)",
    5: "root_mean_square",
    6: "standard_deviation",
    7: "covariance",
    8: "difference(start-end)",
    9: "ratio",
    10: "standardized_anomaly",
    11: "summation",
    100: "severity",
    101: "mode",
}

# https://codes.ecmwf.int/grib/format/grib1/ctable/5/
_TIME_RANGE_INDICATOR: dict[int, str] = {
    4: "accumulation",
    3: "average",
}

_STEP_TYPE_FOR_CONVERSION: dict[str, str] = {
    "min": "minimum",
    "max": "maximum",
    "accum": "accumulation",
    "avg": "average",
}

# Parameters whose GRIB encoding does not identify the statistical
# process (not in the param db).
_PROCESS_PATCHES: dict[str, str] = {
    "10fg6": "maximum",
    "mntpr3": "minimum",
    "mntpr6": "minimum",
    "mxtpr3": "maximum",
    "mxtpr6": "maximum",
}


class VariableFromField(ComponentVariable):
    """A variable described by a :class:`~anemoi.transform.fields.Field`.

    The variable's attributes are read from the field's components on
    demand — there is no intermediate metadata dictionary or delegate
    object.
    """

    def __init__(self, name: str, field: Any) -> None:
        """Initialize the variable with a name and a field.

        Parameters
        ----------
        name : str
            The name of the variable.
        field : Field
            The field describing the variable.
        """
        super().__init__(name)
        self.field = field

    def _component(self, path: str) -> Any:
        """Resolve a dotted earthkit-data component path on the field.

        Parameters
        ----------
        path : str
            The component path (e.g. ``"parameter.units"``).

        Returns
        -------
        Any
            The value, or None when the component is missing.
        """
        return self.field.get(path, default=None)

    @cached_property
    def _mars(self) -> dict[str, Any]:
        """The field's MARS request metadata (empty when the source has none)."""
        return retrieval_system("mars").collect(self.field) or {}

    def retrieval_metadata(self, repository: str) -> dict[str, Any] | None:
        """Collect the request metadata for a data repository from the field.

        Parameters
        ----------
        repository : str
            The name of the data repository / archival system (e.g. ``"mars"``).

        Returns
        -------
        dict or None
            The collected metadata, or None when the field carries none.
        """
        return retrieval_system(repository).collect(self.field)

    @cached_property
    def _time_window(self) -> tuple[str | None, Union["timedelta", None], Union["timedelta", None]]:
        """The variable's time processing as ``(process, start, end)``.

        The window is recovered from the raw GRIB step keys
        (``startStep``/``endStep``), with fixes for mis-encoded GRIB1
        accumulations, or — for in-memory fields that carry no raw GRIB
        keys — from the ``proc.*`` time-processing components. When
        there is no window, the process falls back to the
        ``time.statistical_process`` component (usually None).

        Raises
        ------
        ValueError
            If the field has a time window whose statistical process
            cannot be established.
        """
        from anemoi.transform.grib import grib_key
        from anemoi.transform.grib import raw_key
        from anemoi.transform.metadata import is_computed_forcing

        field = self.field
        # Computed forcings carry the GRIB metadata of their template, not their own
        computed = is_computed_forcing(field)

        # A modified field (``set()``) masks the single GRIB keys: its time processing is
        # then the ``proc`` component when one was set (e.g. by the accumulate source,
        # from a GRIB template whose own step keys are stale), else the GRIB message's.
        masked = field.get("metadata.startStep", default=None) is None
        method = field.get("proc.time_method", default=None)
        use_proc = masked and method is not None and str(method) != "instant"

        startStep = None if use_proc else raw_key(field, "startStep", "time")
        if startStep is not None:
            startStep = as_timedelta(startStep)

        endStep = None if use_proc else raw_key(field, "endStep", "time")
        if endStep is not None:
            endStep = as_timedelta(endStep)

        if use_proc:
            # The GRIB keys are the template's, not this field's
            stepTypeForConversion = stepType = typeOfStatisticalProcessing = timeRangeIndicator = None
        else:
            # Keys outside the metadata collections, which filters mask (e.g. a rename after an accumulate)
            stepTypeForConversion = grib_key(field, "stepTypeForConversion")
            stepType = raw_key(field, "stepType", "time")
            typeOfStatisticalProcessing = grib_key(field, "typeOfStatisticalProcessing")
            timeRangeIndicator = grib_key(field, "timeRangeIndicator")

        # GRIB1 precipitation accumulations are not correctly encoded
        if startStep is not None and startStep == endStep and stepTypeForConversion == "accum":
            # in such case of incorrect encoding, P1 refers to endStep and P2 to startStep.
            # Note that this is, on purpose, the opposite of the usual convention.
            endStep = as_timedelta(grib_key(field, "P1"))
            startStep = as_timedelta(grib_key(field, "P2"))

        if startStep is None and endStep is None:
            # In-memory fields (e.g. from the accumulate source) do not carry
            # raw GRIB keys; recover the window from the time-processing and
            # time components instead.
            method = field.get("proc.time_method", default=None)
            span = field.get("proc.time_value", default=None)
            step = field.get("time.step", default=None)
            if method is not None and method != "instant" and span is not None and step is not None:
                endStep = as_timedelta(step)
                startStep = endStep - as_timedelta(span)
                stepTypeForConversion = str(method)

        if startStep is not None and endStep is not None:
            assert endStep >= startStep, (startStep, endStep, self._mars)

        if startStep == endStep or computed:
            return self._component("time.statistical_process"), None, None

        process = _TYPE_OF_STATISTICAL_PROCESSING.get(typeOfStatisticalProcessing)
        if process is None:
            process = _TIME_RANGE_INDICATOR.get(timeRangeIndicator)
        if process is None:
            process = _STEP_TYPE_FOR_CONVERSION.get(stepTypeForConversion)
        if process is None:
            process = _STEP_TYPE_FOR_CONVERSION.get(stepType)
        if process is None:
            param = self._mars.get("param", self.param)
            process = _PROCESS_PATCHES.get(param)
            if process is not None:
                LOG.error(f"Unknown process {stepTypeForConversion} for {param}, using {process} instead")

        if process is None:
            raise ValueError(
                f"Unknown for {self._mars.get('param', self.param)}:"
                f" {stepTypeForConversion=} ({_STEP_TYPE_FOR_CONVERSION.get(stepTypeForConversion)}),"
                f" {typeOfStatisticalProcessing=} ({_TYPE_OF_STATISTICAL_PROCESSING.get(typeOfStatisticalProcessing)}),"
                f" {timeRangeIndicator=} ({_TIME_RANGE_INDICATOR.get(timeRangeIndicator)})"
            )

        return process, startStep, endStep

    @property
    def is_constant_in_time(self) -> bool | None:
        """Check if the variable is constant in time (unknown for a single field)."""
        return None

    @property
    def is_computed_forcing(self) -> bool | None:
        """Check if the variable is a computed forcing (unknown for a single field)."""
        return None

    @property
    def time_processing(self):
        """Get the time processing type of the variable (e.g. ``"accumulation"``)."""
        return self._time_window[0]

    @cached_property
    def _is_point_in_time(self) -> bool:
        """Whether the field positively declares a zero-length validity window.

        True for a zero-length raw GRIB step range or an explicit
        ``instant`` proc method. A field carrying neither says nothing
        about its window (e.g. in-memory or wrapped fields), so False
        here means "unknown", not "valid over a period".
        """
        start = self.field.get("metadata.startStep", default=None)
        end = self.field.get("metadata.endStep", default=None)
        if start is not None and start == end:
            return True
        return self.field.get("proc.time_method", default=None) == "instant"

    @property
    def period(self) -> Union["timedelta", None]:
        """Get the variable's period as a timedelta.

        Returns a timedelta of 0 only when the field positively declares
        itself instantaneous; ``None`` when the window is unknown (a
        field without time-processing metadata cannot be distinguished
        from an instantaneous one, and a wrong 0 would fail the
        compatibility check against metadata that knows the period).
        """
        process, start, end = self._time_window
        if process is not None:
            if start is None or end is None:
                return None
            return end - start

        if self._is_point_in_time:
            return as_timedelta(0)

        return None

    # This may need to move to a different class
    @property
    def grib_keys(self) -> dict[str, Any]:
        """Get MARS-style GRIB keys for the variable, from the field's components."""
        from anemoi.transform.variables.components import LEVEL_TYPE_MAPPING

        keys = {}
        for grib_key, path in _GRIB_KEYS.items():
            value = self.field.get(path, default=None)
            if value is not None:
                keys[grib_key] = value
        if "levtype" in keys:
            levtype = LEVEL_TYPE_MAPPING.get(keys["levtype"])
            if levtype is None:
                # No MARS equivalent (e.g. ``snow``): treat the level type as unset
                # rather than reporting an earthkit-data name as a MARS ``levtype``.
                del keys["levtype"]
            else:
                keys["levtype"] = levtype
        return keys

    def as_dict(self) -> dict[str, Any]:
        """Serialise the variable to the ``variable/1`` schema.

        The result is validated against
        :class:`~anemoi.transform.variables.schemas.VariableSchemaV1`
        before being dumped, is JSON-compatible, and deserialises to a
        :class:`~anemoi.transform.variables.components.VariableFromComponents`
        via :meth:`Variable.from_dict`. Sections with nothing to record
        (``vertical``, ``process``/``period``, ``grib``, ``mars``) are
        omitted.

        Returns
        -------
        dict
            The serialised variable.
        """
        from anemoi.transform.units import BUILD_UNIT_ALIASES

        result: dict[str, Any] = {"schema": SCHEMA}

        parameter: dict[str, Any] = {"variable": self.param}
        from anemoi.transform.grib import raw_key
        from anemoi.transform.metadata import is_computed_forcing

        # The units as the source wrote them (the GRIB key, or the ``labels.units``
        # label that a filter or the xarray source sets), unless missing or stale
        # (e.g. computed forcings, or a filter that changed the units).
        units = self.field.get("labels.units", default=None) or raw_key(self.field, "units", "parameter")
        pint_units = self._component("parameter.units")
        if pint_units is not None and (units is None or pint_units != units):
            units = str(pint_units)
        # normalise the WMO fraction/percent spellings
        units = BUILD_UNIT_ALIASES.get(units, units)
        if units is not None:
            parameter["units"] = units
        result["parameter"] = parameter

        vertical: dict[str, Any] = {}
        level_type = self._component("vertical.level_type")
        if level_type is not None:
            vertical["level_type"] = str(level_type)
        if (level := self.level) is not None:
            vertical["level"] = level
        if vertical:
            result["vertical"] = vertical

        process, start, end = self._time_window
        if process is not None:
            result["process"] = str(process)
        if start is not None and end is not None:
            result["period"] = (start, end)

        grib = {}
        if not is_computed_forcing(self.field):
            for key in ("paramId", "shortName"):
                value = raw_key(self.field, key, "parameter")
                if value is not None:
                    grib[key] = value
        if grib:
            result["grib"] = grib

        # Collect every registered data repository's request metadata (MARS,
        # and any others registered) so the variable can later be re-retrieved.
        for name in retrieval_systems():
            block = retrieval_system(name).collect(self.field)
            if block:
                result[name] = block

        return VariableSchemaV1.model_validate(result).as_dict()
