# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy
import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Any

from anemoi.utils.dates import as_timedelta
from anemoi.utils.dates import frequency_to_string
from anemoi.utils.logs import OnceLogger
from earthkit.data.field.component.parameter import EmptyParameter
from earthkit.data.field.component.parameter import ParameterBase
from earthkit.data.field.component.parameter import create_parameter
from earthkit.data.field.component.vertical import EmptyVertical
from earthkit.data.field.component.vertical import VerticalBase
from earthkit.data.field.component.vertical import create_vertical

from anemoi.transform.metadata import mars_value_to_component

LOG = logging.getLogger(__name__)
LOG_ONCE = OnceLogger(LOG)

SCHEMA = "variable/1"


def _same_units(units1: Any, units2: Any) -> bool:
    """Whether two units are the same unit, however they are spelled (``K`` and ``kelvin``, ``kg m-2`` and
    ``kilogram / meter ** 2``). Different units are never the same, even if one converts to the other.
    """
    if units1 == units2:
        return True
    if units1 is None or units2 is None:
        return False
    try:
        from earthkit.utils.units import Units

        return Units.from_any(str(units1)) == Units.from_any(str(units2))
    except Exception:
        return False


class TimeMethod(StrEnum):
    """Time processing method of a variable.

    earthkit-data method names where they exist, otherwise the GRIB2 code table 4.10 names.
    See: https://codes.ecmwf.int/grib/format/grib2/ctables/4/10/
    """

    INSTANT = "instant"
    ACCUM = "accum"
    AVG = "avg"
    MAX = "max"
    MIN = "min"
    DIFFERENCE_END_START = "difference(end-start)"
    ROOT_MEAN_SQUARE = "root_mean_square"
    STANDARD_DEVIATION = "standard_deviation"
    COVARIANCE = "covariance"
    DIFFERENCE_START_END = "difference(start-end)"
    RATIO = "ratio"
    STANDARDIZED_ANOMALY = "standardized_anomaly"
    SUMMATION = "summation"
    SEVERITY = "severity"
    MODE = "mode"


# Legacy ``process`` name (written before ``variable/1``) -> method.
LEGACY_PROCESS_TO_TIME_METHOD: dict[str, TimeMethod] = {
    "accumulation": TimeMethod.ACCUM,
    "average": TimeMethod.AVG,
    "maximum": TimeMethod.MAX,
    "minimum": TimeMethod.MIN,
    "difference(end-start)": TimeMethod.DIFFERENCE_END_START,
    "root_mean_square": TimeMethod.ROOT_MEAN_SQUARE,
    "standard_deviation": TimeMethod.STANDARD_DEVIATION,
    "covariance": TimeMethod.COVARIANCE,
    "difference(start-end)": TimeMethod.DIFFERENCE_START_END,
    "ratio": TimeMethod.RATIO,
    "standardized_anomaly": TimeMethod.STANDARDIZED_ANOMALY,
    "summation": TimeMethod.SUMMATION,
    "severity": TimeMethod.SEVERITY,
    "mode": TimeMethod.MODE,
}


@dataclass(frozen=True)
class TimeProcessing:
    """Time processing of a variable, stored as ``components.proc.time``.

    Follows earthkit-data's ``TimeProcItem`` (``method``, ``value``) and adds the window ``start`` and ``end``.

    Attributes
    ----------
    method : TimeMethod
        The time processing method.
    value : timedelta or None
        Length of the processing window; zero for instantaneous variables, None if unknown.
    start : timedelta or None
        Start of the window relative to the step, if known.
    end : timedelta or None
        End of the window relative to the step, if known.
    """

    method: TimeMethod = TimeMethod.INSTANT
    value: timedelta | None = timedelta(0)
    start: timedelta | None = None
    end: timedelta | None = None

    @property
    def is_instant(self) -> bool:
        """Whether the variable is instantaneous."""
        return self.method is TimeMethod.INSTANT

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimeProcessing":
        """Create from a ``proc`` component dictionary.

        Parameters
        ----------
        data : dict
            The ``proc`` component, e.g. ``{"time": {"method": "accum", "value": "6h"}}``.

        Returns
        -------
        TimeProcessing
            The time processing.
        """
        time = data.get("time", {})
        method = TimeMethod(time.get("method", TimeMethod.INSTANT))
        start = as_timedelta(time["start"]) if "start" in time else None
        end = as_timedelta(time["end"]) if "end" in time else None
        value = as_timedelta(time["value"]) if "value" in time else None
        if value is None and start is not None and end is not None:
            value = end - start
        if value is None and method is TimeMethod.INSTANT:
            value = timedelta(0)
        return cls(method=method, value=value, start=start, end=end)

    @classmethod
    def from_legacy(cls, process: str | None, period: Any) -> "TimeProcessing":
        """Create from the legacy top-level ``process`` and ``period`` keys.

        Parameters
        ----------
        process : str or None
            Legacy process name (e.g. ``accumulation``); None for instantaneous variables.
        period : Any
            Legacy ``(start, end)`` window; malformed values are treated as missing.

        Returns
        -------
        TimeProcessing
            The time processing.
        """
        if process is None:
            return cls()

        start = end = value = None
        if isinstance(period, Sequence) and not isinstance(period, str) and len(period) == 2:
            start, end = as_timedelta(period[0]), as_timedelta(period[1])
            value = end - start
        elif period is not None:
            LOG.warning("Ignoring malformed variable period: %r", period)

        if process not in LEGACY_PROCESS_TO_TIME_METHOD:
            raise ValueError(f"Unknown time processing: {process!r}")
        return cls(method=LEGACY_PROCESS_TO_TIME_METHOD[process], value=value, start=start, end=end)

    @classmethod
    def from_field(cls, field: Any) -> "TimeProcessing | None":
        """Create from the ``proc`` component of an earthkit-data field.

        The ``proc`` component is experimental in earthkit-data, so all access to it goes through here.
        ``instant`` is taken as instantaneous, although earthkit-data also reports GRIB step types it does
        not support (e.g. ``diff``) as ``instant``. Missing or unreadable time processing gives None (unknown).

        Parameters
        ----------
        field : Any
            The earthkit-data field.

        Returns
        -------
        TimeProcessing or None
            The time processing, or None if unknown.
        """
        try:
            method = field.get("proc.time_method", default=None)
            if method is None:
                return None
            method = TimeMethod(str(method))
            if method is TimeMethod.INSTANT:
                return cls()
            value = field.get("proc.time_value", default=None)
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            LOG_ONCE.warning(f"Cannot read time processing from earthkit-data field, treating it as unknown: {e}")
            return None

        value = as_timedelta(value) if value else None
        step = field.get("time.step", default=None)
        end = as_timedelta(step) if value is not None and step is not None else None
        start = end - value if end is not None else None
        return cls(method=method, value=value, start=start, end=end)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a ``proc`` component dictionary.

        Returns
        -------
        dict
            The ``proc`` component.
        """
        time = {"method": self.method.value}
        for key in ("value", "start", "end"):
            if (span := getattr(self, key)) is not None:
                time[key] = frequency_to_string(span)
        return {"time": time}


class Variable:
    """A variable of a dataset or model, described by earthkit-data components.

    The stored layout (``variable/1``) mirrors the attributes: ``components``, ``encoding``,
    ``retrieval`` and the top-level flags.
    """

    def __init__(
        self,
        name: str,
        *,
        parameter: ParameterBase | None = None,
        vertical: VerticalBase | None = None,
        proc: TimeProcessing | None = None,
        encoding: dict[str, dict[str, Any]],
        retrieval: dict[str, dict[str, Any]] | None = None,
        constant_in_time: bool = False,
        computed_forcing: bool = False,
    ) -> None:
        """Parameters
        ----------
        name : str
            The name of the variable.
        parameter : ParameterBase, optional
            earthkit-data parameter component.
        vertical : VerticalBase, optional
            earthkit-data vertical component.
        proc : TimeProcessing, optional
            Time processing; None if unknown.
        encoding : dict
            Encoding keys per output format (e.g. ``{"grib": {...}}``).
        retrieval : dict, optional
            Request keys per retrieval system (e.g. ``{"mars": {...}}``).
        constant_in_time : bool, optional
            Whether the variable does not change with time.
        computed_forcing : bool, optional
            Whether the variable is computed rather than read from a source.
        """
        self.name: str = name
        self.parameter: ParameterBase = parameter if parameter is not None else EmptyParameter()
        self.vertical: VerticalBase = vertical if vertical is not None else EmptyVertical()
        self.proc: TimeProcessing | None = proc
        self.encoding: dict[str, dict[str, Any]] = encoding
        self.retrieval: dict[str, dict[str, Any]] = retrieval or {}
        self.constant_in_time: bool = constant_in_time
        self.computed_forcing: bool = computed_forcing

    @property
    def components(self) -> dict[str, Any]:
        """The stored components, keyed by earthkit-data component name."""
        return {"parameter": self.parameter, "vertical": self.vertical, "proc": self.proc}

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "Variable":
        """Create a Variable from its serialised form.

        Reads ``variable/1`` and the legacy MARS-vocabulary layout (no ``schema`` key).

        Parameters
        ----------
        name : str
            The name of the variable.
        data : dict
            The serialised variable.

        Returns
        -------
        Variable
            The variable.
        """
        schema = data.get("schema")
        if schema is None:
            return cls._from_legacy(name, data)
        if schema != SCHEMA:
            raise ValueError(f"Variable {name}: unsupported schema {schema!r}, expected {SCHEMA!r}")
        if "encoding" not in data:
            raise ValueError(f"Variable {name}: missing 'encoding'")

        components = data.get("components", {})
        proc = components.get("proc")
        return cls(
            name,
            parameter=create_parameter(components["parameter"]) if "parameter" in components else None,
            vertical=create_vertical(components["vertical"]) if "vertical" in components else None,
            proc=TimeProcessing.from_dict(proc) if proc is not None else None,
            encoding=copy.deepcopy(data["encoding"]),
            retrieval=copy.deepcopy(data.get("retrieval")),
            constant_in_time=data.get("constant_in_time", False),
            computed_forcing=data.get("computed_forcing", False),
        )

    @classmethod
    def _from_legacy(cls, name: str, data: dict[str, Any]) -> "Variable":
        """Create a Variable from the legacy layout, written before ``variable/1``.

        Parameters
        ----------
        name : str
            The name of the variable.
        data : dict
            The legacy dictionary: ``mars``, ``units``, ``process``, ``period`` and flags at the top level.

        Returns
        -------
        Variable
            The variable.
        """
        mars = data.get("mars", {})

        parameter = {"variable": mars.get("param", name)}
        if data.get("units"):
            parameter["units"] = data["units"]

        vertical = None
        if "levtype" in mars:
            vertical = {"level_type": mars_value_to_component("levtype", mars["levtype"])}
            if mars.get("levelist") is not None:
                vertical["level"] = mars["levelist"]

        grib = data.get("grib") or mars
        return cls(
            name,
            parameter=create_parameter(parameter),
            vertical=create_vertical(vertical) if vertical else None,
            proc=TimeProcessing.from_legacy(data.get("process"), data.get("period")),
            encoding={"grib": copy.deepcopy(grib)} if grib else {},
            retrieval={"mars": copy.deepcopy(mars)} if mars else {},
            constant_in_time=data.get("constant_in_time", False),
            computed_forcing=data.get("computed_forcing", False),
        )

    @classmethod
    def from_field(cls, name: str, field: Any) -> "Variable":
        """Create a Variable from an earthkit-data field.

        Parameters
        ----------
        name : str
            The name of the variable.
        field : Any
            The earthkit-data field.

        Returns
        -------
        Variable
            The variable.
        """
        from anemoi.transform.variables.from_field import variable_from_field

        return variable_from_field(cls, name, field)

    @classmethod
    def from_earthkit(cls, name: str, field: Any) -> "Variable":
        """Create a Variable from an earthkit-data field (deprecated alias of :meth:`from_field`).

        Parameters
        ----------
        name : str
            The name of the variable.
        field : Any
            The earthkit-data field.

        Returns
        -------
        Variable
            The variable.
        """
        warnings.warn(
            "Variable.from_earthkit is deprecated, use Variable.from_field instead.", DeprecationWarning, stacklevel=2
        )
        return cls.from_field(name, field)

    def as_dict(self) -> dict[str, Any]:
        """Serialise to the ``variable/1`` layout.

        Returns
        -------
        dict
            The serialised variable.
        """
        components = {}
        parameter = {k: v for k, v in self.parameter.to_dict().items() if v is not None}
        if parameter:
            components["parameter"] = parameter
        vertical = {k: v for k, v in self.vertical.to_dict().items() if v is not None}
        if vertical:
            components["vertical"] = vertical
        if self.proc is not None:
            components["proc"] = self.proc.to_dict()

        result = {"schema": SCHEMA, "components": components, "encoding": copy.deepcopy(self.encoding)}
        if self.retrieval:
            result["retrieval"] = copy.deepcopy(self.retrieval)
        result["constant_in_time"] = self.constant_in_time
        result["computed_forcing"] = self.computed_forcing
        return result

    def __repr__(self) -> str:
        return self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Variable):
            return False
        return self.name == other.name

    def similarity(self, other: Any) -> int:
        """Score how alike two variables are, by counting matching serialised values.

        Used to pick the closest GRIB template when a variable has none.

        Parameters
        ----------
        other : Any
            The other variable to compare with.

        Returns
        -------
        int
            The similarity score.
        """
        if not isinstance(other, Variable):
            return 0

        score = 0
        pairs = [(self.as_dict(), other.as_dict())]
        while pairs:
            a, b = pairs.pop()
            if isinstance(a, dict) and isinstance(b, dict):
                pairs.extend((a[k], b[k]) for k in a.keys() & b.keys())
            elif isinstance(a, list) and isinstance(b, list):
                pairs.extend(zip(a, b))
            elif a == b:
                score += 1
        return score

    def compatible(
        self,
        other: Any,
        return_reason: bool = False,
        ignore_units: Any = False,
        ignore_time_processing: Any = False,
        ignore_processing_period: Any = False,
        ignore_type_of_level: Any = False,
    ) -> bool | tuple[bool, str | None]:
        """Check if two variables are compatible.

        Parameters
        ----------
        other : Any
            The other variable to compare with.
        return_reason : bool, optional
            If True, return a tuple of (bool, str) with the reason for incompatibility.
            Default is False.
        ignore_units : bool or str or list, optional
            Don't check units. Can be a boolean, a variable name, or a list of variable names.
            Default is False.
        ignore_time_processing : bool or str or list, optional
            Don't check time processing (e.g. whether the data is instantaneous or accumulated).
            Can be a boolean, a variable name, or a list of variable names.
            Default is False.
        ignore_processing_period : bool or str or list, optional
            Don't check time processing period (e.g. whether the data are 3-hourly or 6-hourly accumulations).
            Can be a boolean, a variable name, or a list of variable names.
            Default is False.
        ignore_type_of_level : bool or str or list, optional
            Don't check type of level (e.g. whether the data are on pressure levels or model levels).
            Can be a boolean, a variable name, or a list of variable names.
            Default is False.

        Returns
        -------
        bool or tuple[bool, str | None]
            If return_reason is False, returns True if compatible, False otherwise.
            If return_reason is True, returns a tuple of (bool, str | None) where the string
            is the reason for incompatibility, or None if compatible.
        """

        assert self.name == other.name
        name = self.name

        def _ignore(what, ignore):

            match ignore:
                case bool():
                    return ignore

                case str():
                    return name == ignore

                case list() | tuple() | set():
                    return name in ignore

                case _:
                    raise ValueError(
                        f"Invalid value for option '{what}': {ignore}. Expected a boolean, a string or a list of variable names."
                    )

        check_units = not _ignore("ignore_units", ignore_units)
        check_time_processing = not _ignore("ignore_time_processing", ignore_time_processing)
        check_period = not _ignore("ignore_processing_period", ignore_processing_period)
        check_type_of_level = not _ignore("ignore_type_of_level", ignore_type_of_level)

        def _compare():

            if check_units:
                if not _same_units(self.units, other.units):
                    if self.units is None or other.units is None:
                        LOG_ONCE.warning(
                            f"{self}: one of the variables has missing units: {self.units} vs {other.units}. Assuming they are compatible."
                        )
                    else:
                        return f"Units are not compatible: {self.units} vs {other.units}"

            if check_time_processing:
                if self.time_processing != other.time_processing:
                    if self.time_processing is None or other.time_processing is None:
                        LOG_ONCE.warning(
                            f"{self}: time processing types are not compatible: {self.time_processing} vs {other.time_processing}. Ignoring this incompatibility."
                        )
                    else:
                        return f"Time processinging types are not compatible: {self.time_processing} vs {other.time_processing}"

            if check_period:
                if self.period != other.period:
                    if self.period is None or other.period is None:
                        LOG_ONCE.warning(
                            f"{self}: periods are not compatible: {self.period} vs {other.period}. Ignoring this incompatibility."
                        )
                    else:
                        return f"Periods are not compatible: {self.period} vs {other.period}"

            if check_type_of_level:
                if self.is_pressure_level != other.is_pressure_level:
                    if self.is_pressure_level is None or other.is_pressure_level is None:
                        LOG_ONCE.warning(
                            f"{self}: pressure level status is not compatible: {self.is_pressure_level} vs {other.is_pressure_level}. Ignoring this incompatibility."
                        )
                    else:
                        return f"Pressure level status is not compatible: {self.is_pressure_level} vs {other.is_pressure_level}"

                if self.is_model_level != other.is_model_level:
                    if self.is_model_level is None or other.is_model_level is None:
                        LOG_ONCE.warning(
                            f"{self}: model level status is not compatible: {self.is_model_level} vs {other.is_model_level}. Ignoring this incompatibility."
                        )
                    else:
                        return f"Model level status is not compatible: {self.is_model_level} vs {other.is_model_level}"

                if self.is_surface_level != other.is_surface_level:
                    if self.is_surface_level is None or other.is_surface_level is None:
                        LOG_ONCE.warning(
                            f"{self}: surface level status is not compatible: {self.is_surface_level} vs {other.is_surface_level}. Ignoring this incompatibility."
                        )
                    else:
                        return f"Surface level status is not compatible: {self.is_surface_level} vs {other.is_surface_level}"

        reason = _compare()
        if reason:
            return (False, reason) if return_reason else False

        return (True, None) if return_reason else True

    @classmethod
    def check_compatibility(cls, variables1: dict, variables2: dict, *args: dict, **kwargs: Any) -> None:
        """Check that two sets of variables have the same names and are pairwise compatible.

        Parameters
        ----------
        variables1 : dict
            Variables by name.
        variables2 : dict
            Variables by name.
        *args : dict
            Option dictionaries passed to :meth:`compatible`.
        **kwargs : Any
            Options passed to :meth:`compatible`.

        Raises
        ------
        ValueError
            If the names differ or any pair is incompatible.
        """
        options = {}
        for arg in args:
            if isinstance(arg, dict):
                options.update(arg)
            else:
                raise ValueError(f"Invalid argument: {arg}. Expected a dictionary.")

        options.update(kwargs)

        keys1 = set(variables1.keys())
        keys2 = set(variables2.keys())

        if keys1 != keys2:
            raise ValueError(f"Variable compatibility: missing={keys1 - keys2}, added={keys2 - keys1}")

        reasons = []
        for k in keys1:
            compatible, reason = variables1[k].compatible(variables2[k], return_reason=True, **options)
            if not compatible:
                reasons.append(f"{k}: {reason}")

        if reasons:
            raise ValueError(f"Variables are not compatible: {'; '.join(reasons)}")

    @property
    def is_pressure_level(self) -> bool | None:
        """Whether the variable is on pressure levels, None if unknown."""
        level_type = self.vertical.level_type()
        return None if level_type == "unknown" else level_type == "pressure"

    @property
    def is_model_level(self) -> bool | None:
        """Whether the variable is on model levels, None if unknown."""
        level_type = self.vertical.level_type()
        return None if level_type == "unknown" else level_type == "hybrid"

    @property
    def is_surface_level(self) -> bool | None:
        """Whether the variable is on the surface, None if unknown."""
        level_type = self.vertical.level_type()
        return None if level_type == "unknown" else level_type == "surface"

    @property
    def level(self) -> Any:
        """The level of the variable."""
        return self.vertical.level()

    @property
    def is_constant_in_time(self) -> bool:
        """Whether the variable is constant in time."""
        return self.constant_in_time

    @property
    def is_computed_forcing(self) -> bool:
        """Whether the variable is a computed forcing."""
        return self.computed_forcing

    @property
    def is_instantanous(self) -> bool | None:
        """Whether the variable is instantaneous, None if unknown."""
        return None if self.proc is None else self.proc.is_instant

    @property
    def is_valid_over_a_period(self) -> bool | None:
        """Whether the variable is valid over a period, None if unknown."""
        return None if self.proc is None else not self.proc.is_instant

    @property
    def time_processing(self) -> TimeMethod | None:
        """The time processing method, None if instantaneous or unknown."""
        if self.proc is None or self.proc.is_instant:
            return None
        return self.proc.method

    @property
    def is_accumulation(self) -> bool | None:
        """Whether the variable is an accumulation, None if unknown."""
        return None if self.proc is None else self.proc.method is TimeMethod.ACCUM

    @property
    def period(self) -> timedelta | None:
        """Length of the processing window; zero if instantaneous, None if unknown."""
        return None if self.proc is None else self.proc.value

    @property
    def param(self) -> str:
        """The parameter name."""
        return self.parameter.variable() or self.name

    @property
    def units(self) -> Any:
        """The units of the variable."""
        return self.parameter.units()

    @property
    def grib_keys(self) -> dict[str, Any]:
        """The GRIB keys of the variable."""
        return copy.deepcopy(self.encoding.get("grib", {}))
