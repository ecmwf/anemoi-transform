# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Data repositories that variables can be retrieved from.

A *retrieval system* is a data archive, database or repository (MARS,
and others to come) from which the gridded data behind a variable can be
fetched. Each system is registered under a name in ``RETRIEVAL_SYSTEMS``
so new data-access methods can be added — from this or a downstream
package — without touching the :class:`~anemoi.transform.variables.Variable`
classes. A system knows how to:

* **collect** its request metadata from a live
  :class:`~anemoi.transform.fields.Field` at dataset-create time
  (:meth:`Retrieval.collect`), so it is serialised into the variable's
  metadata alongside the earthkit-data components;
* **build a request** from a (deserialised) variable
  (:meth:`Retrieval.request`), so a dataset built from one repository
  carries enough metadata to be re-retrieved later — possibly from a
  different repository.

The MARS block that anemoi-inference reads to generate retrieval
requests (see ``Metadata.simple_mars_requests``) is the ``"mars"``
system implemented here.
"""

import logging
from abc import ABC
from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

if TYPE_CHECKING:
    from anemoi.transform.fields import Field
    from anemoi.transform.variables import Variable

LOG = logging.getLogger(__name__)

# Retrieval system name → singleton instance. Populated at import time by
# ``register_retrieval`` (no lazy mutation, so no lock is required).
RETRIEVAL_SYSTEMS: dict[str, "Retrieval"] = {}


def register_retrieval(retrieval: "Retrieval") -> "Retrieval":
    """Register a retrieval system under its ``name``.

    Parameters
    ----------
    retrieval : Retrieval
        The retrieval system instance to register.

    Returns
    -------
    Retrieval
        The registered instance (so the call can be used as an expression).
    """
    RETRIEVAL_SYSTEMS[retrieval.name] = retrieval
    return retrieval


def retrieval_system(name: str) -> "Retrieval":
    """Look up a registered retrieval system by name.

    Parameters
    ----------
    name : str
        The name of the retrieval system (e.g. ``"mars"``).

    Returns
    -------
    Retrieval
        The registered retrieval system.

    Raises
    ------
    ValueError
        If no retrieval system is registered under ``name``.
    """
    try:
        return RETRIEVAL_SYSTEMS[name]
    except KeyError:
        raise ValueError(
            f"Unknown retrieval system {name!r} (known: {retrieval_systems()}). Register it with 'register_retrieval'."
        )


def retrieval_systems() -> list[str]:
    """List the names of the registered retrieval systems.

    Returns
    -------
    list of str
        The sorted retrieval system names.
    """
    return sorted(RETRIEVAL_SYSTEMS)


class Retrieval(ABC):
    """A data repository / archival system that variables can be retrieved from."""

    name: ClassVar[str]

    def collect(self, field: "Field") -> dict[str, Any] | None:
        """Extract this system's request metadata from a live field.

        Called at dataset-create time; the returned block is serialised
        into the variable's metadata under :attr:`name`. The default
        collects nothing (a system that cannot be recovered from a field).

        Parameters
        ----------
        field : Field
            The field describing the variable.

        Returns
        -------
        dict or None
            The request metadata, or None when the field carries none.
        """
        return None

    @abstractmethod
    def request(self, variable: "Variable") -> dict[str, Any] | None:
        """Build a retrieval request for a variable.

        Parameters
        ----------
        variable : Variable
            The variable to build a request for.

        Returns
        -------
        dict or None
            The retrieval request, or None when the variable carries no
            metadata for this system.
        """
        pass


class MarsRetrieval(Retrieval):
    """The MARS archive — the historical retrieval system.

    Its metadata block (``"mars"``) is the MARS request that
    anemoi-inference expands into per-date retrieval requests and that
    feeds GRIB encoding.
    """

    name = "mars"

    def collect(self, field: "Field") -> dict[str, Any] | None:
        """Collect the field's MARS request metadata.

        Filters leave ``metadata.mars`` as it was before them, so the keys
        the components carry (``param``, ``levtype``, ``levelist``,
        ``date``, ``time``, ``step``, ``number``) are read from the
        components and the collection provides the others. The result keeps
        the keys and values earthkit-data 0.x gave (eccodes' ``mars``
        namespace, or the ``default`` namespace for sources without one,
        such as xarray). Computed forcings have no MARS request.

        Parameters
        ----------
        field : Field
            The field describing the variable.

        Returns
        -------
        dict or None
            The MARS request metadata, or None for computed forcings.
        """
        return _mars_request(field) or None

    def request(self, variable: "Variable") -> dict[str, Any] | None:
        """Build a MARS request from the variable's stored ``mars`` block.

        Parameters
        ----------
        variable : Variable
            The variable to build a request for.

        Returns
        -------
        dict or None
            A copy of the stored MARS request, or None when absent.
        """
        block = variable.retrieval_metadata(self.name)
        return dict(block) if block else None


register_retrieval(MarsRetrieval())


def _ensemble_member(member: Any) -> int:
    """Return ``ensemble.member`` (a string in earthkit 1.x) as an int, with 0 for deterministic fields."""
    return 0 if member is None else int(member)


def _levtype_set(field: Any, level_type: Any, grib: Any) -> str | None:
    """Return the MARS levtype of a GRIB field's level type if a flavour or a filter set it, else None.

    Flavours and filters set a MARS levtype, which earthkit-data stores under its own name for the ones it knows
    (``sfc`` as ``surface``) and as it is for the others (``sol``). A level type decoded from the GRIB message is
    left to eccodes' levtype: MARS files some under several levtypes (``height_above_ground_level`` is ``sfc`` or
    ``hl``) and has none for others (``mean_sea``, or COSMO's ``surface`` for HSURF).
    """
    from anemoi.transform.flavour import FLAVOUR_LEVTYPE_LABEL
    from anemoi.transform.grib import grib_level_type
    from anemoi.transform.metadata import component_value_to_mars
    from anemoi.transform.metadata import mars_value_to_component

    if level_type is None:
        return None
    levtype = component_value_to_mars("levtype", level_type)
    if field.get(FLAVOUR_LEVTYPE_LABEL, default=False):
        return levtype
    if mars_value_to_component("levtype", levtype) != level_type:
        return None
    if level_type == grib_level_type(grib):
        return None
    return levtype


def _mars_request(field: Any) -> dict[str, Any]:
    """Return the MARS request of a field, or an empty dict for computed forcings (see :meth:`MarsRetrieval.collect`)."""
    import datetime

    from anemoi.transform.grib import grib_message
    from anemoi.transform.grib import raw_key
    from anemoi.transform.metadata import LEVEL_TYPE_TO_LEVTYPE
    from anemoi.transform.metadata import is_computed_forcing

    if is_computed_forcing(field):
        return {}

    param = field.get("parameter.variable", default=None)
    member = field.get("ensemble.member", default=None)

    raw = field.get(collections="metadata.mars") or field.get(collections="metadata.default") or {}
    md = {k: v for k, v in raw.items() if k not in ("param", "levtype", "levelist", "date", "time", "step", "number")}
    md = {k: v for k, v in md.items() if not k.startswith("_")}

    if param in (None, "unknown"):
        param = str(raw_key(field, "paramId", "parameter") or "unknown")
    md["param"] = param

    level = field.get("vertical.level", default=None)
    level_type = field.get("vertical.level_type", default=None)
    # The single GRIB key is only readable on fields no filter has changed, where it is eccodes' own levtype
    levtype = field.get("metadata.levtype", default=None)
    grib = grib_message(field)
    if levtype is None and grib is not None:
        levtype = _levtype_set(field, level_type, grib) or raw.get("levtype")
    levtype = (
        levtype
        or LEVEL_TYPE_TO_LEVTYPE.get(level_type)
        or raw.get("levtype")
        or ("sfc" if level is None else level_type)
    )
    md["levtype"] = levtype
    # eccodes gives some surface-like fields a levelist (e.g. cloudTop, COSMO's HSURF), which a flavour sets to None.
    # Other GRIB fields have none, also when a flavour or a filter sets a level type (e.g. soil_to_levtype_sol).
    if "levelist" in raw or (grib is None and levtype != "sfc" and level is not None):
        md["levelist"] = level

    base = field.get("time.base_datetime", default=None)
    if base is not None:
        md["date"] = int(base.strftime("%Y%m%d"))
        md["time"] = base.hour * 100 + base.minute

    step = field.get("time.step", default=None)
    if step is not None:
        hours, rest = divmod(step, datetime.timedelta(hours=1))
        md["step"] = f"{step // datetime.timedelta(minutes=1)}m" if rest else hours
        # eccodes spells a zero step in the message's unit when it is below an hour ("0m"), keep it unless the
        # field was moved in time (e.g. by repeated-dates)
        moved = (md.get("date"), md.get("time")) != (raw.get("date"), raw.get("time"))
        if not step and isinstance(raw.get("step"), str) and not moved:
            md["step"] = raw["step"]

    if "number" in raw or (not raw and member is not None):
        md["number"] = _ensemble_member(member)

    if not raw:
        # Keys earthkit-data 0.x's "default" namespace added for sources without a mars namespace (xarray)
        md["variable"] = param
        if "levelist" in md:
            md["level"] = md["levelist"]
        units = field.get("labels.units", default=None)
        if units is not None:
            md["units"] = units
        valid = field.get("time.valid_datetime", default=None)
        if valid is not None:
            md["valid_datetime"] = valid.isoformat()

    return md
