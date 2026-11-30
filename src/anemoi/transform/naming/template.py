# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import re
from typing import Any

from anemoi.transform import Field
from anemoi.transform.fields import metadata_key
from anemoi.transform.metadata import COMPUTED_FORCINGS
from anemoi.transform.metadata import RENAMED_PARAM_LABEL
from anemoi.transform.naming import Naming
from anemoi.transform.naming import naming_registry

LOG = logging.getLogger(__name__)


# Pattern that matches bare {key} or {key:type} template variables but leaves
# already-prefixed {component.key} forms (e.g. {parameter.variable}) untouched.
# Group 1: key name (no dots → bare key).  Group 2: optional eccodes type
# qualifier (e.g. ":d" for double, ":l" for long).
_BARE_TEMPLATE_VAR = re.compile(r"\{(\w+)(:\w+)?\}")

# Splits a template into alternating literal / key parts, e.g.
# "{parameter.variable}_{vertical.level}" -> ["", "parameter.variable", "_",
# "vertical.level", ""].  Odd indices are keys.
_TEMPLATE_SPLIT = re.compile(r"\{([^}]*)\}")

# Computed forcing variables are identified by name alone and never carry a
# meaningful level distinction: any level suffix inherited from the template
# field they were built from is stripped from their name.


def _to_earthkit10_template(template: str) -> str:
    """Translate bare ``{key}`` → earthkit 1.0 path ``{component.key}``.

    Known legacy keys (``param``, ``level``) are mapped to their earthkit 1.0
    equivalents (``parameter.variable``, ``vertical.level``); ``levelist`` is
    the level of the field's name (:data:`NAME_LEVEL`, see :func:`name_level`).
    Already-prefixed forms such as ``{parameter.variable}`` are left unchanged
    (idempotent).  Unknown bare keys fall back to ``{metadata.key}`` so that
    custom template entries still work.

    Eccodes type qualifiers (e.g. ``{level:d}`` for double) are preserved:
    the base key is mapped and the qualifier is appended.  When a type
    qualifier is present, the mapping always targets ``metadata.key:type``
    (not a component path) because component paths like ``vertical.level:d``
    are not supported.
    """

    def _replace(m: re.Match) -> str:
        key = m.group(1)
        type_qual = m.group(2) or ""  # e.g. ":d" or ""

        if type_qual:
            # Type-qualified keys must use metadata.key:type — component
            # paths (e.g. vertical.level:d) do not support eccodes types.
            return "{metadata." + key + type_qual + "}"
        if key == "levelist":
            # The MARS levelist, not the GRIB level (see :func:`name_level`)
            return "{" + NAME_LEVEL + "}"
        return "{" + metadata_key(key, default=f"metadata.{key}") + "}"

    return _BARE_TEMPLATE_VAR.sub(_replace, template)


# Template key standing for the level of a field's name (``{levelist}``).
NAME_LEVEL = "anemoi.name_level"


def name_level(field: Field) -> Any:
    """Return the level of a field's name (``{levelist}`` in a naming template), or None.

    This is eccodes' ``levelist`` key, as earthkit-data 0.x gave it. eccodes has none for many single-level
    fields (e.g. ECMWF soil layers or 10 m fields, filed under MARS ``levtype=sfc``), whose ``vertical.level``
    is their GRIB level (7, 10). A flavour or a filter that sets the level of such a field is followed, also to
    its GRIB level (a flavour records it on the field), and one that sets it to None removes it, as in 0.x.
    Computed forcings have no level.

    Parameters
    ----------
    field : Field
        The (wrapped or raw) field.

    Returns
    -------
    Any
        The level, or None.
    """
    from anemoi.transform.flavour import FLAVOUR_LEVEL_LABEL
    from anemoi.transform.grib import grib_message

    if field.get("parameter.variable", default=None) in COMPUTED_FORCINGS:
        return None
    # Only readable on fields no filter has changed
    levelist = field.get("metadata.levelist", default=None)
    if levelist is not None:
        return levelist
    level = field.get("vertical.level", default=None)
    grib = grib_message(field)
    if grib is None and level == 0:
        # earthkit-data 1.0 gives surface-type fields a level of 0 rather than None
        return None
    if level is None or grib is None or grib.get("levelist", default=None) is not None:
        return level
    if field.get(FLAVOUR_LEVEL_LABEL, default=False):
        return level
    # The filters that set the level of such a field change it (e.g. soil_to_levtype_sol)
    return None if level == grib.get("level", default=None) else level


def _template_value(field: Field, key: str) -> Any:
    """Return the value of a template key for a field, or None when the name has no such part."""
    if key == NAME_LEVEL:
        return name_level(field)
    if key == "parameter.variable" and (renamed := field.get(RENAMED_PARAM_LABEL, default=None)) is not None:
        return renamed
    value = field.get(key, default=None)
    if key == "vertical.level" and (value == 0 or field.get("parameter.variable", default=None) in COMPUTED_FORCINGS):
        # earthkit-data 1.0 gives surface-type fields a level of 0 rather than None, and
        # computed forcings inherit the level of the field they were built from
        return None
    return value


@naming_registry.register("template")
class TemplateNaming(Naming):
    """Name fields by evaluating a ``{key}`` template against their metadata.

    Bare legacy keys (``param``, ``level``) are translated to their earthkit
    1.0 component paths and ``levelist`` is the level of the field's name
    (see :func:`name_level`); unknown bare keys are looked up under
    ``metadata.``.  Surface fields (level 0) and computed forcings have no
    level in their name.
    """

    def __init__(self, template: str) -> None:
        self.template = template
        self._parts = _TEMPLATE_SPLIT.split(_to_earthkit10_template(template))

    def name(self, field: Field) -> str:
        # Missing values drop the preceding literal separator (so a surface
        # field named with "{param}_{levelist}" is "2t", not "2t_") — the
        # same behaviour as earthkit-data's Remapping.
        bits: list[str] = []
        for i, part in enumerate(self._parts):
            if i % 2:
                value = _template_value(field, part)
                if value is None:
                    bits = bits[:-1]
                else:
                    bits.append(str(value))
            else:
                bits.append(part)
        return "".join(bits)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.template!r})"
