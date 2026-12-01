# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Mapping between MARS-style metadata keys and earthkit-data component keys.

earthkit-data 1.0 replaced flat MARS-style metadata keys (``param``, ``levelist``,
...) with namespaced component keys (``parameter.variable``, ``vertical.level``,
...). This module is the single source of truth for that mapping.

All the keys below can be both read (``field.get(key)``) and written
(``field.set(**{key: value})``).
"""

from typing import Any

import earthkit.data as ekd

# MARS-style metadata key -> earthkit-data component key.
_MARS_TO_COMPONENT: dict[str, str] = {
    "param": "parameter.variable",
    "units": "parameter.units",
    "levtype": "vertical.level_type",
    "levelist": "vertical.level",
    "number": "ensemble.member",
    "step": "time.step",
    "valid_datetime": "time.valid_datetime",
    "base_datetime": "time.base_datetime",
}

# earthkit-data component key -> MARS-style metadata key.
_COMPONENT_TO_MARS: dict[str, str] = {v: k for k, v in _MARS_TO_COMPONENT.items()}

# Alternative spellings of MARS-style keys, accepted on input only (so the
# component -> MARS mapping above stays one-to-one).
_MARS_ALIASES: dict[str, str] = {
    "shortName": "param",
    "level": "levelist",
}

# MARS levtype -> earthkit-data level type name.
_LEVTYPE_TO_LEVEL_TYPE: dict[str, str] = {
    "sfc": "surface",
    "pl": "pressure",
    "ml": "hybrid",
    "pv": "potential_vorticity",
    "pt": "potential_temperature",
    "sol": "soil_layer",
}

# earthkit-data level type name -> MARS levtype. MARS files some other level types under "sfc" too.
# NB the keys must be earthkit-data level type *names*: get_level_type() silently
# registers unknown names instead of raising, so a typo here would simply never
# match. test_variable_level_type_mapping_keys_are_known guards against that.
# earthkit-data level type -> MARS ``levtype``. Many-to-one: single-level
# vertical coordinates (mean sea, entire atmosphere, ...) are all MARS ``sfc``.
LEVEL_TYPE_TO_LEVTYPE: dict[str, str] = {
    **{v: k for k, v in _LEVTYPE_TO_LEVEL_TYPE.items()},
    "depth_below_land_layer": "sfc",
    "depth_below_land_level": "sfc",
    "height_above_ground_level": "sfc",
    "mean_sea": "sfc",
    "entire_atmosphere": "sfc",
}

# Sentinel so that None can be passed as a default.
_RAISE = object()

# Label holding the parameter name given by a ``rename`` of ``param``. The
# underlying metadata (and so the MARS request) keeps the source parameter;
# naming templates use the renamed one for ``{param}`` (so a renamed field
# keeps its level in its name, e.g. ``temperature_500``).
RENAMED_PARAM_LABEL = "labels.param"

# earthkit-data namespace for arbitrary, non-standard metadata.
LABELS_NAMESPACE = "labels"


def mars_to_component(key: str, default: Any = _RAISE) -> Any:
    """Map a MARS-style metadata key to its earthkit-data component key.

    Parameters
    ----------
    key : str
        The MARS-style metadata key, e.g. ``"param"``.
    default : Any, optional
        Value to return if the key is unknown. If not given, a KeyError is raised.

    Returns
    -------
    Any
        The component key, e.g. ``"parameter.variable"``, or ``default``.

    Raises
    ------
    KeyError
        If the key is unknown and no default was given.
    """
    key = _MARS_ALIASES.get(key, key)
    if key in _MARS_TO_COMPONENT:
        return _MARS_TO_COMPONENT[key]
    if default is _RAISE:
        raise KeyError(f"Unknown MARS metadata key '{key}'. Known keys are: {sorted(mars_keys())}")
    return default


def component_to_mars(key: str, default: Any = _RAISE) -> Any:
    """Map an earthkit-data component key to its MARS-style metadata key.

    Parameters
    ----------
    key : str
        The component key, e.g. ``"parameter.variable"``.
    default : Any, optional
        Value to return if the key is unknown. If not given, a KeyError is raised.

    Returns
    -------
    Any
        The MARS-style key, e.g. ``"param"``, or ``default``.

    Raises
    ------
    KeyError
        If the key is unknown and no default was given.
    """
    if key in _COMPONENT_TO_MARS:
        return _COMPONENT_TO_MARS[key]
    if default is _RAISE:
        raise KeyError(f"Unknown component metadata key '{key}'. Known keys are: {sorted(component_keys())}")
    return default


def mars_keys() -> frozenset[str]:
    """The set of known MARS-style metadata keys.

    Returns
    -------
    frozenset[str]
        The known MARS-style keys.
    """
    return frozenset(_MARS_TO_COMPONENT)


def component_keys() -> frozenset[str]:
    """The set of known earthkit-data component keys.

    Returns
    -------
    frozenset[str]
        The known component keys.
    """
    return frozenset(_COMPONENT_TO_MARS)


def mars_value_to_component(key: str, value: Any) -> Any:
    """Translate the value of a MARS-style key to the earthkit-data vocabulary.

    Only ``levtype`` values differ (e.g. ``sfc`` -> ``surface``). Other values,
    and level types without an earthkit-data equivalent, are returned unchanged.

    Parameters
    ----------
    key : str
        The MARS-style metadata key.
    value : Any
        The MARS-style value.

    Returns
    -------
    Any
        The value to set on the component.
    """
    if key == "levtype":
        return _LEVTYPE_TO_LEVEL_TYPE.get(value, value)
    return value


def component_value_to_mars(key: str, value: Any) -> Any:
    """Translate a component value to the vocabulary of the MARS-style key ``key``.

    Only ``levtype`` values differ (e.g. ``surface`` -> ``sfc``). Other values,
    and level types without a MARS equivalent, are returned unchanged.

    Parameters
    ----------
    key : str
        The MARS-style metadata key.
    value : Any
        The component value.

    Returns
    -------
    Any
        The MARS-style value.
    """
    if key == "levtype":
        return LEVEL_TYPE_TO_LEVTYPE.get(value, value)
    return value


def key_to_component(key: str) -> str:
    """Map a user-supplied metadata key to the key to use with ``field.set()``.

    Three kinds of key are accepted:

    * a MARS-style key (e.g. ``param``) is mapped to its component key
      (``parameter.variable``);
    * an already-namespaced component key (e.g. ``parameter.variable``,
      ``geography.latitudes``) is passed through unchanged;
    * anything else is treated as an arbitrary user label and stored under the
      ``labels`` namespace (e.g. ``anemoi_origin`` -> ``labels.anemoi_origin``).

    Note the dotted form ``labels.x`` must be used rather than ``labels={...}``:
    the former merges into the existing labels, the latter replaces them.

    Parameters
    ----------
    key : str
        The metadata key.

    Returns
    -------
    str
        The key to pass to ``field.set()``.
    """
    if "." in key:
        return key
    return mars_to_component(key, default=f"{LABELS_NAMESPACE}.{key}")


def get_metadata(field: ekd.Field, key: str, default: Any = _RAISE) -> Any:
    """Get a metadata value from a field by key.

    Keys are resolved in order: as a raw metadata key (e.g. a GRIB key such as
    ``shortName``), then as an earthkit-data component key (mapping MARS-style
    keys such as ``param`` on the way), then in the ``labels`` namespace.

    An already-namespaced key (e.g. ``metadata.centre``, ``parameter.variable``)
    is looked up directly with ``field.get()``: ``field.metadata()`` accepts bare
    keys only, as it prefixes the ``metadata`` namespace itself, and the ``labels``
    fallback would change the namespace the caller explicitly asked for.

    Note that ``field.get()`` returns None both for a key the field does not have
    and for a key whose value is None, so the two cannot be told apart here; a
    None value is treated as "not found" and resolution continues.

    Raw GRIB keys are only available until the field's metadata is changed: after
    a ``set()`` of any component key (e.g. through :func:`new_field_with_metadata`,
    a flavour, or a new geography), keys such as ``shortName`` or ``paramId`` are
    no longer found. Use ``param`` (or ``parameter.variable``) for the variable
    name, which is kept. Setting only the data values or labels keeps the raw keys.

    Parameters
    ----------
    field : ekd.Field
        The field to read the metadata from.
    key : str
        The metadata key. Can be a raw metadata key, a MARS-style key, an
        earthkit-data component key, or a user label.
    default : Any, optional
        Value to return if the key cannot be resolved. If not given, a KeyError
        is raised.

    Returns
    -------
    Any
        The metadata value, or ``default``.

    Raises
    ------
    KeyError
        If the key cannot be resolved and no default was given.
    """
    bare = "." not in key

    if bare:
        try:
            return field.metadata(key)
        except KeyError:
            pass

    candidates = [mars_to_component(key, default=key)]
    if bare:
        candidates.append(f"{LABELS_NAMESPACE}.{key}")

    for candidate in candidates:
        value = field.get(candidate)
        if value is not None:
            if candidate == mars_to_component(key, default=None):
                value = component_value_to_mars(key, value)
            return value

    if default is _RAISE:
        raise KeyError(f"Cannot get metadata for key '{key}'")
    return default


# Computed forcing variables (built by the ``forcings`` source from a template
# field): identified by name alone, their GRIB metadata (if any) is the template's.
COMPUTED_FORCINGS = frozenset(
    [
        "cos_julian_day",
        "cos_latitude",
        "cos_local_time",
        "cos_longitude",
        "cos_solar_zenith_angle",
        "insolation",
        "latitude",
        "longitude",
        "sin_julian_day",
        "sin_latitude",
        "sin_local_time",
        "sin_longitude",
    ]
)


def is_computed_forcing(field: Any) -> bool:
    """Whether a field is a computed forcing, whose GRIB metadata (if any) is its template's.

    Parameters
    ----------
    field : Field
        The (wrapped or raw) field.

    Returns
    -------
    bool
        True if the field's variable is a known computed forcing.
    """
    return field.get("parameter.variable", default=None) in COMPUTED_FORCINGS
