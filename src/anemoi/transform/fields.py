# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The ``Field`` and ``FieldList`` wrappers over earthkit-data."""

import datetime
import functools
import logging
import threading
import types
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

import earthkit.data as ekd
import numpy as np
import pandas as pd
from earthkit.data import Field as _EkdField
from earthkit.data import FieldList as _EkdFieldList

from anemoi.transform import _earthkit_fixes  # noqa: F401
from anemoi.transform.metadata import key_to_component, mars_keys, mars_to_component, mars_value_to_component
from anemoi.transform.units import Units

LOG = logging.getLogger(__name__)

# Sentinel returned by a Flavour when it has no value for a given metadata key.
MISSING_METADATA = object()

# Variable names for which a "missing units" warning has already been issued,
# so :meth:`Field.check_units` warns at most once per variable name (guarded by
# a lock, see the thread-safe-globals convention).
_MISSING_UNITS_WARNED: set[str | None] = set()
_MISSING_UNITS_WARNED_LOCK = threading.Lock()


def _warn_missing_units_once(name: str | None) -> None:
    """Warn once per variable name that a field carries no units to check."""
    with _MISSING_UNITS_WARNED_LOCK:
        if name in _MISSING_UNITS_WARNED:
            return
        _MISSING_UNITS_WARNED.add(name)
    warnings.warn(
        f"Field {name!r} has no units ('parameter.units'); skipping units check",
        stacklevel=3,
    )


EarthkitField = _EkdField
EarthkitFieldList = _EkdFieldList


def __getattr__(name: str) -> Any:
    """Re-export earthkit-data classes that are only imported when used."""
    if name == "XArrayFieldList":
        from earthkit.data.readers.xarray.fieldlist import XArrayFieldList

        return XArrayFieldList
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def metadata_key(key: str, default: str | None = None) -> str:
    """Translate a metadata key to its earthkit-data 1.0 component path.

    The legacy-key mapping itself lives in :mod:`anemoi.transform.metadata`
    (the single source of truth); this function adds the deprecation warning
    for user-facing surfaces that accept legacy keys.

    Component paths (keys containing a ``.``, e.g. ``parameter.variable``)
    pass through unchanged. Legacy GRIB/MARS-style keys (``param``,
    ``levelist``, ...) are translated to their component path and emit a
    :class:`DeprecationWarning`: user-facing surfaces that historically
    accept them (naming templates, the ``rename`` filter,
    :meth:`Field.with_new_metadata` kwargs, ``sel()`` kwargs) remain
    supported, but the component vocabulary is the one to use.

    Parameters
    ----------
    key : str
        The metadata key to translate — a component path or a legacy key.
    default : str, optional
        The value to return for a bare key that is not a known legacy key
        (e.g. ``f"metadata.{key}"`` to fall back to a raw GRIB key). When
        omitted, an unknown bare key raises ``ValueError``.

    Returns
    -------
    str
        The earthkit-data 1.0 component path for the key.
    """
    if "." in key:
        return key
    mapped = mars_to_component(key, default=None)
    if mapped is not None:
        warnings.warn(
            f"Metadata key {key!r} is deprecated, use {mapped!r} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return mapped
    if default is not None:
        return default
    raise ValueError(f"Unknown metadata key {key!r}. Known legacy keys: {sorted(mars_keys())}")


def _flatten_metadata(metadata: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Flatten nested metadata dicts into ``component.subkey`` path/value pairs.

    A metadata value that is itself a ``dict`` is interpreted as a component
    whose entries are its subkeys, so ``parameter={"variable": v, "units": u}``
    expands to ``parameter.variable=v`` and ``parameter.units=u``. Non-dict
    values are yielded unchanged. Nesting is handled recursively.

    Parameters
    ----------
    metadata : dict of str to Any
        The metadata mapping, possibly containing nested dict values.
    prefix : str, optional
        The component path accumulated so far (used for the recursion).

    Yields
    ------
    tuple of (str, Any)
        The dotted component path and its value.
    """
    for key, value in metadata.items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _flatten_metadata(value, full)
        else:
            yield full, value


def _wrap(value: Any) -> Any:
    if isinstance(value, _EkdFieldList):
        return FieldList(value)
    if isinstance(value, _EkdField):
        return Field(value)
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, _Wrapper):
        return value._earthkit
    return value


def ensure_anemoi(data: Any) -> Any:
    """Return ``data`` as a :class:`Field` or :class:`FieldList`.

    Wrapped objects and pandas DataFrames are returned unchanged.

    Raises
    ------
    TypeError
        If ``data`` is neither a field, a fieldlist nor a DataFrame.
    """
    if isinstance(data, (_Wrapper, pd.DataFrame)):
        return data
    if isinstance(data, (_EkdField, _EkdFieldList)):
        return _wrap(data)
    raise TypeError(f"Expected a field, a fieldlist or a DataFrame, got {type(data)}")


def ensure_earthkit(data: Any) -> Any:
    """Return ``data`` as an earthkit-data field or fieldlist.

    Earthkit-data objects and pandas DataFrames are returned unchanged.

    Raises
    ------
    TypeError
        If ``data`` is neither a field, a fieldlist nor a DataFrame.
    """
    if isinstance(data, (_EkdField, _EkdFieldList, pd.DataFrame)):
        return data
    if isinstance(data, _Wrapper):
        return data._earthkit
    raise TypeError(f"Expected a field, a fieldlist or a DataFrame, got {type(data)}")


def _pass_through(value: Any) -> Any:
    if not isinstance(value, types.MethodType):
        return _wrap(value)

    @functools.wraps(value)
    def method(*args: Any, **kwargs: Any) -> Any:
        args = [_unwrap(arg) for arg in args]
        kwargs = {key: _unwrap(arg) for key, arg in kwargs.items()}
        return _wrap(value(*args, **kwargs))

    return method


class _Wrapper:
    """Pass everything not defined here through to the wrapped earthkit-data object.

    Values returned by earthkit-data are wrapped again, so that a wrapper never
    gives back a raw earthkit-data field or fieldlist.
    """

    def __init__(self, data: Any):
        self._earthkit = data

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return _pass_through(getattr(self._earthkit, name))

    def __eq__(self, other: Any) -> bool:
        return self._earthkit is _unwrap(other)

    def __hash__(self) -> int:
        return hash(self._earthkit)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._earthkit!r})"


# The operators earthkit-data defines on fields and fieldlists. Python looks
# them up on the class, so __getattr__ does not see them.
_OPERATORS = (
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__mul__",
    "__rmul__",
    "__truediv__",
    "__rtruediv__",
    "__floordiv__",
    "__rfloordiv__",
    "__mod__",
    "__rmod__",
    "__pow__",
    "__rpow__",
    "__neg__",
    "__pos__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__ne__",
)


def _operator(name: str) -> Any:
    def method(self: _Wrapper, *args: Any) -> Any:
        return _wrap(getattr(self._earthkit, name)(*[_unwrap(arg) for arg in args]))

    method.__name__ = name
    return method


for _name in _OPERATORS:
    setattr(_Wrapper, _name, _operator(_name))


class _FieldWrapper(_Wrapper):
    """A wrapped earthkit-data field."""

    def set(self, *args: Any, **kwargs: Any) -> "Field":
        """Return a new field with the given components overridden.

        Same as :meth:`earthkit.data.Field.set`, but also accepts the
        ``proc.time_value`` / ``proc.time_method`` keys (e.g.
        ``proc.time_method="accum"`` with ``proc.time_value=timedelta(hours=6)``).
        """
        args = [_unwrap(arg) for arg in args]
        kwargs = {key: _unwrap(arg) for key, arg in kwargs.items()}
        # earthkit fix (earthkit-data 1.4.0): set() is not implemented for the proc component.
        proc = {key[len("proc.time_") :]: kwargs.pop(key) for key in list(kwargs) if key.startswith("proc.time_")}
        result = self._earthkit.set(*args, **kwargs) if (args or kwargs) else self._earthkit
        if proc:
            from earthkit.data.field.component.proc import Proc

            # The underlying set() only hides the raw metadata itself when it
            # received a (non-data, non-labels) metadata key.
            already_hidden = bool(args) or any(key.split(".", 1)[0] not in ("data", "labels") for key in kwargs)
            result = _EkdField.from_field(result, proc=Proc.from_dict({"time": proc}))
            if not already_hidden:
                # ``from_field`` keeps the raw (e.g. GRIB) ``metadata.*`` keys
                # visible, which would now be stale; replicate the hiding that
                # ``set()`` performs when it receives new metadata.
                for key in list(result._private.keys()):
                    value = result._private[key]
                    if not key.startswith("_"):
                        result._private.pop(key)
                        key = f"_{key}"
                    if hasattr(value, "sync"):
                        value = value.sync(result)
                    result._private[key] = value
        return Field(result)


class _FieldListWrapper(_Wrapper):
    """A wrapped earthkit-data fieldlist."""

    def __init__(self, data: Any = None):
        super().__init__(data if data is not None else ekd.create_fieldlist())

    def __len__(self) -> int:
        return len(self._earthkit)

    def __getitem__(self, index: Any) -> Any:
        return _wrap(self._earthkit[index])

    def __iter__(self) -> Iterator["Field"]:
        return (_wrap(field) for field in self._earthkit)

    def to_fieldlist(self) -> "FieldList":
        """Return self."""
        # earthkit fix (earthkit-data 1.4.0): see FieldList.from_source().
        return self


class FieldAPI:
    """Constructors and helpers for :class:`Field`."""

    def check_units(self, expected: str) -> None:
        """Check that the field's units match ``expected``.

        The field's declared units (``parameter.units``) are compared with
        ``expected`` in their canonical form (see
        :class:`anemoi.transform.units.Units`), so equivalent spellings
        (e.g. ``"m/s"`` and ``"m s**-1"``) are accepted.

        A field with no declared units cannot be checked: a warning is issued
        once per variable name (see :func:`_warn_missing_units_once`) and the
        check passes. Declared units that differ from ``expected`` raise a
        :class:`ValueError`.

        Parameters
        ----------
        expected : str
            The units the field is expected to carry, in any spelling.

        Raises
        ------
        ValueError
            If the field has declared units that differ from ``expected``.
        """
        units = self.get("parameter.units", default=None)
        if units is None:
            _warn_missing_units_once(self.get("parameter.variable", default=None))
            return
        if Units(units) != expected:
            raise ValueError(f"Field {self}: expected units {expected!r}, got {units!r}")

    @classmethod
    def from_components(cls, **kwargs: Any) -> "Field":
        """Create a new field from its components (see :meth:`earthkit.data.Field.from_components`)."""
        return cls(_EkdField.from_components(**{key: _unwrap(value) for key, value in kwargs.items()}))

    @classmethod
    def from_numpy(cls, array: np.ndarray, *, template: "Field", name=None, **metadata: Any) -> "Field":
        """Create a new field from a numpy array.

        The shape of the new field follows the geography of the template, not the
        shape of the array: a flat array on a 2-D grid gives a 2-D field, and a 2-D
        array on an unstructured geography gives a 1-D field. The array must have as
        many values as the template has points. To change the points, set the new
        geography first with :meth:`Field.from_latitudes_longitudes`; flat
        coordinates give a 1-D field.

        Parameters
        ----------
        array : np.ndarray
            The data for the new field.
        template : Field
            The template field to use.
        name : str, optional
            The name to attach to the new field (sets the ``labels.name`` label).
        **metadata : Any
            Additional metadata for the new field, keyed by component path
            (e.g. ``parameter.variable=...``) or by legacy key. A value that
            is itself a ``dict`` is expanded as a component, so
            ``parameter={"variable": v, "units": u}`` is equivalent to
            ``**{"parameter.variable": v, "parameter.units": u}``.

        Returns
        -------
        Field
            The new field created from the numpy array and template.
        """
        result = cls(ensure_earthkit(template).set(**{"data.values": array}))

        if metadata:
            result = cls.with_new_metadata(result, **metadata)

        if name is not None:
            result = cls.with_name(result, name)

        return result

    @classmethod
    def with_new_metadata(cls, template: "Field", **metadata: Any) -> "Field":
        """Create a new field with metadata.

        Parameters
        ----------
        template : Field
            The template field to use.
        **metadata : Any
            The metadata for the new field, keyed by component path
            (e.g. ``{"parameter.variable": ...}``) or by legacy key
            (translated via :func:`metadata_key`, with a deprecation
            warning). A value that is itself a ``dict`` is expanded as a
            component, so ``parameter={"variable": v, "units": u}`` is
            equivalent to ``**{"parameter.variable": v, "parameter.units": u}``.
            Any other bare key is stored as an arbitrary user label under the
            ``labels`` namespace (see
            :func:`anemoi.transform.metadata.key_to_component`), and legacy
            ``levtype`` values are translated (e.g. ``sfc`` -> ``surface``).

            Units given as a string are also kept as the ``labels.units``
            label: earthkit-data parses ``parameter.units`` with pint, which
            does not keep the spelling (``"Pa"`` reads back as ``"pascal"``).

        Returns
        -------
        Field
            The new field with the provided metadata.
        """
        components = {}
        for key, value in _flatten_metadata(metadata):
            component = metadata_key(key, default=key_to_component(key))
            components[component] = mars_value_to_component(key, value)
        # earthkit fix (earthkit-data 1.4.0): pint does not keep the spelling of units ("Pa" reads back as "pascal").
        if isinstance(components.get("parameter.units"), str):
            components.setdefault("labels.units", components["parameter.units"])
        return ensure_anemoi(template).set(**components)

    @classmethod
    def with_name(cls, field: "Field", name: str) -> "Field":
        """Create a new field carrying ``name`` as its ``labels.name`` label.

        Parameters
        ----------
        field : Field
            The field to name.
        name : str
            The name to attach.

        Returns
        -------
        Field
            The new named field.
        """
        return cls(ensure_earthkit(field).set(**{"labels.name": name}))

    @classmethod
    def with_valid_datetime(cls, template: "Field", date: Any) -> "Field":
        """Create a new field with a valid datetime (sets the step to 0).

        Setting the ``step`` to 0 means the ``base_datetime`` is updated to be
        equal to the new ``valid_datetime``.

        Parameters
        ----------
        template : Field
            The template field to use.
        date : Any
            The valid datetime for the new field.

        Returns
        -------
        Field
            The new field with the provided valid datetime and a step of 0.
        """
        return cls(
            ensure_earthkit(template).set(
                **{
                    "time.valid_datetime": date,
                    "time.step": datetime.timedelta(hours=0),
                }
            )
        )

    @classmethod
    def from_latitudes_longitudes(cls, template: "Field", latitudes: np.ndarray, longitudes: np.ndarray) -> "Field":
        """Create a new field from latitudes and longitudes.

        Parameters
        ----------
        template : Field
            The template field to use.
        latitudes : np.ndarray
            The latitudes for the new field.
        longitudes : np.ndarray
            The longitudes for the new field.

        Returns
        -------
        Field
            The new field with the provided latitudes and longitudes.
        """
        return cls(
            ensure_earthkit(template).set(
                **{
                    "geography.latitudes": latitudes,
                    "geography.longitudes": longitudes,
                }
            )
        )

    @classmethod
    def flavoured(cls, field: "Field", flavour: "Flavour") -> "Field":
        """Create a new field with metadata overrides computed from a flavour.

        The flavour's rules are evaluated eagerly against the field and the
        resulting values are baked into a new field via ``set()``, so they
        survive operations that drop wrapper objects (``sel``, GRIB encoding,
        rebuilding fieldlists from raw fields, ...).

        Parameters
        ----------
        field : Field
            The field to which the flavour is applied.
        flavour : Flavour
            The flavour used to resolve metadata keys; :meth:`Flavour.keys`
            gives the keys it may override.

        Returns
        -------
        Field
            The new field with the flavour's metadata applied.
        """
        field = ensure_anemoi(field)
        overrides = {}
        for key in flavour.keys():
            value = flavour(key, field)
            if value is not MISSING_METADATA:
                overrides[metadata_key(key, default=f"metadata.{key}")] = mars_value_to_component(key, value)

        if not overrides:
            return field
        return field.set(**overrides)


class FieldListAPI:
    """Constructors for :class:`FieldList`."""

    @classmethod
    def from_fields(cls, fields: list["Field"]) -> "FieldList":
        """Create a :class:`FieldList` from a list of fields.

        Parameters
        ----------
        fields : list of Field
            The fields (wrapped or raw) to build the fieldlist from.

        Returns
        -------
        FieldList
            The new fieldlist.
        """
        return cls(_EkdFieldList.from_fields([ensure_earthkit(f) for f in fields]))

    @classmethod
    def from_dicts(cls, dicts: list[dict]) -> "FieldList":
        """Create a :class:`FieldList` from a list of dictionaries.

        Parameters
        ----------
        dicts : list of dict
            One dictionary per field, with the field components (``values``,
            ``geography``, ``time``, ...), as accepted by the earthkit-data
            ``list-of-dicts`` source.

        Returns
        -------
        FieldList
            The new fieldlist.
        """
        return cls(ekd.from_source("list-of-dicts", dicts).to_fieldlist())

    @classmethod
    def from_source(cls, name: str, *args, **kwargs) -> "FieldList":
        """Create a :class:`FieldList` from an earthkit-data source.

        Wrapped ``Field``/``FieldList`` arguments are unwrapped before they
        reach earthkit-data (some sources, e.g. ``forcings``, take a field
        or fieldlist as template).

        Parameters
        ----------
        name : str
            The name of the earthkit-data source (``"file"``, ``"mars"``,
            ``"forcings"``, ...).
        *args : Any
            Positional arguments for the source.
        **kwargs : Any
            Keyword arguments for the source.

        Returns
        -------
        FieldList
            The new fieldlist.
        """
        args = tuple(_unwrap(a) for a in args)
        kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        result = ekd.from_source(name, *args, **kwargs)
        # earthkit fix (earthkit-data 1.4.0): calling .to_fieldlist() on a FieldList can corrupt lazily
        # computed fields (seen with the "forcings" source).
        if not isinstance(result, _EkdFieldList):
            result = result.to_fieldlist()
        return cls(result)

    @classmethod
    def concat(cls, *args: "FieldList") -> "FieldList":
        """Concatenate multiple fieldlists into a single :class:`FieldList`.

        In earthkit-data 1.0 ``fieldlist + fieldlist`` is element-wise
        arithmetic; this is the way to concatenate collections.

        Parameters
        ----------
        *args : FieldList
            The fieldlists (wrapped or raw) to concatenate.

        Returns
        -------
        FieldList
            The concatenated fieldlist.
        """
        result = ekd.concat(*[ensure_earthkit(arg) for arg in args])
        if not isinstance(result, _EkdFieldList):
            result = result.to_fieldlist()
        return cls(result)


class Field(FieldAPI, _FieldWrapper):
    """A thin wrapper around an earthkit-data field."""


class FieldList(FieldListAPI, _FieldListWrapper):
    """A thin wrapper around an earthkit-data fieldlist; indexing and iterating give :class:`Field` objects."""


class Flavour(ABC):
    """Base class for flavours: per-field metadata overrides.

    A flavour resolves metadata keys for a field (e.g. from a set of rules)
    and is applied with :meth:`Field.flavoured`.
    """

    @abstractmethod
    def __call__(self, key: str, field: Field) -> Any:
        """Return the flavour's value for ``key`` on ``field``.

        Parameters
        ----------
        key : str
            The metadata key being resolved.
        field : Field
            The field whose metadata is being resolved.

        Returns
        -------
        Any
            The value to use, or :data:`MISSING_METADATA` when the flavour
            has no value for this key.
        """
        pass

    @abstractmethod
    def keys(self) -> Any:
        """The metadata keys this flavour may override."""
        pass


class FieldSelection:
    """A class for specifying which fields to process."""

    ALLOWED_KEYS = {"parameter.variable", "vertical.level"}

    def __init__(self, **kwargs):
        """Build a selection from metadata key/value constraints.

        Parameters
        ----------
        **kwargs : Any
            Constraints, keyed by component path (see ``ALLOWED_KEYS``).
            Values may be scalars or lists of accepted values; ``None`` and
            empty lists mean "no constraint on this key". No constraints at
            all matches every field.
        """
        self._spec = kwargs
        self._validate_spec()
        self._sanitise_spec()
        self._all = len(self._spec) == 0

    def _validate_spec(self):
        """Reject constraint keys that are not in ``ALLOWED_KEYS``."""
        if not set(self._spec).issubset(self.ALLOWED_KEYS):
            raise ValueError(f"Invalid keys in spec: {tuple(self._spec)} - only {self.ALLOWED_KEYS} are allowed.")

    def _sanitise_spec(self):
        """Normalise constraint values to tuples, dropping empty constraints."""
        for key, value in list(self._spec.items()):
            if isinstance(value, (str, int, float, bool)):
                self._spec[key] = (value,)
            elif value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
                del self._spec[key]
            elif not isinstance(value, (list, tuple)):
                raise ValueError(f"Invalid value for key {key}: {value}")

    def match(self, field) -> bool:
        """Return whether ``field`` satisfies every constraint.

        Parameters
        ----------
        field : Field
            The field to test.

        Returns
        -------
        bool
            ``True`` when all constrained keys have one of the accepted
            values (or when the selection has no constraints), ``False``
            otherwise — including when a constrained key is missing from
            the field.
        """
        if self._all:
            return True
        try:
            return all(field.get(key) in values for key, values in self._spec.items())
        except KeyError:
            return False


# Deprecated: kept until anemoi-datasets and anemoi-inference use the wrappers.


def _warn_deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"anemoi.transform.fields.{old}() is deprecated, use {new} instead",
        DeprecationWarning,
        stacklevel=3,
    )


def new_fieldlist_from_list(fields: list) -> _EkdFieldList:
    """Deprecated: use :meth:`FieldList.from_fields`."""
    _warn_deprecated("new_fieldlist_from_list", "FieldList.from_fields()")
    return ensure_earthkit(FieldList.from_fields(fields))


def new_empty_fieldlist() -> _EkdFieldList:
    """Deprecated: use ``FieldList()``."""
    _warn_deprecated("new_empty_fieldlist", "FieldList()")
    return ensure_earthkit(FieldList())


def new_field_from_numpy(array: np.ndarray, *, template: Any, **metadata: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.from_numpy`."""
    _warn_deprecated("new_field_from_numpy", "Field.from_numpy()")
    return ensure_earthkit(Field.from_numpy(array, template=template, **metadata))


def new_field_with_valid_datetime(template: Any, date: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.with_valid_datetime`."""
    _warn_deprecated("new_field_with_valid_datetime", "Field.with_valid_datetime()")
    return ensure_earthkit(Field.with_valid_datetime(template, date))


def new_field_with_metadata(template: Any, **metadata: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.with_new_metadata`."""
    _warn_deprecated("new_field_with_metadata", "Field.with_new_metadata()")
    return ensure_earthkit(Field.with_new_metadata(template, **metadata))


def new_field_with_units(template: Any, units: str) -> _EkdField:
    """Deprecated: use :meth:`Field.with_new_metadata`."""
    _warn_deprecated("new_field_with_units", "Field.with_new_metadata()")
    return ensure_earthkit(Field.with_new_metadata(template, units=units))


def new_field_from_latitudes_longitudes(template: Any, latitudes: np.ndarray, longitudes: np.ndarray) -> _EkdField:
    """Deprecated: use :meth:`Field.from_latitudes_longitudes`."""
    _warn_deprecated("new_field_from_latitudes_longitudes", "Field.from_latitudes_longitudes()")
    return ensure_earthkit(Field.from_latitudes_longitudes(template, latitudes, longitudes))


def new_field_from_grid(template: Any, grid: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.from_latitudes_longitudes`."""
    _warn_deprecated("new_field_from_grid", "Field.from_latitudes_longitudes()")
    return ensure_earthkit(Field.from_latitudes_longitudes(template, *grid.latlon()))


def new_flavoured_field(field: Any, flavour: "Flavour") -> _EkdField:
    """Deprecated: use :meth:`Field.flavoured`."""
    _warn_deprecated("new_flavoured_field", "Field.flavoured()")
    return ensure_earthkit(Field.flavoured(field, flavour))
