# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The wrapper ``Field`` / ``FieldList`` abstraction over earthkit-data.

This module owns everything that pertains to fields and fieldlists: the
wrapper classes themselves and their constructors (``FieldList.from_source``,
``FieldList.concat``, ``Field.from_numpy``, ...). GRIB-specific routines
live in :mod:`anemoi.transform.grib`; non-field earthkit-data utilities
(dates, patterns, availability, temporary files, ...) are imported from
``earthkit.data`` directly at their call sites.
"""

import datetime
import logging
import threading
import warnings
from abc import ABC
from abc import abstractmethod
from collections.abc import Iterator
from typing import Any

import earthkit.data as ekd
import numpy as np
from earthkit.data import Field as _EkdField
from earthkit.data import FieldList as _EkdFieldList
from earthkit.data.core.order import build_remapping

from anemoi.transform.data import DataContainer
from anemoi.transform.metadata import key_to_component
from anemoi.transform.metadata import mars_keys
from anemoi.transform.metadata import mars_to_component
from anemoi.transform.metadata import mars_value_to_component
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


# Raw earthkit-data types, exposed under explicit names so they do not clash
# with the wrapper ``Field`` / ``FieldList`` classes defined below (which are
# the intended abstraction for gridded data collections).
EarthkitField = _EkdField
EarthkitFieldList = _EkdFieldList

# earthkit 1.0rc12 compatibility shim (moved here from anemoi-datasets so that
# earthkit-data internals are only ever touched in this module):
# ``earthkit.data.utils.unique.build_remapping`` always returns ``None`` (bug).
# Patch it to actually return the built remapping. Remove when fixed upstream.
import earthkit.data.utils.unique as _ekd_unique  # noqa: E402

if not getattr(_ekd_unique, "_build_remapping_patched", False):

    def _patched_unique_build_remapping(remapping: Any, patch: Any) -> Any:
        """Fixed version of ``earthkit.data.utils.unique.build_remapping``."""
        if remapping is not None or patch is not None:
            return build_remapping(remapping, patch)
        return None

    _ekd_unique.build_remapping = _patched_unique_build_remapping
    _ekd_unique._build_remapping_patched = True


def __getattr__(name: str) -> Any:
    """Lazily re-export heavier / optional earthkit-data internals.

    Kept out of the eager import block so that importing
    :mod:`anemoi.transform.fields` stays cheap; the underlying module is only
    imported on first access (PEP 562).
    """
    _lazy = {
        "XArrayFieldList": (
            "earthkit.data.readers.xarray.fieldlist",
            "XArrayFieldList",
        ),
    }
    if name in _lazy:
        import importlib

        module_name, attr = _lazy[name]
        return getattr(importlib.import_module(module_name), attr)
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


def _unwrap_field(field: "Field | _EkdField") -> _EkdField:
    """Return the underlying earthkit field for either a wrapped or raw field."""
    return field._field if isinstance(field, Field) else field


def _unwrap_fieldlist(fieldlist: "FieldList | _EkdFieldList") -> _EkdFieldList:
    """Return the underlying earthkit fieldlist for either a wrapped or raw fieldlist."""
    return fieldlist._fieldlist if isinstance(fieldlist, FieldList) else fieldlist


def _unwrap_any(value: Any) -> Any:
    """Unwrap a value for consumption by earthkit-data, if it is a wrapped Field/FieldList.

    Some earthkit-data sources (e.g. ``forcings``) take a field or fieldlist as
    an argument to use as a template; they only know about raw earthkit-data
    types, so any wrapper must be stripped before the value reaches them.
    """
    if isinstance(value, FieldList):
        return _unwrap_fieldlist(value)
    if isinstance(value, Field):
        return _unwrap_field(value)
    return value


class Field:
    """A thin, transparent wrapper around an earthkit-data field.

    Attribute access that is not explicitly defined here is delegated to the
    underlying earthkit field, so component accessors such as ``parameter``,
    ``time``, ``geography``, ``vertical`` and ``ensemble`` remain available.
    """

    def __init__(self, field: _EkdField | None = None):
        """Wrap a raw earthkit-data field.

        Parameters
        ----------
        field : earthkit.data.Field, optional
            The underlying earthkit-data field.
        """
        self._field = field

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the underlying earthkit field.

        Only called when normal attribute lookup fails, so the wrapper's
        own methods and properties take precedence.
        """
        if name == "_field":
            raise AttributeError(name)
        return getattr(self._field, name)

    @property
    def name(self) -> str:
        """The name of the field (the ``labels.name`` label).

        The name is attached by a naming scheme (see
        :mod:`anemoi.transform.naming`) or explicitly with
        :meth:`with_name`; accessing it on a field that has not been
        named is an error.
        """
        name = self._field.get("labels.name", default=None)
        if name is None:
            raise ValueError(f"Field has no name (labels.name not set): {self._field}")
        return name

    @property
    def valid_datetime(self) -> datetime.datetime:
        """The valid datetime of the field (``time.valid_datetime``), timezone-naive."""
        value = self._field.get("time.valid_datetime", default=None)
        if value is None:
            raise ValueError(f"Field has no valid datetime: {self._field}")
        assert isinstance(value, datetime.datetime), f"Expected a datetime, got {type(value)}: {value!r}"
        assert value.tzinfo is None, f"Expected a timezone-naive datetime, got {value!r}"
        return value

    @property
    def param(self) -> str:
        """The variable name of the field (``parameter.variable``)."""
        value = self._field.get("parameter.variable", default=None)
        if value is None:
            raise ValueError(f"Field has no variable name: {self._field}")
        return value

    @property
    def number(self) -> int:
        """The ensemble member of the field (``ensemble.member``), as an int.

        ``ensemble.member`` is set for any source (not only GRIB, unlike
        ``metadata.number``) and is a string in earthkit-data 1.x. Fields
        that carry no ensemble information are member 0, following the
        convention used throughout the pipelines.
        """
        member = self._field.get("ensemble.member", default=None)
        return 0 if member is None else int(member)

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
        units = self._field.get("parameter.units", default=None)
        if units is None:
            _warn_missing_units_once(self._field.get("parameter.variable", default=None))
            return
        if Units(units) != expected:
            raise ValueError(f"Field {self._field}: expected units {expected!r}, got {units!r}")

    # === forwarded methods for Field class

    def set(self, *args, **kwargs) -> "Field":
        """Return a new :class:`Field` with the given components overridden.

        Thin forward of :meth:`earthkit.data.Field.set` that re-wraps the
        result, with one addition: ``proc.time_value`` / ``proc.time_method``
        keys are supported (e.g. ``proc.time_method="accum"`` with
        ``proc.time_value=timedelta(hours=6)`` for a 6h accumulation).
        earthkit-data 1.0 does not implement ``set()`` on the ``proc``
        component, so these are routed through
        :meth:`earthkit.data.Field.from_field` with a rebuilt ``Proc``
        component instead.
        """
        proc = {key[len("proc.time_") :]: kwargs.pop(key) for key in list(kwargs) if key.startswith("proc.time_")}
        result = self._field.set(*args, **kwargs) if (args or kwargs) else self._field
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

    def get(self, *args, **kwargs) -> Any:
        """Get a metadata value by component path (e.g. ``"vertical.level"``).

        Thin forward of :meth:`earthkit.data.Field.get`.
        """
        return self._field.get(*args, **kwargs)

    def to_numpy(self, *args, **kwargs) -> Any:
        """Return the field values as a numpy array.

        Thin forward of :meth:`earthkit.data.Field.to_numpy`.
        """
        return self._field.to_numpy(*args, **kwargs)

    # ===
    @classmethod
    def from_components(cls, **kwargs: Any) -> "Field":
        """Create a new field from its components.

        This is a thin wrapper around :meth:`earthkit.data.Field.from_components`
        that returns a wrapped :class:`Field`.

        Parameters
        ----------
        **kwargs : Any
            The components of the field (e.g. ``values``, ``parameter``,
            ``geography``, ``time``, ``labels``, ...).

        Returns
        -------
        Field
            The new field created from the given components.
        """
        return cls(_EkdField.from_components(**kwargs))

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
        result = cls(_unwrap_field(template).set(**{"data.values": array}))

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
        if isinstance(components.get("parameter.units"), str):
            components.setdefault("labels.units", components["parameter.units"])
        template = template if isinstance(template, cls) else cls(template)
        return template.set(**components)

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
        return cls(_unwrap_field(field).set(**{"labels.name": name}))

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
            _unwrap_field(template).set(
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
            _unwrap_field(template).set(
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
        raw = _unwrap_field(field)
        wrapped = field if isinstance(field, Field) else cls(raw)
        overrides = {}
        for key in flavour.keys():
            value = flavour(key, wrapped)
            if value is not MISSING_METADATA:
                overrides[metadata_key(key, default=f"metadata.{key}")] = mars_value_to_component(key, value)

        if not overrides:
            return wrapped
        return cls(raw.set(**overrides))


class FieldList(DataContainer):
    """A thin, transparent wrapper around an earthkit-data fieldlist.

    Iterating or indexing a :class:`FieldList` yields :class:`Field` objects.
    Attribute access that is not explicitly defined here is delegated to the
    underlying earthkit fieldlist.
    """

    def __init__(self, fieldlist: _EkdFieldList | None = None):
        """Wrap a raw earthkit-data fieldlist.

        Parameters
        ----------
        fieldlist : earthkit.data.FieldList, optional
            The underlying earthkit-data fieldlist. When omitted, the
            fieldlist is empty.
        """
        self._fieldlist = fieldlist if fieldlist is not None else ekd.create_fieldlist()
        self._fields: list[Field] | None = None

    @property
    def _underlying(self) -> _EkdFieldList:
        """The underlying earthkit-data fieldlist (see :class:`DataContainer`)."""
        return self._fieldlist

    @property
    def _wrapped(self) -> list[Field]:
        """The fields as wrapped :class:`Field` objects (built lazily, cached)."""
        if self._fields is None:
            self._fields = [f if isinstance(f, Field) else Field(f) for f in self._fieldlist]
        return self._fields

    @classmethod
    def from_fields(cls, fields: list[Field]) -> "FieldList":
        """Create a :class:`FieldList` from a list of fields.

        Parameters
        ----------
        fields : list of Field
            The fields (wrapped or raw) to build the fieldlist from. The
            identity of wrapped fields is preserved: indexing the result
            returns the same objects.

        Returns
        -------
        FieldList
            The new fieldlist.
        """
        fields = [f if isinstance(f, Field) else Field(f) for f in fields]
        result = cls(ekd.create_fieldlist([f._field for f in fields]))
        # Preserve the identity of the provided fields.
        result._fields = fields
        return result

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
        args = tuple(_unwrap_any(a) for a in args)
        kwargs = {k: _unwrap_any(v) for k, v in kwargs.items()}
        result = ekd.from_source(name, *args, **kwargs)
        # Calling .to_fieldlist() on a value that is already a FieldList
        # (e.g. when a source is mocked in tests) can corrupt some
        # lazily-computed fields (observed with the "forcings" source), so
        # only convert when the source hasn't already produced one.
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
        result = ekd.concat(*[_unwrap_fieldlist(arg) for arg in args])
        # See the comment in from_source(): avoid a redundant .to_fieldlist()
        # call, which can corrupt already-materialised fields.
        if not isinstance(result, _EkdFieldList):
            result = result.to_fieldlist()
        return cls(result)

    def to_fieldlist(self) -> "FieldList":
        """Return self.

        Without this, ``.to_fieldlist()`` (a common idiom for normalising an
        earthkit-data source into a fieldlist) would fall through to
        ``__getattr__`` and delegate to the underlying earthkit fieldlist,
        silently unwrapping this object back into a raw earthkit type.
        """
        return self

    def sel(self, *args, **kwargs) -> "FieldList":
        """Select a subset of the fields.

        Thin forward of :meth:`earthkit.data.FieldList.sel` that re-wraps
        the result.

        Parameters
        ----------
        *args : Any
            Positional arguments for ``sel``.
        **kwargs : Any
            Selection criteria, keyed by component path (e.g.
            ``sel(**{"labels.name": "2t"})``).

        Returns
        -------
        FieldList
            The selected fields.
        """
        return FieldList(self._fieldlist.sel(*args, **kwargs))

    def order_by(self, *args, **kwargs) -> "FieldList":
        """Order the fields.

        Thin forward of :meth:`earthkit.data.FieldList.order_by` that
        re-wraps the result.

        Parameters
        ----------
        *args : Any
            Ordering keys, as component paths (e.g.
            ``order_by("labels.name")``).
        **kwargs : Any
            Additional ordering options.

        Returns
        -------
        FieldList
            The ordered fields.
        """
        return FieldList(self._fieldlist.order_by(*args, **kwargs))

    def __len__(self) -> int:
        """Return the number of fields."""
        return len(self._fieldlist)

    def __getitem__(self, index: int) -> Field:
        """Return the field at ``index``, as a wrapped :class:`Field`."""
        return self._wrapped[index]

    def __iter__(self):
        """Iterate over the fields, as wrapped :class:`Field` objects."""
        return iter(self._wrapped)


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


# --------------------------------------------------------------------------- #
# Deprecated free-function API.
#
# Kept so that downstream packages (anemoi-datasets, anemoi-inference) can
# migrate to the Field / FieldList wrappers at their own pace. They accept
# wrapped or raw fields and, as before, return raw earthkit-data objects.
# --------------------------------------------------------------------------- #


def _warn_deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"anemoi.transform.fields.{old}() is deprecated, use {new} instead",
        DeprecationWarning,
        stacklevel=3,
    )


def _legacy_with_metadata(template: Any, **metadata: Any) -> _EkdField:
    components = {key_to_component(key): mars_value_to_component(key, value) for key, value in metadata.items()}
    if isinstance(components.get("parameter.units"), str):
        components.setdefault("labels.units", components["parameter.units"])
    return _unwrap_field(template).set(**components)


def new_fieldlist_from_list(fields: list) -> _EkdFieldList:
    """Deprecated: use :meth:`FieldList.from_fields`."""
    _warn_deprecated("new_fieldlist_from_list", "FieldList.from_fields()")
    return ekd.create_fieldlist([_unwrap_field(f) for f in fields])


def new_empty_fieldlist() -> _EkdFieldList:
    """Deprecated: use ``FieldList()``."""
    _warn_deprecated("new_empty_fieldlist", "FieldList()")
    return ekd.create_fieldlist()


def new_field_from_numpy(array: np.ndarray, *, template: Any, **metadata: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.from_numpy`."""
    _warn_deprecated("new_field_from_numpy", "Field.from_numpy()")
    new_data = _unwrap_field(template).set(**{"data.values": array})
    if not metadata:
        return new_data
    return _legacy_with_metadata(new_data, **metadata)


def new_field_with_valid_datetime(template: Any, date: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.with_valid_datetime`."""
    _warn_deprecated("new_field_with_valid_datetime", "Field.with_valid_datetime()")
    template = _unwrap_field(template)
    time = template.time.set(valid_datetime=date, step=datetime.timedelta(hours=0))
    return template.set(time=time)


def new_field_with_metadata(template: Any, **metadata: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.with_new_metadata`."""
    _warn_deprecated("new_field_with_metadata", "Field.with_new_metadata()")
    return _legacy_with_metadata(template, **metadata)


def new_field_with_units(template: Any, units: str) -> _EkdField:
    """Deprecated: use :meth:`Field.with_new_metadata`."""
    _warn_deprecated("new_field_with_units", "Field.with_new_metadata()")
    return _legacy_with_metadata(template, units=units)


def new_field_from_latitudes_longitudes(template: Any, latitudes: np.ndarray, longitudes: np.ndarray) -> _EkdField:
    """Deprecated: use :meth:`Field.from_latitudes_longitudes`."""
    _warn_deprecated("new_field_from_latitudes_longitudes", "Field.from_latitudes_longitudes()")
    return _unwrap_field(template).set(**{"geography.latitudes": latitudes, "geography.longitudes": longitudes})


def new_field_from_grid(template: Any, grid: Any) -> _EkdField:
    """Deprecated: use :meth:`Field.from_latitudes_longitudes`."""
    _warn_deprecated("new_field_from_grid", "Field.from_latitudes_longitudes()")
    latitudes, longitudes = grid.latlon()
    return _unwrap_field(template).set(**{"geography.latitudes": latitudes, "geography.longitudes": longitudes})


def new_flavoured_field(field: Any, flavour: Flavour) -> _EkdField:
    """Deprecated: use :meth:`Field.flavoured`."""
    _warn_deprecated("new_flavoured_field", "Field.flavoured()")
    metadata = {}
    for key in flavour.keys():
        value = flavour(key, field)
        if value is not MISSING_METADATA:
            metadata[key] = value
    if not metadata:
        return _unwrap_field(field)
    return _legacy_with_metadata(field, **metadata)
