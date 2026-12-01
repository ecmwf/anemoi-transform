# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""GRIB-specific routines built on the earthkit-data facade.

Everything that touches the GRIB machinery of earthkit-data (encoders,
codes handles) lives here, so that :mod:`anemoi.transform.fields` stays
format-agnostic and GRIB knowledge is confined to a single module. Together
with :mod:`anemoi.transform.fields` this is the only place in the anemoi
packages allowed to import ``earthkit.data``.
"""

import logging
from typing import Any

from anemoi.transform.fields import ensure_earthkit
from anemoi.transform.metadata import is_computed_forcing

LOG = logging.getLogger(__name__)


class _GribOutput:
    """A minimal GRIB file writer.

    earthkit-data 1.0 removed ``earthkit.data.readers.grib.output.new_grib_output``.
    This reproduces the small subset the Anemoi packages depend on
    (``write`` / ``close``) on top of the 1.0 :class:`~earthkit.data.encoders.grib.GribEncoder`.
    """

    def __init__(self, path: str):
        """Open ``path`` for writing GRIB messages."""
        self._file = open(path, "wb")

    def write(
        self,
        values: Any,
        check_nans: bool = True,
        metadata: dict | None = None,
        template: Any = None,
        missing_value: float = 9999,
        **kwargs: Any,
    ) -> None:
        """Encode one GRIB message and append it to the file.

        Parameters
        ----------
        values : Any
            The values to encode.
        check_nans : bool
            Replace NaNs in the values with ``missing_value``.
        metadata : dict, optional
            Metadata to encode; merged with ``**kwargs``.
        template : Field, optional
            A (wrapped or raw) field used as encoding template.
        missing_value : float
            The value encoded in place of NaNs.
        **kwargs : Any
            Additional metadata to encode.
        """
        from earthkit.data.encoders.grib import GribEncoder

        metadata = {**(metadata or {}), **kwargs}
        GribEncoder().encode(
            values=values,
            template=ensure_earthkit(template) if template is not None else None,
            check_nans=check_nans,
            metadata=metadata,
            missing_value=missing_value,
        ).to_file(self._file)

    def close(self) -> None:
        """Close the output file."""
        self._file.close()


def new_grib_output(path: str) -> _GribOutput:
    """Open a GRIB file for writing (earthkit-data 1.0 compatible).

    Drop-in replacement for the removed
    ``earthkit.data.readers.grib.output.new_grib_output``.

    Parameters
    ----------
    path : str
        The path of the GRIB file to create.

    Returns
    -------
    _GribOutput
        The opened GRIB writer (``write`` / ``close``).
    """
    return _GribOutput(path)


def grib_handle(field: Any) -> Any:
    """Return the GRIB codes handle backing a field.

    Encapsulates the earthkit-data private API used to reach the raw
    handle of a GRIB-backed field, so that consumers (e.g. the
    anemoi-inference GRIB encoder, which sets interdependent keys directly
    on a cloned handle) do not touch earthkit-data internals themselves.

    Parameters
    ----------
    field : Field
        The (wrapped or raw) field whose handle is requested. Must be
        backed by a GRIB message, or carry a ``handle`` attribute.

    Returns
    -------
    earthkit.data.readers.grib.handle.GribCodesHandle
        The handle of the field's GRIB message. Clone it before mutating.

    Raises
    ------
    ValueError
        If the field is not backed by a GRIB message.
    """
    # Objects that carry a handle directly (e.g. template wrappers)
    handle = getattr(field, "handle", None)
    if handle is not None:
        return handle

    raw = ensure_earthkit(field)
    get_grib = getattr(raw, "_get_grib", None)
    if get_grib is not None:
        grib = get_grib(strict=True)
        if grib is not None:
            return grib.handle
    else:
        # Public route, for fields whose GRIB keys no filter has masked
        handle = raw.get("metadata.handle", default=None)
        if handle is not None:
            return handle

    raise ValueError(f"Field is not backed by a GRIB message: {field}")


def grib_message(field: Any) -> Any:
    """Return the GRIB message behind a field, also after filters changed it, or None for fields not from GRIB.

    Filters (``set()``) mask the single raw GRIB keys of a field; the message
    behind it still has them.

    Parameters
    ----------
    field : Field
        The (wrapped or raw) field.

    Returns
    -------
    Any
        The GRIB message, or None for fields not backed by one (e.g. xarray
        fields, computed forcings).

    Raises
    ------
    RuntimeError
        If earthkit-data no longer has the accessor, rather than silently
        reading no GRIB keys.
    """
    raw = ensure_earthkit(field)
    # Private, but earthkit-data has no public route to the GRIB keys that set() masked: its GRIB encoder uses it too
    get_grib = getattr(raw, "_get_grib", None)
    if get_grib is not None:
        return get_grib()
    if raw.get(collections="metadata.ls") and not is_computed_forcing(raw):
        raise RuntimeError(f"earthkit-data has no Field._get_grib(): cannot read the GRIB keys of {raw}")
    return None


def grib_key(field: Any, key: str) -> Any:
    """Return a raw GRIB key, from the field's GRIB message when filters mask the single key.

    Parameters
    ----------
    field : Field
        The (wrapped or raw) field.
    key : str
        The GRIB key (e.g. ``"stepTypeForConversion"``).

    Returns
    -------
    Any
        The value, or None if the field has no such key.
    """
    value = field.get(f"metadata.{key}", default=None)
    if value is None and (grib := grib_message(field)) is not None:
        value = grib.get(key, default=None)
    return value


def raw_key(field: Any, key: str, collection: str) -> Any:
    """Return a raw GRIB key, from the ``metadata.<collection>`` namespace when filters mask the single key.

    Parameters
    ----------
    field : Field
        The (wrapped or raw) field.
    key : str
        The GRIB key (e.g. ``"paramId"``).
    collection : str
        The eccodes namespace holding the key (e.g. ``"parameter"``, ``"time"``).

    Returns
    -------
    Any
        The value, or None if the field has no such key.
    """
    value = field.get(f"metadata.{key}", default=None)
    if value is None:
        value = (field.get(collections=f"metadata.{collection}") or {}).get(key)
    return value


def grib_level_type(grib: Any) -> Any:
    """Return the earthkit-data level type decoded from a GRIB message.

    Parameters
    ----------
    grib : Any
        The GRIB message (see :func:`grib_message`).

    Returns
    -------
    Any
        The level type of the message's vertical component.
    """
    from earthkit.data.field.grib.vertical import GribVerticalBuilder

    return GribVerticalBuilder.build(grib).component.level_type()
