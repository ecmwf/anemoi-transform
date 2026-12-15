# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import functools
import logging
from abc import abstractmethod
from collections.abc import Callable
from functools import singledispatchmethod
from typing import Any

import numpy as np
import pandas as pd

from anemoi.transform.fields import EarthkitFieldList, Field, FieldList, FieldSelection, ensure_anemoi, ensure_earthkit
from anemoi.transform.transform import Transform

LOG = logging.getLogger(__name__)


def _accept_earthkit(method: Callable) -> Callable:
    """Deprecated: let a filter take a raw earthkit-data fieldlist, and give one back."""

    @functools.wraps(method)
    def wrapper(self: Any, data: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(data, EarthkitFieldList):
            return method(self, data, *args, **kwargs)
        result = method(self, ensure_anemoi(data), *args, **kwargs)
        return ensure_earthkit(result) if isinstance(result, FieldList) else result

    return wrapper


class Filter(Transform):
    """A filter transform that processes field data."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in ("forward", "backward"):
            if callable(cls.__dict__.get(name)):
                setattr(cls, name, _accept_earthkit(cls.__dict__[name]))


class DispatchingFilter(Transform):
    """A filter transform that processes either tabular or field data."""

    @classmethod
    def _ensure_specialist_forward_provided(cls):
        if cls is DispatchingFilter:
            return

        def overridden(name):
            return getattr(cls, name) is not getattr(DispatchingFilter, name)

        if not (overridden("forward_fields") or overridden("forward_tabular")):
            raise TypeError(f"{cls.__name__} must override at least one of `forward_fields` or `forward_tabular`")

        for data_type in ("fields", "tabular"):
            forward_name = f"forward_{data_type}"
            backward_name = f"backward_{data_type}"
            if overridden(backward_name) and not overridden(forward_name):
                raise TypeError(f"{cls.__name__} overrides `{backward_name}` but not `{forward_name}`")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._ensure_specialist_forward_provided()

    @singledispatchmethod
    def forward(self, data: Any) -> Any:
        return self.forward_fallback(data)

    @forward.register
    def _(self, data: FieldList) -> FieldList:
        return self.forward_fields(data)

    @forward.register
    def _(self, data: EarthkitFieldList) -> EarthkitFieldList:
        # Deprecated: raw earthkit-data fieldlists are accepted until callers use the wrappers.
        result = self.forward_fields(ensure_anemoi(data))
        return ensure_earthkit(result) if isinstance(result, FieldList) else result

    @forward.register
    def _(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.forward_tabular(data)

    def forward_fallback(self, data: Any) -> Any:
        raise TypeError(f"No forward method for {type(data)}")

    def forward_fields(self, data: FieldList) -> FieldList:
        return self.forward_fallback(data)

    def forward_tabular(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.forward_fallback(data)

    @singledispatchmethod
    def backward(self, data: Any) -> Any:
        return self.backward_fallback(data)

    @backward.register
    def _(self, data: FieldList) -> FieldList:
        return self.backward_fields(data)

    @backward.register
    def _(self, data: EarthkitFieldList) -> EarthkitFieldList:
        # Deprecated: raw earthkit-data fieldlists are accepted until callers use the wrappers.
        result = self.backward_fields(ensure_anemoi(data))
        return ensure_earthkit(result) if isinstance(result, FieldList) else result

    @backward.register
    def _(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.backward_tabular(data)

    def backward_fallback(self, data: Any) -> Any:
        raise NotImplementedError(f"No backward method for {type(data)}")

    def backward_tabular(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.backward_fallback(data)

    def backward_fields(self, data: FieldList) -> FieldList:
        return self.backward_fallback(data)


class SingleFieldFilter(Filter):
    """A filter that transforms fields individually (one at a time)."""

    required_inputs: tuple[str, ...] | list[str] | None = None
    optional_inputs: dict[str, Any] = {}

    def __init__(self, **kwargs) -> None:
        """Initialize the SingleFieldFilter.

        kwargs are accessible as attributes for use in transform and selection methods.
        """
        self._config = self.optional_inputs | kwargs
        self._validate_inputs()

        self.prepare_filter()

        self._forward_selection = FieldSelection(**self.forward_select())
        self._backward_selection = FieldSelection(**self.backward_select())

    def prepare_filter(self) -> None:
        """Provide an opportunity for subclasses to do additional work prior to use.
        E.g. validating inputs or loading ancillary data.

        Example use:
            if self.positive_number < 0:
                raise ValueError("positive_number must be positive")
        """
        pass

    def forward_select(self) -> dict[str, str | list[str] | tuple[str]]:
        """Provide an opportunity for subclasses to select specific fields for processing.
        Only matching fields will be transformed (those not matching will be passed through unchanged).

        Return an empty dict to process all fields.

        Example:
            If "temperature" is in self.required_inputs, to transform fields where the field name is provided
            through the constructor as temperature, the following can be used:
            return {"field": self.temperature}
        """
        return {}

    def backward_select(self) -> dict[str, str | list[str] | tuple[str]]:
        """Provide an opportunity for subclasses to select specific fields for processing on the backward transform.
        Defaults to the same fields as the forward select. If metadata is changed on the forward transform (e.g. param renamed),
        then the backward select may need to be updated accordingly.

        (See forward_select for more details.)
        """
        return self.forward_select()

    @abstractmethod
    def forward_transform(self, field: Field) -> Field:
        """Apply the transformation to a field. Must be implemented by subclasses."""
        pass

    def backward_transform(self, field: Field) -> Field:
        """Apply the backward transformation to a field."""
        raise NotImplementedError("Field backward transform not implemented.")

    def new_field_from_numpy(self, array: np.ndarray, *, template: Field, **metadata: Any) -> Field:
        """Deprecated: use :meth:`anemoi.transform.Field.from_numpy`."""
        return Field.from_numpy(array, template=template, **metadata)

    def _validate_inputs(self) -> None:
        if not self.required_inputs:
            return

        if not isinstance(self.required_inputs, (list, tuple)):
            raise TypeError("Required inputs must be a list or tuple.")

        if not all(input in self._config for input in self.required_inputs):
            raise TypeError(f"Missing required input(s): '{set(self.required_inputs) - set(self._config)}'.")

        valid_keys = set(self.required_inputs) | set(self.optional_inputs)
        leftover_keys = set(self._config) - valid_keys
        if leftover_keys:
            raise ValueError(f"Unknown input(s): '{leftover_keys}'.")

    @property
    def config(self):
        return self._config

    def __getattr__(self, name: str) -> Any:
        # Allow access to kwargs passed into constructor as attributes
        return self._config[name]

    @staticmethod
    def _map_transform(transform_function: Callable, fields: FieldList) -> FieldList:
        fieldlist = [transform_function(field) for field in fields]
        return FieldList.from_fields([f for f in fieldlist if f is not None])

    def forward(self, data: FieldList) -> FieldList:
        def transform(field: Field) -> Field:
            return self.forward_transform(field) if self._forward_selection.match(field) else field

        return self._map_transform(transform, data)

    def backward(self, data: FieldList) -> FieldList:
        def transform(field: Field) -> Field:
            return self.backward_transform(field) if self._backward_selection.match(field) else field

        return self._map_transform(transform, data)
