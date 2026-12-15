# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from abc import ABC, ABCMeta, abstractmethod
from typing import Any, Callable, TypeAlias, TypeVar

import pandas as pd

from anemoi.transform.fields import EarthkitFieldList, FieldList

T = TypeVar("T", bound="Transform")

# EarthkitFieldList is accepted until callers use the wrappers.
DataContainer: TypeAlias = FieldList | EarthkitFieldList | pd.DataFrame


class _TransformMetaClass(ABCMeta):
    # This metaclass adds a `reversed` property to all Transform subclasses.
    # And forwards the docstring of the original class to the reversed property.
    # This allows to document the reversed transform in the same way as the original one.

    @property
    def reversed(cls: type[T]) -> Callable[..., "ReversedTransform"]:  # type: ignore[misc]

        def wrap_reversed(*args: Any, **kwargs: Any) -> "ReversedTransform":
            return ReversedTransform(cls(*args, **kwargs))

        def wrap_reversed_str(*args, **kwargs) -> str:
            return cls.documentation(*args, **kwargs)

        wrap_reversed.documentation = wrap_reversed_str  # type: ignore[attr-defined]

        return wrap_reversed


class Transform(ABC, metaclass=_TransformMetaClass):
    """Abstract base class for all transformations."""

    def __repr__(self) -> str:
        """Returns a string representation of the transform.

        Returns
        -------
        str
            A string representation of the transform.
        """
        return f"{self.__class__.__name__}()"

    def __call__(self, data: DataContainer) -> DataContainer:
        """Applies the forward transformation to the data.

        Parameters
        ----------
        data : DataContainer
            The input data to be transformed.

        Returns
        -------
        DataContainer
            The transformed data.
        """
        return self.forward(data)

    @abstractmethod
    def forward(self, data: DataContainer) -> DataContainer:
        """Applies the forward transformation to the data.

        Parameters
        ----------
        data : DataContainer
            The input data to be transformed.

        Returns
        -------
        DataContainer
            The transformed data.
        """
        pass

    def backward(self, data: DataContainer) -> DataContainer:
        """Applies the backward transformation to the data.

        Parameters
        ----------
        data : DataContainer
            The input data to be transformed.

        Returns
        -------
        DataContainer
            The transformed data.
        """
        raise NotImplementedError(f"{self} is not reversible.")

    def reverse(self) -> "Transform":
        """Returns a transform that applies the backward transformation.

        Returns
        -------
        Transform
            A transform that applies the backward transformation.
        """
        return ReversedTransform(self)

    def __or__(self, other: "Transform") -> "Transform":
        """Combines two transforms into a pipeline.

        Parameters
        ----------
        other : Transform
            The other transform to combine with.

        Returns
        -------
        Transform
            A pipeline transform.
        """
        from anemoi.transform.workflows import workflow_registry

        return workflow_registry.create("pipeline", filters=[self, other])

    def patch_data_request(self, data_request: dict) -> dict:
        """Patch the data request with additional information.

        Parameters
        ----------
        data_request : dict
            The data request to patch.

        Returns
        -------
        dict
            The patched data request.
        """
        return data_request

    def repr_rst(self, reversed: bool = False) -> str:
        """Returns an RST representation of the transform."""
        return repr(self)

    @classmethod
    def documentation(cls, documenter) -> str:
        """Returns the documentation for the transform.

        Parameters
        ----------
        documenter : str
            The name of the filter.

        Returns
        -------
        str
            The documentation for the transform.
        """
        from anemoi.transform.documentation import documentation

        return documentation(cls, documenter)

    def reversed(self, *args, **kwargs) -> "Transform":
        """Returns a transform that applies the backward transformation."""
        return self.__class__.reversed(*args, **kwargs)


class ReversedTransform(Transform):
    """Swap the forward and backward methods of a filter."""

    def __init__(self, filter: Transform) -> None:
        """Initializes the reversed transform.

        Parameters
        ----------
        filter : Transform
            The transform to be reversed.
        """
        self.filter = filter

    def __repr__(self) -> str:
        """Returns a string representation of the reversed transform.

        Returns
        -------
        str
            A string representation of the reversed transform.
        """
        return f"Reversed({self.filter})"

    def forward(self, x: DataContainer) -> DataContainer:
        """Applies the backward transformation to the data.

        Parameters
        ----------
        x : DataContainer
            The input data to be transformed.

        Returns
        -------
        DataContainer
            The transformed data.
        """
        return self.filter.backward(x)

    def backward(self, x: DataContainer) -> DataContainer:
        """Applies the forward transformation to the data.

        Parameters
        ----------
        x : DataContainer
            The input data to be transformed.

        Returns
        -------
        DataContainer
            The transformed data.
        """
        return self.filter.forward(x)

    def patch_data_request(self, data_request: dict) -> dict:
        """Patch the data request with additional information.

        Parameters
        ----------
        data_request : dict
            The data request to patch.

        Returns
        -------
        dict
            The patched data request.
        """
        return self.filter.patch_data_request(data_request)

    def repr_rst(self, reversed: bool = False) -> str:
        return self.filter.repr_rst()
