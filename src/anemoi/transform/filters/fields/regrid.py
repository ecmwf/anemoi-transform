# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import Any

import earthkit.data as ekd
import numpy as np
import tqdm

from anemoi.transform.fields import new_field_from_latitudes_longitudes
from anemoi.transform.fields import new_field_from_numpy
from anemoi.transform.fields import new_fieldlist_from_list
from anemoi.transform.filter import Filter
from anemoi.transform.filters.fields import filter_registry

LOG = logging.getLogger(__name__)


def as_gridspec(grid: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert grid specification to a dictionary format.

    Parameters
    ----------
    grid : str | dict[str, Any] | None
        The grid specification.

    Returns
    -------
    dict[str, Any] | None
        The grid specification as a dictionary.
    """
    if grid is None:
        return None

    if isinstance(grid, (str, list, tuple)):
        return {"grid": grid}

    return grid


def as_griddata(grid: str | ekd.Field | dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert grid data to a dictionary format.

    Parameters
    ----------
    grid : str | ekd.Field | dict[str, Any] | None
        The grid data.

    Returns
    -------
    dict[str, Any] | None
        The grid data as a dictionary.
    """
    if grid is None:
        return None

    if isinstance(grid, ekd.Field):
        lat, lon = grid.geography.latlons(flatten=True)
        return dict(latitudes=lat, longitudes=lon)

    if isinstance(grid, dict) and "latitudes" in grid and "longitudes" in grid:
        return grid

    if isinstance(grid, str):
        from anemoi.transform.grids.named import lookup

        return lookup(grid)

    if isinstance(grid, (list, tuple)):
        from anemoi.transform.grids.named import lookup

        return lookup(grid)

    raise ValueError(f"Invalid grid: {grid}")


@filter_registry.register("regrid")
class RegridFilter(Filter):
    """A filter to regrid fields using earthkit-geo.

    When building a dataset for a specific model, it is possible that the
    source grid or resolution does not fit the needs. In that case, it is
    possible to add a filter to interpolate the data to a target grid. It
    will call the ``regrid`` function from `earthkit-geo
    <https://earthkit-geo.readthedocs.io/en/latest/concepts/regridding/precomputed/regrid_array.html#precomputed-regrid-array>`_ if
    the keys ``method``, ``in_grid`` and ``out_grid`` are provided and if a
    `pre-generated matrix
    <https://earthkit-geo.readthedocs.io/en/latest/concepts/regridding/precomputed/inventory/index.html#precomputed-inventory>`_
    exists for this transformation. Otherwise, it is possible to provide a
    ``regrid matrix`` previously generated with :ref:`make-regrid-file`.
    The generated matrix is an NPZ file containing the
    input/output coordinates, the indices, and the weights of the
    interpolation.

    ``regrid`` filter must follow a source or another filter in a
    `building-pipe
    <https://anemoi.readthedocs.io/projects/datasets/en/latest/datasets/building/operations.html#pipe>`_
    operation.

    Examples
    --------

    .. code-block:: yaml

      input:
        pipe:
        - source:
            # mars, grib, netcdf, etc.
            # source attributes here
            # ...

        - regrid:
            method: nearest
            in_grid: o32
            out_grid: o48

    .. code-block:: yaml

      input:
        pipe:
        - source:
            # mars, grib, netcdf, etc.
            # source attributes here
            # ...

        - regrid:
            matrix: /path/to/regrid/matrix.npz

    """

    def __init__(
        self,
        *,
        in_grid: Any | None = None,
        out_grid: Any | None = None,
        method: str | None = None,
        matrix: str | None = None,
        mask: str | None = None,
        check: bool = False,
    ) -> None:
        """Parameters
        -------------
        in_grid : Any, optional
            The input grid specification.
        out_grid : Any, optional
            The output grid specification.
        method : str, optional
            The interpolation method.
        matrix : str, optional
            The regrid matrix file path.
        mask : str, optional
            The mask file path.
        check : bool, default = False
            Whether to perform checks.
        """

        self.in_grid = in_grid
        self.out_grid = out_grid
        self.method = method
        self.interpolator = make_interpolator(
            in_grid=in_grid, out_grid=out_grid, method=method, matrix=matrix, mask=mask, check=check
        )

    def forward(self, data: ekd.FieldList) -> ekd.FieldList:
        """Apply the forward regridding transformation.

        Parameters
        ----------
        data : ekd.FieldList
            The input data to be transformed.

        Returns
        -------
        ekd.FieldList
            The transformed data.
        """

        return self._interpolate(data)

    def _interpolate(self, data: Any) -> Any:
        """Interpolate the data from one grid to another.

        Parameters
        ----------
        data : Any
            The input data to be interpolated.

        Returns
        -------
        Any
            The interpolated data.
        """

        result = []
        for field in tqdm.tqdm(data, desc="Regridding"):
            result.append(self.interpolator(field))

        return new_fieldlist_from_list(result)


class EarthkitRegrid:
    """Default interpolator using earthkit."""

    def __init__(self, *, in_grid: Any, out_grid: Any, method: str = "linear", check: bool = False) -> None:
        """Parameters
        -------------
        in_grid : Any
            The input grid specification.
        out_grid : Any
            The output grid specification.
        method : str
            The interpolation method.
        check : bool, default = False
            Whether to perform checks.
        """
        self.in_grid = as_gridspec(in_grid)
        self.out_grid = as_gridspec(out_grid)
        self.out_griddata = as_griddata(out_grid) or {}
        self.method = method
        if check:
            LOG.warning("Check is not supported by EarthkitRegrid")

    def __call__(self, field: Any) -> ekd.Field:
        """Interpolate the field data.

        Parameters
        ----------
        field : Any
            The field to be interpolated.

        Returns
        -------
        ekd.Field
            The interpolated field.
        """
        from earthkit.geo.grids.array import regrid

        regrid_result = regrid(
            field.to_numpy(flatten=True),
            in_grid=self.in_grid,
            out_grid=self.out_grid,
            interpolation=self.method,
        )
        # regrid returns (data, grid_spec)
        regrid_data, _ = regrid_result

        return new_field_from_latitudes_longitudes(
            new_field_from_numpy(
                regrid_data,
                template=field,
            ),
            **self.out_griddata,
        )


class MIRMatrix:
    """Assume matrix was created by ``anemoi-transform make-regrid-file``."""

    def __init__(self, *, matrix: str, check: bool) -> None:
        """Parameters
        -------------
        matrix : str
            The regrid matrix file path.
        check : bool
            Whether to perform checks.
        """
        import numpy as np
        from scipy.sparse import csr_array

        self.check = check

        if self.check:
            LOG.warning("Check is not supported by MIRMatrix")

        loaded = dict(np.load(matrix))

        self.matrix: csr_array = csr_array(
            (loaded["matrix_data"], loaded["matrix_indices"], loaded["matrix_indptr"]), shape=loaded["matrix_shape"]
        )

        self.in_grid: dict[str, np.ndarray] = dict(latitudes=loaded["in_latitudes"], longitudes=loaded["in_longitudes"])
        self.out_grid: dict[str, np.ndarray] = dict(
            latitudes=loaded["out_latitudes"], longitudes=loaded["out_longitudes"]
        )

    def __call__(self, field: ekd.Field) -> ekd.Field:
        """Interpolate the field data using the regrid matrix.

        Parameters
        ----------
        field : ekd.Field
            The field to be interpolated.

        Returns
        -------
        ekd.Field
            The interpolated field.
        """
        if self.check:
            from anemoi.transform.grids.latlon import LatLonGrid

            if self._in_latlon_grid is None:
                self._in_latlon_grid = LatLonGrid.from_latlon(**self.in_grid)
            field_grid = LatLonGrid.from_field(field)
            if not field_grid.same_ordering_as(self._in_latlon_grid):
                raise ValueError(
                    f"Field is not on the expected input grid ({field_grid.size} points vs {self._in_latlon_grid.size})"
                )

        data = field.to_numpy(flatten=True)
        data = self.matrix @ data

        return new_field_from_latitudes_longitudes(new_field_from_numpy(data, template=field), **self.out_grid)


class ScipyKDTreeNearestNeighbours:
    """Interpolator tools for the grids that are not supported yet by earthkit."""

    nearest_grid_points = None

    def __init__(self, *, in_grid: Any, out_grid: Any, method: str, check: bool = False) -> None:
        """Parameters
        -------------
        in_grid : Any
            The input grid specification.
        out_grid : Any
            The output grid specification.
        method : str
            The interpolation method.
        check : bool, default = False
            Whether to perform checks.
        """
        if method != "nearest":
            # TODO Rename to scipy_kdtree_nearest_neighbours
            # To use earthkit.regrid nearest
            raise NotImplementedError(f"ScipyKDTreeNearestNeighbours does not support {method}, only 'nearest'")

        self.in_grid = as_griddata(in_grid)
        self.out_grid = as_griddata(out_grid)

        if self.out_grid is None:
            raise ValueError("out_grid is required, but not provided")

        if check:
            LOG.warning("Check is not supported by ScipyKDTreeNearestNeighbours")

    def __call__(self, field: Any) -> ekd.Field:
        """Interpolate the field data using nearest neighbours.

        Parameters
        ----------
        field : Any
            The field to be interpolated.

        Returns
        -------
        ekd.Field
            The interpolated field.
        """
        if self.in_grid is None:
            self.in_grid = as_griddata(field)
            assert self.in_grid is not None, field

        if self.nearest_grid_points is None:
            from anemoi.transform.spatial import nearest_grid_points

            if self.out_grid is None:
                raise ValueError("out_grid is required, but not provided")

            self.nearest_grid_points = nearest_grid_points(
                self.in_grid["latitudes"],
                self.in_grid["longitudes"],
                self.out_grid["latitudes"],
                self.out_grid["longitudes"],
            )

        data = field.to_numpy(flatten=True)
        assert data.shape == self.in_grid["latitudes"].shape, (data.shape, self.in_grid["latitudes"].shape)
        assert data.shape == self.in_grid["longitudes"].shape, (data.shape, self.in_grid["longitudes"].shape)

        data = data[..., self.nearest_grid_points]
        return new_field_from_latitudes_longitudes(new_field_from_numpy(data, template=field), **self.out_grid)


class MaskedRegrid:
    """Tool to regrid data using a spatial mask (latitude, longitude)."""

    out_latitudes = None
    out_longitudes = None

    def __init__(self, *, mask: str, check: bool) -> None:
        """Parameters
        -------------
        mask : str
            The mask file path.
        check : bool
            Whether to perform checks.
        """

        if check:
            LOG.warning("Check is not supported by MaskedRegrid")

        self.mask = np.load(mask)["mask"]

    def __call__(self, field: ekd.Field) -> ekd.Field:
        """Regrid the field data using the mask.

        Parameters
        ----------
        field : Field
            The field to be regridded.

        Returns
        -------
        ekd.Field
            The regridded field.
        """

        data = field.to_numpy(flatten=True)

        data = data[..., self.mask]

        if self.out_latitudes is None or self.out_longitudes is None:
            in_latitudes, in_longitudes = field.geography.latlons(flatten=True)
            self.out_latitudes = in_latitudes[self.mask]
            self.out_longitudes = in_longitudes[self.mask]

        return new_field_from_latitudes_longitudes(
            new_field_from_numpy(data, template=field), latitudes=self.out_latitudes, longitudes=self.out_longitudes
        )


def _interpolator(
    *,
    method: str | None = None,
    matrix: str | None = None,
    mask: str | None = None,
) -> str:
    """Determine the interpolator to use.

    Parameters
    ----------
    method : str, optional
        The interpolation method.
    matrix : str, optional
        The regrid matrix file path.
    mask : str, optional
        The mask file path.

    Returns
    -------
    str
        The interpolator to use.
    """

    if matrix is not None:
        return "MIRMatrix"

    if mask is not None:
        return "MaskedRegrid"

    if method == "nearest":
        # Use nearest neighbours with Scipy KDTree
        # earthkit.regrid used method 'nearest-neighbour' or 'nn'
        # maybe rename to scipy_nearest_neighbours
        return "ScipyKDTreeNearestNeighbours"

    return "EarthkitRegrid"


def make_interpolator(
    in_grid: Any = None,
    out_grid: Any = None,
    method: str | None = None,
    matrix: str | None = None,
    mask: str | None = None,
    check: bool | None = None,
) -> Any:
    """Create an interpolator.

    Parameters
    ----------

    in_grid : Any, optional
        The input grid specification.
    out_grid : Any, optional
        The output grid specification.
    method : str, optional
        The interpolation method.
    matrix : str, optional
        The regrid matrix file path.
    mask : str, optional
        The mask file path.
    check : bool, optional
        Whether to perform checks.

    Returns
    -------
    Any
        The created interpolator.
    """
    interpolator = _interpolator(method=method, matrix=matrix, mask=mask)

    kwargs = {
        "in_grid": in_grid,
        "out_grid": out_grid,
        "method": method,
        "matrix": matrix,
        "mask": mask,
        "check": check,
    }

    for key, value in list(kwargs.items()):
        if value is None:
            del kwargs[key]

    return globals()[interpolator](**kwargs)
