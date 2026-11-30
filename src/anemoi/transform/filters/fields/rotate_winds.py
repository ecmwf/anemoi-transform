# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections.abc import Iterator

from earthkit.geo.rotate import rotate_vector
from pyproj import CRS

from anemoi.transform import Field
from anemoi.transform.filters.fields import filter_registry
from anemoi.transform.filters.fields.matching import MatchingFieldsFilter
from anemoi.transform.filters.fields.matching import MatchingSpec


class RotateWinds(MatchingFieldsFilter):
    """A filter to rotate wind components from one projection to another."""

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("x_wind", "y_wind"),
        backward=("x_wind", "y_wind"),
    )

    def __init__(
        self,
        *,
        x_wind: str,
        y_wind: str,
        source_projection: str | None = None,
        target_projection: str = "+proj=longlat",
    ):
        """Initialize the RotateWinds filter.

        Parameters
        ----------
        x_wind : str
            X wind component parameter.
        y_wind : str
            Y wind component parameter.
        source_projection : str | None, optional
            Source projection, by default None.
            If None, the forward transform try to get it from the input fields.
            Cannot be None if using unrotate!
        target_projection : str, optional
            Target projection, by default "+proj=longlat".
        """
        self.x_wind = x_wind
        self.y_wind = y_wind
        self.source_projection = source_projection
        self.target_projection = target_projection
        super().__init__()

    def forward_transform(self, x_wind: Field, y_wind: Field) -> Iterator[Field]:
        """Rotate wind components from source projection to target projection.

        Parameters
        ----------
        x_wind : Field
            The x wind component field.
        y_wind : Field
            The y wind component field.

        Yields
        ------
        Iterator[Field]
            The rotated wind component fields.
        """
        lats, lons = x_wind.geography.latlons()
        if self.source_projection is not None:
            source_proj = self.source_projection
        else:
            projection = x_wind.geography.projection()
            source_proj = CRS.from_string(projection.to_proj_string())

        x_new, y_new = rotate_vector(
            lats,
            lons,
            x_wind.to_numpy(),
            y_wind.to_numpy(),
            source_proj,
            self.target_projection,
        )

        yield Field.from_numpy(
            x_new,
            template=x_wind,
            parameter={
                "variable": x_wind.parameter.variable(),
            },
        )
        yield Field.from_numpy(
            y_new,
            template=y_wind,
            parameter={
                "variable": y_wind.parameter.variable(),
            },
        )

    def backward_transform(self, x_wind: Field, y_wind: Field) -> Iterator[Field]:
        """Rotate wind components from target projection back to source projection.

        Parameters
        ----------
        x_wind : Field
            The x wind component field.
        y_wind : Field
            The y wind component field.

        Yields
        ------
        Iterator[Field]
            The rotated wind component fields.
        """
        lats, lons = x_wind.geography.latlons()

        assert self.source_projection is not None, "source_projection cannot be None when unrotating winds!"

        x_unrotated, y_unrotated = rotate_vector(
            lats,
            lons,
            x_wind.to_numpy(),
            y_wind.to_numpy(),
            self.target_projection,
            self.source_projection,
        )

        yield Field.from_numpy(
            x_unrotated,
            template=x_wind,
            parameter={"variable": x_wind.parameter.variable()},
        )
        yield Field.from_numpy(
            y_unrotated,
            template=y_wind,
            parameter={"variable": y_wind.parameter.variable()},
        )


filter_registry.register("rotate_winds", RotateWinds)
filter_registry.register("unrotate_winds", RotateWinds.reversed)
