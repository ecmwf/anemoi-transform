# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from collections.abc import Iterator

from earthkit.meteo.wind.array import polar_to_xy
from earthkit.meteo.wind.array import xy_to_polar

from anemoi.transform import Field
from anemoi.transform.filters.fields import filter_registry
from anemoi.transform.filters.fields.matching import MatchingFieldsFilter
from anemoi.transform.filters.fields.matching import MatchingSpec


class WindComponents(MatchingFieldsFilter):
    """A filter to convert wind speed and direction to U and V components, and back.

    This filter converts wind speed and direction from U and V
    components, and back. This filter a source that provides the wind (U and
    V) components. For details regarding the exact formula used please refer
    to :func:`xy_to_polar <earthkit.meteo.wind.array.xy_to_polar>` and
    :func:`polar_to_xy <earthkit.meteo.wind.array.polar_to_xy>`.

    """

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("u_component", "v_component"),
        backward=("wind_speed", "wind_direction"),
    )

    def __init__(
        self,
        *,
        u_component: str = "u",
        v_component: str = "v",
        wind_speed: str = "ws",
        wind_direction: str = "wdir",
        convention: str = "meteo",
        radians: bool = False,
    ) -> None:
        """Initialize the WindComponents filter.

        Parameters
        ----------
        u_component : str, optional
            Name of the U component, by default "u".
        v_component : str, optional
            Name of the V component, by default "v".
        wind_speed : str, optional
            Name of the wind speed parameter, by default "ws".
        wind_direction : str, optional
            Name of the wind direction parameter, by default "wdir".
        convention : str, optional
            Convention to use for conversion, by default "meteo".
        radians : bool, optional
            Whether to use radians, by default False.
        """

        self.u_component = u_component
        self.v_component = v_component
        self.wind_speed = wind_speed
        self.wind_direction = wind_direction
        self.convention = convention
        self.radians = radians

        assert not self.radians, "Radians not (yet) supported"
        super().__init__()

    def forward_transform(self, u_component: Field, v_component: Field) -> Iterator[Field]:
        """Convert U and V wind components to wind speed and direction.

        Parameters
        ----------
        u_component : Field
            The U component of the wind.
        v_component : Field
            The V component of the wind.

        Returns
        -------
        Iterator[Field]
            The wind speed field.
            The wind direction field.
        """

        u_component.check_units("m s**-1")
        v_component.check_units("m s**-1")

        speed, direction = xy_to_polar(
            u_component.to_numpy(),
            v_component.to_numpy(),
            convention=self.convention,
        )

        yield Field.from_numpy(
            speed,
            template=u_component,
            parameter={
                "variable": self.wind_speed,
                "units": "m s**-1",
            },
        )

        yield Field.from_numpy(
            direction,
            template=v_component,
            parameter={
                "variable": self.wind_direction,
                "units": "degree",
            },
        )

    def backward_transform(self, wind_speed: Field, wind_direction: Field) -> Iterator[Field]:
        """Convert wind speed and direction to U and V components.

        Parameters
        ----------
        wind_speed : Field
            The wind speed field.
        wind_direction : Field
            The wind direction field.

        Returns
        -------
        Iterator[Field]
            The U component of the wind.
            The V component of the wind.
        """

        wind_speed.check_units("m s**-1")
        wind_direction.check_units("degree")

        u, v = polar_to_xy(
            wind_speed.to_numpy(),
            wind_direction.to_numpy(),
            convention=self.convention,
        )

        yield Field.from_numpy(
            u,
            template=wind_speed,
            parameter={"variable": self.u_component, "units": "m s**-1"},
        )
        yield Field.from_numpy(
            v,
            template=wind_direction,
            parameter={"variable": self.v_component, "units": "m s**-1"},
        )


filter_registry.register("uv_to_ddff", WindComponents)
filter_registry.register("ddff_to_uv", WindComponents.reversed)
