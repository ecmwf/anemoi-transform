# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from collections.abc import Iterator
from typing import Literal

from anemoi.transform import Field
from anemoi.transform.constants import g_gravitational_acceleration
from anemoi.transform.filters.fields import filter_registry

from .matching import MatchingFieldsFilter
from .matching import MatchingSpec


class VerticalVelocity(MatchingFieldsFilter):
    """A filter to convert vertical wind speed expressed in m/s to vertical wind speed expressed in Pa/s using the hydrostatic hypothesis,
    and back.

    This filter converts geometric vertical velocity (provided in
    m/s) to vertical velocity in pressure coordinates (Pa/s). This filter
    must follow a source that provides the vertical velocity, humidity and
    temperature. The hydrostatic hypothesis is used for this conversion.

    """

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("vertical_velocity", "temperature", "humidity"),
        backward=("geometric_vertical_velocity", "temperature", "humidity"),
    )

    def __init__(
        self,
        *,
        vertical_velocity: str = "w",
        geometric_vertical_velocity: str = "wz",
        temperature: str = "t",
        humidity: str = "q",
        return_inputs: Literal["all", "none"] | list[str] = "all",
    ):
        """Initialize the VerticalVelocity filter.

        Parameters
        ----------
        vertical_velocity : str, optional
            Name of the W component, by default "w".
        geometric_vertical_velocity : str, optional
            Name of the Wz (in m/s) component, by default "wz".
        temperature : str, optional
            Name of the temperature parameter, by default "t".
        humidity : str, optional
            Name of the humidity parameter, by default "q".
        return_inputs : Literal["all", "none"] | list[str], optional
            list of which filter inputs should be returned, by default "all"
        """
        self.return_inputs = return_inputs
        # wind speed in Pa/s
        self.vertical_velocity = vertical_velocity
        # wind speed in m/s
        self.geometric_vertical_velocity = geometric_vertical_velocity
        self.temperature = temperature
        self.humidity = humidity
        super().__init__()

    def forward_transform(
        self,
        vertical_velocity: Field,
        temperature: Field,
        humidity: Field,
    ) -> Iterator[Field]:
        """Convert vertical wind speed from Pa/s to m/s.

        Parameters
        ----------
        vertical_velocity : Field
            The vertical wind speed in Pa/s.
        temperature : Field
            The temperature field.
        humidity : Field
            The humidity field.

        Returns
        -------
        Iterator[Field]
            The vertical wind speed in m/s.
        """

        vertical_velocity.check_units("Pa s**-1")
        temperature.check_units("K")
        humidity.check_units("kg kg**-1")

        level = float(vertical_velocity.get("vertical.level"))
        # here the pressure gradient is assimilated to volumic weight : hydrostatic hypothesis
        rho = (100 * level) / (287 * temperature.to_numpy() * (1 + 0.61 * humidity.to_numpy()) + 1e-8)
        wz = (-1.0 / (rho * g_gravitational_acceleration + 1e-8)) * vertical_velocity.to_numpy()

        yield Field.from_numpy(
            wz,
            template=vertical_velocity,
            parameter={
                "variable": self.geometric_vertical_velocity,
                "units": "m s**-1",
            },
        )

    def backward_transform(
        self, geometric_vertical_velocity: Field, temperature: Field, humidity: Field
    ) -> Iterator[Field]:
        """Convert vertical wind speed from m/s to Pa/s.

        Parameters
        ----------
        geometric_vertical_velocity : Field
            The vertical wind speed in m/s.
        temperature : Field
            The temperature field.
        humidity : Field
            The humidity field.

        Returns
        -------
        Iterator[Field]
            The vertical wind speed in Pa/s.
        """

        geometric_vertical_velocity.check_units("m s**-1")
        temperature.check_units("K")
        humidity.check_units("kg kg**-1")

        level = float(geometric_vertical_velocity.get("vertical.level"))
        # here the pressure gradient is assimilated to volumic weight : hydrostatic hypothesis
        rho = (100 * level) / (287 * temperature.to_numpy() * (1 + 0.61 * humidity.to_numpy()) + 1e-8)
        w = -1.0 * rho * g_gravitational_acceleration * geometric_vertical_velocity.to_numpy()

        yield Field.from_numpy(
            w,
            template=geometric_vertical_velocity,
            parameter={
                "variable": self.vertical_velocity,
                "units": "Pa s**-1",
            },
        )


filter_registry.register("w_to_wz", VerticalVelocity)
filter_registry.register("wz_to_w", VerticalVelocity.reversed)
