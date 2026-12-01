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

from earthkit.meteo import thermo

from anemoi.transform import Field
from anemoi.transform.filters.fields import filter_registry

from .matching import MatchingFieldsFilter
from .matching import MatchingSpec

EPS = 1.0e-4


class DewPoint(MatchingFieldsFilter):
    """A filter to extract dewpoint temperature from relative humidity and temperature"""

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("relative_humidity", "temperature"),
        backward=("dewpoint", "temperature"),
    )

    def __init__(
        self,
        *,
        relative_humidity: str = "r",
        temperature: str = "t",
        dewpoint: str = "d",
        return_inputs: Literal["all", "none"] | list[str] = "all",
    ):
        """Initialize the DewPoint filter.

        Parameters
        ----------
        relative_humidity : str, optional
            Name of the humidity parameter, by default "r".
        temperature : str, optional
            Name of the temperature parameter, by default "t".
        return_inputs : Literal["all", "none"] | list[str], optional
            List of which filter inputs should be returned, by default "all"
        """
        self.return_inputs = return_inputs
        self.relative_humidity = relative_humidity
        self.temperature = temperature
        self.dewpoint = dewpoint
        super().__init__()

    def forward_transform(self, relative_humidity: Field, temperature: Field) -> Iterator[Field]:
        """Return the dewpoint temperature (Td, in K) along with temperature (K) and relative humidity (in %)"""

        relative_humidity.check_units("%")
        temperature.check_units("K")

        relative_humidity_values = relative_humidity.to_numpy()
        relative_humidity_values[relative_humidity_values == 0] = EPS
        td = thermo.dewpoint_from_relative_humidity(t=temperature.to_numpy(), r=relative_humidity_values)

        yield Field.from_numpy(
            td,
            template=relative_humidity,
            parameter={
                "variable": self.dewpoint,
                "units": "K",
            },
        )

    def backward_transform(self, dewpoint: Field, temperature: Field) -> Iterator[Field]:
        """This will return the relative humidity (in %) from temperature (in K) and dewpoint (Td, in K),
        along with temperature and dewpoint
        """
        dewpoint.check_units("K")
        temperature.check_units("K")
        rh = thermo.relative_humidity_from_dewpoint(t=temperature.to_numpy(), td=dewpoint.to_numpy())

        yield Field.from_numpy(
            rh,
            template=temperature,
            parameter={
                "variable": self.relative_humidity,
                "units": "%",
            },
        )


filter_registry.register("r_to_d", DewPoint)
filter_registry.register("d_to_r", DewPoint.reversed)
