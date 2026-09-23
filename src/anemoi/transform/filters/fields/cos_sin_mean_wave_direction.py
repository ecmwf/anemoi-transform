# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from collections.abc import Iterator
from typing import Any

import numpy as np

from anemoi.transform import Field
from anemoi.transform.filters.fields import filter_registry
from anemoi.transform.filters.fields.matching import MatchingFieldsFilter
from anemoi.transform.filters.fields.matching import MatchingSpec


@filter_registry.register("cos_sin_mean_wave_direction")
class CosSinWaveDirection(MatchingFieldsFilter):
    """A filter to convert mean wave direction to cos() and sin() and back."""

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("mean_wave_direction",),
        backward=("cos_mean_wave_direction", "sin_mean_wave_direction"),
    )

    def __init__(
        self,
        *,
        mean_wave_direction: str = "mwd",
        cos_mean_wave_direction: str = "cos_mwd",
        sin_mean_wave_direction: str = "sin_mwd",
    ) -> None:
        """Initialize the CosSinWaveDirection filter.

        Parameters
        ----------
        mean_wave_direction : str, optional
            The name of the mean wave direction variable. Default is "mwd".
        cos_mean_wave_direction : str, optional
            The name of the cosine of the mean wave direction variable. Default is "cos_mwd".
        sin_mean_wave_direction : str, optional
            The name of the sine of the mean wave direction variable. Default is "sin_mwd".
        """

        self.mean_wave_direction = mean_wave_direction
        self.cos_mean_wave_direction = cos_mean_wave_direction
        self.sin_mean_wave_direction = sin_mean_wave_direction
        super().__init__()

    def forward_transform(
        self,
        mean_wave_direction: Field,
    ) -> Iterator[Field]:
        """Convert mean wave direction to its cosine and sine components.

        Parameters
        ----------
        mean_wave_direction : Field
            The mean wave direction field.

        Returns
        -------
        Iterator[Field]
            Fields of cosine and sine of the mean wave direction.
        """
        data = mean_wave_direction.to_numpy()
        data = np.deg2rad(data)

        yield Field.from_numpy(
            np.cos(data),
            template=mean_wave_direction,
            name=self.cos_mean_wave_direction,
            parameter={
                "variable": self.cos_mean_wave_direction,
            },
        )

        yield Field.from_numpy(
            np.sin(data),
            template=mean_wave_direction,
            name=self.sin_mean_wave_direction,
            parameter={
                "variable": self.sin_mean_wave_direction,
            },
        )

    def backward_transform(
        self,
        cos_mean_wave_direction: Field,
        sin_mean_wave_direction: Field,
    ) -> Iterator[Field]:
        """Convert cosine and sine components back to mean wave direction.

        Parameters
        ----------
        cos_mean_wave_direction : Field
            The cosine of the mean wave direction field.
        sin_mean_wave_direction : Field
            The sine of the mean wave direction field.

        Returns
        -------
        Iterator[Field]
            Field of the mean wave direction.
        """
        mwd = np.rad2deg(np.arctan2(sin_mean_wave_direction.to_numpy(), cos_mean_wave_direction.to_numpy()))
        mwd = np.where(mwd >= 360, mwd - 360, mwd)
        mwd = np.where(mwd < 0, mwd + 360, mwd)

        yield Field.from_numpy(
            mwd,
            template=cos_mean_wave_direction,
            name=self.mean_wave_direction,
            parameter={"variable": self.mean_wave_direction},
        )

    def patch_data_request(self, data_request: dict[str, Any]) -> dict[str, Any]:
        """Modify the data request to include mean wave direction.

        Parameters
        ----------
        data_request : Dict[str, Any]
            The original data request.

        Returns
        -------
        Dict[str, Any]
            The modified data request.
        """
        """We have a chance to modify the data request here."""

        param = data_request.get("param")
        if param is None:
            return data_request

        if self.cos_mean_wave_direction in param or self.sin_mean_wave_direction in param:
            data_request["param"] = [
                p for p in param if p not in (self.cos_mean_wave_direction, self.sin_mean_wave_direction)
            ]
            data_request["param"].append(self.mean_wave_direction)

        return data_request
