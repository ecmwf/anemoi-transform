# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections.abc import Iterator

from anemoi.transform import Field
from anemoi.transform.filters.fields import filter_registry
from anemoi.transform.filters.fields.matching import MatchingFieldsFilter
from anemoi.transform.filters.fields.matching import MatchingSpec

from .rodeo_opera_preprocessing import clip_opera

FACTOR_TP = 1000  # convert from mm to m

MAX_TP = 10000  # clip TP


@filter_registry.register("rodeo_opera_clipping")
class RodeoOperaClipping(MatchingFieldsFilter):
    """A filter to clip reprojected data in Rodeo Opera data.

    The ``rodeo_opera_clipping`` applies a filter to the OPERA Pan-European
    composites to clip precipitation between ``[0,
    max_total_precipitation]``, where ``max_total_precipitation`` is defined
    at the configuration level. If no value is passed a default value
    (``MAX_TP``) of 10000 is used. The quality index is also clipped to be
    between ``[0,1]``. Additionally this filter converts the
    ``total_precipitation`` field from ``m`` to ``mm``.

    Notes
    -----

    The ``rodeo_opera_clipping`` filter was primarily designed to work
    with the 'OPERA Pan-European' Composites. It's likely these filters
    will be moved into a plugin in the near-future.
    """

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("total_precipitation", "quality"),
    )

    def __init__(
        self,
        *,
        total_precipitation: str = "tp",
        max_total_precipitation: int = MAX_TP,
        quality: str = "qi",
    ) -> None:
        """Initialize the RodeoOperaPreProcessing filter.

        Parameters
        ----------
        tp : str, optional
            The name of the tp field, by default "tp".
        max_total_precipitation : int, optional
            The maximum value for tp, by default MAX_TP.
        quality : Field
            The quality data.
        """
        self.total_precipitation = total_precipitation
        self.max_total_precipitation = max_total_precipitation
        self.quality = quality
        super().__init__()

    def forward_transform(
        self,
        total_precipitation: Field,
        quality: Field,
    ) -> Iterator[Field]:
        """Pre-process Rodeo Opera data.

        Parameters
        ----------
        total_precipitation : Field
            The tp data.
        quality : Field
            The quality data.
        Returns
        -------
        Iterator[Field]
            Transformed fields.

        """
        total_precipitation_cleaned, quality_clipped = clip_opera(
            tp=total_precipitation.to_numpy(),
            quality=quality.to_numpy(),
            max_total_precipitation=self.max_total_precipitation,
        )

        total_precipitation_cleaned = total_precipitation_cleaned / FACTOR_TP

        yield Field.from_numpy(
            total_precipitation_cleaned,
            template=total_precipitation,
            parameter={"variable": self.total_precipitation},
        )
        yield Field.from_numpy(
            quality_clipped,
            template=quality,
            parameter={
                "variable": self.quality,
            },
        )
