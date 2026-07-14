# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from collections.abc import Iterator

import numpy as np

from anemoi.transform import Field
from anemoi.transform.filters.fields import filter_registry
from anemoi.transform.filters.fields.matching import MatchingFieldsFilter
from anemoi.transform.filters.fields.matching import MatchingSpec

LOG = logging.getLogger(__name__)


@filter_registry.register("timeseries")
class Timeseries(MatchingFieldsFilter):
    """A source to add a timeseries depending on time but not on location."""

    MATCHING = MatchingSpec(
        select="parameter.variable",
        forward=("template_param",),
    )

    def __init__(
        self,
        *,
        netcdf: dict[str, str] | None = None,
        template_param: str = "2t",
    ) -> None:
        """Initialize the Timeseries filter.

        Parameters
        ----------
        netcdf : dict, optional
            Dictionary containing the path to the netCDF file, by default None.
        template_param : str, optional
            Template parameter name, by default "2t".
        """

        if netcdf:
            import xarray as xr

            self.ds = xr.open_dataset(netcdf["path"])  # .to_dataframe()
        LOG.warning("Using the timeseries filter will be deprecated in the future. Please do not rely on it.")

        self.template_param = template_param
        super().__init__()

    def forward_transform(self, template_param: Field) -> Iterator[Field]:
        """Convert snow depth and snow density to snow cover.

        Parameters
        ----------
        template_param : Field
            Template field to transform.

        Returns
        -------
        Iterator[Field]
            Transformed fields.
        """
        dt = template_param.time.valid_datetime()
        template_array = template_param.to_numpy()

        sel = self.ds.sel(time=dt)

        for name in self.ds.data_vars:
            value = sel[name].values
            data = np.full_like(template_array, value)
            yield self.new_field_from_numpy(data, template=template_param, **{"parameter.variable": name})
