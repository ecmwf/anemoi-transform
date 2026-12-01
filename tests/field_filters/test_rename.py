# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import pytest
from anemoi.utils.testing import skip_if_offline

from anemoi.transform.filters import create_filter_by_name as create_filter


@pytest.fixture
def grib_source(test_source):
    return test_source("anemoi-datasets/create/grib-20100101.grib")


@pytest.fixture
def netcdf_source(test_source):
    return test_source("anemoi-datasets/create/netcdf.nc")


@skip_if_offline
def test_rename_grib_dict_rename(grib_source):
    rename = create_filter(
        "rename",
        param={"z": "geopotential", "t": "temperature"},
    )
    pipeline = grib_source | rename

    for original, result in zip(grib_source, pipeline):
        # Renaming 'param' sets the parameter used by the naming template (the
        # labels.param label); the GRIB metadata is untouched.
        if original.parameter.variable() == "z":
            assert result.get("labels.param") == "geopotential"
        elif original.parameter.variable() == "t":
            assert result.get("labels.param") == "temperature"
        else:
            raise RuntimeError(f"Unexpected param: {original.parameter.variable()}")
        assert result.parameter.variable() == original.parameter.variable()


@skip_if_offline
def test_rename_grib_format_rename(grib_source):
    rename = create_filter(
        "rename",
        param="{param}_{levelist}_{levtype}_{levelist:d}",
    )
    pipeline = grib_source | rename

    for original, result in zip(grib_source, pipeline):
        orig_param = original.metadata("param")
        orig_level = original.metadata("levelist")
        orig_levtype = original.metadata("levtype")
        orig_level_d = original.metadata("levelist:d")
        assert isinstance(orig_level, int)
        assert isinstance(orig_level_d, float)
        assert result.get("labels.param") == f"{orig_param}_{orig_level}_{orig_levtype}_{orig_level_d}"


@skip_if_offline
def test_rename_grib_dict_multiple(grib_source):
    rename = create_filter(
        "rename",
        param={"z": "geopotential", "t": "temperature"},
        levelist={1000: "1000hPa", 850: "850hPa", 700: "700hPa", 500: "500hPa", 400: "400hPa", 300: "300hPa"},
    )
    pipeline = grib_source | rename

    for original, result in zip(grib_source, pipeline):
        # 'levelist' is ordinary metadata (rewritten); 'param' names the field.
        assert result.vertical.level() == f"{original.vertical.level()}hPa"
        if original.parameter.variable() == "z":
            assert result.get("labels.param") == "geopotential"
        elif original.parameter.variable() == "t":
            assert result.get("labels.param") == "temperature"
        else:
            raise RuntimeError(f"Unexpected param: {original.parameter.variable()}")


@skip_if_offline
def test_rename_netcdf(netcdf_source):
    rename = create_filter(
        "rename",
        param={"t2m": "2m temperature", "msl": "mean sea level pressure"},
    )
    pipeline = netcdf_source | rename

    for original, result in zip(netcdf_source, pipeline):
        if original.parameter.variable() == "t2m":
            assert result.get("labels.param") == "2m temperature"
        elif original.parameter.variable() == "msl":
            assert result.get("labels.param") == "mean sea level pressure"
        else:
            raise RuntimeError(f"Unexpected param: {original.parameter.variable()}")


if __name__ == "__main__":
    """Run all test functions that start with 'test_'."""
    for name, obj in list(globals().items()):
        if name.startswith("test_") and callable(obj):
            print(f"Running {name}...")
            obj()
