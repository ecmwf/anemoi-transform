# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from anemoi.utils.testing import skip_if_offline

from anemoi.transform import FieldList
from anemoi.transform.filters import create_filter_by_name as create_filter


def calc_stats(fieldlist):
    stats = {}
    for param in ("2t", "sp"):
        fields = fieldlist.sel(**{"parameter.variable": param})
        assert len(fields) == 1
        data = fields[0].to_numpy()
        stats[param] = {"min": np.min(data), "max": np.max(data)}
    return stats


@skip_if_offline
def test_clipper_fields(fieldlist: FieldList) -> None:
    before_stats = calc_stats(fieldlist)
    clipper = create_filter("clipper", minimum=300.0, maximum=305.0, param="2t")
    clipped = clipper(fieldlist)
    after_stats = calc_stats(clipped)

    data = fieldlist.sel(**{"parameter.variable": "2t"}).to_numpy()
    ref = np.clip(data, 300.0, 305.0)

    npt.assert_allclose(clipped.sel(**{"parameter.variable": "2t"}).to_numpy(), ref)
    npt.assert_allclose(
        clipped.sel(**{"parameter.variable": "sp"}).to_numpy(), fieldlist.sel(**{"parameter.variable": "sp"}).to_numpy()
    )

    assert after_stats["sp"]["min"] == before_stats["sp"]["min"]
    assert after_stats["sp"]["max"] == before_stats["sp"]["max"]

    assert after_stats["2t"]["min"] == pytest.approx(300.0)
    assert after_stats["2t"]["max"] == pytest.approx(305.0)


def test_clip_tabular():
    config = {
        "col1": (1, 2),
    }
    df = pd.DataFrame({"col1": [0, 1, 2, 3], "col2": [3, 4, 5, 6]})
    clip = create_filter("clip", **config)
    result = clip(df.copy())

    assert isinstance(result, pd.DataFrame)
    assert tuple(result.columns) == tuple(df.columns)
    assert result.shape == df.shape

    assert result["col2"].equals(df["col2"])
    expected_result = pd.Series([1, 1, 2, 2], name="col1")
    assert result["col1"].equals(expected_result)
