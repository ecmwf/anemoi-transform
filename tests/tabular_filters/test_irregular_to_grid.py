# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from anemoi.utils.window import Window

from anemoi.transform.filters import create_filter_by_name as create_filter
from anemoi.transform.filters.tabular.irregular_to_grid import IrregularToGrid
from anemoi.transform.metadata import get_metadata


@pytest.fixture
def small_grid():
    lats = np.array([45.0, 45.0, -45.0, -45.0])
    lons = np.array([0.0, 90.0, 0.0, 90.0])
    return lats, lons


@pytest.fixture
def mock_define_grid(small_grid):
    with patch.object(IrregularToGrid, "_define_grid", return_value=small_grid):
        yield


@pytest.mark.parametrize(
    "config, df, expected_arrays",
    [
        pytest.param(
            {
                "window_date_column": "window_date",
                "time_freq": "6h",
                "columns": ["temperature", "humidity"],
            },
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        [
                            "2023-01-01 05:00",
                            "2023-01-01 05:30",
                            "2023-01-01 05:00",
                            "2023-01-01 11:00",
                            "2023-01-01 11:30",
                        ]
                    ),
                    "window_date": pd.to_datetime(
                        [
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                            "2023-01-01 12:00",
                            "2023-01-01 12:00",
                        ]
                    ),
                    "spatial_index": [0, 1, 2, 0, 3],
                    "temperature": [10.0, 20.0, 30.0, 15.0, 25.0],
                    "humidity": [50.0, 60.0, 70.0, 55.0, 65.0],
                }
            ),
            {
                "temperature": np.array(
                    [
                        [10.0, 20.0, 30.0, np.nan],
                        [15.0, np.nan, np.nan, 25.0],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                "humidity": np.array(
                    [
                        [50.0, 60.0, 70.0, np.nan],
                        [55.0, np.nan, np.nan, 65.0],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
            },
            id="values_mapped_to_correct_time_and_spatial_positions",
        ),
        pytest.param(
            # window for target 06:00 is (00:00 exclusive, 06:00 inclusive]; all three obs fall in it
            # nearest to 06:00 is 05:50 (10 min away), so 200.0 is selected over 300.0 (60 min) and 100.0 (180 min)
            {
                "window_date_column": "window_date",
                "time_freq": "6h",
                "columns": ["temperature"],
            },
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        [
                            "2023-01-01 03:00",
                            "2023-01-01 05:50",
                            "2023-01-01 05:00",
                        ]
                    ),
                    "window_date": pd.to_datetime(
                        [
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                        ]
                    ),
                    "spatial_index": [0, 0, 0],
                    "temperature": [100.0, 200.0, 300.0],
                }
            ),
            {
                "temperature": np.array(
                    [
                        [200.0, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
            },
            id="nearest_observation_selected_in_window",
        ),
        pytest.param(
            # rows where ALL columns are NaN are dropped entirely; rows where only SOME columns are NaN
            # are kept – the NaN value is written to the grid for that column
            {
                "window_date_column": "window_date",
                "time_freq": "6h",
                "columns": ["temperature", "humidity"],
            },
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        [
                            "2023-01-01 05:00",  # spatial_index=0: all NaN → excluded
                            "2023-01-01 05:30",  # spatial_index=1: temperature valid, humidity NaN → kept
                            "2023-01-01 05:00",  # spatial_index=2: temperature NaN, humidity valid → kept
                        ]
                    ),
                    "window_date": pd.to_datetime(
                        [
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                        ]
                    ),
                    "spatial_index": [0, 1, 2],
                    "temperature": [np.nan, 20.0, np.nan],
                    "humidity": [np.nan, np.nan, 70.0],
                }
            ),
            {
                "temperature": np.array(
                    [
                        [np.nan, 20.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                "humidity": np.array(
                    [
                        [np.nan, np.nan, 70.0, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
            },
            id="all_nan_rows_excluded_partial_nan_rows_kept",
        ),
        pytest.param(
            # spatial indices outside [0, n_grid) are silently ignored — both over-bound and negative
            {
                "window_date_column": "window_date",
                "time_freq": "6h",
                "columns": ["temperature"],
            },
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        [
                            "2023-01-01 05:00",
                            "2023-01-01 05:00",
                            "2023-01-01 05:00",
                        ]
                    ),
                    "window_date": pd.to_datetime(
                        [
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                        ]
                    ),
                    "spatial_index": [0, 99, -1],
                    "temperature": [10.0, 999.0, 888.0],
                }
            ),
            {
                "temperature": np.array(
                    [
                        [10.0, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
            },
            id="out_of_range_spatial_indices_ignored",
        ),
        pytest.param(
            {
                "window_date_column": "window_date",
                "time_freq": "6h",
                "columns": ["temperature"],
            },
            pd.DataFrame(
                {
                    "date": pd.Series(dtype="datetime64[ns]"),
                    "window_date": pd.Series(dtype="datetime64[ns]"),
                    "spatial_index": pd.Series(dtype=int),
                    "temperature": pd.Series(dtype=float),
                }
            ),
            {
                "temperature": np.full((4, 4), np.nan),
            },
            id="empty_input_returns_all_nan",
        ),
        pytest.param(
            # custom window [-3h, +3h) centred on target 06:00: window is [03:00, 09:00)
            # obs at 03:00 (at closed lower bound) → included at spatial_index=0
            # obs at 05:00 (inside) → included at spatial_index=1
            # obs at 09:00 (at open upper bound) → excluded
            {
                "window_date_column": "window_date",
                "time_freq": "6h",
                "columns": ["temperature"],
                "window": "[-3h, +3h)",
            },
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        [
                            "2023-01-01 03:00",  # at closed lower bound → included
                            "2023-01-01 05:00",  # inside window → included
                            "2023-01-01 09:00",  # at open upper bound → excluded
                        ]
                    ),
                    "window_date": pd.to_datetime(
                        [
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                            "2023-01-01 06:00",
                        ]
                    ),
                    "spatial_index": [0, 1, 2],
                    "temperature": [10.0, 20.0, 999.0],
                }
            ),
            {
                "temperature": np.array(
                    [
                        [10.0, 20.0, np.nan, np.nan],
                    ]
                ),
            },
            id="custom_window_selects_correct_observations",
        ),
    ],
)
def test_irregular_to_grid(mock_define_grid, small_grid, config, df, expected_arrays):
    filter_fn = create_filter("irregular_to_grid", **config)
    result = filter_fn(df)

    lats, lons = small_grid
    expected_times = list(pd.to_datetime(df["window_date"].unique()))
    columns = config["columns"]
    assert len(result) == len(expected_times) * len(columns)

    for field in result:
        param = field.parameter.variable()
        vdt = pd.Timestamp(field.time.valid_datetime())
        field_lats, field_lons = field.geography.latlons(flatten=True)

        assert param in columns
        assert vdt in expected_times
        np.testing.assert_array_equal(field_lats, lats)
        np.testing.assert_array_equal(field_lons, lons)
        assert field.get("labels.resolution") == "O96"

        t_idx = expected_times.index(vdt)
        np.testing.assert_array_equal(field.to_numpy(), expected_arrays[param][t_idx])


@pytest.mark.parametrize("grid, expected", [("o96", "O96"), ("O96", "O96"), ("n320", "N320")])
def test_irregular_to_grid_sets_resolution(grid, expected):
    # Uses the real named grid (no mock). The resolution must match the GRIB gridName spelling
    # (e.g. "O96"), as anemoi-datasets compares resolutions exactly when combining datasets
    config = {
        "window_date_column": "window_date",
        "time_freq": "6h",
        "columns": ["temperature"],
        "grid": grid,
    }
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-01 05:00", "2023-01-01 05:00"]),
            "window_date": pd.to_datetime(["2023-01-01 06:00", "2023-01-01 06:00"]),
            "spatial_index": [0, 5],
            "temperature": [10.0, 20.0],
        }
    )
    result = create_filter("irregular_to_grid", **config)(df)

    assert len(result) == 1
    field = result[0]
    assert field.get("labels.resolution") == expected
    assert get_metadata(field, "resolution") == expected

    values = field.to_numpy(flatten=True)
    lats, _ = IrregularToGrid._define_grid(grid)
    assert values.shape == lats.shape
    assert values[0] == 10.0 and values[5] == 20.0
    assert np.isnan(values).sum() == values.size - 2


def test_missing_column_raises():
    config = {
        "window_date_column": "window_date",
        "time_freq": "6h",
        "columns": ["temperature", "missing_col"],
    }
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-01 05:00"]),
            "window_date": pd.to_datetime(["2023-01-01 06:00"]),
            "spatial_index": [0],
            "temperature": [10.0],
        }
    )
    filter = create_filter("irregular_to_grid", **config)
    with pytest.raises(ValueError):
        filter(df)


def test_fill_grids():
    # don't usually test private methods – make an exception to allow for future optimisation
    # (remove test in future if implementation changes and this is longer useful)
    t_idx, n_spatial = 2, 4
    grids = {"temperature": np.full((t_idx, n_spatial), np.nan)}
    df_nearest = pd.DataFrame({"spatial_index": [0, 2], "temperature": [10.0, 30.0]})
    # note: grids arrays are mutated in place
    IrregularToGrid._fill_grids(grids, df_nearest, ["temperature"], n_spatial, t_idx - 1)

    # only last time index is filled in
    expected = np.array([[np.nan, np.nan, np.nan, np.nan], [10.0, np.nan, 30.0, np.nan]])
    np.testing.assert_array_equal(grids["temperature"], expected)


@pytest.mark.parametrize(
    "target_time, window, input_df, expected",
    [
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:00"]),
                    "spatial_index": [0],
                    "temperature": [10.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:00"]),
                    "spatial_index": [0],
                    "temperature": [10.0],
                },
                index=pd.Index([0]),
            ),
            id="observation_inside_window_returns_data",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 06:00"]),  # exactly at target (inclusive upper bound)
                    "spatial_index": [0],
                    "temperature": [10.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 06:00"]),
                    "spatial_index": [0],
                    "temperature": [10.0],
                },
                index=pd.Index([0]),
            ),
            id="observation_at_upper_boundary_included",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 00:00"]),  # exactly at target - freq (exclusive lower bound)
                    "spatial_index": [0],
                    "temperature": [10.0],
                }
            ),
            None,
            id="observation_at_lower_boundary_excluded",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 06:01"]),  # after target
                    "spatial_index": [0],
                    "temperature": [10.0],
                }
            ),
            None,
            id="observation_after_window_returns_none",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:00"]),
                    "spatial_index": [0],
                    "temperature": [np.nan],
                }
            ),
            None,
            id="all_nan_columns_filtered_returns_none",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:00", "2023-01-01 05:30"]),
                    "spatial_index": [0, 1],
                    "temperature": [np.nan, 20.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:30"]),
                    "spatial_index": [1],
                    "temperature": [20.0],
                },
                index=pd.Index([1]),
            ),
            id="all_nan_rows_filtered_partial_data_returned",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("[-6h, 0]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 00:00", "2023-01-01 06:00"]),  # both boundaries, both closed
                    "spatial_index": [0, 1],
                    "temperature": [10.0, 20.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 00:00", "2023-01-01 06:00"]),
                    "spatial_index": [0, 1],
                    "temperature": [10.0, 20.0],
                },
                index=pd.Index([0, 1]),
            ),
            id="closed_both_bounds_includes_boundaries",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-6h, 0)"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 06:00"]
                    ),  # both boundaries excluded, middle included
                    "spatial_index": [0, 1, 2],
                    "temperature": [10.0, 20.0, 30.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 03:00"]),
                    "spatial_index": [1],
                    "temperature": [20.0],
                },
                index=pd.Index([1]),
            ),
            id="open_both_bounds_excludes_boundaries",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            Window("(-3h, +1h]"),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2023-01-01 03:00", "2023-01-01 04:00", "2023-01-01 07:00", "2023-01-01 07:01"]
                    ),  # lower bound excluded, upper bound included, one obs outside
                    "spatial_index": [0, 1, 2, 3],
                    "temperature": [10.0, 20.0, 30.0, 40.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 04:00", "2023-01-01 07:00"]),
                    "spatial_index": [1, 2],
                    "temperature": [20.0, 30.0],
                },
                index=pd.Index([1, 2]),
            ),
            id="asymmetric_window_selects_correct_range",
        ),
    ],
)
def test_select_window(target_time, window, input_df, expected):
    result = IrregularToGrid.select_window(input_df, target_time, ["temperature"], window)
    if expected is None:
        assert result is None
    else:
        pd.testing.assert_frame_equal(result, expected, check_like=True)


@pytest.mark.parametrize(
    "target_time, input_df, expected",
    [
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 06:00"]),
                    "spatial_index": [0],
                    "temperature": [42.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 06:00"]),
                    "spatial_index": [0],
                    "temperature": [42.0],
                },
                index=pd.Index([0]),
            ),
            id="single_spatial_index_exact_match",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 03:00", "2023-01-01 05:50", "2023-01-01 05:00"]),
                    "spatial_index": [0, 0, 0],
                    "temperature": [100.0, 200.0, 300.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:50"]),
                    "spatial_index": [0],
                    "temperature": [200.0],
                },
                index=pd.Index([1]),
            ),
            id="single_spatial_index_selects_nearest",
        ),
        pytest.param(
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2023-01-01 03:00", "2023-01-01 05:50", "2023-01-01 06:05", "2023-01-01 06:10"]
                    ),
                    "spatial_index": [0, 0, 1, 1],
                    "temperature": [100.0, 200.0, 300.0, 400.0],
                }
            ),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:50", "2023-01-01 06:05"]),
                    "spatial_index": [0, 1],
                    "temperature": [200.0, 300.0],
                },
                index=pd.Index([1, 2]),
            ),
            id="multiple_spatial_indices_selects_nearest",
        ),
    ],
)
def test_get_nearest_obs(target_time, input_df, expected):
    result = IrregularToGrid.get_nearest_obs(input_df, target_time, pd.Timedelta("6h"), ["temperature"])
    pd.testing.assert_frame_equal(result, expected, check_like=True)


@pytest.mark.parametrize(
    "target_time, input_df, columns, nan_score_weight, expected",
    [
        pytest.param(
            # Nearer obs (05:50) has a NaN, further obs (05:00) is complete.
            # With weight=1.0 (pure NaN scoring), the complete obs wins.
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:50", "2023-01-01 05:00"]),
                    "spatial_index": [0, 0],
                    "temperature": [np.nan, 20.0],
                    "humidity": [60.0, 50.0],
                }
            ),
            ["temperature", "humidity"],
            1.0,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:00"]),
                    "spatial_index": [0],
                    "temperature": [20.0],
                    "humidity": [50.0],
                },
                index=pd.Index([1]),
            ),
            id="full_nan_weight_prefers_complete_observation",
        ),
        pytest.param(
            # Same data as above but with weight=0.0: nearest in time wins
            # even though it has a NaN.
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:50", "2023-01-01 05:00"]),
                    "spatial_index": [0, 0],
                    "temperature": [np.nan, 20.0],
                    "humidity": [60.0, 50.0],
                }
            ),
            ["temperature", "humidity"],
            0.0,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:50"]),
                    "spatial_index": [0],
                    "temperature": [np.nan],
                    "humidity": [60.0],
                },
                index=pd.Index([0]),
            ),
            id="zero_nan_weight_selects_nearest_in_time",
        ),
        pytest.param(
            # Two obs equally distant in time (±30min). One has 1/2 NaN, the other
            # is complete. A small nan_score_weight is enough to break the tie
            # in favour of the complete observation.
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:30", "2023-01-01 06:30"]),
                    "spatial_index": [0, 0],
                    "temperature": [np.nan, 15.0],
                    "humidity": [60.0, 55.0],
                }
            ),
            ["temperature", "humidity"],
            0.1,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 06:30"]),
                    "spatial_index": [0],
                    "temperature": [15.0],
                    "humidity": [55.0],
                },
                index=pd.Index([1]),
            ),
            id="small_nan_weight_breaks_time_tie",
        ),
        pytest.param(
            # NaN weighting applies independently per spatial_index.
            # spatial_index=0: nearer obs has NaN → complete obs preferred
            # spatial_index=1: both complete → nearer obs preferred
            datetime(2023, 1, 1, 6, 0),
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2023-01-01 05:50", "2023-01-01 05:00", "2023-01-01 05:55", "2023-01-01 05:00"]
                    ),
                    "spatial_index": [0, 0, 1, 1],
                    "temperature": [np.nan, 20.0, 30.0, 40.0],
                }
            ),
            ["temperature"],
            1.0,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2023-01-01 05:00", "2023-01-01 05:55"]),
                    "spatial_index": [0, 1],
                    "temperature": [20.0, 30.0],
                },
                index=pd.Index([1, 2]),
            ),
            id="nan_weight_applied_per_spatial_index",
        ),
    ],
)
def test_get_nearest_obs_nan_weighting(target_time, input_df, columns, nan_score_weight, expected):
    result = IrregularToGrid.get_nearest_obs(input_df, target_time, pd.Timedelta("6h"), columns, nan_score_weight)
    pd.testing.assert_frame_equal(result, expected, check_like=True)
