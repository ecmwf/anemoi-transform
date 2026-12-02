# (C) Copyright 2026 Anemoi contributors.

#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import numpy as np
import pytest

from anemoi.transform.spatial import cutout_mask
from anemoi.transform.spatial import nearest_grid_points


@pytest.mark.parametrize("cropping_distance", [1.0, 3.0, 5.0])
def test_cutout_mask_with_max_distance(cropping_distance: float):
    """Test cutout_mask with max_distance_km parameter.

    The results should be independent of the cropping_distance parameter.
    """
    # Create a LAM region
    lam_lat_range = np.linspace(44.0, 46.0, 11)
    lam_lon_range = np.linspace(0.0, 2.0, 11)
    lam_lats, lam_lons = np.meshgrid(lam_lat_range, lam_lon_range)
    lam_lats = lam_lats.flatten()
    lam_lons = lam_lons.flatten()

    # Create a global grid with points at varying distances
    global_lats = np.array([43.1, 44.0, 45.0, 45.5, 46.0, 50.0])
    global_lons = np.array([359.1, 359.5, 0.0, 1.0, 2.0, 0.0])

    # Apply mask with max_distance_km to exclude far points
    mask = cutout_mask(
        lam_lats,
        lam_lons,
        global_lats,
        global_lons,
        cropping_distance=cropping_distance,
        max_distance_km=250.0,  # 250 km limit
    )

    # The first point at lat=43.1 should be included (distance in [0, max_distance_km])
    # The next 4 points should be excluded (inside)
    # The last point at lat=50.0 should be excluded (too far)
    assert isinstance(mask, np.ndarray)
    assert mask.shape == global_lats.shape
    assert np.array_equal(mask, np.array([True, False, False, False, False, False]))


def test_cutout_mask_with_min_distance():
    """Test cutout_mask with both min_distance_km."""
    # Create a LAM region
    lam_lat_range = np.linspace(44.0, 46.0, 11)
    lam_lon_range = np.linspace(0.0, 2.0, 11)
    lam_lats, lam_lons = np.meshgrid(lam_lat_range, lam_lon_range)
    lam_lats = lam_lats.flatten()
    lam_lons = lam_lons.flatten()

    # Create a global grid
    global_lats = np.array([44.0, 45.0, 46.0, 46.1, 47.5])
    global_lons = np.array([0.0, 1.0, 2.0, -0.1, -1.5])

    mask = cutout_mask(
        lam_lats,
        lam_lons,
        global_lats,
        global_lons,
        min_distance_km=100.0,
    )

    # The first 3 points should be excluded (inside)
    # The 4th point at lat=46.1 should be excluded (too close)
    # The last point at lat=47.5 should be included
    assert isinstance(mask, np.ndarray)
    assert mask.shape == global_lats.shape
    assert np.array_equal(mask, np.array([False, False, False, False, True]))


def test_cutout_mask_array_shapes():
    """Test that input arrays must be 1D."""
    lam_lats = np.array([[45.0, 45.0], [46.0, 46.0]])
    lam_lons = np.array([[0.0, 1.0], [0.0, 1.0]])
    global_lats = np.array([45.0])
    global_lons = np.array([0.0])

    # Should raise assertion error due to 2D arrays
    with pytest.raises(AssertionError):
        cutout_mask(lam_lats, lam_lons, global_lats, global_lons)


def test_cutout_mask_parameter_types():
    """Test that max_distance_km accepts int and float."""
    lam_lat_range = np.linspace(44.0, 46.0, 11)
    lam_lon_range = np.linspace(0.0, 2.0, 11)
    lam_lats, lam_lons = np.meshgrid(lam_lat_range, lam_lon_range)
    lam_lats = lam_lats.flatten()
    lam_lons = lam_lons.flatten()

    global_lats = np.array([45.0, 46.0])
    global_lons = np.array([0.0, 2.0])

    # Test with int
    mask_int = cutout_mask(lam_lats, lam_lons, global_lats, global_lons, max_distance_km=100)
    assert isinstance(mask_int, np.ndarray)

    # Test with float
    mask_float = cutout_mask(lam_lats, lam_lons, global_lats, global_lons, max_distance_km=100.0)
    assert isinstance(mask_float, np.ndarray)


def test_cutout_mask_large_grid():
    """Test cutout_mask with a larger, more realistic grid."""
    # Create a LAM region (21x21 grid)
    lam_lat_range = np.linspace(40.0, 50.0, 21)
    lam_lon_range = np.linspace(0.0, 10.0, 21)
    lam_lats, lam_lons = np.meshgrid(lam_lat_range, lam_lon_range)
    lam_lats = lam_lats.flatten()
    lam_lons = lam_lons.flatten()

    # Create a global grid (31x31 grid)
    global_lat_range = np.linspace(30.0, 60.0, 31)
    global_lon_range = np.linspace(-10.0, 20.0, 31)
    global_lats, global_lons = np.meshgrid(global_lat_range, global_lon_range)
    global_lats = global_lats.flatten()
    global_lons = global_lons.flatten()

    mask = cutout_mask(
        lam_lats,
        lam_lons,
        global_lats,
        global_lons,
        min_distance_km=150.0,
        max_distance_km=300.0,
    )

    assert isinstance(mask, np.ndarray)
    assert mask.shape == (961,)  # 31x31 flattened
    assert mask.dtype == bool
    # Some points should be masked (excluded)
    assert np.any(mask)
    # Some points should not be masked
    assert not np.all(mask)


@pytest.mark.parametrize("neighbours", [0, 1, 2])
def test_cutout_mask_rejects_too_few_neighbours(neighbours):
    """Nearest LAM points are used as triangle vertices, so at least 3 are required."""
    glat, glon = np.meshgrid(np.arange(-10, 10.01, 2.0), np.arange(-10, 10.01, 2.0), indexing="ij")
    llat, llon = np.meshgrid(np.arange(-3, 3.01, 0.5), np.arange(-3, 3.01, 0.5), indexing="ij")
    with pytest.raises(AssertionError, match="at least 3"):
        cutout_mask(llat.ravel(), llon.ravel(), glat.ravel(), glon.ravel(), neighbours=neighbours)


def test_longitude_extent():
    from anemoi.transform.spatial import longitude_extent

    assert longitude_extent(np.array([10.0, 20.0, 30.0])) == (10.0, 30.0)
    # Straddling the 0 meridian, [0, 360) convention
    assert longitude_extent(np.array([335.0, 350.0, 0.0, 20.0, 55.0])) == (335.0, 415.0)
    # Straddling the 0 meridian, [-180, 180) convention
    assert longitude_extent(np.array([-25.0, -10.0, 0.0, 20.0, 55.0])) == (335.0, 415.0)
    # Straddling the date line
    assert longitude_extent(np.array([170.0, 180.0, -170.0])) == (170.0, 190.0)
    assert longitude_extent(np.array([42.0])) == (42.0, 42.0)


def test_cutout_mask_lam_across_zero_meridian():
    """A LAM straddling the 0 meridian with longitudes in [0, 360) is handled like any other LAM.

    The mask must not depend on where the longitude origin sits: rotating the
    whole configuration by 180 degrees gives a LAM that does not straddle the
    0 meridian and must produce the identical mask.
    """
    rng = np.random.default_rng(2)
    glat, glon = np.meshgrid(np.arange(-50, 50.01, 2.0), np.arange(0, 360, 2.0), indexing="ij")
    glat, glon = glat.ravel(), glon.ravel()
    llat, llon = np.meshgrid(np.arange(-15, 15.01, 0.5), np.arange(-25, 35.01, 0.5), indexing="ij")
    llat = llat.ravel() + rng.normal(0, 0.05, llat.size)
    llon = np.mod(llon.ravel() + rng.normal(0, 0.05, llon.size), 360.0)

    actual = cutout_mask(llat, llon, glat, glon)
    rotated = cutout_mask(llat, np.mod(llon + 180, 360), glat, np.mod(glon + 180, 360))
    np.testing.assert_array_equal(actual, rotated)
    assert 0 < actual.sum() < actual.size


def test_nearest_grid_points_tie_picks_lowest_index():
    """Equidistant source points are resolved to the lowest index."""
    # target (0, 0.5) is equidistant from (0, 0) and (0, 1)
    lat, lon = np.array([0.0, 0.0, 10.0]), np.array([1.0, 0.0, 50.0])
    t_lat, t_lon = np.array([0.0]), np.array([0.5])
    assert nearest_grid_points(lat, lon, t_lat, t_lon)[0] == 0
    # same points in reverse order: the winner follows the index, not the coordinates
    assert nearest_grid_points(lat[::-1].copy(), lon[::-1].copy(), t_lat, t_lon)[0] == 1


@pytest.mark.parametrize("max_distance", [None, 1e-1])
@pytest.mark.parametrize(
    "targets",
    [(10.0, 20.5), (np.zeros((4, 3)), np.full((4, 3), 0.5))],
    ids=["scalar", "2d"],
)
def test_nearest_grid_points_one_result_per_target(targets, max_distance):
    """Scalar and multi-dimensional targets give one result per target point.

    The axis order for multi-dimensional targets is not part of the contract,
    so only the size is checked.
    """
    lat, lon = np.meshgrid(np.arange(-5.0, 6.0), np.arange(0.0, 10.0))
    idx, dist = nearest_grid_points(
        lat.ravel(), lon.ravel(), *targets, max_distance=max_distance, return_distances=True
    )
    assert idx.shape == dist.shape
    assert idx.size == np.size(targets[0])
