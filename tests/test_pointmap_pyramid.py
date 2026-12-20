"""Regression tests for fixed pointmap sampling and sparse voxel indexing."""

import numpy as np
import pytest

from morphalo.nodes.modeling3d.utils.pointmap_pyramid import (
    build_pointmap_pyramid, sample_pointmap,
)


def test_mask_validity_and_centroid():
    xyz = np.array([[[0., 0., 0.], [1., 0., 0.], [3., 0., 0.],
                     [np.nan, 0., 0.], [100., 0., 0.]]])
    mask = np.array([[1, 1, 1, 1, 0]])
    np.testing.assert_array_equal(sample_pointmap(xyz, mask, 8), xyz[0, :3])
    np.testing.assert_array_equal(sample_pointmap(xyz, mask, 1), xyz[0, 1:2])
    with pytest.raises(ValueError):
        sample_pointmap(xyz, mask * 0, 3)


def test_sampling_is_repeatable_and_keeps_real_points():
    xyz = np.random.default_rng(42).random((100, 100, 3), dtype=np.float32)
    mask = np.ones(xyz.shape[:2], dtype=bool)
    result = sample_pointmap(xyz, mask, 1000)
    assert 950 <= len(result) <= 1050
    assert result.dtype == xyz.dtype
    assert set(map(tuple, result)) <= set(map(tuple, xyz.reshape(-1, 3)))
    np.testing.assert_array_equal(result, sample_pointmap(xyz, mask, 1000))


def test_planar_retry_and_independent_levels():
    xy = np.indices((9, 9)).reshape(2, -1).T
    points = np.column_stack((xy, np.zeros(len(xy))))
    coarse, fine = build_pointmap_pyramid(points, (1, 8))
    assert len(coarse.points) == 9
    assert len(fine.points) == 81
    assert fine.cells.max() == 7
    assert fine.offsets[-1] == len(points)
    np.testing.assert_array_equal(
        np.repeat(fine.cells, np.diff(fine.offsets), axis=0),
        np.minimum(fine.points.astype(int), 7),
    )


def test_dense_octants_and_sparse_cell():
    corners = np.indices((2, 2, 2)).reshape(3, -1).T.astype(float)
    points = np.vstack((corners, corners * .9, [[3., 0., 0.]] * 8))
    level, = build_pointmap_pyramid(points, (2,))
    assert level.offsets.tolist() == [0, 8, 16]


def test_invalid_grids():
    with pytest.raises(ValueError):
        build_pointmap_pyramid(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        build_pointmap_pyramid(np.eye(3), (16, 16))
