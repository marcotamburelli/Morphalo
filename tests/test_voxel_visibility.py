"""Regression tests for fixed-origin projected voxel visibility."""

import pytest
import torch

from morphalo.nodes.modeling3d.utils.voxel_visibility import (
    VisibilityGrid, estimate_visibility_grid, select_visible_vertices,
)


def test_calibrate():
    uv = torch.tensor([[0., 0.], [3., 0.], [3., 4.]])
    grid = estimate_visibility_grid(
        uv, torch.tensor([1., 2., 4.]), torch.tensor([[0, 1, 2]]),
        image_size=(11, 12), focal_px=100.,
    )
    assert grid == VisibilityGrid(11, 12, 5, 0.1)


def test_same_layer_and_shared_boundaries():
    grid = VisibilityGrid(11, 9, 4, .25)
    uv = torch.tensor([[1., 1.], [3., 3.], [2., 1.], [4., 1.], [10., 8.]])
    z = torch.tensor([2., 2.249, 2.25, 2.25, 4.])
    assert select_visible_vertices(uv, z, grid).tolist() == [True, True, False, True, True]


def test_invalid_and_empty():
    grid = VisibilityGrid(7, 7, 4, .25)
    uv = torch.tensor([[7., 1.], [-.1, 0.], [0., 7.], [torch.nan, 0.],
                       [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
    z = torch.tensor([1., 1., 1., 1., -1., 0., torch.inf, 3.])
    assert select_visible_vertices(uv, z, grid).tolist() == [False] * 7 + [True]
    assert select_visible_vertices(uv[:0], z[:0], grid).numel() == 0


def test_recompute_and_backpropagate():
    grid = VisibilityGrid(8, 8, 4, .25)
    uv = torch.ones(2, 2, requires_grad=True)
    z = torch.tensor([1., 3.], requires_grad=True)
    visible = select_visible_vertices(uv, z, grid)
    (uv[visible].sum() + z[visible].sum()).backward()
    assert z.grad.tolist() == [1., 0.]
    assert uv.grad.tolist() == [[1., 1.], [0., 0.]]
    assert select_visible_vertices(uv, z.flip(0), grid).tolist() == [False, True]


def test_degenerate_edges():
    with pytest.raises(ValueError, match='edge'):
        estimate_visibility_grid(
            torch.zeros(3, 2), torch.ones(3), torch.tensor([[0, 1, 2]]),
            image_size=(8, 8), focal_px=10.,
        )
