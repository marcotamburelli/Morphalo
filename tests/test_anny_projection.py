"""Camera projection, visibility and fitting gradients."""

import torch

from morphalo.nodes.modeling3d.utils.anny_body_fitting import project_vertices
from morphalo.nodes.modeling3d.utils.anny_model import AnnyCamera
from morphalo.nodes.modeling3d.utils.voxel_visibility import (
    VisibilityGrid, select_visible_vertices,
)


def test_placed_root_and_axis_conversion():
    camera = AnnyCamera(640, 480, 100., 200., 310., 220., (1., 2., 4.))
    root = torch.tensor([3., 4., 5.])
    xyz, uv = project_vertices(torch.stack((root, root + 1)), root, camera)
    torch.testing.assert_close(xyz, torch.tensor([[1., 2., 4.], [2., 1., 5.]]))
    torch.testing.assert_close(uv, torch.tensor([[335., 320.], [350., 260.]]))


def test_visibility_and_invalid_depth_backward():
    camera = AnnyCamera(640, 480, 100., 100., 320., 240., (0., 0., 0.))
    vertices = torch.tensor([
        [0., 2., 0.], [0., 3., 0.], [0., 0., 0.], [0., -1., 0.],
        [20., 2., 0.], [float('nan'), 1., 0.],
    ], requires_grad=True)
    xyz, uv = project_vertices(vertices, torch.zeros(3), camera)
    visible = select_visible_vertices(uv, xyz[:, 2], VisibilityGrid(640, 480, 4, .1))
    assert visible.tolist() == [True, False, False, False, False, False]
    assert uv[[2, 3, 5]].isnan().all()
    uv[visible].sum().backward()
    assert vertices.grad.isfinite().all()


def test_fitting_gradients():
    camera = AnnyCamera(640, 480, 100., 100., 320., 240., (0., 0., 0.))
    vertices = torch.eye(3, dtype=torch.double, requires_grad=True)
    root = torch.zeros(3, dtype=torch.double, requires_grad=True)
    position = torch.tensor([.1, .2, 3.], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda v, r, t: project_vertices(v, r, camera, translation=t),
        (vertices, root, position),
    )
