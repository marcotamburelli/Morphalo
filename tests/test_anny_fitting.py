"""Regression tests for discrete matching and differentiable fitting."""

import numpy as np
import pytest
import torch

from morphalo.nodes.modeling3d.utils.anny_body_fitting import fit_body, project_vertices
from morphalo.nodes.modeling3d.utils.anny_model import (
    AnnyAnthropometry, AnnyBody, AnnyCamera, AnnyPose,
)
from morphalo.nodes.modeling3d.utils.local_chamfer import LocalChamfer
from morphalo.nodes.modeling3d.utils.pointmap_pyramid import build_pointmap_pyramid
from morphalo.nodes.modeling3d.utils.voxel_visibility import (
    estimate_visibility_grid, select_visible_vertices,
)


@pytest.mark.parametrize('resolution', [1, 16, 256])
def test_local_pairs_and_gradients(resolution):
    rng = np.random.default_rng(42)
    points = rng.random((100, 3))
    level, = build_pointmap_pyramid(points, (resolution,))
    vertices = torch.tensor(rng.uniform(-.1, 1.1, (80, 3)), requires_grad=True)
    match = LocalChamfer(level, vertices)

    # Independent exhaustive reference with the same neighbourhood restriction.
    a = np.floor((vertices.detach().numpy() - level.origin) / level.cell_size)
    b = np.repeat(level.cells, np.diff(level.offsets), axis=0)
    local = torch.from_numpy(np.abs(a[:, None] - b).max(-1) <= 1)
    distances = (vertices[:, None] - match.points).square().sum(-1)
    restricted = distances.masked_fill(~local, torch.inf)
    expected = sum(torch.where(local.any(axis), restricted.min(axis).values,
                               distances.min(axis).values).mean() for axis in (0, 1))
    actual = match(vertices)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, vertices)[0],
                               torch.autograd.grad(expected, vertices)[0])


def test_empty_neighbourhood_and_upper_face():
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    v = torch.tensor([[1., 0., 0.]])
    match = LocalChamfer(level, v)
    assert match(v).item() == .5
    assert match(v + 10).isfinite()
    with pytest.raises(ValueError):
        match(v[:0])


def test_body_refinement_on_translated_surface():
    anny = pytest.importorskip('anny')
    model = anny.Anny(rig='anny', topology='anny', phenotypes='all',
                      local_changes='default', pose_parameterization='local-bone').float().eval()
    camera = AnnyCamera(640, 640, 700., 700., 320., 320., (0., 0., 3.))
    body = AnnyBody(AnnyAnthropometry(), AnnyPose(), camera)
    original = body.to_dict()

    def project(current):
        output = model(**current.to_model_kwargs(model))
        root = output['bone_poses'][0, model.bone_labels.index('root'), :3, 3]
        return project_vertices(output['vertices'][0], root, current.camera)

    xyz, uv = project(body)
    grid = estimate_visibility_grid(uv, xyz[:, 2], model.get_triangular_faces(),
                                    image_size=(640, 640), focal_px=camera.fx)
    visible = xyz[select_visible_vertices(uv, xyz[:, 2], grid)]
    target = visible.detach().numpy() + np.array([.04, 0., 0.], dtype=np.float32)
    pyramid = build_pointmap_pyramid(target)
    measure = LocalChamfer(pyramid[-1], visible)
    fitted = fit_body(model, body, grid, pyramid)
    refined, uv = project(fitted)
    mask = select_visible_vertices(uv, refined[:, 2], grid)
    assert measure(refined[mask]) < measure(visible)
    assert body.to_dict() == original
    assert fitted.anthropometry.phenotypes['age'] == .5
    assert fitted.camera.fx == camera.fx
    assert fitted.camera.translation[0] > 0.
    assert AnnyBody.from_dict(fitted.to_dict()) == fitted


def test_surface_joint_activation():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _active_surface_joint

    for level in (16, 32, 64, 128, 256):
        for name in ('neck01', 'neck02', 'neck03', 'head', 'wrist.L', 'wrist.R',
                     'foot.L', 'foot.R', 'spine01', 'upperarm01.L', 'lowerleg01.R'):
            assert _active_surface_joint(name, level)
        for name in ('finger1-1.L', 'finger5-3.R', 'toe1-2.R', 'toe5-3.L'):
            assert _active_surface_joint(name, level) == (level >= 128)
        # Root mobility is added separately so it remains unregularized.
        for name in ('root', 'metacarpal1.R', 'upperarm02.L'):
            assert not _active_surface_joint(name, level)
