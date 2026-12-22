"""Regression tests for the differentiable landmark prior and scale transfer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from morphalo.cache.models import get_anny_keypoints_regressor, get_anny_model
from morphalo.nodes.modeling3d.utils.anny_alignment import align_surfaces
from morphalo.nodes.modeling3d.utils.anny_body_fitting import project_vertices
from morphalo.nodes.modeling3d.utils.anny_model import (
    AnnyAnthropometry, AnnyBody, AnnyCamera, AnnyPose)
from morphalo.nodes.modeling3d.utils.anny_skeleton_fitting import (
    _LABELS, _MP, _comparison_points, fit_skeleton)


def test_virtual_toes_preserve_gradient():
    points = torch.randn(23, 3, requires_grad=True)
    paired = _comparison_points(points, list(range(23)))
    paired[18].sum().backward()
    torch.testing.assert_close(points.grad[18], torch.full((3,), .75))
    torch.testing.assert_close(points.grad[20], torch.full((3,), .25))
    assert points.grad[19].count_nonzero() == 0


@pytest.mark.parametrize('half_width', [25, 0])
def test_shared_rays_preserve_camera(half_width):
    camera = AnnyCamera(160, 140, 100., 110., 80., 70., (0., 0., 2.))
    uv = np.array([[30., 20.], [130., 20.], [130., 120.], [30., 120.]])
    xyz = np.column_stack(((uv - [80, 70]) * 2 / [100, 110], np.full(4, 2.)))
    y, x = np.indices((100, 100))
    points = np.stack(((x - 50) / 100, (y - 50) / 110, np.ones_like(x)), axis=2)
    points *= 6.
    points[:12] *= 5.
    torso = np.array([[50 - half_width, 20], [50 + half_width, 20],
                      [50 + half_width, 80], [50 - half_width, 80]])
    result = align_surfaces(
        xyz, uv, np.array([[0, 1, 2], [0, 2, 3]]), points, x >= 0,
        initial_camera=camera, bbox=(30, 20, 130, 120), torso_xy=torso,
    )
    assert result.camera == camera
    assert result.scale == pytest.approx(1 / 3)
    assert result.diagnostics['method'] == ('torso' if half_width else 'torso_band')


def test_fit_reduces_reprojection_without_changing_fingers():
    pytest.importorskip('anny')
    model = get_anny_model()
    reg = get_anny_keypoints_regressor()
    assert reg is get_anny_keypoints_regressor()
    camera = AnnyCamera(640, 640, 690., 715., 305., 320., (.09, -.05, 3.))
    body = AnnyBody(AnnyAnthropometry(), AnnyPose(), camera)
    output = model()
    root = output['bone_poses'][0, model.bone_labels.index('root'), :3, 3]
    indices = [reg.labels.index(name) for name in (*_LABELS, 'nose')]
    points = _comparison_points(reg(output)[0], indices)
    xyz, uv = project_vertices(points, root, camera, translation=torch.tensor([0., 0., 3.]))
    xy = np.full((33, 2), np.nan)
    world = np.full((33, 3), np.nan)
    xy[_MP] = uv.detach().numpy() - [30, 20]
    world[_MP] = xyz.detach().numpy()
    world[29] = np.nan
    landmarks = SimpleNamespace(xy=xy, world_xyz=world, valid=np.isfinite(xy[:, 0]),
                                visibility=np.ones(33), presence=np.ones(33))
    diagnostics = {}
    fitted = fit_skeleton(model, reg, body, landmarks, bbox=(30, 20, 625, 620),
                          anny_to_mp_scale=1., diagnostics=diagnostics)
    assert diagnostics['after_px'] < diagnostics['before_px'] * .5
    assert fitted.camera.fx == camera.fx and fitted.camera.cy == camera.cy
    assert not any(k.startswith('finger') for k in fitted.pose.rotations)
    assert fitted.anthropometry.phenotypes == body.anthropometry.phenotypes
    assert body.pose.rotations == {}
