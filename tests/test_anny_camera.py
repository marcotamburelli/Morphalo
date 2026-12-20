"""Synthetic full-frame camera regressions with a translated crop."""

from types import SimpleNamespace

import numpy as np
import pytest

from morphalo.nodes.modeling3d.utils.anny_body_fitting import estimate_initial_camera


def observations(focal, planar=False):
    xyz = np.random.default_rng(42).uniform(-.3, .3, (33, 3))
    xyz[23:25] = [[.1, 0., 0.], [-.1, 0., 0.]]
    if planar:
        xyz[:, 2] = 0.
    camera = xyz + [.1, -.1, 3.]
    uv = focal * camera[:, :2] / camera[:, 2:] + [640 - 210, 480 - 80]
    return SimpleNamespace(
        world_xyz=1.3 * xyz, xy=uv, valid=np.ones(33, bool),
        visibility=np.ones(33), presence=np.ones(33),
    )


@pytest.mark.parametrize('focal,planar,known', [
    (960., False, None), (1280., True, None), (850., True, 850.),
])
def test_initial_camera(focal, planar, known):
    landmarks = observations(focal, planar)
    landmarks.xy[11] = np.nan
    camera = estimate_initial_camera(
        landmarks, image_size=(1280, 960), bbox=(210, 80, 980, 910),
        anny_to_mp_scale=1.3, root_to_hips=np.array([.01, .02, .03]),
        focal_px=known,
    )
    np.testing.assert_allclose(camera.translation, [.09, -.07, 2.98], atol=1e-6)
    np.testing.assert_allclose([camera.fx, camera.fy, camera.cx, camera.cy],
                               [focal, focal, 640, 480], atol=1e-5)


def test_missing_hips():
    landmarks = observations(960.)
    landmarks.valid[23] = False
    with pytest.raises(ValueError, match='hips'):
        estimate_initial_camera(
            landmarks, image_size=(1280, 960), bbox=(210, 80, 980, 910),
            anny_to_mp_scale=1.3, root_to_hips=np.zeros(3),
        )
