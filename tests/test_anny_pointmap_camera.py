"""Full-frame calibration from a translated crop with known camera rays."""

import numpy as np
import pytest

from morphalo.nodes.modeling3d.utils.anny_body_fitting import estimate_pointmap_camera
from morphalo.nodes.modeling3d.utils.anny_model import AnnyCamera


def observation():
    v, u = np.indices((80, 120))
    z = 2. + u / 120 + v / 160
    xyz = np.stack(((u + 270 - 321) * z / 800,
                    (v + 170 - 223) * z / 740, z), axis=-1)
    camera = AnnyCamera(640, 480, 400., 400., 320., 240., (.1, .2, 1.))
    return xyz, dict(initial_camera=camera, bbox=(270, 170, 390, 250))


@pytest.mark.parametrize('scale', [.25, 1., 1000.])
def test_reprojection(scale):
    xyz, kwargs = observation()
    mask = np.ones(xyz.shape[:2], dtype=bool)
    mask[:, :25] = False
    xyz[~mask] = 100.
    xyz[0] = np.nan
    xyz[1, :, 2] = -1.
    xyz[2::13, :, 2] = 1e-8
    camera = estimate_pointmap_camera(xyz * scale, mask, **kwargs)
    assert (camera.fx, camera.fy, camera.cx, camera.cy) == pytest.approx((800, 740, 321, 223))
    assert camera.translation == kwargs['initial_camera'].translation
    assert kwargs['initial_camera'].fx == 400.
    x, y, z = xyz[40, 60]
    assert camera.fx * x / z + camera.cx == pytest.approx(330)
    assert camera.fy * y / z + camera.cy == pytest.approx(210)


def test_invalid_observations():
    xyz, kwargs = observation()
    mask = np.ones(xyz.shape[:2], dtype=bool)
    for invalid in (mask[:-1], ~mask, np.indices(mask.shape)[0] == 3):
        with pytest.raises(ValueError):
            estimate_pointmap_camera(xyz, invalid, **kwargs)
    xyz[..., 0] *= -1
    with pytest.raises(ValueError):
        estimate_pointmap_camera(xyz, mask, **kwargs)
