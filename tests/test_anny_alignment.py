"""Surface registration under a change of units, intrinsics and root."""

import numpy as np
import pytest

from morphalo.nodes.modeling3d.utils.anny_alignment import align_surfaces
from morphalo.nodes.modeling3d.utils.anny_model import AnnyCamera


def test_registration():
    # A plane at Z=2 with focal 100 projects at the same magnification
    # as a plane at Z=4 with focal 200. Shifting the principal point
    # compensates the lateral displacement of the second surface.
    camera = AnnyCamera(200, 150, 100., 100., 90., 70., (0., 0., 2.))
    bbox = (30, 20, 150, 120)
    uv = np.array([[40., 30.], [140., 30.], [140., 110.], [40., 110.]])
    xyz = np.column_stack(((uv - [90, 70]) / 50, np.full(4, 2.)))
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    v, u = np.indices((100, 120))
    points = np.stack(((u + 30 - 85) / 50, (v + 20 - 80) / 50,
                       np.full_like(u, 4)), axis=2) * 3.
    mask = np.ones(u.shape, dtype=bool)
    points[40, 50] = np.nan
    args = dict(initial_camera=camera, bbox=bbox)
    result = align_surfaces(xyz, uv, faces, points, mask, **args)
    assert result.scale == pytest.approx(1 / 3)
    assert result.camera.translation == pytest.approx((.1, -.2, 4.))
    assert result.camera.fx == pytest.approx(200)
    assert result.camera.cy == pytest.approx(80)
    assert result.diagnostics['median_pair_distance'] < 1e-6
    assert camera.translation == (0., 0., 2.)
    assert points[10, 10, 2] == 12.
    with pytest.raises(ValueError, match='overlap'):
        align_surfaces(xyz, uv + 300, faces, points, mask, **args)
