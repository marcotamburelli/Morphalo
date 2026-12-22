import cv2
import numpy as np
import pytest

from morphalo.nodes.preprocess.utils.mask_geometry import largest_inscribed_rectangle


@pytest.mark.parametrize('limit', [256, 2048, None])
def test_original_coordinates(limit):
    mask = np.zeros((512, 1024), dtype=bool)
    mask[128:384, 300:700] = True
    rect = largest_inscribed_rectangle(mask, angles=(0.,), max_side=limit)
    assert (rect.cx, rect.cy) == pytest.approx((500, 256), abs=1)
    assert sorted((rect.width, rect.height)) == pytest.approx([256, 400], abs=1)


def test_rotated_search_recovers_oblique_region():
    mask = np.zeros((397, 511), dtype=np.uint8)
    corners = cv2.boxPoints(((250, 190), (300, 70), 25.))
    cv2.fillConvexPoly(mask, corners.round().astype(np.int32), 255)
    aligned = largest_inscribed_rectangle(mask, angles=(0.,))
    rect = largest_inscribed_rectangle(mask)
    assert rect.width * rect.height > 2 * aligned.width * aligned.height
    assert (rect.cx, rect.cy) == pytest.approx((250, 190), abs=5)


def test_empty_mask():
    with pytest.raises(ValueError):
        largest_inscribed_rectangle(np.zeros((8, 8)))


@pytest.mark.parametrize('kwargs', [dict(angles=()), dict(max_side=0)])
def test_invalid_search(kwargs):
    with pytest.raises(ValueError):
        largest_inscribed_rectangle(np.ones((8, 8)), **kwargs)
