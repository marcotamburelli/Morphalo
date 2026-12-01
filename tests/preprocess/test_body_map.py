from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from morphalo.dag import DAG
from morphalo.dag.validation import validate_dag
from morphalo.nodes import FileImage
from morphalo.nodes.preprocess.mhr_mannequin_render import MHRMannequinRender
from morphalo.nodes.preprocess.utils import body_map
from morphalo.nodes.preprocess.utils.body_map import (
    ReferenceView,
    _control_points,
    _label_markers,
    _map_masks,
    _warp_coverage,
)
from morphalo.nodes.preprocess.utils.body_render import render_body
from morphalo.nodes.preprocess.wiring import BodyMapBundle


def test_body_map_wiring_resolves_depth_then_declaration_order(tmp_path):
    path = tmp_path / 'map.png'
    path.touch()

    with DAG('body_maps', out_dir=tmp_path) as dag:
        body = MHRMannequinRender(name='body')
        template = FileImage(name='template', path=str(path))
        template >> body.maps.add(depth=9, side='both', color='red', key='outer')
        template >> body.maps.add(depth=1, side='back', color='blue', key='back')
        template >> body.maps.add(depth=1, side='front', color='blue', key='front')
        with pytest.raises(ValueError, match='side'):
            body.maps.add(depth=1, side='left', color='blue')

    validate_dag(dag)
    assert [edge.input_id for edge in dag.edges] == [
        'body_map:outer', 'body_map:back', 'body_map:front',
    ]
    payload = {edge.input_id: {'image': str(path)} for edge in dag.edges}
    bundle = BodyMapBundle(body.maps.specs, node_id=body.id, input=payload)
    assert [(spec.key, spec.side, spec.color) for spec, _ in bundle.layers] == [
        ('back', 'back', (0, 0, 255)),
        ('front', 'front', (0, 0, 255)),
        ('outer', 'both', (255, 0, 0)),
    ]


def _body_template():
    rgb = np.zeros((215, 201, 3), dtype=np.uint8)
    outline = np.array([
        (64, 20), (136, 20), (181, 85), (194, 101), (182, 111), (171, 104),
        (137, 61), (137, 111), (145, 199), (126, 209), (111, 200),
        (104, 122), (96, 122), (89, 200), (74, 209), (55, 199),
        (63, 111), (63, 61), (29, 104), (18, 111), (6, 101), (19, 85),
    ])
    cv2.fillPoly(rgb, [outline], (255, 255, 255))
    rgb[109:186][rgb[109:186, :, 0] == 255] = (90, 90, 90)
    joints = [(68, 32), (39, 66), (22, 94), (75, 110), (74, 154), (73, 186)]

    for x, y in joints:
        cv2.circle(rgb, (x, y), 3, (0, 255, 0), -1)
        cv2.circle(rgb, (200 - x, y), 3, (0, 255, 0), -1)

    return rgb


def test_landmark_blobs_and_segmented_warp_keep_the_pants_region():
    rgb = _body_template()
    rgb[157:160, 76:79] = 0
    silhouette, coverage, centers = _map_masks(rgb)
    front = _label_markers(silhouette, centers, 'front')
    back = _label_markers(silhouette, centers, 'back')
    np.testing.assert_array_equal(front['r_uparm'], [68, 32])
    np.testing.assert_array_equal(back['l_uparm'], [68, 32])
    assert coverage[184, 73]
    assert not coverage[188, 73]
    controls = _control_points(silhouette, front, 'front')

    triangle_ids = np.full(silhouette.shape, -1, dtype=np.int32)
    triangle_ids[:109][silhouette[:109]] = 0
    triangle_ids[109:186][silhouette[109:186]] = 1
    triangle_ids[186:][silhouette[186:]] = 2
    counts = np.bincount(triangle_ids[silhouette])
    view = ReferenceView(triangle_ids, controls, counts, np.zeros((3, 2)))

    warped = _warp_coverage(view, silhouette, coverage, controls)
    assert warped[160, 73]
    assert not warped[158, 77]
    assert not warped[105, 73]
    assert not warped[195, 73]


def test_both_mirrors_coverage_and_joins_hidden_triangles(tmp_path, monkeypatch):
    rgb = _body_template()
    gray = (rgb[:, :100] == 90).all(axis=2)
    rgb[:, :100][gray] = 255
    path = tmp_path / 'asymmetric.png'
    Image.fromarray(rgb).save(path)
    references = {}

    for side, pixels, screen_triangle_ids, hidden_x in (
        ('front', rgb, (0, 1), (126, 74)),
        ('back', rgb[:, ::-1], (2, 3), (74, 126)),
    ):
        silhouette, _, centers = _map_masks(pixels)
        points = _control_points(silhouette, _label_markers(silhouette, centers, side), side)
        ids = np.full(silhouette.shape, -1, dtype=np.int32)
        ids[125:174, :100][silhouette[125:174, :100]] = screen_triangle_ids[0]
        ids[125:174, 101:][silhouette[125:174, 101:]] = screen_triangle_ids[1]
        ids[150, hidden_x[0]] = -1
        counts = np.bincount(ids[ids >= 0], minlength=6)
        centers = np.zeros((6, 2))
        centers[4:, 0] = hidden_x
        centers[4:, 1] = 150
        references[side] = ReferenceView(ids, points, counts, centers)

    monkeypatch.setattr(body_map, '_neutral_geometry', lambda runtime: (None, None))
    monkeypatch.setattr(body_map, '_shoulder_triangles', lambda runtime: None)
    monkeypatch.setattr(body_map, '_reference_view', lambda *args: references[args[-1]])
    runtime = SimpleNamespace(faces=np.zeros((6, 3), dtype=np.int32))

    with DAG('body_map_both', out_dir=tmp_path):
        body = MHRMannequinRender(name='body')
        front = body.maps.add(depth=1, side='front', color='#0000ff')
        both = body.maps.add(depth=0, side='both', color='#ff0000')

    bundle = BodyMapBundle(body.maps.specs, node_id=body.id, input={
        front.input_id: {'image': str(path)},
        both.input_id: {'image': str(path)},
    })
    colors = body_map.body_map_triangle_colors(runtime, bundle, (180, 180, 180))
    np.testing.assert_array_equal(colors, [
        (180, 180, 180), (0, 0, 255), (255, 0, 0), (180, 180, 180),
        (255, 0, 0), (180, 180, 180),
    ])


def test_reference_view_keeps_shoulders_above_neck_height(monkeypatch):
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0.5, 1, 0],
        [2, 2.5, 0], [3, 2.5, 0], [2.5, 3.5, 0],
        [0, 2.5, 0], [1, 2.5, 0], [0.5, 3.5, 0],
    ])
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    joints = {'c_neck': np.array([0.5, 2.0, 0.0])}
    monkeypatch.setattr(body_map, '_control_points', lambda *args: np.empty((0, 2)))

    view = body_map._reference_view(
        vertices, joints, triangles, np.array([False, True, False]), 'front',
    )

    np.testing.assert_array_equal(view.visible_counts > 0, [True, True, False])
    np.testing.assert_array_equal(view.triangle_centers[2], [-1, -1])


def test_triangle_color_follows_the_depth_test():
    near = np.array(((-2, -2, 2), (-2, 3, 2), (3, -2, 2)), dtype=np.float32)
    vertices = np.concatenate((near, near * 2))
    triangles = np.array(((0, 1, 2), (3, 5, 4)))
    rgba = render_body(
        vertices, triangles, width=20, height=20, focal=8,
        body_color=(200, 200, 200), background_color=None,
        triangle_colors=np.array(((230, 0, 0), (0, 0, 230))),
    )

    r, g, b, alpha = rgba.getpixel((10, 10))
    assert r > 0 and g == b == 0 and alpha == 255
