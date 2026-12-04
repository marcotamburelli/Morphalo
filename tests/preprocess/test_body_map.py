from dataclasses import replace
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
    rgb = np.zeros((270, 201, 3), dtype=np.uint8)
    outline = np.array([
        (64, 20), (136, 20), (181, 85), (194, 101), (182, 111), (171, 104),
        (137, 61), (137, 111), (145, 199), (126, 209), (111, 200),
        (104, 122), (96, 122), (89, 200), (74, 209), (55, 199),
        (63, 111), (63, 61), (29, 104), (18, 111), (6, 101), (19, 85),
    ])
    cv2.fillPoly(rgb, [outline + (0, 55)], (255, 255, 255))
    cv2.circle(rgb, (100, 39), 25, (255, 255, 255), -1)
    cv2.rectangle(rgb, (92, 59), (108, 76), (255, 255, 255), -1)
    rgb[164:241][rgb[164:241, :, 0] == 255] = (90, 90, 90)
    joints = [(68, 32), (39, 66), (22, 94), (75, 110), (74, 154), (73, 186)]

    for x, y in joints:
        cv2.circle(rgb, (x, y + 55), 3, (0, 255, 0), -1)
        cv2.circle(rgb, (200 - x, y + 55), 3, (0, 255, 0), -1)

    for point in ((78, 40), (89, 34), (100, 45), (111, 34), (122, 40)):
        cv2.circle(rgb, point, 2, (0, 255, 0), -1)

    return rgb


def test_landmark_blobs_and_segmented_warp_keep_the_pants_region():
    rgb = _body_template()
    rgb[212:215, 76:79] = 0
    rgb[30:38, 84:95] = (90, 90, 90)
    cv2.circle(rgb, (89, 34), 2, (0, 255, 0), -1)
    silhouette, coverage, centers = _map_masks(rgb)
    front = _label_markers(silhouette, centers, 'front')
    back = _label_markers(silhouette, centers, 'back')
    np.testing.assert_array_equal(front['r_uparm'], [68, 87])
    np.testing.assert_array_equal(back['l_uparm'], [68, 87])
    np.testing.assert_array_equal(front['r_eye'], [89, 34])
    np.testing.assert_array_equal(back['l_eye'], [89, 34])
    np.testing.assert_array_equal(front['nose'], [100, 45])
    assert coverage[239, 73]
    assert not coverage[243, 73]
    controls = _control_points(silhouette, front, 'front')

    triangle_ids = np.full(silhouette.shape, -1, dtype=np.int32)
    triangle_ids[:164][silhouette[:164]] = 0
    triangle_ids[164:241][silhouette[164:241]] = 1
    triangle_ids[241:][silhouette[241:]] = 2
    view = ReferenceView(triangle_ids, controls, np.empty((0, 3)), np.empty((0, 0)), 1)

    warped = _warp_coverage(view, silhouette, coverage, controls)
    assert warped[34, 89]
    assert not warped[34, 111]
    assert warped[215, 73]
    assert not warped[213, 77]
    assert not warped[160, 73]
    assert not warped[250, 73]


def test_body_map_requires_head_landmarks():
    rgb = _body_template()
    rgb[:65][(rgb[:65] == (0, 255, 0)).all(axis=2)] = 255

    with pytest.raises(ValueError, match='expected 17 separate green landmarks, found 12'):
        _map_masks(rgb)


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
        ids[180:229, :100][silhouette[180:229, :100]] = screen_triangle_ids[0]
        ids[180:229, 101:][silhouette[180:229, 101:]] = screen_triangle_ids[1]
        ids[205, hidden_x[0]] = -1
        coordinates = np.zeros((6, 3))
        coordinates[:, 1] = 205
        coordinates[:, 2] = -10
        coordinates[list(screen_triangle_ids), 0] = (74, 126)
        coordinates[list(screen_triangle_ids), 2] = 0
        invisible = (2, 3) if side == 'front' else (0, 1)
        coordinates[list(invisible), 0] = (126, 74)
        coordinates[4:, 0] = hidden_x
        depth = np.where(ids >= 0, 0, -np.inf)
        references[side] = ReferenceView(ids, points, np.repeat(coordinates, 3, axis=0), depth, 1)

    monkeypatch.setattr(body_map, '_neutral_geometry', lambda runtime: (None, None))
    monkeypatch.setattr(body_map, '_reference_view', lambda *args: references[args[-1]])
    runtime = SimpleNamespace(faces=np.arange(18).reshape((6, 3)))

    with DAG('body_map_both', out_dir=tmp_path):
        body = MHRMannequinRender(name='body')
        front = body.maps.add(depth=1, side='front', color='#0000ff')
        both = body.maps.add(depth=0, side='both', color='#ff0000')

    bundle = BodyMapBundle(body.maps.specs, node_id=body.id, input={
        front.input_id: {'image': str(path)},
        both.input_id: {'image': str(path)},
    })
    ids = np.arange(6)
    weights = np.full((6, 3), 1 / 3)
    base = np.full((6, 3), 180)
    colors = body_map.prepare_body_maps(runtime, bundle).sample_colors(ids, weights, base)
    np.testing.assert_array_equal(colors, [
        (180, 180, 180), (0, 0, 255), (255, 0, 0), (180, 180, 180),
        (255, 0, 0), (180, 180, 180),
    ])
    mirror_path = tmp_path / 'mirrored.png'
    Image.fromarray(rgb[:, ::-1]).save(mirror_path)
    front_spec, both_spec = body.maps.specs
    front_copy = replace(both_spec, side='front')
    back_copy = replace(both_spec, key='rear', side='back')
    separate = BodyMapBundle((front_copy, back_copy, front_spec), node_id=body.id, input={
        front.input_id: {'image': str(path)},
        front_copy.input_id: {'image': str(path)},
        back_copy.input_id: {'image': str(mirror_path)},
    })
    np.testing.assert_array_equal(
        body_map.prepare_body_maps(runtime, separate).sample_colors(ids, weights, base),
        colors,
    )


def test_reference_views_include_head_and_mirror_the_same_landmarks(monkeypatch):
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0.5, 1, 0],
        [2, 2.5, 0], [3, 2.5, 0], [2.5, 3.5, 0],
        [0, 2.5, 0], [1, 2.5, 0], [0.5, 3.5, 0],
    ])
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    joints = {
        'nose': np.array([0.5, 3.0, 0.0]),
        'c_neck': np.array([0.5, 2.0, 0.0]),
    }
    monkeypatch.setattr(
        body_map, '_control_points', lambda _, points, __: np.array([points['nose']]),
    )
    front = body_map._reference_view(vertices, joints, triangles, 'front')
    back = body_map._reference_view(vertices, joints, triangles, 'back')
    assert set(front.triangle_ids[front.triangle_ids >= 0]) == {0, 1, 2}
    assert set(back.triangle_ids[back.triangle_ids >= 0]) == {0, 1, 2}
    np.testing.assert_allclose(front.control_points[:, 1], back.control_points[:, 1])
    assert front.control_points[0, 0] < back.control_points[0, 0]


def test_head_coverage_includes_subpixel_triangles():
    projected = np.array([
        [1.0, 0.0], [9.0, 0.0], [1.0, 8.0],
        [5.1, 1.1], [5.3, 1.1], [5.1, 1.3],
    ], dtype=np.float32)
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    depth = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    ids = body_map.orthographic_triangle_ids(projected, depth, triangles, width=11, height=10)
    head = body_map._head_projection(projected, depth, triangles, neck_row=4)
    assert not (ids == 1).any()
    assert (head.triangle_ids == 1).any()

    view = ReferenceView(
        ids, np.empty((0, 2)), np.column_stack((projected, depth)),
        np.where(ids >= 0, 0, -np.inf), 0.1, head,
    )
    weights = np.array(((0.85, 0.1375, 0.0125), (1 / 3, 1 / 3, 1 / 3)))
    _, _, visible = body_map._reference_samples(view, np.arange(2), triangles, weights)
    np.testing.assert_array_equal(visible, [True, True])


def test_body_map_boundary_crosses_a_perspective_triangle_without_blending(monkeypatch):
    vertices = np.array(((-2, -2, 2), (-2, 3, 2), (6, -4, 4)), dtype=np.float32)
    triangles = np.array(((0, 1, 2),))
    projected = np.array(((0, 0, 0), (0, 20, 0), (20, 0, 0)), dtype=np.float32)
    view = ReferenceView(
        np.zeros((21, 21), dtype=np.int32), np.empty((0, 2)),
        projected, np.zeros((21, 21)), 0.1,
    )
    mask = np.broadcast_to(np.arange(21) >= 10, (21, 21))
    spec = body_map.BodyMapSpec('shirt', 0, 'front', (40, 100, 160))
    maps = body_map.BodyMapProjection(triangles, {'front': view}, [(spec, {'front': mask})])
    monkeypatch.setattr(
        'morphalo.nodes.preprocess.utils.body_render._vertex_shading',
        lambda vertices, triangles: np.ones(len(vertices)),
    )
    rgba = render_body(
        vertices, triangles, width=20, height=20, focal=8,
        body_color=(200, 200, 200), background_color=None,
        sample_colors=maps.sample_colors,
    )

    assert rgba.getpixel((12, 4)) == (200, 200, 200, 255)
    assert rgba.getpixel((16, 4)) == (40, 100, 160, 255)
    assert {tuple(color) for color in np.asarray(rgba)[4, 4:19, :3]} == {
        (200, 200, 200), (40, 100, 160),
    }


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
