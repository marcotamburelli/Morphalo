import json

import numpy as np
from scipy.spatial.transform import Rotation

from morphalo.dag import DAG
from morphalo.dag.validation import validate_dag
from morphalo.nodes.file_image import FileImage
from morphalo.nodes.preprocess import MHRMannequinRender
from morphalo.nodes.preprocess.utils.wearable_collision import (
    _contact_grid, _triangle_samples, drape_over_posed_body,
)
from morphalo.nodes.preprocess.utils.wearable_fit import (
    CAMERA_AXES, WearableBody, _gravity_pose, fit_wearable,
)
from morphalo.nodes.preprocess.wiring import WearableBundle


def test_saved_wearable_mesh_can_be_wired_with_its_landmark_card(tmp_path):
    path = tmp_path / 'accessory.npz'
    path.touch()
    landmarks = {'front': {'nose': {'xy': [0, 0]}}}
    path.with_suffix('.json').write_text(json.dumps({'landmarks': landmarks}))
    with DAG('wearable_test', out_dir=tmp_path) as dag:
        asset = FileImage(name='asset', path=path)
        body = MHRMannequinRender(name='body')
        sink = body.wearables.add(mode='head', key='helmet', clearance_cm=1)
        asset >> sink

    validate_dag(dag)
    bundle = WearableBundle(body.wearables.specs, node_id=body.id, input={
        sink.input_id: {'image': str(path), 'metadata': str(tmp_path / 'file_image.json')},
    })
    spec, resolved, points = bundle.items[0]
    assert sink.input_id == 'wearable:helmet'
    assert (spec.key, spec.mode, spec.clearance_cm) == ('helmet', 'head', 1)
    assert resolved == path
    assert points == landmarks


def test_body_wearable_follows_posed_surface_with_landmark_alignment():
    xy = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]])
    surface = np.column_stack((np.tile(xy, (2, 1)), np.repeat([2, -2], 4))).astype(float)
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])
    rotation = Rotation.from_euler('z', 60, degrees=True).as_matrix()
    translation = np.array([0.04, 0.06, 3.0])
    joint_delta = np.array([1.0, 1.5, 2.0])
    points = {'a': [-5, -5, 0], 'b': [5, -5, 0], 'c': [-5, 5, 0]}
    body = WearableBody(
        surface, surface @ rotation.T + joint_delta, triangles,
        {name: np.array(point) for name, point in points.items()},
        np.ones((len(surface), 1)), rotation[None], np.zeros((1, 3)),
        joint_delta[None], ['root'], translation,
    )
    anchors = {name: {'xy': np.array(point[:2]) / 10} for name, point in points.items()}
    accessory = np.array([[0., 0., 0.1], [0.2, 0., 0.1], [0.2, 0.1, -0.1]])

    result, matched = fit_wearable(
        accessory, {'front': anchors}, body,
        triangles=np.array([[0, 1, 2]]), mode='body', clearance_cm=0.5,
    )

    expected_fit = np.array([[0., 0., 3.5], [2., 0., 3.5], [2., 1., -3.5]])
    expected = (expected_fit @ rotation.T + joint_delta) * CAMERA_AXES + translation
    np.testing.assert_allclose(result, expected, atol=1e-6)
    assert matched == list(anchors)


def test_head_anchors_follow_the_pose_while_free_vertices_hang_along_mesh_y():
    neutral = np.array([[0., 0, 0], [0, -5, 0]])
    rotation = Rotation.from_euler('x', 55, degrees=True).as_matrix()
    translation = np.array([3., 10, 4])
    rigid = neutral @ rotation.T + translation

    fitted = _gravity_pose(
        neutral, rigid, (np.zeros(3), translation), rotation, np.array([0., 1.]),
    )

    np.testing.assert_allclose(fitted, [[3, 10, 4], [3, 5, 4]])


def _box():
    vertices = np.array([
        [-2., 0, -1], [2, 0, -1], [2, 2, -1], [-2, 2, -1],
        [-2., 0, 1], [2, 0, 1], [2, 2, 1], [-2, 2, 1],
    ])
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ])

    return vertices, faces


def test_drape_propagates_contact_downward_and_preserves_a_clear_sheet():
    body, faces = _box()
    hanging = np.array([
        [-.2, 3, .5], [.2, 3, .5], [-.2, 1, .5], [.2, 1, .5],
        [-.2, -1, .5], [.2, -1, .5],
    ])
    triangles = np.array([[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]])
    mobility = np.array([0., 0, 1, 1, 1, 1])

    corrected = drape_over_posed_body(
        hanging, hanging, triangles, mobility, body, faces, .3,
    )

    np.testing.assert_allclose(corrected[:2], hanging[:2])
    assert (corrected[2:, 2] > 1).all()
    grid = _contact_grid(body, faces, .3)
    np.testing.assert_allclose(grid.outward_distances(corrected[2:], 1), 0)

    clear = hanging + (0, 0, 4)
    np.testing.assert_allclose(
        drape_over_posed_body(clear, clear, triangles, mobility, body, faces, .3), clear,
    )


def test_drape_moves_whole_bands_and_accumulates_separate_front_and_rear_contacts():
    box, faces = _box()
    body = np.concatenate((
        box * (.3, 1, .8) + (2.6, 4, -.8),
        box * (.3, 1, .65) + (2.6, -2, -2.35),
        box * (.3, 1, .8) + (-2.6, -10, .8),
    ))
    body_faces = np.concatenate([faces + i * len(box) for i in range(3)])
    rows = np.array([12., 8., 5., 2., -1., -5., -9., -12., -15.])
    widths = np.array([5., 4., 4.5, 5., 4., 3.5, 4.5, 3.5, 3.])
    sheet = np.column_stack((
        np.column_stack((-widths, widths)).ravel(), np.repeat(rows, 2), np.full(18, .5),
    ))
    hanging = np.concatenate((sheet, sheet * (1, 1, -1)))
    strips = np.vstack([
        np.array([[0, 2, 1], [1, 2, 3]]) + 2 * i for i in range(len(rows) - 1)
    ])
    # Join the sheets at the pinned crown only.
    triangles = np.vstack((strips, strips + len(sheet), [[0, 1, 18], [1, 19, 18]]))
    mobility = np.ones(len(hanging))
    mobility[[0, 1, 18, 19]] = 0
    side = np.sign(hanging[:, 2])
    outward = np.column_stack((np.zeros(len(hanging)), side))

    corrected = drape_over_posed_body(
        hanging, hanging, triangles, mobility, body, body_faces, .2, outward=outward,
    )

    displacement = ((corrected[:, 2] - hanging[:, 2]) * side).reshape(2, len(rows), 2)
    np.testing.assert_allclose(corrected[:, :2], hanging[:, :2])
    np.testing.assert_allclose(displacement[:, :, 0], displacement[:, :, 1])
    assert (np.diff(displacement[:, :, 0], axis=1) >= -1e-8).all()
    front, back = displacement[:, :, 0]
    np.testing.assert_allclose(front[:5], 0)
    assert back[2] > 0
    assert back[5] > back[2]
    assert front[7] > 0
    np.testing.assert_allclose(back[5:], back[5])
    np.testing.assert_allclose(front[7:], front[7])
    assert not _has_penetration(corrected, triangles, _contact_grid(body, body_faces, .2))


def test_drape_clears_a_triangle_that_bridges_an_arm_between_the_usual_samples():
    body, faces = _box()
    body[:, 0] = body[:, 0] / 4 + 3
    hanging = np.array([
        [-5., .5, 0], [5., .5, 0], [-5., 1.5, 0],
        [3., 1., 2.4], [3.1, 1., 2.4], [3., 1.1, 2.4],
    ])
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    grid = _contact_grid(body, faces, .3)
    corners = hanging[triangles[0]]
    midpoints = (corners + corners[[1, 2, 0]]) / 2
    coarse_samples = np.vstack((corners, midpoints, corners.mean(axis=0)))

    assert not grid.contains(coarse_samples).any()
    assert _has_penetration(hanging, triangles, grid)

    corrected = drape_over_posed_body(
        hanging, hanging, triangles, np.ones(len(hanging)), body, faces, .3,
        outward=np.tile((0., 1.), (len(hanging), 1)),
    )

    assert not _has_penetration(corrected, triangles, grid)
    np.testing.assert_allclose(corrected[:, 1], hanging[:, 1])
    np.testing.assert_allclose(corrected[3:], hanging[3:])


def _has_penetration(points, triangles, grid):
    return any(
        grid.contains(samples.reshape(-1, 3)).any()
        for _, samples, _ in _triangle_samples(points[triangles])
    )
