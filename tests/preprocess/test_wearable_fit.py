import json

import numpy as np
from scipy.spatial.transform import Rotation

from morphalo.dag import DAG
from morphalo.dag.validation import validate_dag
from morphalo.nodes.file_image import FileImage
from morphalo.nodes.preprocess import MHRMannequinRender
from morphalo.nodes.preprocess.utils.wearable_collision import clear_posed_limbs
from morphalo.nodes.preprocess.utils.wearable_fit import (
    CAMERA_AXES, WearableBody, _blend_deformable_pose, _clear_posed_torso, fit_wearable,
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


def test_deformable_transition_preserves_width_between_different_rotations():
    primary = np.array([[-5., 0, 0], [5., 0, 0]])
    rotation = Rotation.from_euler('y', 60, degrees=True).as_matrix()
    secondary = primary @ rotation.T
    fitted = _blend_deformable_pose(
        primary=primary,
        secondary=secondary,
        secondary_weight=np.full((2, 1), 0.5),
        lateral_offset=primary[:, 0],
        primary_axis=np.eye(3)[:, 0],
        secondary_axis=np.broadcast_to(rotation[:, 0], (2, 3)),
    )

    np.testing.assert_allclose(np.linalg.norm(fitted[1] - fitted[0]), 10)


def test_hair_clearance_uses_posed_back_and_preserves_existing_relief():
    names = [
        'body_world', 'root', 'c_spine0', 'c_spine1', 'c_spine2', 'c_spine3',
        'c_neck', 'l_clavicle', 'r_clavicle',
    ]
    neutral = np.array([[-4., -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]])
    rotation = Rotation.from_euler('y', 55, degrees=True).as_matrix()
    posed = (neutral - (0, 0, 2)) @ rotation.T
    torso_weights = np.zeros((4, len(names)))
    torso_weights[:, names.index('c_spine3')] = 1
    body = WearableBody(
        neutral, posed, np.array([[0, 1, 2], [0, 2, 3]]), {},
        torso_weights, np.broadcast_to(rotation, (len(names), 3, 3)),
        np.zeros((len(names), 3)), np.zeros((len(names), 3)), names, np.zeros(3),
    )
    hair = np.array([[0., 0, -1.5], [1., 0, -4]]) @ rotation.T

    corrected = _clear_posed_torso(body, hair, np.array([-1, -1]), np.ones(2), 0.6)

    np.testing.assert_allclose((corrected @ rotation)[:, 2], [-2.6, -4])


def test_limb_contact_moves_connected_flexible_vertices_but_preserves_occlusion():
    # Two opposed faces of an arm in the torso frame, with outward winding.
    limb = np.array([
        [-1., -1, -1], [1., -1, -1], [1., 1, -1], [-1., 1, -1],
        [-1., -1, 1], [1., -1, 1], [1., 1, 1], [-1., 1, 1],
    ])
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])
    body = WearableBody(
        limb, limb, faces, {}, np.tile([0., 1.], (8, 1)),
        np.tile(np.eye(3), (2, 1, 1)), np.zeros((2, 3)), np.zeros((2, 3)),
        ['c_spine3', 'r_lowarm'], np.zeros(3),
    )
    vertices = np.array([
        [.5, 0, 0], [1.1, 0, 0], [0, .6, 0],
        [0, 0, 2], [.1, 0, 2], [0, .1, 2],
    ])
    mesh = np.array([[0, 1, 2], [3, 4, 5]])
    mobility = np.array([1., 1, 0, 1, 1, 1])

    corrected = clear_posed_limbs(body, vertices, mesh, -np.ones(6), mobility, 0.6)

    np.testing.assert_allclose(corrected[:, 2], [-1.6, -1.15, 0, 2, 2, 2])
