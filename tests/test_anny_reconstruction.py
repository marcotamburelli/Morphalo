"""Exercise reconstruction from synthetic observations through JSON export."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from morphalo.dag import DAG
from morphalo.nodes.modeling3d import anny_body_reconstruction as node
from morphalo.nodes.modeling3d.utils.anny_model import AnnyAnthropometry


def test_reconstruction_channels(tmp_path, monkeypatch):
    pytest.importorskip('anny')
    model = node.get_anny_model(device='cpu', dtype=torch.float32)
    output = model()
    heads = output['bone_poses'][0, :, :3, 3].detach().numpy()
    root = heads[model.bone_labels.index('root')]
    ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    labels = ('upperarm01', 'lowerarm01', 'wrist',
              'upperleg01', 'lowerleg01', 'foot')
    indices = [model.bone_labels.index(
        f'{k}.{side}') for k in labels for side in ('L', 'R')]

    # Project the neutral skeleton with a known camera, then express its
    # pixels relative to a crop whose center differs from the principal point.
    xyz = np.zeros((33, 3))
    xyz[ids] = (heads[indices] - root)[:, [0, 2, 1]] * [1., -1., 1.]
    xyz[:, 2] += 3.
    xy = 640 * xyz[:, :2] / xyz[:, 2:] + [320 - 32, 320 - 40]
    landmarks = SimpleNamespace(
        world_xyz=xyz - xyz[23:25].mean(0), xy=xy,
        visibility=np.ones(33), presence=np.ones(33), valid=np.ones(33, dtype=bool),
    )
    bbox = (32, 40, 632, 620)
    crop = np.zeros((580, 600, 3), dtype=np.uint8)
    monkeypatch.setattr(node, '_extract_subject_landmarks',
                        lambda *a, **kw: (bbox, crop, landmarks))

    vertices = output['vertices'][0].detach().numpy()
    points = (vertices - root)[:, [0, 2, 1]] * [1., -1., 1.] + [0., 0., 3.]
    pixels = np.rint(640 * points[:, :2] /
                     points[:, 2:] + [288, 280]).astype(int)
    pointmap = np.full(crop.shape, np.nan, dtype=np.float32)
    for i in np.argsort(-points[:, 2]):
        u, v = pixels[i]
        if 0 <= u < 600 and 0 <= v < 580:
            pointmap[v, u] = points[i]
    monkeypatch.setattr(node, '_extract_surface_observations',
                        lambda *a, **kw: (np.isfinite(pointmap[..., 2]), pointmap))

    path = tmp_path / 'input.png'
    Image.new('RGB', (640, 640)).save(path)
    spec = {'model': {'device': 'cpu', 'pose_landmarker_task': 'unused'},
            'params': {'outputs': ['pose', 'camera']}}
    with DAG('target_test', out_dir=tmp_path):
        target = node.AnnyBodyReconstruction(
            name='target',
            path=path,
            spec=spec
        )
    result = target.run(tmp_path)

    metadata = json.loads(Path(result['metadata']).read_text())

    assert metadata['body_params'] == result['body_params']

    saved = torch.load(
        metadata['body_params'],
        map_location='cpu',
        weights_only=True,
    )

    assert set(saved) == {'pose', 'camera'}
    assert saved['camera']['width'] == 640
    assert saved['camera']['cx'] == 320
    assert np.isfinite(saved['camera']['translation']).all()
    assert 'root' in saved['pose']['rotations']

    # Use distinct known coefficients to check multi-view averaging.
    values = iter([.2, .6])

    def fitted(**kwargs):
        body = kwargs['initial_body']
        value = next(values)
        body.anthropometry = AnnyAnthropometry(
            {'weight': value}, {'hip-scale-horiz-incr': -value})
        return body

    monkeypatch.setattr(node, '_reconstruct_body', fitted)
    spec['params']['outputs'] = ['anthropometry']
    with DAG('identity_test', out_dir=tmp_path):
        identity = node.AnnyBodyReconstruction(
            name='identity', path=[path, path], spec=spec)

    channels = torch.load(
        identity.run(tmp_path)['body_params'],
        map_location='cpu',
        weights_only=True,
    )

    assert set(channels) == {'anthropometry'}
    assert channels['anthropometry']['phenotypes']['weight'] == pytest\
        .approx(.4)
    assert channels['anthropometry']['local_changes'][
        'hip-scale-horiz-incr'] == pytest.approx(-.4)

    # Replay the same observations with output corrections enabled.
    values = iter([.2, .6])
    spec['params']['outputs'] = [{
        'channel': 'anthropometry',
        'changes': {
            'phenotypes': {'weight': {'adjust': .5}},
            'local_changes': {'hip-scale-horiz-incr': {'set': .1}},
        },
    }]
    with DAG('corrected_identity', out_dir=tmp_path):
        corrected = node.AnnyBodyReconstruction(
            name='corrected', path=[path, path], spec=spec)
    result = corrected.run(tmp_path)
    data = torch.load(result['body_params'], map_location='cpu', weights_only=True)
    assert data['anthropometry']['phenotypes']['weight'] == pytest.approx(.7)
    assert data['anthropometry']['local_changes']['hip-scale-horiz-incr'] == .1

    monkeypatch.setattr(node, '_reconstruct_body', lambda **kw: kw['initial_body'])
    spec['params']['outputs'] = [
        {'channel': 'pose', 'changes': {'rotations': {'root': {'set': [.1, 0, 0]}}}},
        {'channel': 'camera', 'changes': {'cx': {'adjust': -5}, 'fy': {'set': 500}}},
    ]
    with DAG('corrected_target', out_dir=tmp_path):
        target = node.AnnyBodyReconstruction(name='edited', path=path, spec=spec)
    result = target.run(tmp_path)
    data = torch.load(result['body_params'], map_location='cpu', weights_only=True)
    assert data['pose']['rotations']['root'] == (.1, 0., 0.)
    assert data['camera']['cx'] == 315
    assert data['camera']['fy'] == 500
    metadata = json.loads(Path(result['metadata']).read_text())
    assert metadata['params']['outputs'] == spec['params']['outputs']


def test_local_rotation_order_and_camera_offsets():
    from scipy.spatial.transform import Rotation
    from morphalo.nodes.modeling3d.utils.anny_model import AnnyCamera, AnnyPose

    pose = AnnyPose({'root': (0., 0., np.pi / 2)})
    edited = pose.modified({'root': {'adjust': [np.pi / 2, 0., 0.]}})
    rotation = Rotation.from_rotvec(edited.rotations['root'])
    np.testing.assert_allclose(rotation.apply([0, 0, 1]), [1, 0, 0], atol=1e-8)
    assert pose.rotations['root'] == (0., 0., np.pi / 2)

    camera = AnnyCamera(640, 480, 600., 600., 320., 240., (0., 1., 3.))
    shifted = camera.modified({'translation': {'adjust': [1, -1, .5]}})
    assert shifted.translation == (1., 0., 3.5)
    assert camera.translation == (0., 1., 3.)
    with pytest.raises(ValueError):
        camera.modified({'fx': {'adjust': -600}})
    with pytest.raises(ValueError):
        camera.modified({'width': {'set': 100}})
    with pytest.raises(ValueError):
        pose.modified({'root': {'adjust': [1, 2]}})
    with pytest.raises(ValueError):
        pose.modified({'root': {'set': [0, 0, 0], 'adjust': [1, 0, 0]}})


@pytest.mark.parametrize('channel,changes', [
    ('pose', {'rotation': {}}),
    ('anthropometry', {'phenotypes': []}),
    ('camera', []),
])
def test_bad_changes_structure(channel, changes):
    with pytest.raises(ValueError, match='changes'):
        node._read_output({'channel': channel, 'changes': changes}, 'example')
