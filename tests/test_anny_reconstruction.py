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
