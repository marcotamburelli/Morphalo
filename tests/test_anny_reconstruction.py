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
        visibility=np.ones(33), presence=np.ones(33), valid=np.isin(np.arange(33), ids),
    )
    bbox = (32, 40, 632, 620)
    crop = np.zeros((580, 600, 3), dtype=np.uint8)
    monkeypatch.setattr(node, '_extract_subject_landmarks',
                        lambda *a, **kw: (bbox, crop, landmarks))

    vertices = output['vertices'][0].detach().numpy()
    points = (vertices - root)[:, [0, 2, 1]] * [1., -1., 1.] + [0., 0., 3.]
    # A pointmap covers the visible triangles, including pixels between
    # vertices. Deliberately change its units to exercise registration.
    from morphalo.nodes.rendering.rasterize import rasterize_mesh
    pixels = 640 * points[:, :2] / points[:, 2:] + [288, 280]
    depth, pointmap = rasterize_mesh(
        pixels, points[:, 2], model.get_triangular_faces().numpy(),
        crop.shape[:2], attributes=points, perspective=True,
    )
    pointmap[~np.isfinite(depth)] = np.nan
    pointmap *= 2.
    monkeypatch.setattr(node, '_extract_surface_observations',
                        lambda *a, **kw: (np.isfinite(pointmap[..., 2]), pointmap))

    path = tmp_path / 'input.png'
    Image.new('RGB', (640, 640)).save(path)
    spec = {'model': {'device': 'cpu', 'pose_landmarker_task': 'unused'},
            'params': {'outputs': ['pose', 'camera']}}
    spec['debug'] = {'save_debug': True}
    with DAG('target_test', out_dir=tmp_path):
        target = node.AnnyBodyReconstruction(
            name='target',
            path=path,
            spec=spec
        )
    result = target.run(tmp_path)
    spec.pop('debug')
    view = result['debug']['source_views'][0]
    assert view['bbox'] == list(bbox)
    assert view['skeleton']['valid_points'] == 12
    assert np.isfinite(view['skeleton']['after_px'])
    assert view['alignment']['method'] == 'torso'
    assert view['alignment']['scale'] == pytest.approx(.5, rel=.05)
    assert set(view['debug']) == {
        'alignment_region', 'alignment_front', 'alignment_45', 'alignment_side',
        'fitted_alignment_front', 'fitted_alignment_45',
        'fitted_alignment_side', 'fitted_pointmap_shaded',
        'initial_pose', 'initial_visible', 'pointmap', 'pointmap_shaded',
        'initial_overlay', 'fitted', 'fitted_pose', 'fitted_overlay', 'fitted_side',
    }
    for key, filename in view['debug'].items():
        assert Path(filename).name == f'source_1_{key}.png'
        with Image.open(filename) as render:
            assert render.size == (640, 640)
            assert render.getpixel(bbox[:2]) == (255, 220, 0)
            pixels = np.asarray(render)
            assert pixels[50:600, 50:600].max() > 50
            if key in ('initial_pose', 'fitted_pose', 'fitted'):
                # Check that each view has exactly the intended skeleton.
                pink = np.all(pixels == (255, 65, 205), axis=-1).any()
                cyan = np.all(pixels == (0, 220, 255), axis=-1).any()
                assert pink == (key == 'initial_pose')
                assert cyan == (key == 'fitted_pose')

    metadata = json.loads(Path(result['metadata']).read_text())

    assert metadata['debug'] == result['debug']
    assert metadata['body_params'] == result['body_params']

    saved = torch.load(
        metadata['body_params'],
        map_location='cpu',
        weights_only=True,
    )

    assert set(saved) == {'pose', 'camera'}
    assert saved['camera']['width'] == 640
    assert saved['camera']['cx'] == pytest.approx(320, abs=.01)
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
    assert 'debug' not in result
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
    assert 'debug' not in result
    data = torch.load(result['body_params'], map_location='cpu', weights_only=True)
    assert data['pose']['rotations']['root'] == (.1, 0., 0.)
    assert data['camera']['cx'] == pytest.approx(315, abs=1e-5)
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


def test_dense_pointmap_debug():
    from morphalo.nodes.modeling3d.utils.anny_debug import _pointmap_views

    y, x = np.indices((30, 40))
    points = np.stack((x * .01, y * .01, np.where(x < 20, 2., 3.)), axis=-1)
    mask = y > 0
    points[2, 2] = np.nan
    depth, shaded = _pointmap_views(points, mask)
    assert depth[5, 5] > depth[5, 25]
    assert not shaded[0].any() and not shaded[2, 2].any()
    assert not depth[0].any() and depth[2, 2] == 0
    np.testing.assert_array_equal(shaded[5, 5], shaded[5, 25])
    assert shaded[5, 19].max() < shaded[5, 5].min()
