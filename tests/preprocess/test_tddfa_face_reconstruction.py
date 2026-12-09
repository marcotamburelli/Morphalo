"""3DDFA-V3 parameter, alignment, rendering, and node contract checks."""
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from morphalo.cache.models import resolve_reconstruction_assets
from third_party.tddfa_v3.model import MorphableFaceModel
from third_party.tddfa_v3.runtime import COEFFICIENT_SLICES, FaceReconstructionRuntime
from morphalo.nodes.preprocess.tddfa_face_reconstruction import (
    TDDFAFaceReconstruction, _read_cfg,
)
from morphalo.nodes.preprocess.utils.face_color import apply_skin_chroma, estimate_skin_chroma
from morphalo.nodes.preprocess.utils.tddfa_geometry import (
    _JAW_ARC, _MP_JAW_ARC, _jaw_prior_direction, AlignedFace, JawPriorFit,
    align_reconstruction_face, apply_jaw_prior, fit_jaw_prior, match_projected_face_scale,
    rasterize_face_correspondence, reconstruction_to_image, render_reconstruction,
    reproject_face_texture, transfer_reconstruction_parameters,
)


def _alignment_fixture():
    reference = np.array([
        [-0.6, 0.6, 0], [0.6, 0.6, 0], [0, 0, 0.6],
        [-0.4, -0.5, 0], [0.4, -0.5, 0],
    ])
    points = np.zeros((478, 3))
    points[[33, 133], :2] = (60, 60)
    points[[362, 263], :2] = (140, 60)
    points[1, :2] = (100, 100)
    points[61, :2], points[291, :2] = (75, 140), (125, 140)
    return points, reference


def test_configuration_fixes_identity_pose_and_lighting_origins():
    model = {'face_landmarker_task': 'unused.task'}
    cfg = _read_cfg({'model': model}, 'reconstruction')
    assert cfg.device == 'cuda'
    assert cfg.occlusion_threshold == 0.
    assert cfg.texture == 'pixel'
    assert cfg.save_debug is False
    assert cfg.repo_id == 'Zidu-Wang/3DDFA-V3'
    alternative = _read_cfg({'model': {**model, 'id': 'alternative/reconstruction'}}, 'reconstruction')
    assert alternative.repo_id == 'alternative/reconstruction'
    with pytest.raises(ValueError, match='face_landmarker_task'):
        _read_cfg({}, 'reconstruction')
    with pytest.raises(ValueError, match='debug'):
        _read_cfg({'model': model, 'debug': False}, 'reconstruction')


def test_source_registry_validates_slots_and_resolves_unique_paths(tmp_path):
    from morphalo.dag import DAG
    from morphalo.dag.validation import validate_dag
    from morphalo.nodes import FileImage
    from morphalo.nodes.preprocess.wiring import FaceSourceBundle

    path = tmp_path / 'reference.png'
    path.touch()
    with DAG('face_source_slots', out_dir=tmp_path) as dag:
        node = TDDFAFaceReconstruction(name='reconstruct')
        image = FileImage(name='reference', path=str(path))
        for invalid in (None, [], 'identity', ('identity',), [''], [3], ['unknown'],
                        ['expression', 'expression']):
            with pytest.raises(ValueError, match='channels'):
                node.source.add(invalid)
        for invalid_key in ('', ' ', ' reference ', 3):
            with pytest.raises(ValueError, match='key'):
                node.source.add(['color'], key=invalid_key)
        image >> node.source.add(['expression'], key='source1')
        with pytest.raises(ValueError, match='Duplicate face source key'):
            node.source.add(['identity'], key='source1')
        image >> node.source.add(['expression', 'color'])

    validate_dag(dag)
    assert [edge.input_id for edge in dag.edges] == ['source:source1', 'source:source2']
    payload = {'source:source1': {'image': str(path)}}
    with pytest.raises(ValueError, match='source:source2'):
        FaceSourceBundle(node.source.specs, node_id=node.id, input=payload)
    payload['source:source2'] = {'images': [str(path), str(path)]}
    bundle = FaceSourceBundle(node.source.specs, node_id=node.id, input=payload)
    assert bundle.views == {path: {'expression', 'color'}}
    with pytest.raises(ValueError, match='source.add'):
        FaceSourceBundle((), node_id=node.id, input={})


def test_source_mean_only_uses_views_assigned_to_each_coefficient_group():
    target = np.linspace(0, 1, 257, dtype=np.float32)
    before = target.copy()
    identity = [np.full(257, 2, np.float32), np.full(257, 4, np.float32)]
    expression = [np.full(257, 7, np.float32)]

    means, mixed = transfer_reconstruction_parameters(
        {'identity': identity, 'expression': expression}, target,
    )
    for name, indices in COEFFICIENT_SLICES.items():
        expected = np.full_like(target[indices], {'identity': 3, 'expression': 7}[name]) if name in means else target[indices]
        np.testing.assert_array_equal(mixed[indices], expected)
        if name in means:
            np.testing.assert_array_equal(means[name], expected)
    np.testing.assert_array_equal(target, before)

    means, mixed = transfer_reconstruction_parameters({'expression': expression}, target)
    assert set(means) == {'expression'}
    np.testing.assert_array_equal(mixed[COEFFICIENT_SLICES['identity']], target[:80])
    with pytest.raises(ValueError, match='Unsupported coefficient group'):
        transfer_reconstruction_parameters({'color': expression}, target)
    for invalid in ([np.zeros(256)], [np.full(257, np.nan)]):
        with pytest.raises(ValueError, match='source vectors'):
            transfer_reconstruction_parameters({'identity': invalid}, target)


def test_alignment_matrix_matches_actual_crop_image_and_round_trips():
    landmarks, reference = _alignment_fixture()
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    locations = landmarks[[33, 263, 1, 61, 291], :2]
    for xy in locations:
        cv2.circle(image, tuple(xy.astype(int)), 3, (255, 0, 0), -1)
    alignment = align_reconstruction_face(image, landmarks, reference)
    assert alignment.rgb.shape == (224, 224, 3)
    original = np.column_stack((alignment.landmarks, np.ones(5)))
    cropped = original @ alignment.image_to_crop.T
    np.testing.assert_allclose(cropped @ alignment.crop_to_image.T, original, atol=1e-9)
    for x, y, _ in cropped:
        px, py = int(round(x)), int(round(y))
        assert alignment.rgb[py - 2:py + 3, px - 2:px + 3, 0].max() > 200
        assert alignment.rgb[py - 2:py + 3, px - 2:px + 3, 1:].max() == 0


def _decoded(xy, z, color):
    count = len(xy)
    return {
        'screen_vertices': np.asarray(xy, dtype=float),
        'camera_vertices': np.column_stack((np.zeros((count, 2)), z)),
        'colors': np.broadcast_to(color, (count, 3)).copy(),
        'gray_colors': np.full((count, 3), 0.75),
    }


@pytest.mark.parametrize('mixed_height, expected_scale', [
    (80, 1.25), (125, 0.8), (95, 1.0), (105, 1.0), (0, 1.0),
])
def test_projected_face_scale_uses_anatomical_segment_and_preserves_eye_center(
    mixed_height, expected_scale,
):
    target = np.zeros((35_709, 2))
    mixed = target.copy()
    target[33_838] = (100, 0)
    mixed[33_838] = (mixed_height, 0)
    eyes = [2_215, 5_828, 10_455, 14_066]
    mixed[eyes] = [(20, -10), (20, -5), (20, 5), (20, 10)]

    scaled, factor = match_projected_face_scale(target, mixed, np.eye(3))

    assert factor == pytest.approx(expected_scale)
    np.testing.assert_allclose(scaled[eyes].mean(axis=0), [20, 0])
    assert np.linalg.norm(scaled[33_838] - scaled[29_909]) == pytest.approx(
        mixed_height * expected_scale,
    )
    np.testing.assert_array_equal(mixed[33_838], [mixed_height, 0])


def test_jaw_offset_matches_decoding_with_an_adjusted_mean_and_preserves_cached_mean():
    mean = np.array([[-1, -0.5, 0], [0, -1, 0.15], [1, -0.5, 0.08]], dtype=np.float32)
    original_mean = mean.copy()
    data = {
        'u': mean.ravel(), 'id': np.ones((9, 80), dtype=np.float32),
        'exp': np.ones((9, 64), dtype=np.float32), 'u_alb': np.full(9, 128, dtype=np.float32),
        'alb': np.zeros((9, 80), dtype=np.float32),
        'tri': [[0, 1, 2]], 'point_buf': [[0], [0], [0]],
    }
    runtime = FaceReconstructionRuntime.__new__(FaceReconstructionRuntime)
    runtime.device = 'cpu'
    runtime.model = MorphableFaceModel(data, device=runtime.device)
    coefficients = np.zeros(257, dtype=np.float32)
    coefficients[[0, 80, 224, 225, 226, 228, 254, 255, 256]] = 0.1
    base = runtime.decode(coefficients)
    fit = JawPriorFit(0.9, np.array([0.1, 0.0, -0.05]), 0.1, 0.05)

    corrected = apply_jaw_prior(runtime, base, coefficients, fit)

    np.testing.assert_array_equal(runtime.model.u.numpy(), original_mean.ravel())
    adjusted_mean = original_mean.copy()
    adjusted_mean[:, 0] += fit.offset_x
    runtime.model = MorphableFaceModel({**data, 'u': adjusted_mean.ravel()}, device=runtime.device)
    expected = runtime.decode(coefficients)
    for field, vertices in expected.items():
        np.testing.assert_allclose(corrected[field], vertices, atol=2e-5)
    assert not np.array_equal(corrected['colors'], base['colors'])


def test_fit_jaw_prior_recovers_a_known_change_from_landmarks():
    mean = np.zeros((35_709, 3), np.float32)
    left = np.array([
        [-0.65, -0.10, 0], [-0.62, -0.20, 0], [-0.58, -0.35, 0],
        [-0.45, -0.50, 0], [-0.30, -0.65, 0], [-0.15, -0.75, 0], [0, -0.8, 0],
    ])
    mean[_JAW_ARC] = np.vstack((left, left[-2::-1] * [-1, 1, 1]))
    eye_corners = [2_215, 5_828, 10_455, 14_066]
    mouth_corners = [5_522, 10_795]
    mean[eye_corners, :2] = [(-0.4, 0.3), (-0.3, 0.3), (0.3, 0.3), (0.4, 0.3)]
    mean[mouth_corners, :2] = [(-0.2, -0.25), (0.2, -0.25)]
    model = MorphableFaceModel.__new__(MorphableFaceModel)
    model.device = 'cpu'
    model.u = torch.from_numpy(mean.ravel())
    model.compute_shape = lambda *_: model.u.reshape(1, -1, 3)
    model.camera_distance = 10.0
    model.persc_proj = torch.tensor([[1015., 0, 0], [0, 1015., 0], [112., 112., 1.]])

    direction = _jaw_prior_direction(mean)
    assert direction[33_838] == 0.0
    np.testing.assert_array_equal(direction[eye_corners + mouth_corners], 0.0)
    assert np.all(direction[_JAW_ARC[1:6]] < 0)
    expected_width = 0.9
    reference = mean.copy()
    reference[:, 0] += direction * (expected_width - 1)
    observed = model.to_image(model.to_camera(torch.from_numpy(reference)[None]))[0].numpy()
    observed[:, 1] = 223 - observed[:, 1]
    jaw = observed[_JAW_ARC]
    # Add two points per side to keep the same profile in MediaPipe's 17-point arc.
    jaw = np.insert(jaw, [1, 3, 10, 12], (jaw[[0, 2, 9, 11]] + jaw[[1, 3, 10, 12]]) / 2, axis=0)
    landmarks = np.zeros((478, 3))
    landmarks[_MP_JAW_ARC, :2] = jaw
    eyes = observed[eye_corners].reshape(2, 2, 2).mean(axis=1)
    # The landmark and model eye spans can differ in the same photo. Their
    # difference must never rescale either jaw profile independently.
    eyes = eyes.mean(axis=0) + 0.8 * (eyes - eyes.mean(axis=0))
    alignment = AlignedFace(
        np.zeros((224, 224, 3)), np.eye(3), np.eye(3),
        np.vstack((eyes, np.zeros((1, 2)), observed[mouth_corners])),
    )

    fit = fit_jaw_prior(
        SimpleNamespace(model=model, device='cpu'), np.zeros(257, np.float32), alignment, landmarks,
    )

    assert fit.width == pytest.approx(expected_width)
    assert fit.error_after < 1e-6 < fit.error_before


def test_rasterizer_uses_nearest_depth_independently_of_winding_or_order():
    xy = [[1, 1], [10, 1], [1, 10]] * 2
    data = _decoded(xy, [5, 5, 5, 10, 10, 10], [1, 0, 0])
    data['colors'][:3] = [0, 0, 1]
    for triangles in (np.array([[3, 4, 5], [0, 1, 2]]), np.array([[2, 1, 0], [5, 4, 3]])):
        raster = render_reconstruction(data, triangles, size=224)
        np.testing.assert_array_equal(raster['color'][3, 3], [0, 0, 255])
        assert raster['depth'][3, 3] == pytest.approx(5)
        assert np.isnan(raster['depth'][20, 20])


def test_rasterizer_interpolates_attributes_in_perspective():
    data = _decoded([[0, 0], [4, 0], [0, 4]], [1, 2, 4], [0, 0, 0])
    data['colors'] = np.eye(3)
    raster = render_reconstruction(data, np.array([[0, 1, 2]]), size=224)
    weights = np.array([0.5, 0.25, 0.25]) / [1, 2, 4]
    expected = np.rint(weights / weights.sum() * 255).astype(np.uint8)
    np.testing.assert_array_equal(raster['color'][1, 1], expected)


def test_render_maps_back_using_the_alignment_transform():
    alignment = AlignedFace(np.zeros((224, 224, 3), np.uint8),
                            np.array([[2, 0, -10], [0, 2, -20], [0, 0, 1.]]),
                            np.eye(3), np.zeros((5, 2)))
    image = np.zeros((224, 224, 3), np.uint8)
    image[20:41, 20:41] = [255, 0, 0]
    raster = {'color': image, 'shape': image, 'mask': image[:, :, 0] > 0}
    mapped = reconstruction_to_image(raster, alignment, (100, 100, 3))
    # Crop [30, 30] corresponds to original [(30+10)/2, (30+20)/2].
    np.testing.assert_array_equal(mapped['color'][25, 20], [255, 0, 0])
    assert mapped['mask'][25, 20]
    assert not mapped['mask'][0, 0]


def test_runtime_normalizes_only_rgb_range_and_disables_gradients():
    import torch

    class Network(torch.nn.Module):
        def forward(self, image):
            assert not torch.is_grad_enabled()
            assert image.shape == (1, 3, 224, 224)
            assert image[0, 0, 0, 0] == 1
            assert image[0, 1, 0, 0] == 0
            return torch.zeros((1, 257))

    runtime = FaceReconstructionRuntime.__new__(FaceReconstructionRuntime)
    runtime.network = Network()
    runtime.device = 'cpu'
    rgb = np.zeros((224, 224, 3), np.uint8)
    rgb[:, :, 0] = 255
    assert runtime.infer(rgb).shape == (257,)
    with pytest.raises(ValueError, match='224'):
        runtime.infer(rgb[:10])


def test_assets_use_standard_hugging_face_cache_without_directory_overrides(monkeypatch):
    import huggingface_hub

    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return f"/standard-cache/{kwargs['filename']}"

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    paths = resolve_reconstruction_assets(repo_id='alternative/3DDFA-V3', revision='fixed-revision')
    assert set(paths) == {'face_model.npy', 'net_recon.pth', 'similarity_Lm3D_all.mat'}
    assert len(calls) == 3
    for call in calls:
        assert set(call) == {'repo_id', 'repo_type', 'revision', 'filename'}
        assert call['repo_id'] == 'alternative/3DDFA-V3'
        assert call['repo_type'] == 'dataset'
        assert call['revision'] == 'fixed-revision'


@pytest.mark.parametrize('with_occlusion', [False, True])
@pytest.mark.parametrize('save_debug', [None, False, True])
@pytest.mark.parametrize('device', ['cpu', 'cuda:1'])
@pytest.mark.parametrize(('texture', 'mode'), [
    ('pixel', 'split'), ('pixel', 'expression'), ('albedo', 'identity'),
])
def test_node_persists_source_target_and_mixed_renders_and_rejects_missing_faces(
    tmp_path, monkeypatch, save_debug, device, texture, mode, with_occlusion,
):
    import json
    from morphalo.dag import DAG
    from morphalo.nodes.preprocess import tddfa_face_reconstruction as module

    landmarks, reference = _alignment_fixture()
    target = np.linspace(0.01, 0.03, 257, dtype=np.float32)
    first, second = target.copy(), target.copy()
    first[:80], second[:80] = 1, 3
    first[144:224], second[144:224] = 4, 6
    expression = COEFFICIENT_SLICES['expression']
    first[expression], second[expression] = 5, 7
    remaining = [target.copy(), first.copy(), second.copy()]
    decoded_fields = []
    observed_coefficients = []
    statistics_calls = []
    clock = [100.]
    save_reconstruction = module._save_reconstruction

    def timed_save(*args, **kwargs):
        result = save_reconstruction(*args, **kwargs)
        # Give each completed diagnostic save a deterministic one-second cost.
        # Stopping the timer before the mixed save would lose the fourth second.
        clock[0] += 1.
        return result

    monkeypatch.setattr(module, '_save_reconstruction', timed_save)
    monkeypatch.setattr(module, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    memory = {'allocated_gb': 0.5, 'peak_allocated_gb': 0.8} if device != 'cpu' else {}

    def prerun(value):
        assert value == device and remaining
        statistics_calls.append('prerun')

    def sync(value):
        assert value == device and not remaining
        statistics_calls.append('sync')

    def mem_stats(value):
        assert value == device and statistics_calls == ['prerun', 'sync']
        statistics_calls.append('memory')
        return memory

    monkeypatch.setattr(module, 'cuda_prerun', prerun)
    monkeypatch.setattr(module, 'cuda_sync', sync)
    monkeypatch.setattr(module, 'cuda_mem_stats', mem_stats)

    class Runtime:
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        assets = {'face_model.npy': tmp_path / 'external.npy'}

        def infer(self, crop):
            assert crop.shape == (224, 224, 3)
            return remaining.pop(0)

        def decode(self, coefficients, *, render_fields=('color', 'shape')):
            decoded_fields.append(render_fields)
            observed_coefficients.append(coefficients.copy())
            width = 40 + coefficients[0]
            height = 90 if coefficients[0] == 2 else 110
            xy = np.zeros((35_709, 2))
            top = 90 - (height * 3 / 11)
            bottom = top + height
            xy[:4] = [[112 - width, top], [112 + width, top],
                      [112 + width, bottom], [112 - width, bottom]]
            xy[29_909], xy[33_838] = (112, top), (112, bottom)
            xy[[2_215, 5_828, 10_455, 14_066]] = [(80, 90), (100, 90), (124, 90), (144, 90)]
            result = _decoded(xy, np.full(len(xy), 10), [0.6, 0.4, 0.3])
            result['canonical_vertices'] = np.column_stack((xy, np.zeros(len(xy))))
            result['albedo'] = result['colors'].copy()
            return result

    runtime = Runtime()
    runtime.reference = reference
    monkeypatch.setattr(module, 'get_face_reconstruction_model', lambda **kwargs: runtime)
    monkeypatch.setattr(module, 'get_mediapipe_face_landmarker', lambda **kwargs: object())

    def detect(img_rgb, **kwargs):
        if img_rgb[0, 0, 0] == 13:
            raise RuntimeError('MediaPipe found no face landmarks.')
        return landmarks.copy()

    monkeypatch.setattr(module, 'mp_face_landmarks_xyz', detect)
    files = []
    for name, value in (('target', 30), ('first', 20), ('missing', 13), ('second', 40)):
        path = tmp_path / f'{name}.png'
        Image.fromarray(np.full((200, 200, 3), value, np.uint8)).save(path)
        files.append(str(path))
    occlusion_path = tmp_path / 'occlusion.png'
    occlusion = np.zeros((100, 100), np.uint8)
    occlusion[55:60] = 128
    occlusion[60:] = 255
    if with_occlusion:
        Image.fromarray(occlusion).save(occlusion_path)
    with DAG('face_reconstruction_test', out_dir=tmp_path) as dag:
        node = TDDFAFaceReconstruction(name='reconstruct', spec={
            'model': {'face_landmarker_task': 'unused.task', 'device': device},
            'params': {'texture': texture, 'occlusion_threshold': 0.5},
            **({'debug': {'save_debug': save_debug}} if save_debug is not None else {}),
        })
        if mode != 'expression':
            node.source.add(['identity'], key='identity_refs')
        if mode != 'identity':
            node.source.add(['expression'], key='expression_refs')
        if mode == 'split':
            node.source.add(['identity'], key='duplicate')
        if with_occlusion:
            from morphalo.nodes import FileImage
            occlusion_node = FileImage(name='occluder', path=str(occlusion_path))
            occlusion_node >> node.occlusion()
    if with_occlusion:
        assert any(edge.node_from == 'occluder' and edge.node_to == 'reconstruct'
                   and edge.input_id == 'occlusion' for edge in dag.edges)
    payload = {'default': {'image': files[0]}}
    if mode != 'expression':
        payload['source:identity_refs'] = {'images': files[1:]}
    if mode != 'identity':
        payload['source:expression_refs'] = {
            'images': files[1:] if mode == 'expression' else files[-1:],
        }
    if mode == 'split':
        payload['source:duplicate'] = {'image': files[1]}
    if with_occlusion:
        payload['occlusion'] = {'image': str(occlusion_path)}
    out = node.run(tmp_path, input=payload)
    assert ('occlusion_image' in out) == with_occlusion
    if with_occlusion:
        assert out['occlusion_image'] == str(occlusion_path)
    assert remaining == []
    assert len(out['source_views']) == 2 and len(out['rejected_source_images']) == 1
    assert out['parameter_origins']['identity'] == (
        'target' if mode == 'expression' else 'source_mean'
    )
    assert out['parameter_origins']['expression'] == (
        'target' if mode == 'identity' else 'source_mean'
    )
    expected_channels = {}
    if mode != 'expression':
        expected_channels['identity'] = [files[1], files[3]]
    if mode != 'identity':
        expected_channels['expression'] = [files[1], files[3]] if mode == 'expression' else files[-1:]
    assert out['source_channels'] == expected_channels
    assert out['parameter_origins']['illumination'] == 'target'
    assert out['parameter_origins']['rotation'] == 'target'
    assert node.uses_cuda == (device != 'cpu')
    assert statistics_calls == ['prerun', 'sync', 'memory']
    assert out['timing']['seconds'] == (4. if save_debug else 0.)
    assert out.get('cuda_mem', {}) == memory
    assert ('cuda_mem' in out) == bool(memory)
    assert out['params'] == {'texture': texture, 'occlusion_threshold': 0.5}
    scale = 1.0 if mode == 'expression' else 110 / 90
    assert out['composition']['projected_scale'] == pytest.approx(scale)
    assert out['output_kind'] == 'reconstruction_composite'
    assert out['composite'] == out['image']
    mixed = observed_coefficients[-1]
    np.testing.assert_array_equal(mixed[:80], target[:80] if mode == 'expression' else [2.] * 80)
    expected_expression = target[expression]
    if mode != 'identity':
        expected_expression = np.full_like(expected_expression, 6 if mode == 'expression' else 7)
    np.testing.assert_array_equal(mixed[expression], expected_expression)
    np.testing.assert_array_equal(mixed[144:224], target[144:224])
    for group in ('rotation', 'translation', 'illumination'):
        np.testing.assert_array_equal(mixed[COEFFICIENT_SLICES[group]], target[COEFFICIENT_SLICES[group]])
    card = json.loads(Path(out['metadata']).read_text())
    assert card['timing'] == out['timing']
    assert card.get('cuda_mem', {}) == memory
    debug_dir = Path(out['image']).with_name(Path(out['image']).stem + '_debug')
    assert all(set(view) == {'image'} for view in out['source_views'])
    assert 'warp' not in out['composition']
    assert not any(name in out for name in (
        'target', 'mixed', 'debug_directory', 'mean_source_coefficients',
    ))
    if save_debug:
        assert decoded_fields == [('color', 'shape')] * 4
        debug = out['debug']
        assert card['debug'] == debug
        assert debug['debug_directory'] == str(debug_dir)
        assert len(debug['source_views']) == 2
        assert [view['image'] for view in debug['source_views']] == out['source_images']
        assert debug['warp']['min_jacobian'] > 0
        for view in [*debug['source_views'], debug['target'], debug['mixed']]:
            for path in view['debug'].values():
                assert Path(path).is_file()
            with np.load(view['debug']['geometry']) as geometry:
                assert geometry['coefficients'].shape == (257,)
        with (np.load(debug['mixed']['debug']['geometry']) as geometry,
              Image.open(debug['mixed']['debug']['mask']) as mixed_mask,
              Image.open(debug['target']['debug']['mask']) as target_mask):
            np.testing.assert_allclose(geometry['screen_vertices'][[29_909, 33_838]],
                                       [[112, 60], [112, 170]])
            assert mixed_mask.getbbox()[1::2] == target_mask.getbbox()[1::2]
        expected_means = {name: mixed[COEFFICIENT_SLICES[name]].tolist() for name in expected_channels}
        assert debug['mean_source_coefficients'] == expected_means
        assert len(list(debug_dir.glob('*.png'))) == (21 if with_occlusion else 20)
        if with_occlusion:
            with Image.open(debug['occlusion_mask']) as mask_image:
                expected_mask = np.repeat(np.repeat(occlusion, 2, axis=0), 2, axis=1)
                np.testing.assert_array_equal(np.array(mask_image), expected_mask)
        assert len(list(debug_dir.glob('*.npz'))) == 4
    else:
        assert decoded_fields == [(), ('color',) if texture == 'albedo' else ()]
        assert not debug_dir.exists()
        assert 'debug' not in card
        assert 'coefficients' not in json.dumps(card)
        assert not any(name in out for name in ('target', 'mixed', 'debug_directory'))
        assert all(set(view) == {'image'} for view in out['source_views'])
        assert sorted(path.suffix for path in Path(out['image']).parent.iterdir()) == ['.json', '.png']
    with Image.open(out['image']) as image:
        assert image.size == (200, 200)
        assert image.mode == 'RGB'
        composite = np.array(image)
    if with_occlusion:
        np.testing.assert_array_equal(composite[120:], np.full((80, 200, 3), 30, np.uint8))
    assert bool(np.any(composite != 30)) == (texture == 'albedo')
    if save_debug:
        # The diagnostic path must produce exactly the same composite.
        node.spec = {**node.spec, 'debug': {'save_debug': False}}
        remaining.extend([target.copy(), first.copy(), second.copy()])
        statistics_calls.clear()
        baseline = node.run(tmp_path / 'without_debug', input=payload)
        with Image.open(baseline['image']) as image:
            np.testing.assert_array_equal(composite, np.array(image))
    assert json.loads(Path(out['metadata']).read_text())['ok']



def test_pixel_texture_reprojects_detail_but_excludes_hidden_and_protected_samples():
    shape = (40, 40, 3)
    rgb = np.zeros(shape, np.uint8)
    rgb[..., 0] = np.arange(40)
    rgb[..., 1] = np.arange(40)[:, None]
    target_xy = np.array([[4, 8], [20, 8], [4, 24], [4, 8], [20, 8], [4, 24]])
    mixed_xy = target_xy.copy()
    mixed_xy[:3, 0] += 20
    mixed_xy[3:, 0] += 8
    target = _decoded(target_xy, [11, 11, 11, 10, 10, 10], [0, 0, 0])
    mixed = _decoded(mixed_xy, [11, 11, 11, 10, 10, 10], [0, 0, 0])
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    alignment = AlignedFace(rgb, np.eye(3), np.eye(3), np.zeros((5, 2)))
    occlusion = np.zeros(shape[:2], np.float32)
    occlusion[10, 6] = 0.25

    original, coverage, sample_xy, valid = rasterize_face_correspondence(
        target, mixed, triangles, alignment, shape, occlusion=occlusion,
    )
    texture = reproject_face_texture(rgb, coverage, sample_xy, valid)
    assert original[10, 6] and coverage[10, 29]
    assert not valid[10, 29]  # Corresponding surface is hidden in the target.
    assert not valid[10, 14]  # Corresponding source tap is protected.
    assert valid[11, 14]
    np.testing.assert_array_equal(texture['color'][11, 14], rgb[11, 6])
    np.testing.assert_array_equal(texture['color'][10, 14], rgb[10, 14])
    np.testing.assert_array_equal(texture['color'][10, 29], rgb[10, 29])


def test_skin_chroma_uses_nose_when_forehead_is_covered_and_preserves_luminance():
    size = 100
    landmarks = np.full((478, 3), (50., 50., 0.))
    landmarks[[10, 234, 454, 152], :2] = [(50, 10), (15, 50), (85, 50), (50, 90)]
    landmarks[[151, 108, 107, 9, 336, 337], :2] = [
        (50, 22), (40, 28), (40, 38), (50, 40), (60, 38), (60, 28),
    ]
    landmarks[[168, 193, 122, 196, 5, 419, 351, 417], :2] = [
        (50, 42), (42, 45), (41, 50), (43, 57),
        (50, 60), (57, 57), (59, 50), (58, 45),
    ]
    landmarks[[33, 160, 158, 133, 153, 144], :2] = [
        (24, 45), (28, 43), (32, 43), (37, 45), (32, 48), (28, 48),
    ]
    source = np.full((size, size, 3), [165, 111, 88], dtype=np.uint8)
    chroma = estimate_skin_chroma(source, landmarks)
    assert chroma is not None
    covered = source.copy()
    covered[:42] = [10, 8, 6]
    np.testing.assert_array_equal(estimate_skin_chroma(covered, landmarks), chroma)
    assert estimate_skin_chroma(np.zeros_like(source), landmarks) is None

    target = np.full_like(source, [120, 120, 120])
    yy, xx = np.mgrid[:size, :size]
    sample_xy = np.stack((xx, yy), axis=-1).astype(np.float32)
    mask = np.ones((size, size), bool)
    occlusion = np.zeros((size, size), np.float32)
    occlusion[49:52, 53:56] = 0.2
    corrected, metadata = apply_skin_chroma(
        target, mask, landmarks, sample_xy, mask, [chroma, chroma, -chroma],
        occlusion=occlusion,
    )
    assert metadata['applied'] and metadata['source_views'] == 3
    np.testing.assert_array_equal(corrected[45, 30], target[45, 30])
    np.testing.assert_array_equal(corrected[occlusion > 0], target[occlusion > 0])
    np.testing.assert_array_equal(corrected[0, 0], target[0, 0])
    mid_nose = np.array([[corrected[52, 48], target[52, 48]]], dtype=np.float32)
    first, second = cv2.cvtColor(mid_nose / 255, cv2.COLOR_RGB2Lab)[0]
    assert first[0] == pytest.approx(second[0], abs=0.5)
    np.testing.assert_allclose(first[1:], chroma, atol=1.)


def test_mixed_texture_preserves_detail_and_ignores_colors_outside_skin():
    from morphalo.nodes.preprocess.utils.face_color import blend_albedo_chroma

    y, x = np.mgrid[:80, :80]
    sample_xy = np.stack((x, y), axis=-1).astype(np.float32)
    landmarks = np.full((478, 3), (40., 40., 0.))
    landmarks[[10, 234, 454, 152], :2] = [(40, 4), (4, 40), (75, 40), (40, 75)]
    landmarks[[33, 160, 158, 133, 153, 144], :2] = [
        (21, 33), (25, 30), (29, 30), (34, 33), (29, 36), (25, 36),
    ]
    pixel_lab = np.stack((55 + 3 * (y % 2), 3 + 5 * (x % 2), 8 + 0 * x), axis=-1).astype(np.float32)
    albedo_lab = np.full_like(pixel_lab, [65, 16, 24])
    image = cv2.cvtColor(pixel_lab, cv2.COLOR_Lab2RGB)
    image = np.rint(image * 255).astype(np.uint8)
    albedo = np.rint(cv2.cvtColor(albedo_lab, cv2.COLOR_Lab2RGB) * 255).astype(np.uint8)
    support = np.ones(image.shape[:2], dtype=bool)
    support[46:48, 40:48] = False
    occlusion = np.zeros_like(y, dtype=np.float32)
    occlusion[53:56, 48:51] = 0.3

    def blend(rgb, strength):
        return blend_albedo_chroma(
            image, rgb, landmarks, sample_xy, support, strength, occlusion=occlusion,
        )

    np.testing.assert_array_equal(blend(albedo, 0), image)
    full = blend(albedo, 1)
    half = blend(albedo, 0.5)
    untouched = ~support | (occlusion > 0) | ((x == 26) & (y == 33))
    np.testing.assert_array_equal(full[untouched], image[untouched])
    contaminated = albedo.copy()
    contaminated[untouched] = [255, 0, 0]
    np.testing.assert_array_equal(blend(contaminated, 1), full)

    def sample_lab(rgb):
        return cv2.cvtColor(rgb[47:49, 56:58].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)

    base_lab, full_lab, half_lab = map(sample_lab, (image, full, half))
    np.testing.assert_allclose(full_lab[..., 0], base_lab[..., 0], atol=0.5)
    np.testing.assert_allclose(np.diff(full_lab[..., 1], axis=1), np.diff(base_lab[..., 1], axis=1), atol=0.7)
    assert np.min(full_lab[..., 2] - base_lab[..., 2]) > 12
    np.testing.assert_allclose(half_lab[..., 1:], (base_lab[..., 1:] + full_lab[..., 1:]) / 2, atol=0.6)


def test_mouth_cylinder_fits_aperture_and_clips_donor_pixels():
    from morphalo.nodes.preprocess.utils.tddfa_geometry import reproject_mouth_opening

    xy = np.array([
        [1, 1], [38, 1], [38, 38], [1, 38],
        [9, 14], [24, 14], [24, 22], [9, 22],
    ], dtype=float)
    ring = np.array([4, 5, 6, 7])
    triangles = np.array([
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ])
    source = np.full((40, 40, 3), [255, 0, 0], dtype=np.uint8)
    source[15:18, 10:24] = [180, 160, 140]
    source[18:22, 10:24] = [110, 75, 58]
    alignment = AlignedFace(source, np.eye(3), np.eye(3), np.zeros((5, 2)))
    depth = np.array([9.5, 10.5, 9.5, 10.5, 10, 10, 10, 10])

    def decode(points, offset=(0, 0)):
        camera_xy = (points - 20) * [1, -1] * depth[:, None] / 80
        camera = np.column_stack((camera_xy, depth))
        return {
            'canonical_vertices': camera * [1, 1, -1],
            'camera_vertices': camera,
            'screen_vertices': points + offset,
        }

    donor = decode(xy)
    mixed = decode(xy, offset=(4, 3))
    openings = np.zeros(source.shape[:2], dtype=bool)
    openings[18:25, 14:28] = True

    patch = reproject_mouth_opening(
        source, donor, alignment, mixed, alignment, triangles, ring, openings,
    )
    assert patch is not None
    assert np.count_nonzero(patch.alpha) > 0.9 * openings.sum()
    assert not np.any(np.all(patch.color[patch.alpha > 0] == [255, 0, 0], axis=1))

    opened_xy = xy.copy()
    opened_xy[6:8, 1] += 5
    wider_opening = openings.copy()
    wider_opening[25:30, 14:28] = True
    wider = reproject_mouth_opening(
        source, donor, alignment, decode(opened_xy, offset=(4, 3)), alignment,
        triangles, ring, wider_opening,
    )
    assert wider is not None
    wide_alpha = np.zeros(openings.shape, dtype=np.float32)
    wide_alpha[wider.region] = wider.alpha
    assert np.any(wide_alpha[wider_opening & ~openings] > 0)
    assert not np.any(wide_alpha[~wider_opening])
    assert not np.any(np.all(wider.color[wider.alpha > 0] == [255, 0, 0], axis=1))
    assert reproject_mouth_opening(
        source, donor, alignment, mixed, alignment, triangles, ring, openings,
        donor_occlusion=np.ones(source.shape[:2]),
    ) is None


def test_mouth_texture_fit_scales_around_midline_and_upper_lip():
    from morphalo.nodes.preprocess.utils.tddfa_geometry import _fit_mouth_coordinates

    u, v = np.meshgrid(np.linspace(-0.45, 0.40, 100), np.linspace(0.20, 0.40, 30))
    donor = np.column_stack((u.ravel(), v.ravel()))
    target = donor * [1.1, 1.2] + [0.0, 0.08]

    scale, offset = _fit_mouth_coordinates(donor, target)

    assert offset[0] == 0
    assert scale == pytest.approx([1.1 * 1.03, 1.2 * 1.03])
    assert abs(0.20 * scale[1] + offset[1] - (0.20 * 1.2 + 0.08)) < 0.007


def test_optional_render_fields_preserve_visibility_and_color():
    data = _decoded([[20, 20], [100, 20], [20, 100]], [1, 2, 4], [0.6, 0.4, 0.2])
    triangles = np.array([[0, 1, 2]])
    complete = render_reconstruction(data, triangles, size=224)
    color = render_reconstruction(
        {key: value for key, value in data.items() if key != 'gray_colors'},
        triangles, size=224, render_fields=('color',),
    )
    visibility = render_reconstruction(
        {key: value for key, value in data.items() if key not in ('gray_colors', 'colors')},
        triangles, size=224, render_fields=(),
    )
    np.testing.assert_array_equal(color['color'], complete['color'])
    for raster in (color, visibility):
        np.testing.assert_array_equal(raster['mask'], complete['mask'])
        np.testing.assert_array_equal(raster['depth'], complete['depth'])
    assert set(visibility) == {'mask', 'depth'}
    alignment = AlignedFace(np.zeros((224, 224, 3), np.uint8), np.eye(3), np.eye(3), np.zeros((5, 2)))
    mapped = reconstruction_to_image(visibility, alignment, (224, 224, 3))
    assert set(mapped) == {'mask'}
    np.testing.assert_array_equal(mapped['mask'], complete['mask'])



def test_runtime_constructs_from_local_assets_without_cache_or_downloads(tmp_path, monkeypatch):
    import torch
    from scipy.io import savemat
    from third_party.tddfa_v3 import runtime as module

    data = {
        'u': np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32).reshape(-1),
        'id': np.zeros((9, 80), np.float32),
        'exp': np.zeros((9, 64), np.float32),
        'alb': np.zeros((9, 80), np.float32),
        'u_alb': np.full(9, 128, np.float32),
        'tri': np.array([[0, 1, 2]]),
        'point_buf': np.zeros((3, 1), dtype=np.int64),
    }
    np.save(tmp_path / 'face_model.npy', data)
    reference68 = np.arange(204, dtype=np.float32).reshape(68, 3)
    savemat(tmp_path / 'similarity_Lm3D_all.mat', {'lm': reference68})
    # A small checkpoint exercises strict loading without the full regressor.
    network = torch.nn.Linear(1, 257)
    torch.save({'net_recon': network.state_dict()}, tmp_path / 'net_recon.pth')
    monkeypatch.setattr(module, 'define_net_recon', lambda *args, **kw: torch.nn.Linear(1, 257))
    assets = {name: tmp_path / name for name in module.ASSET_FILENAMES}
    runtime = module.FaceReconstructionRuntime(assets=assets, device='cpu')
    assert runtime.assets == assets
    assert runtime.network.training is False
    for name, value in network.state_dict().items():
        torch.testing.assert_close(runtime.network.state_dict()[name], value)
    expected = np.stack((
        reference68[[36, 39]].mean(axis=0), reference68[[42, 45]].mean(axis=0),
        reference68[30], reference68[48], reference68[54],
    ))
    np.testing.assert_array_equal(runtime.reference, expected)
    np.testing.assert_array_equal(runtime.triangles, data['tri'])
    coefficients = np.zeros(257, np.float32)
    full = runtime.decode(coefficients)
    geometry = runtime.decode(coefficients, render_fields=())
    assert set(geometry) == {'canonical_vertices', 'camera_vertices', 'screen_vertices'}
    for key, value in geometry.items():
        np.testing.assert_array_equal(value, full[key])


def test_reconstruction_cache_uses_resolved_assets_device_and_file_signature(tmp_path, monkeypatch):
    from morphalo.cache import CacheKey
    from morphalo.cache import models
    from third_party.tddfa_v3 import runtime as module

    paths = {}
    for name in module.ASSET_FILENAMES:
        path = tmp_path / name
        path.write_bytes(b'initial')
        paths[name] = path
    resolved = []
    constructed = []
    cache = {}

    def resolve(**kwargs):
        resolved.append(kwargs)
        return paths

    def construct(**kwargs):
        constructed.append(kwargs)
        return object()

    monkeypatch.setattr(models, 'resolve_reconstruction_assets', resolve)
    monkeypatch.setattr(module, 'FaceReconstructionRuntime', construct)
    monkeypatch.setattr(models.ModelCache, '_store', cache)
    kwargs = {'repo_id': 'alternative/reconstruction', 'revision': 'fixed'}
    first = models.get_face_reconstruction_model(**kwargs, device='cpu')
    assert models.get_face_reconstruction_model(**kwargs, device='cpu') is first
    assert models.get_face_reconstruction_model(**kwargs, device='cuda:1') is not first
    paths['net_recon.pth'].write_bytes(b'updated checkpoint')
    assert models.get_face_reconstruction_model(**kwargs, device='cpu') is not first
    assert len(constructed) == 3
    assert all(call == kwargs for call in resolved)
    assert constructed[0] == {'assets': paths, 'device': 'cpu'}
    assert constructed[1]['device'] == 'cuda:1'
    assert all(isinstance(key, CacheKey) and key.kind == 'tddfa_v3' for key in cache)



def test_occlusion_loader_preserves_soft_values_when_resizing(tmp_path):
    from morphalo.nodes.preprocess.utils.face_compositing import load_face_occlusion

    values = np.array([[0, 127], [128, 255]], np.uint8)
    path = tmp_path / 'occlusion.png'
    Image.fromarray(values).save(path)
    actual = load_face_occlusion(path, (4, 6, 3))
    expected = np.repeat(np.repeat(values.astype(np.float32) / 255., 2, axis=0), 3, axis=1)
    np.testing.assert_array_equal(actual, expected)



@pytest.mark.parametrize(('texture', 'percent'), [
    ('mixed', 50), ('mixed:0', 0), ('mixed:75', 75), ('mixed:100', 100),
])
def test_configuration_resolves_mixed_texture_strength(texture, percent):
    cfg = _read_cfg({
        'model': {'face_landmarker_task': 'unused.task'},
        'params': {'texture': texture},
    }, 'reconstruction')
    assert cfg.texture == texture
    assert cfg.mix_percent == percent


@pytest.mark.parametrize('texture', [
    'rgb', 'source', '', None, [], 'mixed:', 'mixed:-1', 'mixed:101',
    'mixed:1.5', 'mixed:abc', 'mixed: 50', 'mixed:25:50',
])
def test_configuration_rejects_invalid_texture(texture):
    with pytest.raises(ValueError, match='texture'):
        _read_cfg({
            'model': {'face_landmarker_task': 'unused.task'},
            'params': {'texture': texture},
        }, 'reconstruction')


@pytest.mark.parametrize('key', ['color_transfer', 'fit_jaw_prior', 'preserve'])
def test_configuration_rejects_removed_parameters(key):
    with pytest.raises(ValueError, match=key):
        _read_cfg({
            'model': {'face_landmarker_task': 'unused.task'},
            'params': {key: False},
        }, 'reconstruction')


@pytest.mark.parametrize('threshold', [-0.1, 1.1, float('nan'), float('inf'), None, 'bad'])
def test_configuration_rejects_invalid_occlusion_threshold(threshold):
    with pytest.raises(ValueError, match='occlusion_threshold'):
        _read_cfg({
            'model': {'face_landmarker_task': 'unused.task'},
            'params': {'occlusion_threshold': threshold},
        }, 'reconstruction')


@pytest.mark.parametrize('threshold', [0., 0.5, 1.])
def test_configuration_accepts_occlusion_threshold(threshold):
    cfg = _read_cfg({
        'model': {'face_landmarker_task': 'unused.task'},
        'params': {'occlusion_threshold': threshold},
    }, 'reconstruction')
    assert cfg.occlusion_threshold == threshold
