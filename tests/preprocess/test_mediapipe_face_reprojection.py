import numpy as np
import pytest

from morphalo.nodes.preprocess.mediapipe_face_reprojection import _read_cfg
from morphalo.nodes.vision.face_geometry import (
    _depth_yaw_weight,
    _draw_landmarks,
    _estimate_landmark_similarity,
    _transform_landmarks,
    draw_geometry_alignment,
    face_mesh_mask,
    fuse_source_landmarks,
    reproject_face_rgb,
    yaw_degrees_from_transform,
)


def test_read_cfg_requires_face_landmarker_task():
    with pytest.raises(ValueError, match='face_landmarker_task required'):
        _read_cfg({}, 'transfer')

    cfg = _read_cfg(
        {'model': {'face_landmarker_task': '~/models/face_landmarker.task'}},
        'transfer',
    )

    assert cfg.device == 'cpu'
    assert cfg.face_landmarker_task == '~/models/face_landmarker.task'
    assert cfg.occlusion_threshold == 0.0
    assert cfg.save_debug is False


def test_similarity_reproduces_3d_scale_rotation_and_translation():
    source = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]],
        dtype=np.float32,
    )
    expected_matrix = np.eye(4, dtype=np.float32)
    expected_matrix[:3, :3] = np.array(
        [[2, 0, 0], [0, 0, -2], [0, 2, 0]],
        dtype=np.float32,
    )
    expected_matrix[:3, 3] = (10, 20, 30)
    target = _transform_landmarks(source, expected_matrix)

    matrix = _estimate_landmark_similarity(source, target)
    transformed = _transform_landmarks(source, matrix)

    np.testing.assert_allclose(matrix, expected_matrix, atol=1e-5)
    np.testing.assert_allclose(transformed, target, atol=1e-5)


def test_similarity_rejects_incompatible_landmark_sets():
    with pytest.raises(ValueError, match=r'matching \(N, 3\) shapes'):
        _estimate_landmark_similarity(
            np.zeros((3, 3), dtype=np.float32),
            np.zeros((4, 3), dtype=np.float32),
        )


def test_draw_landmarks_clips_points_outside_the_canvas():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    landmarks = np.array([[4, 5], [-1, 3], [20, 20]], dtype=np.float32)

    output = _draw_landmarks(image, landmarks, color=(255, 255, 255))

    np.testing.assert_array_equal(output[5, 4], [255, 255, 255])
    assert np.count_nonzero(output) > 0
    np.testing.assert_array_equal(image, np.zeros_like(image))


def test_geometry_alignment_draws_both_landmarks_and_contours():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    target_mask = np.zeros((32, 32), dtype=bool)
    synthetic_mask = np.zeros_like(target_mask)
    target_mask[4:20, 4:20] = True
    synthetic_mask[8:24, 8:24] = True

    output = draw_geometry_alignment(
        image,
        np.asarray(((10, 10),), dtype=np.float32),
        np.asarray(((14, 14),), dtype=np.float32),
        target_mask,
        synthetic_mask,
    )

    np.testing.assert_array_equal(output[10, 10], (0, 255, 255))
    np.testing.assert_array_equal(output[14, 14], (255, 0, 255))
    assert np.count_nonzero(output) > 0


def test_face_reprojection_moves_pixels_between_corresponding_triangles():
    y, x = np.mgrid[:10, :10]
    target_rgb = np.stack((x * 10, y * 20, 2 * (x + y)), axis=-1).astype(np.uint8)
    target = np.array([[1, 1, 0], [6, 1, 0], [1, 6, 0]], dtype=np.float32)
    moved = target + [1.5, 2, 0]

    output, mask = reproject_face_rgb(
        target_rgb, target, moved, triangles=[(0, 1, 2)],
    )

    assert output.dtype == np.uint8
    assert output.shape == target_rgb.shape
    assert mask[4, 4]
    np.testing.assert_array_equal(output[4, 4], [25, 40, 9])
    np.testing.assert_array_equal(output[0, 0], [0, 0, 0])
    assert not mask[0, 0]


def test_face_reprojection_samples_the_nearest_overlapping_triangle():
    target_rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    target_rgb[:7, :7] = [50, 0, 0]
    target_rgb[:7, 7:] = [0, 100, 0]
    triangle = np.array([[1, 1, 0], [4, 1, 0], [1, 4, 0]], dtype=np.float32)
    target = np.vstack((triangle, triangle + [6, 0, 0]))
    moved = np.vstack((triangle + [0, 0, 1], triangle))

    output, mask = reproject_face_rgb(
        target_rgb, target, moved, triangles=[(0, 1, 2), (3, 4, 5)],
    )

    assert mask[2, 2]
    np.testing.assert_array_equal(output[2, 2], [0, 100, 0])


def test_face_mesh_mask_fills_enclosed_mesh_openings():
    landmarks = np.array(
        [
            [1, 1], [7, 1], [7, 7], [1, 7],
            [3, 3], [5, 3], [5, 5], [3, 5],
        ],
        dtype=np.float32,
    )
    triangles = [
        (0, 1, 4), (1, 5, 4), (1, 2, 5), (2, 6, 5),
        (2, 3, 6), (3, 7, 6), (3, 0, 7), (0, 4, 7),
    ]

    mask = face_mesh_mask(
        (9, 9, 3),
        landmarks,
        triangles=triangles,
    )

    assert mask[4, 4]
    assert not mask[0, 0]

    y, x = np.mgrid[:9, :9]
    target_rgb = np.stack((x * 10, y * 20, x + y), axis=-1).astype(np.uint8)
    xyz = np.column_stack((landmarks, np.zeros(len(landmarks))))
    output, reprojected_mask = reproject_face_rgb(target_rgb, xyz, xyz, triangles=triangles)
    np.testing.assert_array_equal(reprojected_mask, mask)
    np.testing.assert_array_equal(output[4, 4], target_rgb[4, 4])


@pytest.mark.parametrize(
    ('yaw', 'expected'),
    [(0, 0.1), (6, 0.1), (30, 0.5), (60, 1.0), (70, 0.5), (80, 0.0)],
)
def test_depth_yaw_weight(yaw, expected):
    assert _depth_yaw_weight(yaw) == pytest.approx(expected)
    assert _depth_yaw_weight(-yaw) == pytest.approx(expected)


def test_yaw_is_extracted_from_face_transform():
    yaw_radians = np.deg2rad(35.0)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.array(
        [
            [np.cos(yaw_radians), 0, np.sin(yaw_radians)],
            [0, 1, 0],
            [-np.sin(yaw_radians), 0, np.cos(yaw_radians)],
        ]
    )

    assert yaw_degrees_from_transform(transform) == pytest.approx(35.0)


def test_fusion_uses_most_frontal_xy_and_weighted_normalized_depth():
    frontal = np.array(
        [[0, 0, 0], [2, 0, 1], [0, 2, 2], [2, 2, 0]],
        dtype=np.float32,
    )
    oblique = frontal.copy()
    oblique[:, 2] += np.array([0, 1, 0, -1], dtype=np.float32)

    fused, normalized, base_index, weights = fuse_source_landmarks(
        [oblique, frontal],
        [60.0, 5.0],
    )

    assert base_index == 1
    assert weights == pytest.approx([1.0, 0.1])
    np.testing.assert_array_equal(fused[:, :2], frontal[:, :2])
    np.testing.assert_allclose(
        fused[:, 2],
        np.average(
            np.stack([points[:, 2] for points in normalized]),
            axis=0,
            weights=weights,
        ),
    )


def test_single_source_fusion_preserves_the_base_geometry():
    source = np.array(
        [[0, 0, 0], [2, 0, 1], [0, 2, 2], [2, 2, 0]],
        dtype=np.float32,
    )

    fused, normalized, base_index, weights = fuse_source_landmarks(
        [source],
        [25.0],
    )

    assert base_index == 0
    assert weights == pytest.approx([25.0 / 60.0])
    np.testing.assert_array_equal(fused, source)
    np.testing.assert_array_equal(normalized[0], source)


@pytest.mark.parametrize('save_debug', [None, False, True])
def test_node_only_computes_and_saves_diagnostics_when_enabled(
    tmp_path, monkeypatch, save_debug,
):
    import json
    from pathlib import Path
    from PIL import Image
    from morphalo.dag import DAG
    from morphalo.nodes.preprocess import mediapipe_face_reprojection as module

    landmarks = np.array(
        [[16, 16, 0], [48, 16, 0], [48, 48, 0], [16, 48, 1]],
        dtype=np.float32,
    )
    triangles = [(0, 1, 2), (0, 2, 3)]
    monkeypatch.setattr(module, 'get_mediapipe_face_landmarker', lambda **kw: object())
    monkeypatch.setattr(module, 'mp_face_landmarks_xyz', lambda **kw: landmarks.copy())
    monkeypatch.setattr(
        module, 'mp_face_landmarks_xyz_with_transform',
        lambda **kw: (landmarks.copy(), np.eye(4)),
    )
    monkeypatch.setattr(
        module, 'face_mesh_mask',
        lambda shape, xy: face_mesh_mask(shape, xy, triangles=triangles),
    )
    monkeypatch.setattr(
        module, 'reproject_face_rgb',
        lambda rgb, target, transferred: reproject_face_rgb(
            rgb, target, transferred, triangles=triangles,
        ),
    )
    diagnostic_calls = []
    for name in ('_draw_landmarks', 'draw_geometry_alignment', 'compare_face_masks'):
        original = getattr(module, name)

        def diagnostic(*args, _name=name, _original=original, **kwargs):
            assert save_debug is True, f'{_name} ran with diagnostics disabled'
            diagnostic_calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, diagnostic)

    y, x = np.mgrid[:64, :64]
    rgb = np.stack((30 + x + y, 2 * x, 255 - y), axis=-1).astype(np.uint8)
    image_path = tmp_path / 'input.png'
    Image.fromarray(rgb).save(image_path)
    spec = {
        'model': {'face_landmarker_task': 'unused.task'},
    }
    if save_debug is not None:
        spec['debug'] = {'save_debug': save_debug}
    with DAG('geometry_debug_test', out_dir=tmp_path):
        node = module.MediaPipeFaceReprojection(name='geometry', spec=spec)
    out = node.run(tmp_path, input={
        'default': {'image': str(image_path)},
        'source': {'images': [str(image_path), str(image_path)]},
    })
    assert out['output_kind'] == 'face_geometry_composite'
    assert out['composite'] == out['image']
    with Image.open(out['image']) as image:
        assert image.mode == 'RGB'
        np.testing.assert_array_equal(np.asarray(image), rgb)
    card = json.loads(Path(out['metadata']).read_text())
    assert len(card['source_views']) == 2
    debug_dir = Path(out['image']).with_name(Path(out['image']).stem + '_debug')
    if save_debug:
        assert set(diagnostic_calls) == {
            '_draw_landmarks', 'draw_geometry_alignment', 'compare_face_masks',
        }
        assert Path(card['debug']['debug_directory']) == debug_dir
        assert len(list(debug_dir.glob('*.png'))) == 12
        assert Path(card['debug']['face_rgb']).is_file()
        for view in card['source_views']:
            assert Path(view['debug_image']).is_file()
            assert Path(view['debug_normalized']).is_file()
    else:
        assert not diagnostic_calls
        assert not debug_dir.exists()
        assert not any(key.startswith('debug') for key in card)
        assert all(not any(key.startswith('debug') for key in view)
                   for view in card['source_views'])


def test_node_restores_target_occluders_after_blending(tmp_path, monkeypatch):
    from PIL import Image

    from morphalo.dag import DAG
    from morphalo.nodes import FileImage
    from morphalo.nodes.preprocess import mediapipe_face_reprojection as module

    target_path = tmp_path / 'target.png'
    target = np.full((64, 64, 3), [10, 40, 80], dtype=np.uint8)
    Image.fromarray(target).save(target_path)
    mask_path = tmp_path / 'occlusion.png'
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[15:17] = 128
    mask[17:] = 255
    Image.fromarray(mask).save(mask_path)
    expected_mask = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)

    landmarks = np.array([[8, 8, 0], [56, 8, 0], [56, 56, 1], [8, 56, 0]])
    monkeypatch.setattr(module, 'get_mediapipe_face_landmarker', lambda **kwargs: object())
    monkeypatch.setattr(module, 'mp_face_landmarks_xyz', lambda **kwargs: landmarks)
    monkeypatch.setattr(
        module, 'mp_face_landmarks_xyz_with_transform',
        lambda **kwargs: (landmarks, np.eye(4)),
    )
    original = np.zeros(target.shape[:2], dtype=bool)
    original[8:56, 8:56] = True
    inserted = np.zeros_like(original)
    inserted[12:52, 12:52] = True
    face = np.full_like(target, [210, 140, 100])
    monkeypatch.setattr(module, 'face_mesh_mask', lambda *args: original)
    monkeypatch.setattr(module, 'reproject_face_rgb', lambda *args: (face, inserted))

    def warp(rgb, original_mask, insert_mask, *, occlusion_mask, **kwargs):
        np.testing.assert_array_equal(original_mask, original)
        np.testing.assert_array_equal(insert_mask, inserted)
        np.testing.assert_array_equal(occlusion_mask, expected_mask > 128)
        return rgb, None, {}

    monkeypatch.setattr(module, 'warp_face_background', warp)

    with DAG('geometry_occlusion_test', out_dir=tmp_path) as dag:
        node = module.MediaPipeFaceReprojection(name='geometry', spec={
            'model': {'face_landmarker_task': 'unused.task'},
            'params': {'occlusion_threshold': 128 / 255},
            'debug': {'save_debug': True},
        })
        mask_node = FileImage(name='foreground', path=mask_path)
        mask_node >> node.occlusion()

    assert any(edge.node_to == node.id and edge.input_id == 'occlusion' for edge in dag.edges)
    out = node.run(tmp_path, input={
        'default': {'image': str(target_path)},
        'source': {'image': str(target_path)},
        'occlusion': {'image': str(mask_path)},
    })

    assert out['occlusion_image'] == str(mask_path)
    assert out['params']['occlusion_threshold'] == 128 / 255
    with Image.open(out['image']) as image:
        result = np.asarray(image)
        np.testing.assert_array_equal(result[25, 32], face[25, 32])
        np.testing.assert_array_equal(result[32, 32], [110, 90, 90])
        np.testing.assert_array_equal(result[expected_mask == 255], target[expected_mask == 255])
    with Image.open(out['debug']['occlusion_mask']) as saved_mask:
        np.testing.assert_array_equal(np.asarray(saved_mask), expected_mask)
