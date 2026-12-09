import cv2
import numpy as np
import pytest

from morphalo.nodes.preprocess.utils.face_compositing import (
    compare_face_masks,
    composite_face,
    gray_to_rgb,
    sample_landmark_luminance,
    sharpen_face_luminance,
    warp_face_background,
)


def test_compare_face_masks_reports_scale_and_center_offset():
    target = np.zeros((20, 30), dtype=bool)
    synthetic = np.zeros_like(target)
    target[3:15, 4:24] = True
    synthetic[5:13, 8:18] = True

    comparison = compare_face_masks(target, synthetic)

    assert comparison['target']['bbox'] == [4, 3, 23, 14]
    assert comparison['target']['width'] == 20
    assert comparison['target']['height'] == 12
    assert comparison['synthetic']['width'] == 10
    assert comparison['synthetic']['height'] == 8
    assert comparison['target_to_synthetic_width_ratio'] == 2.0
    assert comparison['target_to_synthetic_height_ratio'] == 1.5
    assert comparison['target_to_synthetic_area_ratio'] == 3.0
    assert comparison['synthetic_center_offset'] == [-1.0, 0.0]


def test_sample_landmark_luminance_returns_local_values():
    image = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    landmarks = np.asarray(((8, 12), (24, 20)), dtype=np.float32)

    sampled = sample_landmark_luminance(
        image,
        landmarks,
        blur_sigma=1.0,
    )

    np.testing.assert_allclose(sampled, (8, 24), atol=1)


def test_sharpen_face_luminance_enhances_detail_without_darkening_mask_edge():
    face = np.zeros((32, 32), dtype=np.uint8)
    mask = np.zeros_like(face, dtype=bool)
    mask[5:27, 5:27] = True
    face[mask] = 120
    face[13:19, 13:19] = 150

    sharpened = sharpen_face_luminance(
        face,
        mask,
        detail_gain=1.5,
    )

    assert sharpened[5, 16] == 120
    assert sharpened[13, 16] > face[13, 16]
    assert sharpened[0, 0] == 0


def test_warp_face_background_is_local_and_closes_gap():
    y, x = np.mgrid[:96, :96]
    image = np.rint(30.0 + x + y * 0.5).astype(np.uint8)
    erase_mask = (x - 48) ** 2 + (y - 48) ** 2 <= 32 ** 2
    insert_mask = (x - 48) ** 2 + (y - 48) ** 2 <= 22 ** 2

    warped, displacement, params = warp_face_background(
        image,
        erase_mask,
        insert_mask,
        face_span=64.0,
        erosion_radius=3,
    )

    assert displacement[48, 70] > 0.0
    assert displacement[0, 0] == 0.0
    np.testing.assert_array_equal(warped[0, :], image[0, :])
    assert np.all(np.isfinite(displacement))
    assert params['influence_radius'] == 16
    assert params['ray_count'] >= 64
    assert params['min_jacobian'] > 0


def test_composite_face_keeps_background_and_softens_edge():
    background = np.zeros((31, 31), dtype=np.uint8)
    face = np.full((31, 31), 200, dtype=np.uint8)
    mask = np.zeros_like(background, dtype=bool)
    mask[5:26, 5:26] = True

    composed, alpha = composite_face(
        background,
        face,
        mask,
        feather_radius=4,
    )

    assert composed[0, 0] == 0
    assert 0 < composed[5, 15] < 200
    assert composed[15, 15] == 200
    assert 0.0 < alpha[5, 15] < 1.0
    assert alpha[15, 15] == 1.0


def test_gray_to_rgb_repeats_luminance_channels():
    gray = np.asarray(((0, 127, 255),), dtype=np.uint8)

    output = gray_to_rgb(gray)

    assert output.shape == (1, 3, 3)
    np.testing.assert_array_equal(output[0, 1], (127, 127, 127))


def test_background_warp_without_diagnostics_preserves_pixels_and_skips_statistics(monkeypatch):
    y, x = np.mgrid[:96, :96]
    image = np.rint(30.0 + x + y * 0.5).astype(np.uint8)
    erase = (x - 48) ** 2 + (y - 48) ** 2 <= 32 ** 2
    insert = (x - 48) ** 2 + (y - 48) ** 2 <= 22 ** 2
    expected, _, _ = warp_face_background(
        image, erase, insert, face_span=64.0, erosion_radius=3,
    )

    def unexpected_gradient(*args, **kwargs):
        raise AssertionError('Diagnostic Jacobian was computed')

    monkeypatch.setattr(np, 'gradient', unexpected_gradient)
    actual, displacement, statistics = warp_face_background(
        image, erase, insert, face_span=64.0, erosion_radius=3,
        collect_diagnostics=False,
    )
    np.testing.assert_array_equal(actual, expected)
    assert displacement is None
    assert statistics == {}



@pytest.mark.parametrize('feather_radius', [0, 3])
@pytest.mark.parametrize('insert_radius', [16, 28])
@pytest.mark.parametrize('collect_diagnostics', [False, True])
def test_rgb_warp_and_blend_match_independent_channels(
    feather_radius, insert_radius, collect_diagnostics,
):
    rng = np.random.default_rng(42)
    y, x = np.mgrid[:64, :80]
    image = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    face = rng.integers(0, 256, image.shape, dtype=np.uint8)
    erase = (x - 40) ** 2 + (y - 32) ** 2 <= 24 ** 2
    insert = (x - 40) ** 2 + (y - 32) ** 2 <= insert_radius ** 2
    warped, displacement, parameters = warp_face_background(
        image, erase, insert, face_span=48., erosion_radius=feather_radius,
        collect_diagnostics=collect_diagnostics,
    )
    composed, alpha = composite_face(warped, face, insert, feather_radius=feather_radius)
    assert warped.shape == composed.shape == image.shape
    assert alpha.shape == insert.shape
    for channel in range(3):
        expected, channel_displacement, channel_parameters = warp_face_background(
            image[:, :, channel], erase, insert,
            face_span=48., erosion_radius=feather_radius,
            collect_diagnostics=collect_diagnostics,
        )
        expected_composite, expected_alpha = composite_face(
            expected, face[:, :, channel], insert, feather_radius=feather_radius,
        )
        np.testing.assert_array_equal(warped[:, :, channel], expected)
        np.testing.assert_array_equal(composed[:, :, channel], expected_composite)
        np.testing.assert_array_equal(alpha, expected_alpha)
        assert parameters == channel_parameters
        if collect_diagnostics:
            assert displacement.shape == insert.shape
            np.testing.assert_array_equal(displacement, channel_displacement)
        else:
            assert displacement is channel_displacement is None


def test_rgb_warp_without_gap_keeps_image_and_spatial_diagnostics():
    image = np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3)
    mask = np.zeros((8, 9), dtype=bool)
    mask[2:6, 2:6] = True
    warped, displacement, parameters = warp_face_background(
        image, mask, mask, face_span=4., erosion_radius=0,
    )
    np.testing.assert_array_equal(warped, image)
    assert not np.shares_memory(warped, image)
    np.testing.assert_array_equal(displacement, np.zeros(mask.shape))
    assert parameters == {}


@pytest.mark.parametrize('shape', [(8,), (8, 9, 1), (8, 9, 4)])
def test_compositing_rejects_unsupported_image_layouts(shape):
    image = np.zeros(shape, dtype=np.uint8)
    mask = np.zeros((8, 9), dtype=bool)
    with pytest.raises(ValueError, match='shape'):
        warp_face_background(image, mask, mask, face_span=4., erosion_radius=0)
    with pytest.raises(ValueError, match='shape'):
        composite_face(image, image, mask, feather_radius=0)


def test_compositing_rejects_channel_masks_and_mismatched_images():
    image = np.zeros((8, 9, 3), dtype=np.uint8)
    mask = np.zeros((8, 9), dtype=bool)
    with pytest.raises(ValueError, match='height and width'):
        warp_face_background(image, mask[:, :, None], mask, face_span=4., erosion_radius=0)
    with pytest.raises(ValueError, match='height and width'):
        composite_face(image, image, mask[:, :, None], feather_radius=0)
    with pytest.raises(ValueError, match='matching shapes'):
        composite_face(image, image[:, :, 0], mask, feather_radius=0)



@pytest.mark.parametrize(('original_radius', 'new_radius'), [(32, 22), (20, 32)])
def test_radial_warp_matches_face_boundaries_and_keeps_outer_anchor(
    original_radius, new_radius,
):
    y, x = np.mgrid[:144, :144]
    image = np.stack((x, y, np.zeros_like(x)), axis=-1).astype(np.uint8)
    original = (x - 72) ** 2 + (y - 72) ** 2 <= original_radius ** 2
    inserted = (x - 72) ** 2 + (y - 72) ** 2 <= new_radius ** 2
    warped, displacement, parameters = warp_face_background(
        image, original, inserted, face_span=64., erosion_radius=0,
    )
    assert parameters['center_x'] == parameters['center_y'] == 72.
    assert parameters['min_jacobian'] > 0
    # A destination-boundary pixel must sample the old boundary on the same ray.
    np.testing.assert_array_equal(warped[72, 72 + new_radius, :2], [72 + original_radius, 72])
    np.testing.assert_array_equal(warped[72 + new_radius, 72, :2], [72, 72 + original_radius])
    fixed_radius = max(original_radius, new_radius) + parameters['influence_radius']
    outside = (x - 72) ** 2 + (y - 72) ** 2 >= fixed_radius ** 2
    np.testing.assert_array_equal(warped[outside], image[outside])
    assert not np.any(displacement[outside])


@pytest.mark.parametrize(('old_axes', 'new_axes', 'new_center'), [
    ((30, 36), (19, 26), (80, 80)),
    ((19, 24), (33, 38), (80, 80)),
    ((30, 36), (23, 30), (85, 76)),
])
def test_radial_warp_hides_original_silhouette_under_inserted_face(
    old_axes, new_axes, new_center,
):
    original = np.zeros((160, 160), np.uint8)
    inserted = np.zeros_like(original)
    cv2.ellipse(original, (80, 80), old_axes, 0, 0, 360, 255, -1)
    cv2.ellipse(inserted, new_center, new_axes, 0, 0, 360, 255, -1)
    warped, _, parameters = warp_face_background(
        original, original > 0, inserted > 0, face_span=72., erosion_radius=2,
    )
    assert np.any(warped)
    assert not np.any(warped[inserted == 0])
    assert parameters['min_jacobian'] > 0
    composed, _ = composite_face(
        warped, np.zeros_like(original), inserted > 0, feather_radius=0,
    )
    # Painting over the new face leaves no old-face pixels anywhere in the image.
    assert not np.any(composed)


def test_radial_warp_rejects_shared_center_outside_a_face_mask():
    y, x = np.mgrid[:100, :140]
    original = (x - 35) ** 2 + (y - 50) ** 2 <= 20 ** 2
    inserted = (x - 100) ** 2 + (y - 50) ** 2 <= 20 ** 2
    with pytest.raises(ValueError, match='Shared center'):
        warp_face_background(
            np.zeros((100, 140), np.uint8), original, inserted,
            face_span=40., erosion_radius=1,
        )


def test_radial_warp_rejects_erosion_that_removes_shared_center():
    mask = np.zeros((32, 32), np.uint8)
    cv2.circle(mask, (16, 16), 2, 1, -1)
    with pytest.raises(ValueError, match='Eroded insertion mask'):
        warp_face_background(
            mask, mask, mask, face_span=4., erosion_radius=5,
        )


@pytest.mark.parametrize('concave_destination', [False, True])
def test_radial_warp_contains_face_despite_multiple_boundary_crossings(concave_destination):
    concave = np.zeros((100, 100), np.uint8)
    concave[15:85, 15:85] = 1
    # This notch makes some rays exit and reenter while leaving the center inside.
    concave[54:61, 60:85] = 0
    round_mask = np.zeros_like(concave)
    cv2.circle(round_mask, (50, 50), 25, 1, -1)
    original, inserted = (round_mask, concave) if concave_destination else (concave, round_mask)
    warped, _, parameters = warp_face_background(
        original * 255, original, inserted, face_span=70., erosion_radius=2,
    )
    assert parameters['min_jacobian'] > 0
    assert np.any(warped)
    # The solid old face fits under the replacement in both directions.
    # Bilinear filtering can leave fractional coverage at a grazing boundary,
    # so measure the opaque foreground rather than requiring zero filter tails.
    assert not np.any(warped[inserted == 0] == 255)


def test_reconstruction_feathering_does_not_change_warp_or_dilate_original(monkeypatch):
    from morphalo.nodes.preprocess.utils import tddfa_geometry as geometry

    y, x = np.mgrid[:96, :96]
    original = (x - 48) ** 2 + (y - 48) ** 2 <= 30 ** 2
    inserted = (x - 48) ** 2 + (y - 48) ** 2 <= 22 ** 2
    target = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    face = {'mask': inserted, 'color': np.full_like(target, 180)}

    def unexpected_dilation(*args, **kwargs):
        raise AssertionError('Original mask must be passed without dilation')

    monkeypatch.setattr(cv2, 'dilate', unexpected_dilation)
    monkeypatch.setattr(geometry, 'FEATHER_RADIUS_FRACTION', 0.)
    narrow, first = geometry.compose_reconstructed_face(target, original, face)
    monkeypatch.setattr(geometry, 'FEATHER_RADIUS_FRACTION', 0.1)
    wide, second = geometry.compose_reconstructed_face(target, original, face)

    assert first['erosion_radius'] == second['erosion_radius'] == 2
    assert first['warp'] == second['warp']
    assert first['feather_radius'] == 2
    assert second['feather_radius'] == 6
    assert not np.array_equal(narrow, wide)


def test_reconstruction_fills_enclosed_opening_and_restores_protected_pixels():
    from morphalo.nodes.preprocess.utils.tddfa_geometry import (
        MouthPatch, compose_reconstructed_face,
    )

    target = np.full((100, 100, 3), [245, 5, 25], dtype=np.uint8)
    silhouette = np.zeros(target.shape[:2], dtype=bool)
    silhouette[20:80, 20:80] = True
    silhouette[20:32, 38:43] = False  # Connected to the exterior.
    original = silhouette.copy()
    original[48:53, 46:55] = False
    hole = np.zeros_like(silhouette)
    hole[53:57, 44:56] = True
    hole[39:42, 59:63] = True  # A separate opening does not receive mouth color.
    inserted = {'mask': silhouette & ~hole, 'color': np.full_like(target, 180)}
    protection = np.zeros_like(silhouette, dtype=np.float32)
    protection[54, 49] = 1.0
    # The patch straddles the opening, but the reconstructed lip stays on top.
    patch_color = np.full((4, 8, 3), [225, 180, 140], dtype=np.uint8)
    patch_color[1:3, 2:4] = [64, 32, 24]
    alpha = np.ones((4, 8), dtype=np.float32)
    alpha[0, 7] = 0.5
    patch = MouthPatch((slice(53, 57), slice(42, 50)), patch_color, alpha)

    result, _ = compose_reconstructed_face(
        target, original, inserted, mouth_patch=patch, occlusion_mask=protection,
    )

    expected = patch_color[:, 2:].copy()
    cavity = np.array([48, 24, 18], dtype=np.uint8)
    expected[0, 5] = np.rint(expected[0, 5] * 0.5 + cavity * 0.5).astype(np.uint8)
    expected[1, 5] = target[54, 49]
    np.testing.assert_array_equal(result[53:57, 44:50], expected)
    np.testing.assert_array_equal(result[55, 51], cavity)
    assert np.all(result[40, 60] == 0)
    np.testing.assert_array_equal(result[54, 49], target[54, 49])
    np.testing.assert_array_equal(result[53, 43], inserted['color'][53, 43])
    np.testing.assert_array_equal(result[25, 40], target[25, 40])
    assert np.all(inserted['color'] == 180)
    assert not np.any(inserted['mask'][hole])


def test_mouth_patch_highlights_follow_local_face_luminance():
    from morphalo.nodes.preprocess.utils.tddfa_geometry import (
        MouthPatch, compose_reconstructed_face,
    )

    face = np.full((100, 100, 3), [147, 105, 79], dtype=np.uint8)
    silhouette = np.zeros(face.shape[:2], dtype=bool)
    silhouette[20:80, 20:80] = True
    region = (slice(50, 56), slice(38, 62))
    mesh_mask = silhouette.copy()
    mesh_mask[region] = False
    color = np.empty((6, 24, 3), dtype=np.uint8)
    color[:, :8] = [48, 22, 19]
    color[:, 8:16] = [215, 204, 190]
    color[:, 16:] = [250, 240, 221]
    patch = MouthPatch(region, color, np.ones(color.shape[:2], dtype=np.float32))
    target = np.full_like(face, 230)

    result, _ = compose_reconstructed_face(
        target, silhouette, {'mask': mesh_mask, 'color': face}, mouth_patch=patch,
    )

    np.testing.assert_array_equal(result[region][:, :8], color[:, :8])
    np.testing.assert_array_equal(result[49, 50], face[49, 50])
    samples = np.array([[result[52, 50], result[52, 59], face[49, 50]]])
    middle, peak, skin = cv2.cvtColor(samples.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[0, :, 0]
    assert skin < middle < peak <= skin + 8.5


@pytest.mark.parametrize('deep_notch', [False, True])
def test_radial_intersections_select_outer_original_and_inner_destination(deep_notch):
    from morphalo.nodes.preprocess.utils.face_compositing import _radial_contour_radii

    contour = np.array([
        [-10, -10], [10, -10], [10, 3], [9, 3],
        [9, 4], [10, 4], [10, 10], [-10, 10],
    ], dtype=np.float64)
    if deep_notch:
        contour[[3, 4], 0] = 2
        contour[[2, 3], 1] = 0.5
    angle = np.array([np.arctan(0.42)])
    outer = _radial_contour_radii(contour, np.zeros(2), angle, outermost=True)
    inner = _radial_contour_radii(contour, np.zeros(2), angle, outermost=False)
    np.testing.assert_allclose(outer, [10 / np.cos(angle[0])])
    np.testing.assert_allclose(inner, [(2 if deep_notch else 9) / np.cos(angle[0])])


def test_radial_intersections_still_reject_a_ray_without_hits():
    from morphalo.nodes.preprocess.utils.face_compositing import _radial_contour_radii

    contour = np.array([[-3, -1], [-2, -1], [-2, 1], [-3, 1]], dtype=np.float64)
    with pytest.raises(ValueError, match='without a positive boundary intersection'):
        _radial_contour_radii(contour, np.zeros(2), np.array([0.]), outermost=True)



def test_radial_intersections_include_tangent_vertex_hits():
    from morphalo.nodes.preprocess.utils.face_compositing import _radial_contour_radii

    contour = np.array([
        [-10, -10], [10, -10], [10, 2], [8, 0],
        [10, 4], [10, 10], [-10, 10],
    ], dtype=np.float64)
    # The ray touches the notch vertex at x=8, without crossing it, before
    # exiting the outer side at x=10. Both are boundary intersections.
    inner = _radial_contour_radii(contour, np.zeros(2), np.array([0.]), outermost=False)
    outer = _radial_contour_radii(contour, np.zeros(2), np.array([0.]), outermost=True)
    np.testing.assert_allclose(inner, [8.])
    np.testing.assert_allclose(outer, [10.])


def test_radial_intersections_include_collinear_boundary_endpoints():
    from morphalo.nodes.preprocess.utils.face_compositing import _radial_contour_radii

    contour = np.array([
        [-10, -10], [10, -10], [10, 0], [8, 0],
        [8, 2], [10, 2], [10, 10], [-10, 10],
    ], dtype=np.float64)
    inner = _radial_contour_radii(contour, np.zeros(2), np.array([0.]), outermost=False)
    outer = _radial_contour_radii(contour, np.zeros(2), np.array([0.]), outermost=True)
    np.testing.assert_allclose(inner, [8.])
    np.testing.assert_allclose(outer, [10.])


@pytest.mark.parametrize('protected_columns', [(94, 100), (84, 89)])
def test_only_occluded_destination_blocks_ray(protected_columns):
    y, x = np.mgrid[:128, :128]
    image = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    original = (x - 64) ** 2 + (y - 64) ** 2 <= 32 ** 2
    inserted = (x - 64) ** 2 + (y - 64) ** 2 <= 22 ** 2
    occlusion = np.zeros(original.shape, bool)
    occlusion[:, slice(*protected_columns)] = True
    warped, displacement, statistics = warp_face_background(
        image, original, inserted, face_span=64., erosion_radius=0,
        occlusion_mask=occlusion,
    )
    if protected_columns == (94, 100):
        # Only the original endpoint is covered (e.g. adjacent hair). The new
        # contour is free, so the face must still contract toward it.
        assert statistics['blocked_ray_count'] == 0
        baseline, baseline_displacement, _ = warp_face_background(
            image, original, inserted, face_span=64., erosion_radius=0,
        )
        np.testing.assert_array_equal(warped[64, 70:84], baseline[64, 70:84])
        np.testing.assert_array_equal(displacement[64, 70:84], baseline_displacement[64, 70:84])
        assert np.any(displacement[64, 70:84] > 0)
    else:
        assert 0 < statistics['blocked_ray_count'] < statistics['ray_count']
        np.testing.assert_array_equal(warped[64, 70:84], image[64, 70:84])
        assert not np.any(displacement[64, 70:84])
        # +X is the circular seam; both sides of 0/2pi stay blocked too.
        np.testing.assert_array_equal(warped[63:66, 78:83], image[63:66, 78:83])
    assert displacement[64, 40] > 0
    assert not np.array_equal(warped[64, 40], image[64, 40])


def test_reconstruction_restores_occluders_after_blending_and_keeps_full_geometry(monkeypatch):
    from morphalo.nodes.preprocess.utils import tddfa_geometry as geometry

    y, x = np.mgrid[:128, :128]
    image = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    before = image.copy()
    original = (x - 64) ** 2 + (y - 64) ** 2 <= 32 ** 2
    inserted = (x - 64) ** 2 + (y - 64) ** 2 <= 22 ** 2
    # Includes the center: cutting geometric masks first would invalidate it.
    occlusion = y >= 64
    actual_warp = geometry.warp_face_background
    calls = []

    def warp(target, old_mask, new_mask, **kwargs):
        np.testing.assert_array_equal(old_mask, original)
        np.testing.assert_array_equal(new_mask, inserted)
        return actual_warp(target, old_mask, new_mask, **kwargs)

    def blend(background, face, visible_mask, **kwargs):
        np.testing.assert_array_equal(visible_mask, inserted)
        calls.append(True)
        # Deliberately overwrite protected pixels: final restoration must happen
        # after this call, using the complete face mask for the paste.
        return np.zeros_like(background), np.zeros(original.shape, np.float32)

    monkeypatch.setattr(geometry, 'warp_face_background', warp)
    monkeypatch.setattr(geometry, 'composite_face', blend)
    result, _ = geometry.compose_reconstructed_face(
        image, original, {'mask': inserted, 'color': np.full_like(image, 200)},
        occlusion_mask=occlusion,
    )
    assert calls
    np.testing.assert_array_equal(result[occlusion], before[occlusion])
    assert not np.any(result[~occlusion])
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize('fully_occluded', [False, True])
def test_reconstruction_empty_and_full_occlusion_masks(fully_occluded):
    from morphalo.nodes.preprocess.utils.tddfa_geometry import compose_reconstructed_face

    y, x = np.mgrid[:128, :128]
    image = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    original = (x - 64) ** 2 + (y - 64) ** 2 <= 32 ** 2
    inserted = {'mask': (x - 64) ** 2 + (y - 64) ** 2 <= 22 ** 2,
                'color': np.full_like(image, 200)}
    baseline, metadata = compose_reconstructed_face(image, original, inserted)
    occlusion = np.full(original.shape, fully_occluded, bool)
    result, masked_metadata = compose_reconstructed_face(
        image, original, inserted, occlusion_mask=occlusion,
    )
    if fully_occluded:
        np.testing.assert_array_equal(result, image)
        stats = masked_metadata['warp']
        assert stats['blocked_ray_count'] == stats['ray_count']
        assert stats['max_displacement'] == 0
        assert stats['min_jacobian'] == 1
    else:
        np.testing.assert_array_equal(result, baseline)
        assert masked_metadata == metadata
    plain, _ = compose_reconstructed_face(
        image, original, inserted, occlusion_mask=occlusion, collect_diagnostics=False,
    )
    np.testing.assert_array_equal(plain, result)


def test_occlusion_mask_shape_is_validated():
    from morphalo.nodes.preprocess.utils.tddfa_geometry import compose_reconstructed_face

    image = np.zeros((32, 32, 3), np.uint8)
    mask = np.ones((32, 32), bool)
    invalid = np.ones((16, 16), bool)
    with pytest.raises(ValueError, match='Occlusion mask'):
        warp_face_background(image, mask, mask, face_span=32., occlusion_mask=invalid)
    with pytest.raises(ValueError, match='Occlusion mask'):
        compose_reconstructed_face(image, mask, {'mask': mask, 'color': image}, occlusion_mask=invalid)


@pytest.mark.parametrize(('protected_x', 'blocked'), [(86, False), (84, True)])
def test_occlusion_uses_eroded_destination_not_raw_face_edge(protected_x, blocked):
    y, x = np.mgrid[:128, :128]
    image = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    original = (x - 64) ** 2 + (y - 64) ** 2 <= 32 ** 2
    inserted = (np.abs(x - 64) <= 22) & (np.abs(y - 64) <= 22)
    occlusion = np.zeros(original.shape, bool)
    # The raw +X boundary is x=86; after two-pixel erosion it is x=84.
    occlusion[64, protected_x] = True
    warped, displacement, statistics = warp_face_background(
        image, original, inserted, face_span=64., erosion_radius=2,
        occlusion_mask=occlusion,
    )
    assert (statistics['blocked_ray_count'] > 0) == blocked
    assert (displacement[64, 75] == 0) == blocked


def test_cubic_warp_displacement_becomes_tangent_at_fixed_outer_contour(monkeypatch):
    y, x = np.mgrid[:192, :192]
    image = np.stack((x, y, np.zeros_like(x)), axis=-1).astype(np.uint8)
    original = (x - 96) ** 2 + (y - 96) ** 2 <= 32 ** 2
    inserted = (x - 96) ** 2 + (y - 96) ** 2 <= 22 ** 2
    remap = cv2.remap
    maps = []

    def capture(image, map_x, map_y, **kwargs):
        maps.append((map_x.copy(), map_y.copy()))
        return remap(image, map_x, map_y, **kwargs)

    monkeypatch.setattr(cv2, 'remap', capture)
    _, _, statistics = warp_face_background(
        image, original, inserted, face_span=64., erosion_radius=0,
    )
    map_x, map_y = maps[0]
    # The bounding-box corner is outside the deformation, so its identity
    # coordinates locate the cropped remap grid in the full image.
    left, top = int(round(map_x[0, 0])), int(round(map_y[0, 0]))
    row = 96 - top
    fixed = 96 + 32 + statistics['influence_radius']
    assert map_x[row, 96 + 22 - left] == pytest.approx(96 + 32)
    assert map_x[row, fixed - left] == pytest.approx(fixed)
    last_displacement = float(map_x[row, fixed - 1 - left] - (fixed - 1))
    previous_displacement = float(map_x[row, fixed - 2 - left] - (fixed - 2))
    # A linear ramp would still move this pixel about 0.38px. The cubic
    # enters much more gently, with displacement growing quadratically nearby.
    assert 0 < last_displacement < 0.05
    assert 3.5 * last_displacement < previous_displacement < 4.1 * last_displacement
    assert np.all(np.diff(map_x[row, 96 - left:fixed - left + 1]) > 0)


def test_cubic_warp_widens_transition_to_prevent_folds(monkeypatch):
    y, x = np.mgrid[:192, :192]
    image = np.zeros((192, 192), np.uint8)
    original = (x - 96) ** 2 + (y - 96) ** 2 <= 70 ** 2
    inserted = (x - 96) ** 2 + (y - 96) ** 2 <= 8 ** 2
    remap = cv2.remap
    maps = []

    def capture(image, map_x, map_y, **kwargs):
        maps.append((map_x.copy(), map_y.copy()))
        return remap(image, map_x, map_y, **kwargs)

    monkeypatch.setattr(cv2, 'remap', capture)
    _, _, statistics = warp_face_background(
        image, original, inserted, face_span=8., erosion_radius=0,
    )
    assert statistics['max_transition_width'] > statistics['influence_radius']
    assert statistics['min_jacobian'] > 0
    map_x, map_y = maps[0]
    left, top = int(round(map_x[0, 0])), int(round(map_y[0, 0]))
    assert np.all(np.diff(map_x[96 - top, 96 - left:]) > 0)


@pytest.mark.parametrize('threshold', [0., 0.49, 0.5, 1.])
def test_soft_protection_applied_once_after_full_face_paste(monkeypatch, threshold):
    from morphalo.nodes.preprocess.utils import tddfa_geometry as geometry

    y, x = np.mgrid[:128, :128]
    target = np.full((128, 128, 3), 40, np.uint8)
    original = (x - 64) ** 2 + (y - 64) ** 2 <= 32 ** 2
    insert_mask = (x - 64) ** 2 + (y - 64) ** 2 <= 22 ** 2
    protection = np.full(original.shape, 0.5, np.float32)
    # Exercise black, white and multiple intermediate alphas away from endpoints.
    protection[:5] = np.array([0., 0.25, 0.5, 0.75, 1.])[:, None]
    baseline = np.full_like(target, 200)

    def paste(background, face, mask, **kwargs):
        np.testing.assert_array_equal(mask, insert_mask)
        return baseline.copy(), np.ones(original.shape, np.float32)

    monkeypatch.setattr(geometry, 'composite_face', paste)
    result, info = geometry.compose_reconstructed_face(
        target, original, {'mask': insert_mask, 'color': baseline},
        occlusion_mask=protection, occlusion_threshold=threshold,
    )
    expected = np.rint(protection[..., None] * target
                       + (1 - protection[..., None]) * baseline).astype(np.uint8)
    np.testing.assert_array_equal(result, expected)
    # A half-protected endpoint is blocked strictly below 0.5, never at equality.
    if threshold < 0.5:
        assert info['warp']['blocked_ray_count'] == info['warp']['ray_count']
    elif threshold < 1.:
        assert info['warp']['blocked_ray_count'] == 0
    else:
        assert 'blocked_ray_count' not in info['warp']
    np.testing.assert_array_equal(result[64, 64], [120, 120, 120])


@pytest.mark.parametrize('value', [-0.1, 1.1, float('nan'), float('inf')])
def test_composition_rejects_invalid_protection_values(value):
    from morphalo.nodes.preprocess.utils.tddfa_geometry import compose_reconstructed_face

    target = np.zeros((16, 16, 3), np.uint8)
    mask = np.ones((16, 16), bool)
    with pytest.raises(ValueError, match='Occlusion mask values'):
        compose_reconstructed_face(
            target, mask, {'mask': mask, 'color': target},
            occlusion_mask=np.full(mask.shape, value),
        )
