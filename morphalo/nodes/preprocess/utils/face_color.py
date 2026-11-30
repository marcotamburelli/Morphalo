"""Skin chroma transfer and local luminance matching for face reconstruction."""

from __future__ import annotations

import cv2
import numpy as np


_FOREHEAD = (151, 108, 107, 9, 336, 337)
_NOSE_BRIDGE = (168, 193, 122, 196, 5, 419, 351, 417)
_SKIN_EXCLUSIONS = (
    (33, 160, 158, 133, 153, 144),
    (362, 385, 387, 263, 373, 380),
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    (336, 296, 334, 293, 300, 276, 283, 282, 295, 285),
    (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91),
    (2, 97, 98, 327, 326),
)
_MIN_SAMPLES = 16


def _landmark_mask(
    shape: tuple[int, int], points: np.ndarray,
) -> np.ndarray:
    polygon = cv2.convexHull(np.rint(points).astype(np.int32))
    mask = np.zeros(shape, dtype=np.uint8)
    if cv2.contourArea(polygon) >= _MIN_SAMPLES:
        cv2.fillConvexPoly(mask, polygon, 1)
    return mask


def _sample_lab(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    pixels = image[mask]
    if len(pixels) < _MIN_SAMPLES:
        return None

    lab = cv2.cvtColor(
        pixels.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2Lab,
    )[:, 0]
    # Trim shadows and highlights, including specular reflections on the nose.
    low, high = np.percentile(lab[:, 0], [10, 85])
    samples = lab[(lab[:, 0] >= max(low, 8)) & (lab[:, 0] <= min(high, 98))]
    if len(samples) < _MIN_SAMPLES:
        return None

    median = np.median(samples, axis=0)
    spread = np.median(np.linalg.norm(samples[:, 1:] - median[1:], axis=1))
    return median if spread <= 12 else None


def _skin_reference(
    image: np.ndarray, forehead: np.ndarray, nose: np.ndarray,
) -> np.ndarray | None:
    brow_sample = _sample_lab(image, forehead)
    nose_sample = _sample_lab(image, nose)
    if brow_sample is None:
        return nose_sample
    # A much darker or chromatically different forehead can indicate bangs.
    if nose_sample is not None and (
        brow_sample[0] < nose_sample[0] - 20
        or np.linalg.norm(brow_sample[1:] - nose_sample[1:]) > 18
    ):
        return nose_sample
    return brow_sample


def estimate_skin_chroma(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """
    Estimate one source view's skin chroma in CIE Lab.

    Prefer the center of the forehead and fall back to the nose bridge when
    the forehead has too few usable pixels or appears covered. The regions
    are derived from MediaPipe landmarks in the source image frame.
    """
    xy = landmarks[:, :2]
    shape = image.shape[:2]
    forehead = _landmark_mask(shape, xy[list(_FOREHEAD)])
    nose = _landmark_mask(shape, xy[list(_NOSE_BRIDGE)])
    sample = _skin_reference(image, forehead.astype(bool), nose.astype(bool))
    return None if sample is None else sample[1:]


def apply_skin_chroma(
    image: np.ndarray,
    mask: np.ndarray,
    landmarks: np.ndarray,
    sample_xy: np.ndarray,
    valid: np.ndarray,
    source_chroma: list[np.ndarray],
    *,
    occlusion: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Shift visible reconstructed skin toward the median source-view chroma.

    Follow target landmark regions through the mesh correspondence map.
    Keep Lab luminance, exclude features and protected pixels, and fade the
    shift at mask boundaries. Return the RGB image and application metadata.
    """
    metadata = {'applied': False, 'source_views': len(source_chroma)}
    if not source_chroma:
        return image, metadata

    xy = landmarks[:, :2]
    shape = image.shape[:2]
    skin = _landmark_mask(shape, xy[:468])
    features = np.zeros(shape, dtype=np.uint8)
    for indices in _SKIN_EXCLUSIONS:
        features |= _landmark_mask(shape, xy[list(indices)])

    eye_span = np.linalg.norm(xy[33] - xy[263])
    radius = max(1, round(eye_span * 0.025))
    width = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    skin &= 1 - cv2.dilate(features, kernel)
    if occlusion is not None:
        skin[occlusion > 0] = 0

    forehead = _landmark_mask(shape, xy[list(_FOREHEAD)]) & skin
    nose = _landmark_mask(shape, xy[list(_NOSE_BRIDGE)]) & skin
    regions = cv2.remap(
        np.stack((skin, forehead, nose), axis=-1),
        sample_xy, None, cv2.INTER_NEAREST,
    ).astype(bool)
    visible = mask & valid & regions[..., 0]
    if occlusion is not None:
        visible &= occlusion == 0

    reference = _skin_reference(
        image, visible & regions[..., 1], visible & regions[..., 2],
    )
    if reference is None:
        return image, metadata

    delta = np.median(source_chroma, axis=0) - reference[1:]
    distance = cv2.distanceTransform(visible.astype(np.uint8), cv2.DIST_L2, 3)
    weights = np.minimum(distance[visible] / width, 1)
    pixels = image[visible].reshape(-1, 1, 3).astype(np.float32) / 255
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2Lab)
    lab[:, 0, 1:] += weights[:, None] * delta
    result = image.copy()
    result[visible] = np.rint(
        cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[:, 0] * 255,
    ).astype(np.uint8)
    return result, {
        **metadata, 'applied': True, 'pixels': int(np.count_nonzero(visible)),
        'delta_ab': delta.tolist(),
    }


def match_mouth_highlights(
    pixels: np.ndarray,
    face: np.ndarray,
    face_mask: np.ndarray,
    region: tuple[slice, slice],
    *,
    occlusion: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compress mouth highlights against the local reconstructed skin luminance.

    Parameters
    ----------
    pixels : numpy.ndarray
        Valid mouth samples in uint8 RGB, of shape ``(N, 3)``.
    face : numpy.ndarray
        Reconstructed uint8 RGB face in the target frame.
    face_mask : numpy.ndarray
        Boolean mesh coverage, excluding openings.
    region : tuple[slice, slice]
        Mouth patch bounds in the target frame, in Y/X order.
    occlusion : numpy.ndarray or None, optional
        Protected pixels to exclude when sampling the surrounding face.

    Returns
    -------
    numpy.ndarray
        RGB samples in input order. Lab lightness above the local knee is
        compressed when the brightest samples exceed the surrounding skin
        reference by more than eight L* units. Darker samples retain their
        original RGB values. With too few skin samples, return the input.
    """
    if not len(pixels):
        return pixels

    rows, columns = region
    width = columns.stop - columns.start
    gap = max(1, round(width * 0.12))
    band_height = max(3, round(width * 0.25))
    top = max(0, rows.start - gap)
    bottom = rows.stop + gap
    bands = (slice(max(0, top - band_height), top), slice(bottom, bottom + band_height))
    samples = []
    for band in bands:
        visible = face_mask[band, columns]
        if occlusion is not None:
            visible = visible & (occlusion[band, columns] == 0)
        samples.append(face[band, columns][visible])

    skin = np.concatenate(samples)
    if len(skin) < _MIN_SAMPLES:
        return pixels

    skin_lab = cv2.cvtColor(skin[:, None].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    reference = np.percentile(skin_lab[..., 0], 75)
    limit = min(100.0, reference + 8.0)
    lab = cv2.cvtColor(pixels[:, None].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lightness = lab[:, 0, 0]
    peak = lightness.max()
    if peak <= limit:
        return pixels

    # Use a continuous shoulder. Keep the cavity shadows and the ordering
    # of the highlights instead of flattening the teeth to a single value.
    knee = max(0.0, reference - 6.0)
    highlights = lightness > knee
    lightness[highlights] = knee + (lightness[highlights] - knee) * (limit - knee) / (peak - knee)
    result = pixels.copy()
    rgb = cv2.cvtColor(lab[highlights], cv2.COLOR_Lab2RGB)[:, 0]
    result[highlights] = np.rint(rgb * 255).astype(np.uint8)
    return result
