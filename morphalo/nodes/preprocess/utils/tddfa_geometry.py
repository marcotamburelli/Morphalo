"""
Geometry operations connecting 3DDFA-V3 inference to an RGB face composite.

Images are aligned to the model's 224-pixel crop before coefficient inference.
Source and target coefficients are combined, and the resulting mesh can be
adjusted using the source jaw contour and target face height. The mesh is then
rasterized and mapped back to the target image for composition. Diagnostics use
the same coordinate transforms as the final composite.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from morphalo.nodes.preprocess.utils.face_color import (
    match_mouth_highlights, mouth_cavity_color,
)
from morphalo.nodes.rendering.rasterize import rasterize_mesh
from morphalo.nodes.rendering.reproject import (
    fill_enclosed_holes, rasterize_perspective_correspondence, sample_texture,
)
from third_party.tddfa_v3.runtime import (
    COEFFICIENT_SLICES, FaceReconstructionRuntime,
)
from morphalo.nodes.preprocess.utils.face_compositing import (
    FEATHER_RADIUS_FRACTION, INSERT_EROSION_RADIUS_PX, MIN_FEATHER_RADIUS_PX,
    composite_face, restore_face_occlusion, warp_face_background,
)


# Upstream alignment uses 224x224 inputs and focal length 1015 at center 112.
# A 512-pixel diagnostic raster adds sampling resolution, not inferred detail.
RENDER_SIZE = 512
_FACE_OPENING_GRAY = 0

# Vertex order of the official 3DDFA-V3 mesh. The chin and eye corners are
# marked in meanshape-68ldms.obj. The forehead vertex was selected on its midline.
_FACE_VERTEX_COUNT = 35_709
_FACE_HEIGHT_VERTICES = (29_909, 33_838)
_EYE_CORNER_VERTICES = [2_215, 5_828, 10_455, 14_066]
_FACE_HEIGHT_TOLERANCE = 0.05
# Vertex on the inner lip boundary of the official 3DDFA-V3 topology.
_MOUTH_BOUNDARY_VERTEX = 6_038
# Midline landmark near the base of the nose in the official mesh.
_MOUTH_MIDLINE_VERTEX = 8_077

# Lower contour in the official 3DDFA-V3 ldm68 order and MediaPipe face oval.
# Both paths run from one lower cheek through the chin to the other cheek.
_JAW_ARC = np.array([
    16_467, 16_264, 32_244, 32_939, 33_375, 33_654, 33_838,
    34_022, 34_312, 34_766, 35_472, 27_816, 27_608,
])
_MP_JAW_ARC = [
    132, 58, 172, 136, 150, 149, 176, 148, 152,
    377, 400, 378, 379, 365, 397, 288, 361,
]
_JAW_SECTION_LEVELS = np.linspace(-0.2, 0.9, 9)

# Fit a local correction around the original width in half-percent steps.
_JAW_WIDTHS = np.linspace(0.8, 1.2, 81)


@dataclass(frozen=True)
class JawPriorFit:
    """
    Local jaw width correction estimated from a reference source photograph.

    Attributes
    ----------
    width : float
        Fitted width factor for the lateral jaw region of the mean mesh.
        A value of ``1.0`` corresponds to the original prior.
    offset_x : numpy.ndarray
        One horizontal displacement per mesh vertex in canonical model units.
        The displacement fades toward the cheeks and the center of the chin.
    error_before : float
        Mean absolute jaw width error before the fit, measured on the sampled
        source-image sections and divided by the observed eye-center distance.
    error_after : float
        Mean absolute jaw width error for the fitted factor, using the same
        sections and normalization as ``error_before``.
    """

    width: float
    offset_x: np.ndarray
    error_before: float
    error_after: float


@dataclass(frozen=True)
class AlignedFace:
    """
    Reconstruction input and exact crop-to-image coordinate transforms.

    Attributes
    ----------
    rgb : numpy.ndarray
        Aligned uint8 RGB input with shape ``(224, 224, 3)``.
    image_to_crop : numpy.ndarray
        Homogeneous transform from original pixels to aligned crop pixels.
    crop_to_image : numpy.ndarray
        Inverse homogeneous transform.
    landmarks : numpy.ndarray
        Five points in original-image pixels, ordered as the two eye centers,
        nose, and two mouth corners.
    """

    rgb: np.ndarray
    image_to_crop: np.ndarray
    crop_to_image: np.ndarray
    landmarks: np.ndarray


def align_reconstruction_face(
    rgb: np.ndarray,
    landmarks: np.ndarray,
    reference: np.ndarray,
) -> AlignedFace:
    """
    Prepare an RGB image for coefficient inference using upstream alignment.

    Convert the MediaPipe mesh into the five facial references expected by
    3DDFA-V3 and fit them to its canonical 3D reference. The fitted scale and
    translation determine a 224-by-224 crop with the framing used by the
    regressor. The crop retains the head pose from the full image.

    Return both the crop and pixel-coordinate transforms so a later render can
    be placed back into the full image. This function prepares source images
    and the target for coefficient inference in the runtime.

    Parameters
    ----------
    rgb : numpy.ndarray
        Full source or target image with shape ``(H, W, 3)`` and dtype ``uint8``.
    landmarks : numpy.ndarray
        At least 468 MediaPipe landmarks in their standard index order. The fit
        uses X/Y in original-image pixels, with Y increasing downward.
    reference : numpy.ndarray
        Canonical five-point XYZ reference with shape ``(5, 3)``, ordered as
        the two eye centers, nose, and two mouth corners.

    Returns
    -------
    AlignedFace
        The uint8 RGB crop, both coordinate transforms, and the five original
        image landmarks. The transforms follow the upstream integer resize
        and crop rules.

    Raises
    ------
    ValueError
        If the landmark array is too small or contains nonfinite values, or
        if the fitted resize dimensions are invalid.
    """
    from third_party.tddfa_v3.preprocess import POS, align_img

    points = np.asarray(landmarks, dtype=np.float64)
    if (points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2
            or not np.isfinite(points).all()):
        raise ValueError(
            'Alignment requires at least 468 finite MediaPipe landmarks'
        )

    # Match the order of the canonical reference: eye centers, nose, mouth
    # corners. Averaging each eye's inner/outer corners approximates the eye
    # centers expected by upstream without depending on iris landmarks.
    # The full MediaPipe mesh is only used to locate these five references;
    # the reconstruction network infers geometry from the resulting RGB crop.
    five = np.stack((
        points[[33, 133], :2].mean(axis=0),
        points[[362, 263], :2].mean(axis=0),
        points[1, :2], points[61, :2], points[291, :2],
    ))
    height, width = rgb.shape[:2]
    # MediaPipe pixels have downward-positive Y. POS fits the canonical 3D
    # points to 2D observations in the upstream upward-positive convention.
    upward = five.copy()
    upward[:, 1] = height - 1 - upward[:, 1]
    _, fitted_scale = POS(upward.T, np.asarray(reference).T)
    # 102 is the upstream rescale_factor, fixing face size in the 224 crop.
    # Repeat the scale calculation here to reject unusable resize dimensions
    # before align_img allocates the resized image.
    scale = float(102.0 / fitted_scale)
    resized = np.array([width, height]) * scale
    if (not np.isfinite(scale)
            or scale <= 0
            or resized.min() < 2
            or resized.max() > 16384):
        raise ValueError(
            'Detected face cannot produce a valid reconstruction crop'
        )
    parameters, crop, _, _ = align_img(
        img=Image.fromarray(rgb),
        lm=upward,
        lm3D=reference,
    )
    _, _, scale, tx, ty = parameters

    # Reproduce upstream integer resize dimensions and crop offsets, rather
    # than using the unrounded scale. 112 is half the 224-pixel crop size.
    # These transforms link original image pixels to the actual crop frame.
    resized_width, resized_height = int(width * scale), int(height * scale)
    left = int(resized_width / 2 - 112 + (tx - width / 2) * scale)
    top = int(resized_height / 2 - 112 + (height / 2 - ty) * scale)

    matrix = np.array([
        [resized_width / width, 0, -left],
        [0, resized_height / height, -top],
        [0, 0, 1],
    ], dtype=np.float64)

    return AlignedFace(
        rgb=np.array(crop, dtype=np.uint8),
        image_to_crop=matrix,
        crop_to_image=np.linalg.inv(matrix),
        landmarks=five,
    )


def transfer_reconstruction_parameters(
    source_coefficients: dict[str, list[np.ndarray]],
    target: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Blend independently selected source coefficients into a target face.

    The regressor predicts each aligned view in the same 3DDFA-V3 model
    basis. For each supplied channel, extract its coefficient slice from
    every assigned view and take the arithmetic mean, giving each view
    equal weight. Identity and expression can draw from different views.

    Copy the full target vector and replace the slices with a source mean
    before decoding the mixed mesh. A missing or empty channel keeps the
    corresponding target coefficients. The target supplies albedo, rotation,
    illumination, and translation in every case.

    Parameters
    ----------
    source_coefficients : dict[str, list[numpy.ndarray]]
        Mapping from ``'identity'`` or ``'expression'`` to the full coefficient
        vectors of the views assigned to that channel. Each vector has shape
        ``(257,)`` and must contain finite values. A view can contribute to
        both channels when its vector is supplied in both lists.
    target : numpy.ndarray
        Finite target coefficient vector of shape ``(257,)``, in the same
        coefficient order as the source vectors.

    Returns
    -------
    means : dict[str, numpy.ndarray]
        Mean float32 coefficient slices keyed by channel. Identity has
        shape ``(80,)`` and expression has shape ``(64,)``. Only channels
        with at least one source vector appear in the mapping.
    mixed : numpy.ndarray
        New float32 vector of shape ``(257,)`` ready for mesh decoding. It
        combines the supplied source means with the other target coefficients.

    Raises
    ------
    ValueError
        If a channel is unsupported, or the target or any supplied source
        vector has an incompatible shape or nonfinite values.

    Examples
    --------
    Average identity across two views and take expression from a separate
    reference::

        means, mixed = transfer_reconstruction_parameters(
            {
                'identity': [front_coefficients, oblique_coefficients],
                'expression': [smile_coefficients],
            },
            target_coefficients,
        )

    Transfer only the smile while keeping the target identity::

        _, mixed = transfer_reconstruction_parameters(
            {'expression': [smile_coefficients]}, target_coefficients,
        )
    """
    target = np.asarray(target, dtype=np.float32)
    if target.shape != (257,) or not np.isfinite(target).all():
        raise ValueError('Expected a finite target 257-value vector')

    # Start from the full target vector. Replacing only the selected slices
    # preserves every other target group, including pose, lighting, and any
    # identity or expression group without source views.
    mixed = target.copy()
    means = {}
    for channel, vectors in source_coefficients.items():
        if channel not in ('identity', 'expression'):
            raise ValueError(f'Unsupported coefficient group: {channel!r}')
        if not vectors:
            continue

        sources = np.asarray(vectors, dtype=np.float32)
        if sources.ndim != 2 or sources.shape[1:] != (257,) or not np.isfinite(sources).all():
            raise ValueError(
                f'Expected finite 257-value source vectors for {channel!r}'
            )

        # Blend coefficients in the shared model basis, before mesh decoding.
        # Each channel averages its own reference views, which may differ
        # between identity and expression.
        indices = COEFFICIENT_SLICES[channel]
        means[channel] = sources[:, indices].mean(axis=0)
        mixed[indices] = means[channel]

    return means, mixed


def _jaw_prior_direction(mean_vertices: np.ndarray) -> np.ndarray | None:
    """Compute the prior's X displacement per unit change of jaw width."""
    contour = mean_vertices[_JAW_ARC]
    middle = len(contour) // 2
    chin = contour[middle]
    top = contour[[0, -1], 1].mean()
    angle = contour[[2, -3], 1].mean()
    x = mean_vertices[:, 0] - chin[0]
    y = mean_vertices[:, 1]

    # Approximate the lateral edge at each jaw height from both sides of the
    # prior. The inner half of each cross section receives no deformation.
    left, right = contour[:middle + 1], contour[middle:][::-1]
    half_arc = (left[:, 1] + right[:, 1]) / 2
    half_width = np.abs(left[:, 0] - right[:, 0]) / 2

    if not chin[1] < angle < top or np.any(np.diff(half_arc) >= 0):
        return None

    edge = np.interp(y, half_arc[::-1], half_width[::-1])
    lateral = np.divide(np.abs(x), edge, out=np.zeros_like(x), where=edge > 0)
    lateral = np.clip(2 * lateral - 1, 0, 1)

    # Peak at the jaw angle and feather to zero at the chin and lower cheek.
    along = np.clip(
        np.minimum((y - chin[1]) / (angle - chin[1]),
                   (top - y) / (top - angle)),
        0, 1,
    )
    return x * (lateral ** 2 * (3 - 2 * lateral)) * (along ** 2 * (3 - 2 * along))


def _jaw_section_widths(
    contour: np.ndarray,
    levels: np.ndarray,
) -> np.ndarray:
    """Measure horizontal spans with sections outside the contour marked NaN."""
    middle = len(contour) // 2
    sides = (contour[:middle + 1], contour[middle:][::-1])
    heights = np.stack([side[:, 1] for side in sides])

    if not np.isfinite(contour).all() or np.any(np.diff(heights, axis=1) <= 0):
        return np.full(len(levels), np.nan)

    left, right = (
        np.interp(levels, y, side[:, 0], left=np.nan, right=np.nan)
        for side, y in zip(sides, heights)
    )

    return right - left


@torch.inference_mode()
def fit_jaw_prior(
    runtime: FaceReconstructionRuntime,
    coefficients: np.ndarray,
    alignment: AlignedFace,
    landmarks: np.ndarray,
) -> JawPriorFit | None:
    """
    Fit a local jaw width factor to the MediaPipe contour of one source.

    Search factors from ``0.8`` to ``1.2`` using the official 3DDFA-V3
    topology. For each factor, project the jaw vertices with the supplied
    identity, expression, and pose. Compare the projected and observed widths
    at shared sections in the original photo. The observed eyes, mouth, and
    chin define that measurement frame.

    Parameters
    ----------
    runtime : FaceReconstructionRuntime
        Runtime providing the mean mesh and the 3DDFA-V3 camera operations.
    coefficients : numpy.ndarray
        Coefficient vector with shape ``(257,)``. Its geometry combines the
        source identity being fitted with the reference photo's expression,
        rotation, and translation.
    alignment : AlignedFace
        Reference source crop transform and the five original-image landmarks.
    landmarks : numpy.ndarray
        MediaPipe landmarks for that source in standard index order. The fit
        uses their X/Y coordinates in original-image pixels.

    Returns
    -------
    JawPriorFit or None
        The selected factor, canonical offsets from the mean mesh, and mean
        absolute width errors normalized by the observed eye-center distance.
        The fit requires the official vertex count and at least three shared
        sections. If the contour is unusable, return ``None``. If the baseline
        has the lowest error, return a fit with factor ``1.0``.
    """
    model = runtime.model
    mean_vertices = model.u.reshape(-1, 3)

    if len(mean_vertices) != _FACE_VERTEX_COUNT:
        return None

    eye_axis = alignment.landmarks[1] - alignment.landmarks[0]
    eye_span = np.linalg.norm(eye_axis)

    if eye_span <= 0 or not np.isfinite(eye_span):
        return None
    horizontal = eye_axis / eye_span
    axes = np.stack((horizontal, [-horizontal[1], horizontal[0]]))
    mouth = alignment.landmarks[3:].mean(axis=0)
    contour = (landmarks[_MP_JAW_ARC, :2] - mouth) @ axes.T
    chin_height = contour[len(contour) // 2, 1]

    if not np.isfinite(chin_height) or chin_height <= 0:
        return None
    levels = _JAW_SECTION_LEVELS * chin_height
    observed = _jaw_section_widths(contour, levels)

    direction = _jaw_prior_direction(mean_vertices.cpu().numpy())

    if direction is None:
        return None

    params = torch.as_tensor(coefficients, device=runtime.device)[None]
    parts = model.split_alpha(params)
    shape = model.compute_shape(parts['id'], parts['exp'])[:, _JAW_ARC]
    rotation = model.compute_rotation(parts['angle'])

    # Project the small set of landmarks for every candidate in a single batch.
    candidates = shape.expand(len(_JAW_WIDTHS), -1, -1).clone()
    candidates[..., 0] += torch.as_tensor(
        (_JAW_WIDTHS[:, None] - 1) * direction[_JAW_ARC],
        device=runtime.device,
        dtype=shape.dtype,
    )
    camera = model.to_camera(
        model.transform(candidates, rotation, parts['trans'])
    )
    screen = model.to_image(camera).masked_fill(
        camera[..., 2:3] <= 0, torch.nan
    )
    projected = screen.cpu().numpy()
    projected[..., 1] = 223.0 - projected[..., 1]
    pixel_xy = (
        projected @ alignment.crop_to_image[:2, :2].T
        + alignment.crop_to_image[:2, 2]
    )
    contours = (pixel_xy - mouth) @ axes.T
    widths = np.stack(
        [_jaw_section_widths(points, levels)for points in contours]
    )
    baseline = len(_JAW_WIDTHS) // 2

    # Use the same sections for every candidate. A candidate cannot improve
    # its score by dropping sections that the baseline was able to measure.
    shared = np.isfinite(observed) & np.isfinite(widths[baseline])

    if np.count_nonzero(shared) < 3:
        return None

    errors = np.mean(
        np.abs(widths[:, shared] - observed[shared]), axis=1
    ) / eye_span
    errors[~np.isfinite(errors)] = np.inf
    best = int(np.argmin(errors))

    if errors[best] >= errors[baseline]:
        best = baseline
    width = float(_JAW_WIDTHS[best])

    return JawPriorFit(
        width,
        direction * (width - 1),
        float(errors[baseline]),
        float(errors[best]),
    )


@torch.inference_mode()
def apply_jaw_prior(
    runtime: FaceReconstructionRuntime,
    decoded: dict[str, np.ndarray],
    coefficients: np.ndarray,
    fit: JawPriorFit,
) -> dict[str, np.ndarray]:
    """
    Apply the fitted jaw correction to a decoded mesh and reproject it.

    Add the mean-mesh X offsets to the canonical vertices. This carries the
    original identity and expression displacements into the corrected mesh.
    Apply the reconstruction's rotation and translation and recalculate
    lighting from the corrected normals for any requested appearance fields.

    Parameters
    ----------
    runtime : FaceReconstructionRuntime
        Runtime providing the model's projection and lighting operations.
    decoded : dict[str, numpy.ndarray]
        Face geometry from the same runtime. ``canonical_vertices`` supplies
        the vertex positions. The presence of ``colors`` or ``gray_colors``
        selects the appearance fields to rebuild. ``colors`` requires the
        corresponding ``albedo`` array.
    coefficients : numpy.ndarray
        Vector with shape ``(257,)`` used to decode this face. Rotation,
        translation, and illumination are taken from this vector.
    fit : JawPriorFit
        Fitted width factor and X offsets in the same canonical topology.

    Returns
    -------
    dict[str, numpy.ndarray]
        Decoded fields with updated canonical, camera, and crop-space vertices
        and any corresponding vertex colors. A factor of ``1.0`` returns the
        supplied dictionary directly.

    Raises
    ------
    RuntimeError
        If the corrected camera coordinates are nonfinite or any camera-space
        vertex depth is zero or negative.
    """
    if fit.width == 1.0:
        return decoded

    model = runtime.model
    shape = torch.as_tensor(
        decoded['canonical_vertices'], device=runtime.device,
    )[None].clone()
    shape[..., 0] += torch.as_tensor(fit.offset_x, device=runtime.device)
    parts = model.split_alpha(
        torch.as_tensor(coefficients, device=runtime.device)[None],
    )
    rotation = model.compute_rotation(parts['angle'])
    camera = model.to_camera(model.transform(shape, rotation, parts['trans']))

    if not torch.isfinite(camera).all() or torch.any(camera[..., 2] <= 0):
        raise RuntimeError('Jaw-corrected face is outside the camera frustum')
    screen = model.to_image(camera)
    screen[..., 1] = 223.0 - screen[..., 1]
    tensors = {
        'canonical_vertices': shape,
        'camera_vertices': camera,
        'screen_vertices': screen,
    }

    if 'colors' in decoded or 'gray_colors' in decoded:
        normals = model.compute_norm(shape) @ rotation

        if 'colors' in decoded:
            albedo = torch.as_tensor(
                decoded['albedo'],
                device=runtime.device
            )[None]
            tensors['colors'] = model.compute_texture(
                albedo, normals, parts['sh'],
            ).clamp(0, 1)

        if 'gray_colors' in decoded:
            gray = torch.full_like(shape, 0.78)
            tensors['gray_colors'] = model.compute_gray_shading_with_directionlight(
                gray, normals,
            ).clamp(0, 1)

    return {
        **decoded,
        **{name: tensor[0].cpu().numpy().copy() for name, tensor in tensors.items()},
    }


def match_projected_face_scale(
    target_vertices: np.ndarray,
    mixed_vertices: np.ndarray,
    crop_to_image: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Match the projected forehead-to-chin length using a uniform screen scale.

    Compare the same forehead and chin vertices in target-image pixels. If
    the mixed length differs from the target by more than five percent,
    scale the mixed projection around the mean of its four eye corners.

    Parameters
    ----------
    target_vertices : numpy.ndarray
        Projected target vertices of shape ``(N, 2)`` in the aligned crop.
    mixed_vertices : numpy.ndarray
        Projected mixed vertices in the same crop and topology as the target.
    crop_to_image : numpy.ndarray
        Homogeneous ``(3, 3)`` transform from aligned crop coordinates to the
        original target image.

    Returns
    -------
    vertices : numpy.ndarray
        Mixed vertices in aligned crop coordinates after the scale adjustment.
    scale : float
        Applied scale factor. A factor of ``1.0`` accompanies the original
        projection for a zero-length segment, an unsupported vertex count,
        or a length difference within the tolerance.
    """
    if (len(target_vertices) != _FACE_VERTEX_COUNT
            or len(mixed_vertices) != _FACE_VERTEX_COUNT):
        return mixed_vertices, 1.0

    forehead, chin = _FACE_HEIGHT_VERTICES
    image_axes = crop_to_image[:2, :2]
    target_segment = image_axes @ (
        target_vertices[chin] - target_vertices[forehead]
    )
    mixed_segment = image_axes @ (
        mixed_vertices[chin] - mixed_vertices[forehead]
    )
    target_height = float(np.linalg.norm(target_segment))
    mixed_height = float(np.linalg.norm(mixed_segment))

    if (
        target_height == 0.0
        or mixed_height == 0.0
        or abs(mixed_height - target_height) <= _FACE_HEIGHT_TOLERANCE * target_height
    ):
        return mixed_vertices, 1.0

    scale = target_height / mixed_height
    pivot = mixed_vertices[_EYE_CORNER_VERTICES].mean(axis=0)
    return pivot + scale * (mixed_vertices - pivot), scale


def render_reconstruction(
    decoded: dict[str, np.ndarray],
    triangles: np.ndarray,
    size: int = RENDER_SIZE,
    *,
    render_fields: tuple[str, ...] = ('color', 'shape'),
) -> dict[str, np.ndarray]:
    """
    Turn a decoded face mesh into crop-space images and a visibility mask.

    Projected vertices are already expressed in the model's 224-pixel image
    frame. Scale their X/Y coordinates to the requested square raster, then
    fill each triangle while retaining the nearest camera-space surface at
    each pixel. Perspective-correct interpolation uses camera Z to interpolate
    both depth and any requested vertex colors.

    ``color`` supplies the model-lit face used in the RGB composite. ``shape``
    shows the geometry under fixed studio lighting. An empty field selection
    produces the visibility mask and depth for geometric operations such as
    compositing. Use :func:`reconstruction_to_image` to place the raster in the
    original image frame.

    Parameters
    ----------
    decoded : dict[str, numpy.ndarray]
        ``screen_vertices`` contains ``(N, 2)`` projected X/Y coordinates in the
        224-pixel crop, with Y increasing downward. ``camera_vertices`` contains
        ``(N, 3)`` camera coordinates, with smaller positive Z nearer the
        camera. Requested appearance fields use ``(N, 3)`` RGB values in
        ``[0, 1]`` from ``colors`` or ``gray_colors``.
    triangles : numpy.ndarray
        Zero-based mesh indices with shape ``(T, 3)``.
    size : int, optional
        Square raster size. Default: ``512``.
    render_fields : tuple[str, ...], optional
        Requested RGB fields: ``color`` and/or ``shape``. Default: both.
        An empty tuple computes visibility and depth without color interpolation.

    Returns
    -------
    dict[str, numpy.ndarray]
        Boolean ``mask`` and float64 camera-space ``depth``, both of shape
        ``(size, size)``. Depth is NaN outside the mesh. Requested RGB fields
        are uint8 arrays of shape ``(size, size, 3)``. For overlapping triangles,
        the nearest surface contributes depth and color.
    """
    xy = np.asarray(
        decoded['screen_vertices'],
        dtype=np.float64,
    ) * (size / 224.0)
    depth = np.asarray(decoded['camera_vertices'], dtype=np.float64)[:, 2]
    field_keys = {'color': 'colors', 'shape': 'gray_colors'}
    features = (
        np.concatenate(
            [decoded[field_keys[name]] for name in render_fields],
            axis=1,
        )
        if render_fields else None
    )

    buffer, image = rasterize_mesh(
        xy, depth, triangles, (size, size), features, perspective=True,
    )
    color = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)

    return {
        'mask': np.isfinite(buffer),
        'depth': buffer,
        **{
            name: color[:, :, index * 3:(index + 1) * 3]
            for index, name in enumerate(render_fields)
        },
    }


def rasterize_face_correspondence(
    target: dict[str, np.ndarray],
    mixed: dict[str, np.ndarray],
    triangles: np.ndarray,
    alignment: AlignedFace,
    image_shape: tuple[int, ...],
    *,
    occlusion: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Map reconstructed pixels to corresponding visible target pixels.

    Parameters
    ----------
    target, mixed : dict[str, numpy.ndarray]
        Meshes in model crop coordinates with matching topology and camera Z.
    triangles : numpy.ndarray
        Shared zero-based triangle indices with shape ``(T, 3)``.
    alignment : AlignedFace
        Transform from the model crop to the original target frame.
    image_shape : tuple[int, ...]
        Target image shape beginning with height and width.
    occlusion : numpy.ndarray or None, optional
        Target protection alpha. Positive samples are excluded.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Target coverage, reconstructed coverage, the target XY remap, and a
        mask of correspondences that are in-frame and visible in both meshes.
    """
    shape = image_shape[:2]
    affine = alignment.crop_to_image[:2]
    target_xy = target['screen_vertices'] @ affine[:, :2].T + affine[:, 2]
    mixed_xy = mixed['screen_vertices'] @ affine[:, :2].T + affine[:, 2]
    target_z = target['camera_vertices'][:, 2].astype(np.float64)
    mixed_z = mixed['camera_vertices'][:, 2].astype(np.float64)

    return rasterize_perspective_correspondence(
        target_xy, target_z, mixed_xy, mixed_z, triangles, shape,
        depth_tolerance=0.025, protection=occlusion,
    )


def reproject_face_texture(
    target_rgb: np.ndarray,
    mixed_mask: np.ndarray,
    sample_xy: np.ndarray,
    valid: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Sample target RGB at the corresponding locations on the mixed mesh.

    Pixels with no visible match retain the target RGB at their destination.
    The returned mask follows the mixed geometry for background warping.
    """
    color = sample_texture(
        target_rgb, sample_xy, mixed_mask, valid=valid, fallback=target_rgb,
    )
    return {'mask': mixed_mask, 'color': color}


def reconstruction_to_image(
    raster: dict[str, np.ndarray],
    alignment: AlignedFace,
    shape: tuple,
) -> dict[str, np.ndarray]:
    """
    Resample a face raster into its original image coordinates.

    Inference sees a 224-pixel aligned crop, while rasterization may use a
    different resolution. Combine that resolution ratio with the alignment
    transform to sample the raster for every destination pixel in the full
    image. The resulting color and mask share the target image's coordinate
    frame and can therefore be used directly for composition.

    Sample the RGB fields and the visibility mask with the same affine
    transform and linear interpolation. Convert the resampled mask coverage
    back to a boolean mask by requiring at least half coverage.

    Parameters
    ----------
    raster : dict[str, numpy.ndarray]
        Square crop raster from :func:`render_reconstruction` containing
        ``mask`` and any requested ``color`` or ``shape`` fields.
    alignment : AlignedFace
        Target or source crop transform used for reconstruction.
    shape : tuple[int, ...]
        Destination image shape, beginning with height and width.

    Returns
    -------
    dict[str, numpy.ndarray]
        Full-image boolean ``mask`` with shape ``(H, W)`` and the available
        uint8 RGB fields with shape ``(H, W, 3)``. A visibility-only input
        yields a dictionary containing just ``mask``.
    """
    height, width = shape[:2]
    # OpenCV's inverse-map mode expects destination-to-source coordinates:
    # original image -> 224 crop -> raster. Scaling the whole affine matrix
    # also scales its translation into raster pixels.
    matrix = alignment.image_to_crop[:2] * (raster['mask'].shape[0] / 224.0)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP

    output = {
        name: cv2.warpAffine(
            raster[name],
            matrix,
            (width, height),
            flags=flags,
        )
        for name in ('color', 'shape')
        if name in raster
    }

    # Sample the mask with exactly the same transform and interpolation as
    # the RGB fields, then threshold its 0..255 coverage back to boolean.
    # This keeps the inserted face and its support aligned at the boundary.
    mask = cv2.warpAffine(
        raster['mask'].astype(np.uint8) * 255,
        matrix,
        (width, height),
        flags=flags,
    )

    output['mask'] = mask >= 128

    return output


@dataclass(frozen=True)
class MouthPatch:
    """Reprojected RGB and fractional coverage in a target-frame mouth crop."""

    region: tuple[slice, slice]
    color: np.ndarray
    alpha: np.ndarray


def mouth_boundary(triangles: np.ndarray) -> np.ndarray | None:
    """
    Trace the inner lip loop via mesh edges incident to one triangle.

    Return ordered vertex indices in the official 3DDFA-V3 topology, or
    None when the known lip vertex does not belong to a closed boundary.
    """
    edges = np.concatenate((
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ))
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    neighbors = {}
    for first, second in unique[counts == 1]:
        neighbors.setdefault(first, []).append(second)
        neighbors.setdefault(second, []).append(first)

    start = _MOUTH_BOUNDARY_VERTEX
    boundary = [start]
    previous, current = None, start
    while len(neighbors.get(current, ())) == 2:
        first, second = neighbors[current]
        following = second if first == previous else first
        if following == start:
            return np.asarray(boundary) if len(boundary) >= 3 else None
        if following in boundary:
            break
        boundary.append(following)
        previous, current = current, following
    return None


def _mouth_cylinder(
    decoded: dict[str, np.ndarray],
    boundary: np.ndarray,
    sections: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Project a vertical cylinder segment anchored behind the upper lip."""
    canonical = decoded['canonical_vertices'].astype(np.float64)
    camera = decoded['camera_vertices'].astype(np.float64)
    rim = canonical[boundary]
    width = np.ptp(rim[:, 0])
    if width <= 1e-6:
        return None

    center_x = (
        canonical[_MOUTH_MIDLINE_VERTEX, 0]
        if len(canonical) == _FACE_VERTEX_COUNT else 0.0
    )
    center_rim = rim[np.abs(rim[:, 0] - center_x) <= 0.25 * width]
    if not len(center_rim):
        center_rim = rim

    # Use the upper half of the central lip rim to locate the arc. Width
    # sets the radius and height, so lowering the jaw can reveal more of
    # the surface without pulling the texture down with it.
    upper = center_rim[center_rim[:, 1] >= np.median(center_rim[:, 1])]
    anchor_y = np.median(upper[:, 1])
    anchor_z = np.median(upper[:, 2]) - 0.08 * width
    radius = 0.9 * width
    x = sections * width
    z = anchor_z - (radius - np.sqrt(radius**2 - x**2))
    top = np.column_stack((center_x + x, np.full_like(x, anchor_y + 0.30 * width), z))
    bottom = top.copy()
    bottom[:, 1] = anchor_y - 0.85 * width
    cylinder = np.vstack((top, bottom))

    # Recover the pose and effective projection from the decoded vertices.
    # The latter includes any screen-space face scale correction already
    # applied about the eyes in the destination mesh.
    pose, _, rank, _ = np.linalg.lstsq(
        np.column_stack((canonical, np.ones(len(canonical)))), camera, rcond=None,
    )
    if rank < 4:
        return None
    points = cylinder @ pose[:3] + pose[3]
    depth = points[:, 2]
    if np.any(depth <= 0):
        return None

    rays = camera[:, :2] / camera[:, 2, None]
    projection, _, rank, _ = np.linalg.lstsq(
        np.column_stack((rays, np.ones(len(rays)))), decoded['screen_vertices'], rcond=None,
    )
    if rank < 3:
        return None
    xy = (points[:, :2] / depth[:, None]) @ projection[:2] + projection[2]
    return xy, depth


def _mouth_region(xy: np.ndarray, shape: tuple[int, ...]) -> tuple[slice, slice]:
    bound = shape[:2][::-1]
    low = np.clip(np.floor(xy.min(axis=0)).astype(int) - 2, 0, bound)
    high = np.clip(np.ceil(xy.max(axis=0)).astype(int) + 3, 0, bound)
    return slice(low[1], high[1]), slice(low[0], high[0])


def _fit_mouth_coordinates(
    source: np.ndarray, destination: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the source aperture around its face midline and upper lip in UV."""
    bounds = []
    for coordinates in (source, destination):
        left, right = np.percentile(coordinates[:, 0], [1, 99])
        center = np.abs(coordinates[:, 0]) <= 0.25 * max(abs(left), abs(right))
        upper = np.percentile(coordinates[center, 1] if center.any() else coordinates[:, 1], 2)
        lower = np.percentile(coordinates[:, 1], 99)
        bounds.append((left, right, upper, lower))

    left, right, top, bottom = bounds[0]
    target_left, target_right, target_top, target_bottom = bounds[1]
    if min(-left, right, bottom - top, -target_left, target_right, target_bottom - target_top) <= 1e-5:
        return np.ones(2), np.zeros(2)

    # Keep U=0 fixed on the facial midline. One horizontal scale covers both
    # sides without shearing an asymmetric grin. Limit the relative vertical
    # stretch, then add a small margin under the destination lip contour.
    horizontal = np.clip(max(target_left / left, target_right / right), 0.85, 1.25)
    vertical = np.clip(
        (target_bottom - target_top) / (bottom - top),
        0.90 * horizontal, 1.25 * horizontal,
    )
    scale = np.array([horizontal, vertical]) * 1.03
    offset = np.array([0.0, target_top - 0.015 * (target_bottom - target_top) - top * scale[1]])
    return scale, offset


def reproject_mouth_opening(
    donor_rgb: np.ndarray,
    donor: dict[str, np.ndarray],
    donor_alignment: AlignedFace,
    mixed: dict[str, np.ndarray],
    target_alignment: AlignedFace,
    triangles: np.ndarray,
    boundary: np.ndarray,
    openings: np.ndarray,
    *,
    donor_occlusion: np.ndarray | None = None,
) -> MouthPatch | None:
    """
    Reproject visible donor RGB between matching intraoral cylinders.

    Build a cylinder segment behind the lips in each mesh's head frame.
    The mouth width sets its size, and the face midline sets its center.
    Measure both apertures on the cylinder and fit the donor texture about
    that center and the upper lip. Both lip openings clip the cylinder.

    Parameters
    ----------
    donor_rgb : numpy.ndarray
        Original donor image as uint8 RGB.
    donor, mixed : dict[str, numpy.ndarray]
        Decoded meshes containing canonical, camera, and screen vertices.
        They share the same vertex order and triangle topology.
    donor_alignment, target_alignment : AlignedFace
        Transforms from each mesh's model crop to its original image frame.
    triangles : numpy.ndarray
        Connectivity used to rasterize the donor face.
    boundary : numpy.ndarray
        Ordered indices of the shared inner lip loop.
    openings : numpy.ndarray
        Boolean mask of enclosed openings in the target frame.
    donor_occlusion : numpy.ndarray or None, optional
        Donor-frame mask. Positive values exclude samples from the aperture.

    Returns
    -------
    MouthPatch or None
        Cropped RGB and coverage in target coordinates, or None when
        either mouth opening supplies no usable correspondence.

    Notes
    -----
    The cylinder is a proxy for the visible teeth and tongue. Unobserved
    regions of the destination aperture use a shadow color from the donor.
    """
    donor_affine = donor_alignment.crop_to_image[:2]
    donor_xy = donor['screen_vertices'] @ donor_affine[:, :2].T + donor_affine[:, 2]
    donor_depth = donor['camera_vertices'][:, 2].astype(np.float64)
    affine = target_alignment.crop_to_image[:2]
    mixed_xy = mixed['screen_vertices'] @ affine[:, :2].T + affine[:, 2]
    dest_region = _mouth_region(mixed_xy[boundary], openings.shape)
    dest_openings = openings[dest_region]
    source_region = _mouth_region(donor_xy[boundary], donor_rgb.shape)
    source = donor_rgb[source_region]
    if not dest_openings.any() or not source.size:
        return None

    source_offset = np.array([source_region[1].start, source_region[0].start])
    dest_offset = np.array([dest_region[1].start, dest_region[0].start])
    depth, _ = rasterize_mesh(
        donor_xy - source_offset, donor_depth, triangles, source.shape[:2],
        perspective=True,
    )
    coverage = np.isfinite(depth)
    source_opening = fill_enclosed_holes(coverage) & ~coverage
    aperture = source_opening
    if donor_occlusion is not None:
        aperture = aperture & (donor_occlusion[source_region] == 0)
    if not aperture.any():
        return None

    sections = np.linspace(-0.65, 0.65, 25)
    source_surface = _mouth_cylinder(donor, boundary, sections)
    dest_surface = _mouth_cylinder(mixed, boundary, sections)
    if source_surface is None or dest_surface is None:
        return None
    source_xy, source_z = source_surface
    dest_xy, dest_z = dest_surface
    source_xy = source_xy @ donor_affine[:, :2].T + donor_affine[:, 2] - source_offset
    dest_xy = dest_xy @ affine[:, :2].T + affine[:, 2] - dest_offset
    strand = np.arange(len(sections) - 1)
    lower = strand + len(sections)
    cylinder_triangles = np.vstack((
        np.column_stack((strand, strand + 1, lower)),
        np.column_stack((strand + 1, lower + 1, lower)),
    ))
    uv = np.column_stack((np.tile(sections, 2), np.repeat([0., 1.], len(sections))))
    source_depth, source_uv = rasterize_mesh(
        source_xy, source_z, cylinder_triangles, source.shape[:2], uv, perspective=True,
    )
    depth, dest_uv = rasterize_mesh(
        dest_xy, dest_z, cylinder_triangles, dest_openings.shape,
        uv, perspective=True,
    )
    source_visible = source_opening & np.isfinite(source_depth)
    valid = dest_openings & np.isfinite(depth)
    if not source_visible.any() or not valid.any():
        return None

    scale, offset = _fit_mouth_coordinates(source_uv[source_visible], dest_uv[valid])
    donor_uv = (dest_uv[valid] - offset) / scale
    u, v = donor_uv.T
    inside = (u >= sections[0]) & (u <= sections[-1]) & (v >= 0) & (v <= 1)
    valid[valid] = inside
    if not valid.any():
        return None
    u, v = donor_uv[inside].T

    # Recover the donor projection at the adjusted cylinder coordinates.
    # Each strip has parallel vertical edges, so bilinear interpolation
    # in homogeneous coordinates evaluates the same surface as its triangles.
    column = np.interp(u, sections, np.arange(len(sections)))
    left = np.minimum(column.astype(int), len(sections) - 2)
    fraction = (column - left)[:, None]
    homogeneous = np.column_stack((source_xy * source_z[:, None], source_z))
    top = homogeneous[left] * (1 - fraction) + homogeneous[left + 1] * fraction
    lower = left + len(sections)
    bottom = homogeneous[lower] * (1 - fraction) + homogeneous[lower + 1] * fraction
    projected = top * (1 - v[:, None]) + bottom * v[:, None]

    sample_xy = np.full((*dest_openings.shape, 2), -1, dtype=np.float32)
    sample_xy[valid] = projected[:, :2] / projected[:, 2, None]

    # A strongly oblique view can expose two depths on the arc at one pixel.
    # Sample the donor's nearest surface so a hidden side cannot borrow it.
    nearest = cv2.remap(source_depth.astype(np.float32), sample_xy, None, cv2.INTER_NEAREST)
    valid[valid] = projected[:, 2] <= nearest[valid] * 1.002

    # Premultiply before sampling to keep donor lips and skin out of the
    # bilinear taps along the aperture boundary.
    texture = np.dstack((source * aperture[..., None], aperture)).astype(np.float32)
    sampled = cv2.remap(texture, sample_xy, None, cv2.INTER_LINEAR)
    valid &= sampled[..., 3] > 0
    if not valid.any():
        return None

    color = np.zeros((*dest_openings.shape, 3), dtype=np.uint8)
    color[valid] = np.rint(sampled[valid, :3] / sampled[valid, 3, None]).astype(np.uint8)
    alpha = np.where(valid, sampled[..., 3], 0)
    return MouthPatch(dest_region, color, alpha)


def compose_reconstructed_face(
    target: np.ndarray,
    original_mask: np.ndarray,
    inserted: dict[str, np.ndarray],
    *,
    mouth_patch: MouthPatch | None = None,
    occlusion_mask: np.ndarray | None = None,
    occlusion_threshold: float = 0.0,
    collect_diagnostics: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Warp the target and composite a transferred face in the full-image frame.

    Map the original face silhouette beneath the eroded insertion silhouette.
    For each ray, use the farthest original intersection and the nearest
    eroded-destination intersection, including on concave contours. The rays
    start at the mask union's centroid, which must lie inside the original and
    eroded insertion masks. A cubic transition brings displacement and its
    radial derivative to zero at a fixed contour outside both silhouettes.

    Close enclosed openings in both silhouettes before warping. Match mouth
    highlights to the reconstructed skin, then composite the patch beneath
    the rendered lips. Fill missing samples beside the patch with a shadow
    color derived from the mouth texture. Feather along the exterior
    silhouette, then restore protected pixels using occlusion alpha.

    Parameters
    ----------
    target : numpy.ndarray
        Original uint8 RGB target image with shape ``(H, W, 3)``.
    original_mask : numpy.ndarray
        Boolean target reconstruction mask with shape ``(H, W)``.
    inserted : dict[str, numpy.ndarray]
        Mixed reconstruction in the target frame. Supply uint8 ``color`` with
        shape ``(H, W, 3)`` and boolean ``mask`` with shape ``(H, W)``.
    mouth_patch : MouthPatch or None, optional
        Donor RGB and coverage placed beneath the face in enclosed openings.
    occlusion_mask : numpy.ndarray or None, optional
        Float ``(H, W)`` protection alpha in ``[0, 1]``, aligned with the target.
        White restores the original, black permits changes, and gray blends
        proportionally. Boolean masks are also accepted. Default is ``None``.
    occlusion_threshold : float, optional
        A ray is blocked when the protection value at its eroded-destination
        intersection exceeds this threshold in ``[0, 1]``. Default is ``0.0``.
        A value of ``1.0`` permits every ray. The final blend uses the original
        protection values.
    collect_diagnostics : bool, optional
        Compute displacement and radial Jacobian statistics for the warp.
        Default is ``True``.

    Returns
    -------
    composite : numpy.ndarray
        Full-image uint8 RGB composite with shape ``(H, W, 3)``.
    metadata : dict
        Erosion and feather radii in pixels, plus ``warp`` diagnostics when
        enabled.

    Raises
    ------
    RuntimeError
        If either reconstruction mask contains no visible face.
    ValueError
        If the shared center is outside either face mask after erosion, a mask
        lacks a single valid external contour, a ray has no intersection, or
        the mask size, threshold or protection values are invalid.

    """
    if not np.isfinite(occlusion_threshold) or not 0.0 <= occlusion_threshold <= 1.0:
        raise ValueError('occlusion_threshold must be finite and in [0, 1]')

    occlusion = None

    if occlusion_mask is not None:
        occlusion = np.asarray(occlusion_mask, dtype=np.float32)

        if occlusion.shape != target.shape[:2]:
            raise ValueError(
                'Occlusion mask must match the target height and width'
            )

        if (
            not np.all(np.isfinite(occlusion))
            or np.any((occlusion < 0) | (occlusion > 1))
        ):
            raise ValueError(
                'Occlusion mask values must be finite and in [0, 1]'
            )

    mesh_mask = inserted['mask']

    if not np.any(mesh_mask) or not np.any(original_mask):
        raise RuntimeError('Reconstruction render contains no visible face')

    # Warp the silhouettes as solid shapes. In particular, an opening should
    # not create an extra edge during destination erosion or feathering.
    original_mask = fill_enclosed_holes(original_mask)
    insert_mask = fill_enclosed_holes(mesh_mask)
    y, x = np.nonzero(original_mask | insert_mask)
    span = float(max(np.ptp(x), np.ptp(y), 1))

    # Feathering controls alpha only. The small fixed destination erosion
    # controls how far the original silhouette retreats under the new face.
    feather_radius = max(
        MIN_FEATHER_RADIUS_PX,
        int(round(span * FEATHER_RADIUS_FRACTION)),
    )

    # RGB is sampled in one pass; geometry and blend weights depend only on
    # masks, so they are computed once and shared by all three channels.
    warped, _, parameters = warp_face_background(
        target,
        original_mask,
        insert_mask,
        face_span=span,
        erosion_radius=INSERT_EROSION_RADIUS_PX,
        occlusion_mask=None if occlusion is None else occlusion > occlusion_threshold,
        collect_diagnostics=collect_diagnostics,
    )

    openings = insert_mask & ~mesh_mask
    face = inserted['color']

    if openings.any():
        face = face.copy()
        face[openings] = _FACE_OPENING_GRAY
        if mouth_patch is not None:
            visible = (mouth_patch.alpha > 0) & openings[mouth_patch.region]
            if visible.any():
                colors = mouth_patch.color[visible]
                alpha = mouth_patch.alpha[visible, None]
                lit = match_mouth_highlights(
                    colors, face, mesh_mask, mouth_patch.region, occlusion=occlusion,
                )
                # The aperture can extend beyond the patch crop. Fill only
                # components reached by the mouth, keeping other holes separate.
                _, labels = cv2.connectedComponents(openings.astype(np.uint8), connectivity=4)
                mouth_labels = np.unique(labels[mouth_patch.region][visible])
                covered = alpha[:, 0] >= 0.9
                cavity = mouth_cavity_color(colors[covered] if covered.any() else colors)
                face[np.isin(labels, mouth_labels)] = cavity
                face[mouth_patch.region][visible] = np.rint(
                    lit * alpha + cavity * (1 - alpha),
                ).astype(np.uint8)

    composed, _ = composite_face(
        warped,
        face,
        insert_mask,
        feather_radius=feather_radius,
    )

    return restore_face_occlusion(target, composed, occlusion), {
        'erosion_radius': INSERT_EROSION_RADIUS_PX,
        'feather_radius': feather_radius,
        'warp': parameters,
    }
