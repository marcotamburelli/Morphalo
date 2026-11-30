"""
Align MediaPipe face landmarks and reproject facial appearance.

Normalize source views into a common landmark frame before fusing their
relative depth. The resulting geometry can be aligned to a target image and
used to build a silhouette, reproject the target's RGB pixels, or inspect the
alignment with a diagnostic overlay.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from morphalo.nodes.rendering.rasterize import rasterize_mask
from morphalo.nodes.rendering.reproject import (
    displacement_to_coordinates, fill_enclosed_holes, interpolate_displacement_holes,
    rasterize_displacement, sample_texture,
)


def _estimate_landmark_similarity(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
) -> np.ndarray:
    """
    Estimate a 3D similarity transform between corresponding landmarks.

    Fit corresponding points by least squares using translation, uniform
    scale, and a proper 3D rotation. These operations preserve the relative
    shape and expression of the source landmarks.

    Parameters
    ----------
    source_xyz : numpy.ndarray
        Source XYZ coordinates of shape ``(N, 3)`` in the source frame.
    target_xyz : numpy.ndarray
        Target XYZ coordinates of shape ``(N, 3)``, with rows in the same
        landmark order as the source.

    Returns
    -------
    numpy.ndarray
        Float32 homogeneous matrix of shape ``(4, 4)`` mapping source
        points to the target frame. Its upper-left block contains the scaled
        rotation, and its last column contains the translation.

    Raises
    ------
    ValueError
        If the landmark arrays have incompatible shapes.
    RuntimeError
        If the source geometry is degenerate or the transform is not finite.
    """
    source = np.asarray(source_xyz, dtype=np.float64)
    target = np.asarray(target_xyz, dtype=np.float64)

    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(
            'Source and target landmarks must have matching (N, 3) shapes'
        )

    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    source_variance = np.mean(np.sum(source_centered ** 2, axis=1))

    if source_variance <= np.finfo(np.float64).eps:
        raise RuntimeError(
            'Could not estimate transform from degenerate landmarks')

    covariance = target_centered.T @ source_centered / source.shape[0]
    left, singular_values, right_t = np.linalg.svd(covariance)
    orientation = np.ones(3, dtype=np.float64)

    if np.linalg.det(left @ right_t) < 0:
        orientation[-1] = -1.0

    rotation = left @ np.diag(orientation) @ right_t
    scale = float(np.dot(singular_values, orientation) / source_variance)
    translation = target_center - scale * (rotation @ source_center)

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation

    if not np.all(np.isfinite(matrix)):
        raise RuntimeError('Could not estimate a finite landmark transform')

    return matrix.astype(np.float32)


def _transform_landmarks(
    landmarks_xyz: np.ndarray,
    matrix: np.ndarray,
) -> np.ndarray:
    """
    Apply a homogeneous 3D transform to a landmark set.

    Parameters
    ----------
    landmarks_xyz : numpy.ndarray
        Pixel-equivalent landmarks with shape ``(N, 3)``.
    matrix : numpy.ndarray
        Affine homogeneous transform of shape ``(4, 4)`` following the
        column-vector convention. Each point is augmented with a final
        coordinate of one before multiplication.

    Returns
    -------
    numpy.ndarray
        Transformed float32 landmarks of shape ``(N, 3)`` in the matrix's
        destination frame.

    Raises
    ------
    ValueError
        If the landmarks or matrix have an incompatible shape.
    """
    landmarks = np.asarray(landmarks_xyz, dtype=np.float32)
    transform = np.asarray(matrix, dtype=np.float32)

    if landmarks.ndim != 2 or landmarks.shape[1] != 3:
        raise ValueError('Landmarks must have shape (N, 3)')

    if transform.shape != (4, 4):
        raise ValueError('Transform must have shape (4, 4)')

    homogeneous = np.column_stack(
        (landmarks, np.ones(landmarks.shape[0], dtype=np.float32))
    )
    transformed = homogeneous @ transform.T

    return transformed[:, :3]


def yaw_degrees_from_transform(matrix: np.ndarray) -> float:
    """
    Extract signed yaw from a MediaPipe facial transformation matrix.

    Recover the nearest proper rotation from the matrix's upper-left block,
    then measure the angle of its transformed positive Z axis in the XZ
    plane. A positive angle turns that axis toward positive X.

    Parameters
    ----------
    matrix : numpy.ndarray
        MediaPipe facial transformation matrix of shape ``(4, 4)``, mapping
        the canonical face into the observed face frame.

    Returns
    -------
    float
        Signed yaw angle in degrees in the range ``[-180, 180]``.

    Raises
    ------
    ValueError
        If the matrix does not have shape ``(4, 4)``.
    RuntimeError
        If the derived yaw is nonfinite.
    numpy.linalg.LinAlgError
        If the matrix's linear block cannot be decomposed.
    """
    transform = np.asarray(matrix, dtype=np.float64)

    if transform.shape != (4, 4):
        raise ValueError('Face transform must have shape (4, 4)')

    left, _, right_t = np.linalg.svd(transform[:3, :3])
    rotation = left @ right_t

    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1.0
        rotation = left @ right_t

    yaw = np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2]))

    if not np.isfinite(yaw):
        raise RuntimeError('Could not derive yaw from face transform')

    return float(yaw)


def _depth_yaw_weight(yaw_deg: float) -> float:
    """
    Assign a depth fusion weight from the source view's absolute yaw.

    The weighting favors moderately oblique views. It peaks at 60 degrees
    and becomes zero at 80 degrees and beyond.
    Between those cutoffs the weight decreases with angle. Below 60 degrees
    it increases with angle. Both branches use a floor of 0.1.

    Parameters
    ----------
    yaw_deg : float
        Signed yaw in degrees. Only its magnitude affects the weight.

    Returns
    -------
    float
        Relative depth weight in ``[0, 1]``.
    """
    yaw = abs(float(yaw_deg))

    if yaw >= 80.0:
        return 0.0

    if yaw <= 60.0:
        return max(0.1, yaw / 60.0)

    return max(0.1, (80.0 - yaw) / 20.0)


def fuse_source_landmarks(
    source_landmarks: list[np.ndarray],
    source_yaws: list[float],
) -> tuple[np.ndarray, list[np.ndarray], int, list[float]]:
    """
    Normalize source faces to the most frontal view and fuse their depth.

    Choose the view with the smallest absolute yaw as the reference frame.
    Fit a 3D similarity transform from each other view into that frame.
    Keep X/Y from the reference view and average the aligned Z coordinates
    using the original views' yaw weights.

    Parameters
    ----------
    source_landmarks : list[numpy.ndarray]
        Nonempty list of source XYZ landmark sets in their own image frames.
        Each set has shape ``(N, 3)`` and follows the same landmark order.
    source_yaws : list[float]
        Signed yaw in degrees for each source view, in the same order.

    Returns
    -------
    fused : numpy.ndarray
        Float32 XYZ landmarks of shape ``(N, 3)`` in the reference frame.
        The reference view supplies Z when it is the only view or when
        the sum of the depth weights is zero.
    normalized : list[numpy.ndarray]
        Float32 landmark sets aligned to the reference frame, in source order.
    base_index : int
        Zero-based index of the reference view in the input list. Ties use
        the earliest view.
    weights : list[float]
        Relative depth weights in source order, before normalization.

    Raises
    ------
    ValueError
        If there are no source views, the input lists have different lengths,
        or the landmark sets have different shapes.
    RuntimeError
        If a source view has degenerate landmarks or its alignment is nonfinite.
    """
    if not source_landmarks:
        raise ValueError('At least one source landmark set is required')

    if len(source_landmarks) != len(source_yaws):
        raise ValueError(
            'Source landmarks and yaw lists must have equal length')

    shapes = {np.asarray(points).shape for points in source_landmarks}

    if len(shapes) != 1:
        raise ValueError('All source landmark sets must have matching shapes')

    base_index = int(np.argmin(np.abs(np.asarray(source_yaws))))
    base_xyz = np.asarray(source_landmarks[base_index], dtype=np.float32)
    normalized = []

    for index, landmarks in enumerate(source_landmarks):
        points = np.asarray(landmarks, dtype=np.float32)

        if index == base_index:
            normalized.append(points.copy())
            continue

        to_base = _estimate_landmark_similarity(points, base_xyz)
        normalized.append(_transform_landmarks(points, to_base))

    weights = [_depth_yaw_weight(yaw) for yaw in source_yaws]
    fused = base_xyz.copy()

    # TODO: Fuse X/Y across low-yaw views, weighting their reliability by pitch.
    if len(normalized) > 1 and sum(weights) > 0.0:
        depth_values = np.stack([points[:, 2] for points in normalized])
        fused[:, 2] = np.average(depth_values, axis=0, weights=weights)

    return fused, normalized, base_index, weights


def _draw_landmarks(
    image_rgb: np.ndarray,
    landmarks_xy: np.ndarray,
    *,
    color: Tuple[int, int, int],
) -> np.ndarray:
    """
    Draw visible landmark points on an RGB image copy.

    Round landmark positions to the nearest pixels and draw antialiased
    circles centered within the image. The circle radius scales with the
    shorter image dimension and is at least one pixel.

    Parameters
    ----------
    image_rgb : numpy.ndarray
        Background image with shape ``(H, W, 3)``.
    landmarks_xy : numpy.ndarray
        X/Y landmarks of shape ``(N, 2)`` in the background image's frame.
    color : tuple[int, int, int]
        RGB point color.

    Returns
    -------
    numpy.ndarray
        RGB image containing the landmark overlay.
    """
    import cv2

    output = image_rgb.copy()
    height, width = output.shape[:2]
    radius = max(1, int(round(min(height, width) / 512.0)))

    for x, y in np.asarray(landmarks_xy, dtype=np.float32):
        px = int(round(float(x)))
        py = int(round(float(y)))

        if 0 <= px < width and 0 <= py < height:
            cv2.circle(output, (px, py), radius, color, -1, cv2.LINE_AA)

    return output


def draw_geometry_alignment(
    image_rgb: np.ndarray,
    target_xy: np.ndarray,
    synthetic_xy: np.ndarray,
    target_mask: np.ndarray,
    synthetic_mask: np.ndarray,
) -> np.ndarray:
    """
    Compare target and transferred facial geometry in a diagnostic image.

    Draw target landmarks in cyan and transferred landmarks in magenta.
    Overlay the external contours of the target mask in green and the
    transferred mask in red. All geometry uses the background image frame.

    Parameters
    ----------
    image_rgb : numpy.ndarray
        Background RGB image of shape ``(H, W, 3)``.
    target_xy, synthetic_xy : numpy.ndarray
        X/Y landmarks of shape ``(N, 2)`` for the target and transferred
        faces, respectively, in image pixels.
    target_mask, synthetic_mask : numpy.ndarray
        Face coverage masks of shape ``(H, W)``. Values are converted to
        boolean before finding the contours.

    Returns
    -------
    numpy.ndarray
        RGB copy of the background image with landmarks and contours overlaid.

    Raises
    ------
    ValueError
        If either mask has dimensions different from the background image.
    """
    import cv2

    target = np.asarray(target_mask, dtype=bool)
    synthetic = np.asarray(synthetic_mask, dtype=bool)

    if target.shape != image_rgb.shape[:2] or synthetic.shape != target.shape:
        raise ValueError('Geometry masks must match the debug image')

    output = _draw_landmarks(
        image_rgb,
        target_xy,
        color=(0, 255, 255),
    )
    output = _draw_landmarks(
        output,
        synthetic_xy,
        color=(255, 0, 255),
    )
    target_contours, _ = cv2.findContours(
        target.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    synthetic_contours, _ = cv2.findContours(
        synthetic.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    thickness = max(1, int(round(min(output.shape[:2]) / 512.0)))
    cv2.drawContours(
        output,
        target_contours,
        -1,
        (0, 255, 0),
        thickness,
        cv2.LINE_AA,
    )
    cv2.drawContours(
        output,
        synthetic_contours,
        -1,
        (255, 64, 64),
        thickness,
        cv2.LINE_AA,
    )

    return output


def _mediapipe_face_triangles() -> list[tuple[int, int, int]]:
    """
    Decode triangle indices from MediaPipe's facial tessellation.

    The tessellation stores each triangle as three consecutive edges.
    Collect the distinct landmark indices in each group, in edge traversal
    order, and keep groups with exactly three distinct vertices.

    Returns
    -------
    list[tuple[int, int, int]]
        Zero-based landmark index triples in MediaPipe tessellation order.
    """
    import mediapipe as mp

    connections = (
        mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    )
    triangles = []

    # MediaPipe stores every triangle as three consecutive closed edges. Use
    # the unique vertices rather than depending on a particular edge winding.
    for offset in range(0, len(connections), 3):
        edges = connections[offset:offset + 3]
        vertices = []

        for edge in edges:
            for vertex in (int(edge.start), int(edge.end)):
                if vertex not in vertices:
                    vertices.append(vertex)

        if len(vertices) == 3:
            triangles.append(tuple(vertices))

    return triangles


def face_mesh_mask(
    image_shape: tuple[int, ...],
    landmarks_xy: np.ndarray,
    *,
    triangles: Optional[list[tuple[int, int, int]]] = None,
) -> np.ndarray:
    """
    Rasterize the facial silhouette and fill enclosed mesh openings.

    Use the projected X/Y triangles to determine coverage. Fill enclosed
    gaps such as the eye and mouth openings in the default tessellation so
    the mask describes the entire face region for compositing.

    Parameters
    ----------
    image_shape : tuple[int, ...]
        Image shape beginning with height and width.
    landmarks_xy : numpy.ndarray
        Projected landmarks in image pixels, with shape ``(N, 2)`` or
        ``(N, 3)``. Only the first two coordinates contribute to coverage.
    triangles : list[tuple[int, int, int]] or None, optional
        Zero-based indices into the landmark array. Defaults to the
        MediaPipe facial tessellation.

    Returns
    -------
    numpy.ndarray
        Boolean silhouette of shape ``(H, W)``, including enclosed openings.

    Raises
    ------
    ValueError
        If landmarks are not a two-dimensional array with two or three columns.
    """
    points = np.asarray(landmarks_xy, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError('Face landmarks must have shape (N, 2) or (N, 3)')

    mesh_triangles = (
        _mediapipe_face_triangles() if triangles is None else triangles
    )
    coverage = rasterize_mask(points[:, :2], mesh_triangles, image_shape[:2])

    # Eyes and lips are intentional openings in the MediaPipe tessellation,
    # but face replacement needs one continuous region enclosing the complete
    # projected facial surface.
    return fill_enclosed_holes(coverage)


def reproject_face_rgb(
    target_rgb: np.ndarray,
    target_xyz: np.ndarray,
    transferred_xyz: np.ndarray,
    *,
    triangles: list[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reproject target RGB pixels onto a transferred MediaPipe face mesh.

    Interpolate the destination-to-target displacement with screen-space
    barycentric weights. At overlaps, the smallest interpolated destination
    depth selects the visible triangle. Fill the displacement in enclosed
    openings so eyes and the inside of the mouth also sample the target
    image. RGB sampling is bilinear and extends the nearest image edge
    for positions outside the frame.

    Parameters
    ----------
    target_rgb : numpy.ndarray
        Target RGB image with shape ``(H, W, 3)`` and dtype ``uint8``.
    target_xyz : numpy.ndarray
        Finite landmarks of the original target face, of shape ``(N, 3)``.
        Texture sampling uses their X/Y coordinates in target image pixels.
    transferred_xyz : numpy.ndarray
        Transferred facial geometry of shape ``(N, 3)``, in the same landmark
        order and image frame. X/Y give destination positions and smaller
        relative Z indicates a closer surface.
    triangles : list[tuple[int, int, int]] or None, optional
        Vertex indices for each triangle. By default, use the MediaPipe facial
        tessellation.

    Returns
    -------
    rgb : numpy.ndarray
        Reprojected RGB in the target image frame. Pixels outside the mask
        are black.
    mask : numpy.ndarray
        Boolean coverage with shape ``(H, W)``, including enclosed openings.

    Raises
    ------
    ValueError
        If the landmark arrays have different shapes, are empty, or contain
        nonfinite coordinates.
    """
    target = np.asarray(target_xyz, dtype=np.float32)
    points = np.asarray(transferred_xyz, dtype=np.float32)

    if (
        target.shape != points.shape
        or points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(target).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            'Face reprojection requires matching finite (N, 3) landmarks')

    mesh_triangles = _mediapipe_face_triangles() if triangles is None else triangles
    coverage, displacement = rasterize_displacement(
        target[:, :2], points[:, :2], points[:, 2],
        mesh_triangles, target_rgb.shape[:2],
    )
    # The MediaPipe tessellation leaves eye and mouth openings.
    mask = fill_enclosed_holes(coverage)
    displacement = interpolate_displacement_holes(
        displacement=displacement,
        holes=mask & ~coverage
    )
    face = sample_texture(
        target_rgb,
        displacement_to_coordinates(displacement),
        mask
    )

    return face, mask
