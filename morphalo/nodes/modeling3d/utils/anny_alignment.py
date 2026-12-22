"""Estimate a uniform observation scale and an initial Anny root displacement."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from morphalo.nodes.preprocess.utils.mask_geometry import largest_inscribed_rectangle
from morphalo.nodes.rendering.rasterize import rasterize_mesh

from .anny_body_fitting import estimate_pointmap_camera
from .anny_model import AnnyCamera


@dataclass
class SurfaceAlignment:
    """Pre-fit camera and diagnostics for one observed crop.

    Attributes
    ----------
    camera : AnnyCamera
        Full-frame observation intrinsics and translated mannequin root.
    scale : float
        Multiplier converting observed XYZ to Anny units about the camera.
    diagnostics : dict
        JSON-compatible measurements, including the original comparison
        rectangle in full-frame pixels and the residual before optimization.
    """

    camera: AnnyCamera
    scale: float
    diagnostics: dict


def align_surfaces(
    xyz: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    pointmap: np.ndarray,
    subject_mask: np.ndarray,
    *,
    initial_camera: AnnyCamera,
    bbox: tuple[int, int, int, int],
    torso_xy: np.ndarray | None = None,
) -> SurfaceAlignment:
    """
    Register the preliminary visible mesh to a dense camera-space pointmap.

    Parameters
    ----------
    xyz, uv : np.ndarray
        Preliminary camera coordinates (V, 3) in Anny units and matching
        full-frame pixels (V, 2) projected with the landmark camera.
    faces : np.ndarray
        Triangular vertex indices (F, 3).
    pointmap, subject_mask : np.ndarray
        Observed crop XYZ (H, W, 3) and registered foreground mask (H, W).
        Both surfaces use X right, Y down and Z forward.
    initial_camera : AnnyCamera
        Landmark camera used for the supplied projection.
    torso_xy : np.ndarray, optional
        Crop-local shoulders and hips in perimeter order (4, 2). When
        supplied, the projection must already use the pointmap intrinsics.
        Preserve the root and estimate scale from paired depths. Omit for
        legacy callers with two different cameras.
    bbox : tuple of int
        Exclusive full-frame crop bounds (left, top, right, bottom).

    Returns
    -------
    SurfaceAlignment
        Multiply the entire pointmap by scale exactly once and project
        the original posed mesh with camera before building the voxel grid.
        All inputs remain unchanged.

    Raises
    ------
    ValueError
        If intrinsics cannot be estimated or the common region lacks
        sufficient valid support for a two-dimensional scale estimate.

    Notes
    -----
    Corresponding pixels need only cover roughly the same anatomical region.
    This estimates relative units under the assumption that the preliminary
    projection already approximates the subject. Absolute body size cannot
    be recovered from a single silhouette. Occlusion or a large pose error
    can bias this estimate even if the rectangle is densely populated.
    """
    # Rasterize inter-vertex samples in crop pixels while retaining
    # XYZ in the original camera frame.
    valid = np.isfinite(uv).all(1) & np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
    depth, surface = rasterize_mesh(
        uv - np.asarray(bbox[:2]), xyz[:, 2], faces[valid[faces].all(1)],
        subject_mask.shape, attributes=xyz, perspective=True,
    )
    common = np.isfinite(depth) & subject_mask.astype(bool)
    common &= np.isfinite(pointmap).all(2) & (pointmap[..., 2] > 0)

    if not common.any():
        raise ValueError(
            'The preliminary mannequin and subject do not overlap.'
        )

    if torso_xy is not None:
        corners = np.asarray(torso_xy, dtype=float)

        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError('Expected four finite torso landmarks.')

        center = corners.mean(0)
        corners = center + .85 * (corners - center)
        region = np.zeros(common.shape, dtype=np.uint8)
        cv2.fillPoly(region, [np.rint(corners).astype(np.int32)], 1)
        use = common & (region != 0)
        method = 'torso'

        if use.sum() < 16 or cv2.contourArea(corners.astype(np.float32)) < 16:
            # In profile both shoulders may project onto the same pixel.
            # Sample a narrow band along the torso instead of including hair.
            region.fill(0)
            top, bottom = corners.reshape(2, 2, 2).mean(1)
            width = max(3, round(.15 * np.linalg.norm(top - bottom)))
            cv2.line(
                region,
                tuple(np.rint(top).astype(int)),
                tuple(np.rint(bottom).astype(int)),
                1,
                width
            )
            use = common & (region != 0)
            method = 'torso_band'

        if use.sum() < 16:
            raise ValueError('Insufficient torso overlap for depth alignment.')

        # A common pixel denotes the same camera ray. Scaling all XYZ
        # coordinates by its depth ratio leaves the projected pixel fixed.
        scale = float(np.median(depth[use] / pointmap[use, 2]))
        residual = surface[use] - pointmap[use] * scale

        return SurfaceAlignment(initial_camera, scale, {
            'region': (corners + bbox[:2]).tolist(),
            'method': method,
            'pixel_count': int(use.sum()),
            'scale': scale,
            'intrinsics': {k: getattr(initial_camera, k) for k in ('fx', 'fy', 'cx', 'cy')},
            'translation': list(initial_camera.translation),
            'pivot': np.median(surface[use], axis=0).tolist(),
            'median_pair_distance': float(np.median(np.linalg.norm(residual, axis=1))),
        })

    camera = estimate_pointmap_camera(
        pointmap,
        subject_mask,
        initial_camera=initial_camera,
        bbox=bbox,
    )
    rect = largest_inscribed_rectangle(common)
    corners = np.asarray(rect.corners)
    region = np.zeros(common.shape, dtype=np.uint8)
    cv2.fillConvexPoly(region, np.rint(corners).astype(np.int32), 1)
    # Rotation and downsampling can place corners outside the true mask.
    # Always measure both surfaces at exactly the same full-resolution pixels.
    use = common & (region != 0)

    if use.sum() < 16 or min(rect.width, rect.height) < 2:
        raise ValueError('Too little common surface for pointmap alignment.')

    mesh = surface[use].astype(np.float64)
    observed = pointmap[use].astype(np.float64)

    def extent(points):
        # Exclude depth from the size measurement. A forearm crossing the
        # torso can produce a large Z discontinuity within this rectangle.
        low, high = np.percentile(points[:, :2], (5, 95), axis=0)
        return high - low

    source, target = extent(observed), extent(mesh)

    if np.any(source <= 0) or np.any(target <= 0):
        raise ValueError('Degenerate XY extent in the comparison rectangle.')

    # A single diagonal ratio gives more weight to the better sampled
    # long dimension. Scaling all three axes preserves each camera ray.
    scale = float(np.linalg.norm(target) / np.linalg.norm(source))
    residual = observed * scale - mesh

    # Mesh XYZ already includes the original translation. Add only the
    # median displacement to the root, leaving pose and shape unchanged.
    shift = np.median(residual, axis=0)
    root = np.asarray(initial_camera.translation) + shift
    camera = replace(camera, translation=tuple(root.tolist()))

    return SurfaceAlignment(camera, scale, {
        'rectangle': (corners + bbox[:2]).tolist(),
        'pixel_count': int(use.sum()),
        'scale': scale,
        'scale_xy': (target / source).tolist(),
        'intrinsics': {k: getattr(camera, k) for k in ('fx', 'fy', 'cx', 'cy')},
        'shift': shift.tolist(),
        'translation': root.tolist(),
        'pivot': np.median(mesh + shift, axis=0).tolist(),
        'median_pair_distance': float(np.median(np.linalg.norm(residual - shift, axis=1))),
    })
