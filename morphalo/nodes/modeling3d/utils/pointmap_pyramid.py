"""Fixed spatial samples and sparse voxel grids for local Chamfer fitting."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointmapLevel:
    """
    Sparse index of observed surface samples for one fitting resolution.

    Attributes
    ----------
    resolution : int
        Number of cubic cells along the longest bounding-box axis.
    origin : np.ndarray
        Shared lower corner (3,) in camera coordinates.
    cell_size : float
        Voxel side in the same units as the observed XYZ points.
    cells : np.ndarray
        Lexicographically sorted occupied voxel coordinates (K, 3).
    offsets : np.ndarray
        K + 1 boundaries into the grouped point array. Cell i owns
        points[offsets[i]:offsets[i + 1]].
    points : np.ndarray
        Retained observations (N, 3), grouped by cell. Coordinates are
        unchanged so distances can be evaluated in the original units.

    Notes
    -----
    Assign vertices by flooring (xyz - origin) / cell_size. The upper
    bounding face belongs to the last cell. Keep out-of-bounds vertices
    outside the grid when looking up their neighbours.
    """

    resolution: int
    origin: np.ndarray
    cell_size: float
    cells: np.ndarray
    offsets: np.ndarray
    points: np.ndarray


def _representatives(points: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Return one original row index per dense group ID, in group order."""
    counts = np.bincount(groups)
    centers = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(centers, groups, points)
    centers /= counts[:, None]

    # A centroid may fall between two surfaces. Keep a measured point,
    # breaking distance ties by the original input order.
    distances = np.sum((points - centers[groups]) ** 2, axis=1)
    order = np.lexsort((distances, groups))
    return order[np.cumsum(counts) - counts]


def sample_pointmap(
    pointmap: np.ndarray,
    subject_mask: np.ndarray,
    target_count: int,
) -> np.ndarray:
    """
    Sample the masked XYZ surface approximately uniformly in 3D.

    Parameters
    ----------
    pointmap : np.ndarray
        Floating-point coordinates (H, W, 3) in the fitting frame.
    subject_mask : np.ndarray
        Binary foreground mask (H, W) registered to the pointmap.
        Exclude any model-specific invalid depth codes here. Nonfinite
        coordinates are always discarded.
    target_count : int
        Desired sample count, typically the number of visible vertices
        in the initial mannequin pose. Must be positive.

    Returns
    -------
    np.ndarray
        Original XYZ samples (N, 3) with the input dtype. If there are
        too few valid pixels, all are retained. The count is approximate
        because each occupied spatial cell contributes one observation.

    Notes
    -----
    A bounded search adjusts the voxel side to approach target_count.
    Occupancy can fluctuate as cell boundaries move, so keep the best
    grid visited. This sampling grid is independent of the fitting levels.
    Compute the sample once and reuse it across optimization iterations.
    """
    xyz = np.asarray(pointmap)
    mask = np.asarray(subject_mask, dtype=bool)

    if xyz.ndim != 3 or xyz.shape[-1] != 3 or mask.shape != xyz.shape[:2]:
        raise ValueError(
            'Expected pointmap (H, W, 3) and matching mask (H, W).')

    if not np.issubdtype(xyz.dtype, np.floating) or target_count < 1:
        raise ValueError(
            'Expected floating-point XYZ and a positive target_count.')

    points = xyz[mask & np.isfinite(xyz).all(axis=-1)]

    if not len(points):
        raise ValueError('No valid foreground points.')

    if len(points) <= target_count:
        return points

    # Translate the point cloud so that the minimum corner of its
    # axis-aligned bounding box (AABB) becomes the coordinate origin.
    # This ensures that all coordinates are nonnegative, simplifying
    # the subsequent conversion from spatial coordinates to voxel indices.
    #
    # The new origin does not necessarily coincide with an observed
    # point, since each coordinate minimum may belong to a different point.
    relative = points.astype(np.float64) - points.min(axis=0)

    # After translation, the maximum coordinate across all points and
    # axes corresponds to the length of the longest bounding-box side.
    extent = relative.max()

    if extent == 0 or target_count == 1:
        return points[_representatives(points, np.zeros(len(points), dtype=int))]

    # Normalize the point cloud into a unit cube using a single scale
    # factor for all three axes. This preserves the original proportions
    # and ensures that voxels remain cubic in the original coordinate
    # system. Normalizing each axis independently would distort distances.
    #
    # Normalized coordinates are used exclusively for spatial indexing.
    # The selected points retain their original XYZ coordinates.
    relative /= extent

    # Start near the expected resolution for a two-dimensional surface.
    # Double until the target is bracketed, then bisect. Pack XYZ into
    # one integer per point to avoid allocating a dense cubic grid.
    low, high = 0, None
    size = int(np.ceil(np.sqrt(target_count)))
    best_error = len(points)

    for _ in range(24):
        size = min(size, 2 ** 20)
        x, y, z = np.minimum((relative * size).astype(np.int64), size - 1).T
        keys = (x * size + y) * size + z
        count = len(np.unique(keys))
        error = abs(count - target_count)

        if error < best_error:
            best_error, best_keys = error, keys

        if error <= 0.02 * target_count:
            break

        if count < target_count:
            low = size
            if size == 2 ** 20:
                break
        else:
            high = size

        if high is not None and high - low <= 1:
            break

        size = 2 * low if high is None else (low + high) // 2

    _, groups = np.unique(best_keys, return_inverse=True)

    return points[_representatives(points, groups)]


def build_pointmap_pyramid(
    points: np.ndarray,
    resolutions: tuple[int, ...] = (16, 32, 64, 128, 256),
) -> tuple[PointmapLevel, ...]:
    """
    Build independent sparse grids over a fixed sampled point cloud.

    Parameters
    ----------
    points : np.ndarray
        Finite floating-point coordinates (N, 3) from sample_pointmap.
        The cloud must have nonzero spatial extent.
    resolutions : tuple of int
        Strictly increasing positive cell counts along the longest axis.

    Returns
    -------
    tuple of PointmapLevel
        Coarse-to-fine grids ready for neighbourhood lookup. Build once
        per image after alignment. Only the mannequin changes during fit.

    Notes
    -----
    Each level starts from the same input so coarse sampling never
    removes detail from finer levels. Keep cells with up to eight points
    intact. For denser cells, select the observation nearest the centroid
    of each occupied octant. If at most four octants are occupied, retry
    with 3 subdivisions per axis using all original points in that cell.
    This improves coverage of nearly planar patches. The resulting limit
    is 27 points per cell, including at the finest resolution.
    """
    points = np.asarray(points)

    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.issubdtype(points.dtype, np.floating)
            or not np.isfinite(points).all()):
        raise ValueError(
            'Expected a nonempty finite floating-point (N, 3) array.')

    if not resolutions or any(
        not isinstance(r, (int, np.integer)) or r < 1 or (
            i and r <= resolutions[i - 1])
        for i, r in enumerate(resolutions)
    ):
        raise ValueError(
            'Resolutions must be positive and strictly increasing.')

    # Use the minimum corner of the sampled point cloud's axis-aligned
    # bounding box as the common origin of every voxel grid in the pyramid.
    # Mannequin vertices must be indexed relative to this same origin
    # when searching for local point-to-point correspondences.
    origin = points.min(axis=0)
    relative = points.astype(np.float64) - origin

    # The largest translated coordinate is the length of the longest
    # bounding-box side. All grid resolutions refer to this dimension,
    # regardless of the subject's orientation or physical size.
    extent = float(relative.max())

    if extent == 0:
        raise ValueError('A pointmap pyramid requires nonzero spatial extent.')

    levels = []
    for resolution in resolutions:
        # Derive a uniform voxel side length from the longest bounding-box
        # side. Using the same spatial scale along all three axes preserves
        # cubic voxels and makes the grid resolution independent of the
        # measurement units used by the point cloud.
        side = extent / resolution
        scaled = relative / side

        coords = np.minimum(scaled.astype(np.int64), resolution - 1)
        cells, ids, counts = np.unique(
            coords, axis=0, return_inverse=True, return_counts=True,
        )
        ids = ids.reshape(-1)
        keep = counts[ids] <= 8
        dense = np.flatnonzero(~keep)

        # Only dense cells need subdivision. Group all cells together
        # using a key that combines the parent ID and local subcell ID.
        for divisions in (2, 3):
            if not len(dense):
                break

            local = scaled[dense] - coords[dense]
            x, y, z = np.minimum(
                (local * divisions).astype(int),
                divisions - 1
            ).T
            keys = ((ids[dense] * divisions + x) *
                    divisions + y) * divisions + z
            _, groups = np.unique(keys, return_inverse=True)
            selected = dense[_representatives(points[dense], groups)]

            if divisions == 2:
                # Retry from the full parent cell, discarding the first
                # selection only for parents with too few occupied octants.
                retry = np.bincount(ids[selected], minlength=len(cells)) <= 4
                selected = selected[~retry[ids[selected]]]
                dense = dense[retry[ids[dense]]]

            keep[selected] = True

        retained = np.flatnonzero(keep)
        order = retained[np.argsort(ids[retained], kind='stable')]
        offsets = np.r_[0, np.cumsum(np.bincount(ids[order]))]
        levels.append(PointmapLevel(
            resolution=resolution,
            origin=origin,
            cell_size=side,
            cells=cells,
            offsets=offsets,
            points=points[order]
        ))

    return tuple(levels)
