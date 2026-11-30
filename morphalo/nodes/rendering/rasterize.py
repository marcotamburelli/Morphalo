"""
Rasterize projected triangle meshes in image coordinates.

Use :func:`rasterize_mask` for a silhouette or :func:`rasterize_mesh` for
depth-tested coverage with optional interpolated vertex attributes. The
rasterizers sample at integer pixel centers in a frame with Y increasing
downward.
"""

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike


def _triangle_pixels(
    xy: np.ndarray,
    triangles: np.ndarray,
    shape: tuple[int, int],
    *,
    area_epsilon: float,
    edge_epsilon: float,
) -> Iterator[tuple[np.ndarray, tuple[slice, slice], np.ndarray, np.ndarray]]:
    """
    Compute barycentric weights in each triangle's clipped pixel region.

    Parameters
    ----------
    xy : numpy.ndarray
        Projected vertex coordinates of shape ``(N, 2)``.
    triangles : numpy.ndarray
        Valid zero-based triangle indices of shape ``(T, 3)``.
    shape : tuple[int, int]
        Raster height and width.
    area_epsilon : float
        Skip triangles whose absolute doubled projected area is below this
        threshold.
    edge_epsilon : float
        Allow barycentric weights down to the negative of this tolerance
        when testing whether a pixel lies inside the triangle.

    Yields
    ------
    indices : numpy.ndarray
        Indices of the three vertices.
    region : tuple[slice, slice]
        Y and X slices of the triangle's visible bounding box.
    weights : numpy.ndarray
        Barycentric weights of shape ``(3, region_height, region_width)``.
    inside : numpy.ndarray
        Boolean coverage in the region. Triangles covering zero pixels
        are skipped.
    """
    height, width = shape
    vertices = xy[triangles]
    low = np.maximum(np.floor(vertices.min(axis=1)).astype(int), 0)
    high = np.minimum(
        np.ceil(vertices.max(axis=1)).astype(int),
        (width - 1, height - 1)
    )

    for index in np.flatnonzero(np.all(low <= high, axis=1)):
        (x1, y1), (x2, y2), (x3, y3) = vertices[index]
        denominator = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)

        if abs(denominator) < area_epsilon:
            continue

        min_x, min_y = low[index]
        max_x, max_y = high[index]
        grid_y, grid_x = np.mgrid[min_y:max_y + 1, min_x:max_x + 1]

        first = (
            (y2 - y3) * (grid_x - x3) + (x3 - x2) * (grid_y - y3)
        ) / denominator
        second = (
            (y3 - y1) * (grid_x - x3) + (x1 - x3) * (grid_y - y3)
        ) / denominator

        weights = np.stack((first, second, 1 - first - second))
        inside = np.all(weights >= -edge_epsilon, axis=0)

        if np.any(inside):
            region = (slice(min_y, max_y + 1), slice(min_x, max_x + 1))
            yield triangles[index], region, weights, inside


def _mesh_triangles(triangles: ArrayLike, vertex_count: int) -> np.ndarray:
    """
    Normalize triangle indices for safe vertex indexing.

    Parameters
    ----------
    triangles : array_like
        Zero-based vertex indices supplied in triples.
    vertex_count : int
        Number of rows in the mesh's vertex array.

    Returns
    -------
    numpy.ndarray
        Int64 array of shape ``(T, 3)`` containing only triangles with all
        indices in range, in the original order.
    """
    mesh = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)

    return mesh[np.all((mesh >= 0) & (mesh < vertex_count), axis=1)]


def rasterize_mask(
    xy: np.ndarray,
    triangles: ArrayLike,
    shape: tuple[int, int],
) -> np.ndarray:
    """
    Compute the union of projected triangle coverage.

    Parameters
    ----------
    xy : numpy.ndarray
        Projected vertex positions of shape ``(N, 2)`` in image pixels.
    triangles : array_like
        Zero-based vertex indices of shape ``(T, 3)``.
    shape : tuple[int, int]
        Output height and width.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape ``(height, width)``. True means at least one
        triangle covers the pixel center. Enclosed openings retain their
        original coverage.

    Notes
    -----
    Out-of-range indices and degenerate triangles are skipped. Both windings
    contribute to the mask.
    """
    mesh = _mesh_triangles(triangles, len(xy))
    coverage = np.zeros(shape, dtype=bool)

    for _, region, _, inside in _triangle_pixels(
        xy, mesh, shape, area_epsilon=1e-6, edge_epsilon=1e-5,
    ):
        coverage[region] |= inside

    return coverage


def rasterize_mesh(
    xy: np.ndarray,
    depth: np.ndarray,
    triangles: ArrayLike,
    shape: tuple[int, int],
    attributes: np.ndarray | None = None,
    *,
    perspective: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rasterize a projected mesh with a nearest-surface depth test.

    Parameters
    ----------
    xy : numpy.ndarray
        Projected vertex positions of shape ``(N, 2)`` in image pixels.
    depth : numpy.ndarray
        Vertex depths of shape ``(N,)``. Smaller values are closer. With
        perspective interpolation, supply camera-space depths. Triangles
        with any nonpositive vertex depth are skipped in that mode.
    triangles : array_like
        Zero-based triangle indices of shape ``(T, 3)``.
    shape : tuple[int, int]
        Output height and width.
    attributes : numpy.ndarray or None, optional
        Per-vertex attributes of shape ``(N, C)``, such as RGB values or
        coordinates to interpolate on the visible surface.
    perspective : bool, optional
        Interpolate reciprocal depth and perspective-correct attributes.
        The default uses affine interpolation in screen space.

    Returns
    -------
    depth_buffer : numpy.ndarray
        Visible depth of shape ``(height, width)``, with NaN outside coverage.
        The dtype is float64 in perspective mode and float32 in affine mode.
    attributes_image : numpy.ndarray
        Float32 array of shape ``(height, width, C)``, with zeros outside
        coverage. The channel axis has length zero when attributes are omitted.

    Notes
    -----
    Both triangle windings are supported. At overlapping triangles, only
    attributes from the nearest sampled surface contribute to the output.
    """
    mesh = _mesh_triangles(triangles, len(xy))

    if perspective:
        mesh = mesh[np.all(depth[mesh] > 0, axis=1)]

    channels = 0 if attributes is None else attributes.shape[1]
    image = np.zeros((*shape, channels), dtype=np.float32)
    buffer = np.full(
        shape, np.inf, dtype=np.float64 if perspective else np.float32)

    for indices, region, weights, inside in _triangle_pixels(
        xy, mesh, shape,
        area_epsilon=1e-8 if perspective else 1e-6,
        edge_epsilon=1e-6 if perspective else 1e-5,
    ):
        if perspective:
            inverse = weights / depth[indices, None, None]
            total = inverse.sum(axis=0)
            candidate = np.divide(
                1.0, total, out=np.full_like(total, np.inf), where=total > 0,
            )
        else:
            candidate = np.einsum('ijk,i->jk', weights, depth[indices])

        depth_region = buffer[region]
        update = inside & (candidate < depth_region)

        if not np.any(update):
            continue

        if attributes is not None:
            blend = inverse[:, update] / \
                total[update] if perspective else weights[:, update]
            image[region][update] = blend.T @ attributes[indices]

        depth_region[update] = candidate[update]

    buffer[~np.isfinite(buffer)] = np.nan

    return buffer, image
