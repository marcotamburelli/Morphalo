"""Settle flexible head-mounted wearables over a posed mannequin."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from morphalo.nodes.rendering.rasterize import _triangle_pixels


CELL_CM = 0.6
BAND_CM = CELL_CM / 2
CONTACT_PASSES = 12
MAX_BEND = 2.0


@dataclass(frozen=True)
class BodyContactGrid:
    """Voxelized body and its clearance volume in the panel's coordinate frame."""

    origin: np.ndarray
    solid: np.ndarray
    blocked: np.ndarray

    def _cells(self, points):
        x, y, z = np.rint((points - self.origin) / CELL_CM).astype(np.intp).T
        height, width, depth = self.solid.shape
        valid = (
            (x >= 0) & (x < width) & (y >= 0) & (y < height)
            & (z >= 0) & (z < depth)
        )

        return np.flatnonzero(valid), y[valid], x[valid], z[valid]

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Check which samples lie inside the voxelized body."""
        indices, y, x, z = self._cells(points)
        hit = np.zeros(len(points), dtype=bool)
        hit[indices] = self.solid[y, x, z]

        return hit

    def outward_distances(self, points, direction):
        """Return the distance to the next free cell along the panel's outward axis."""
        indices, y, x, z = self._cells(points)
        active = np.flatnonzero(self.blocked[y, x, z])
        distances = np.zeros(len(points))
        depth = self.blocked.shape[2]

        while active.size:
            z[active] += direction
            row = z[active]
            inside = (row >= 0) & (row < depth)
            blocked = np.zeros(len(active), dtype=bool)
            blocked[inside] = self.blocked[y[active[inside]], x[active[inside]], row[inside]]
            exited = active[~blocked]
            samples = indices[exited]
            boundary = self.origin[2] + (z[exited] - direction * .5) * CELL_CM
            distances[samples] = (boundary - points[samples, 2]) * direction + 1e-6
            active = active[blocked]

        return distances


def _contact_grid(vertices: np.ndarray, triangles: np.ndarray, clearance: float) -> BodyContactGrid:
    """Rasterize closed body volumes and expand them by the requested clearance."""
    # Offset the lattice so a mesh edge is unlikely to lie on a sampling ray.
    margin = clearance + 2 * CELL_CM
    origin = vertices.min(axis=0) - margin - CELL_CM * np.array((0.23, 0.37, 0.19))
    grid = (vertices - origin) / CELL_CM
    width, height, depth = np.ceil(grid.max(axis=0) + margin / CELL_CM).astype(int) + 1
    crossings = np.zeros((height, width, depth), dtype=bool)

    for indices, region, weights, inside in _triangle_pixels(
        grid[:, :2], triangles, (height, width), area_epsilon=1e-8, edge_epsilon=0,
    ):
        y, x = np.nonzero(inside)
        z = np.ceil(grid[indices, 2] @ weights[:, inside]).astype(np.intp)
        np.logical_xor.at(crossings, (y + region[0].start, x + region[1].start, z), True)

    # Parity preserves the free space between disconnected surfaces along a ray.
    solid = np.logical_xor.accumulate(crossings, axis=2)
    solid[solid[:, :, -1].copy()] = False
    blocked = distance_transform_edt(~solid, sampling=CELL_CM) <= clearance + CELL_CM / 2

    return BodyContactGrid(origin, solid, blocked)


def _panels(triangles, movable, sides):
    """Group free vertices through edges on the same anatomical side."""
    edges = np.concatenate((
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ))
    edges = edges[movable[edges].all(axis=1) & (sides[edges[:, 0]] == sides[edges[:, 1]])]
    graph = coo_matrix(
        (np.ones(len(edges), dtype=bool), tuple(edges.T)), shape=(len(movable), len(movable)),
    )
    _, labels = connected_components(graph, directed=False)
    labels[~movable] = -1

    return labels


def _triangle_samples(corners):
    """Yield triangle indices and barycentric samples at subvoxel spacing."""
    span = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2).max(axis=1)
    subdivisions = np.maximum(2, np.ceil(span / (CELL_CM * .75)).astype(int))

    for steps in np.unique(subdivisions):
        selected = np.flatnonzero(subdivisions == steps)
        i, j = np.tril_indices(steps + 1)
        weights = np.column_stack((j, i - j, steps - i)) / steps
        batch_size = max(1, 200_000 // len(weights))

        for start in range(0, len(selected), batch_size):
            batch = selected[start:start + batch_size]
            points = np.einsum('st,ntc->nsc', weights, corners[batch])

            yield batch, points, weights


def _settle_panel(points, bands, triangles, grid, direction):
    """Move whole bands outward, including when a triangle crosses between bands."""
    movable = bands >= 0
    count = bands.max() + 1
    order = np.argsort(bands, kind='stable')
    limits = np.searchsorted(bands[order], np.arange(count + 1))
    offsets = np.zeros(count)
    trial = points.copy()
    offset = 0.

    for band in range(count):
        vertices = order[limits[band]:limits[band + 1]]
        trial[vertices, 2] += direction * offset
        extra = grid.outward_distances(trial[vertices], direction).max(initial=0.)

        while extra > 0:
            offset += extra
            trial[vertices, 2] += direction * extra
            extra = grid.outward_distances(trial[vertices], direction).max(initial=0.)

        offsets[band] = offset

    triangle_bands = bands[triangles]
    free_corners = triangle_bands >= 0
    first_band = np.where(free_corners, triangle_bands, count).min(axis=1)

    for _ in range(CONTACT_PASSES):
        # Extend a steep bend a short way upward. This only adds outward motion.
        slope = MAX_BEND * BAND_CM * np.arange(count)
        offsets = np.maximum.accumulate((offsets - slope)[::-1])[::-1] + slope
        trial[movable, 2] = points[movable, 2] + direction * offsets[bands[movable]]
        required = offsets.copy()

        for batch, samples, weights in _triangle_samples(trial[triangles]):
            free_weight = free_corners[batch] @ weights.T
            # A sample mostly attached to the crown cannot clear by moving its free
            # corner without excessively stretching the transition out of the anchor.
            can_move = free_weight >= .5
            distances = grid.outward_distances(samples[can_move], direction)
            faces, _ = np.nonzero(can_move)
            contact = distances > 0
            start = first_band[batch[faces[contact]]]
            extra = distances[contact] / free_weight[can_move][contact]
            np.maximum.at(required, start, offsets[start] + extra)

        if np.array_equal(required, offsets):
            break

        offsets = np.maximum.accumulate(required)

    trial[movable, 2] = points[movable, 2] + direction * offsets[bands[movable]]

    return trial


def drape_over_posed_body(
    gravity: np.ndarray,
    neutral: np.ndarray,
    triangles: np.ndarray,
    mobility: np.ndarray,
    body_vertices: np.ndarray,
    body_triangles: np.ndarray,
    clearance: float,
    *,
    outward: np.ndarray | None = None,
) -> np.ndarray:
    """
    Settle a head-mounted mesh downward in MHR coordinates around body contacts.

    Move each panel's horizontal bands outward as a unit. Lower bands inherit
    the cumulative displacement. Sample triangle interiors to detect contacts
    between bands, including when both ends of a triangle are individually free.

    Parameters
    ----------
    gravity, neutral : numpy.ndarray
        Initial hanging and neutral wearable vertices in MHR centimetres.
        Neutral heights define bands in the material.
    triangles : numpy.ndarray
        Wearable mesh triangles.
    mobility : numpy.ndarray
        Per-vertex deformation weight in [0, 1]. Zero anchors the vertex.
        Free vertices share the displacement of their band.
    body_vertices, body_triangles : numpy.ndarray
        Posed mannequin vertices in the same frame and their triangle indices.
    clearance : float
        Requested gap from the body's volume in centimetres.
    outward : numpy.ndarray or None, optional
        Front and rear X/Z directions, which are opposite vectors. Without an
        explicit direction, each panel moves out along Z on its own side.

    Returns
    -------
    numpy.ndarray
        Posed wearable vertices in the same order as the input.
    """
    movable = mobility > 0

    if not movable.any():
        return gravity

    axis = np.array([0., 1.])
    sides = np.zeros(len(gravity), dtype=int)

    if outward is not None:
        lengths = np.linalg.norm(outward, axis=1)
        if lengths.max() > 1e-8:
            i = lengths.argmax()
            axis = outward[i] / lengths[i]
            sides = np.sign(outward @ axis).astype(int)

    # Rotate about Y so both panel directions lie on the depth axis of the grid.
    x, z = axis
    frame = np.array([[z, 0, x], [0, 1, 0], [-x, 0, z]])
    points = gravity @ frame
    body = body_vertices @ frame
    grid = _contact_grid(body, body_triangles, clearance)
    labels = _panels(triangles, movable, sides)
    result = points.copy()
    body_center = (body[:, 2].min() + body[:, 2].max()) / 2

    for label in np.unique(labels[movable]):
        panel = labels == label
        vertices = np.flatnonzero(panel)
        faces = triangles[panel[triangles].any(axis=1)]
        # Keep anchors on neighboring triangles in place during contact checks.
        indices = np.union1d(vertices, faces)
        local_panel = panel[indices]
        bands = np.full(len(indices), -1, dtype=int)
        heights = neutral[vertices, 1]
        bands[local_panel] = np.floor((heights.max() - heights) / BAND_CM).astype(int)
        direction = sides[vertices[0]] or (1 if points[vertices, 2].mean() >= body_center else -1)
        fitted = _settle_panel(
            points[indices], bands, np.searchsorted(indices, faces), grid, direction,
        )
        result[vertices] = fitted[local_panel]

    # Reuse the original coordinates of pinned vertices exactly.
    fitted = gravity.copy()
    fitted[movable] += (result[movable] - points[movable]) @ frame.T

    return fitted
