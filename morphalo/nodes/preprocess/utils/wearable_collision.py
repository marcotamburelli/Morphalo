"""Resolve local contacts between deformable wearables and posed limbs."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


MAX_DISPLACEMENT_CM = 8.0
CONTACT_EPSILON_CM = 0.05
MAX_CONTACT_PASSES = 3


def _limb_triangle_groups(triangles, skin_weights, joint_names):
    """Select each arm and leg surface by its dominant skinning region."""
    for side in ('l_', 'r_'):
        for parts in (
            ('uparm', 'lowarm', 'wrist', 'thumb', 'index', 'middle', 'ring', 'pinky'),
            ('upleg', 'lowleg', 'foot', 'ball', 'talocrural', 'subtalar', 'transversetarsal'),
        ):
            joints = [
                i for i, name in enumerate(joint_names)
                if name.startswith(side) and name[2:].startswith(parts)
            ]

            if not joints:
                continue

            limb = skin_weights[:, joints].sum(axis=1) > 0.5
            faces = triangles[limb[triangles].any(axis=1)]

            if faces.size:
                yield faces


def _limb_penetration(points, faces, sides, clearance):
    """
    Return outward displacements for points enclosed by a limb surface.

    Points and faces use the same local MHR frame in centimetres. Rays
    parallel to its Z axis must find an outward-facing boundary on each
    side of the point. The exit follows the wearable's front or rear
    attachment so ordinary occlusion leaves the point in place.
    """
    displacement = np.zeros(len(points))
    lower = faces.min(axis=1)
    upper = faces.max(axis=1)
    candidates = np.flatnonzero(
        ((points >= lower.min(axis=0)) & (points <= upper.max(axis=0))).all(axis=1)
    )

    for start in range(0, len(candidates), 128):
        indices = candidates[start:start + 128]
        samples = points[indices]
        selected = (
            (upper[:, :2] >= samples[:, :2].min(axis=0))
            & (lower[:, :2] <= samples[:, :2].max(axis=0))
        ).all(axis=1)
        a, b, c = faces[selected].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        valid = np.abs(area) > 1e-8
        a, ab, ac, area = a[valid], ab[valid], ac[valid], area[valid]

        if not len(area):
            continue

        dx = samples[:, None, 0] - a[:, 0]
        dy = samples[:, None, 1] - a[:, 1]
        u = (dx * ac[:, 1] - dy * ac[:, 0]) / area
        v = (ab[:, 0] * dy - ab[:, 1] * dx) / area
        hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        delta = a[:, 2] + u * ab[:, 2] + v * ac[:, 2] - samples[:, 2:]
        below = np.where(hit & (delta <= 0), delta, -np.inf)
        above = np.where(hit & (delta > 0), delta, np.inf)
        near = below.argmax(axis=1)
        far = above.argmin(axis=1)
        rows = np.arange(len(indices))
        low, high = below[rows, near], above[rows, far]
        enclosed = (
            (area[near] < 0) & (area[far] > 0)
            & np.isfinite(low) & np.isfinite(high)
            & (np.minimum(-low, high) > CONTACT_EPSILON_CM)
        )
        distance = np.where(sides[indices] > 0, high, -low) + clearance
        displacement[indices[enclosed]] = distance[enclosed]

    return displacement


def _spread_displacement(vertices, triangles, displacement, movable):
    """Extend contact offsets along connected mesh edges with distance falloff."""
    edges = np.concatenate((
        triangles[:, [0, 1]],
        triangles[:, [1, 2]],
        triangles[:, [2, 0]],
    ))
    edges = np.unique(np.sort(edges[movable[edges].all(axis=1)], axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    length = np.maximum(0.75 * lengths, 1e-6)
    count = len(vertices)
    seeds = np.flatnonzero(displacement > 0)
    maximum = displacement.max()
    source = np.full(len(seeds), count)
    graph = coo_matrix(
        (
            np.concatenate((length, length, maximum - displacement[seeds])),
            (
                np.concatenate((edges[:, 0], edges[:, 1], source)),
                np.concatenate((edges[:, 1], edges[:, 0], seeds)),
            ),
        ),
        shape=(count + 1, count + 1),
    ).tocsr()
    # Each source starts at its offset below the strongest contact. The
    # shortest distance then gives the largest surviving displacement.
    distance = dijkstra(graph, indices=count, limit=maximum)[:count]

    return np.maximum(maximum - distance, 0)


def clear_posed_limbs(body, vertices, triangles, sides, mobility, clearance):
    """
    Keep a deformable wearable clear of the arms and legs after pose transfer.

    Detect intersections in the posed torso frame and move affected
    regions outward on their existing front or rear side. Neighboring
    vertices share the displacement over the wearable's mesh. The
    mobility weights pin rigid regions and limit motion near attachments.

    Parameters
    ----------
    body : WearableBody
        Posed body geometry, joint transforms, and skinning weights.
    vertices : numpy.ndarray
        Posed wearable positions of shape ``(V, 3)`` in MHR centimetres.
    triangles : numpy.ndarray
        Wearable triangles used to propagate contact offsets.
    sides : numpy.ndarray
        Front (``1``) or rear (``-1``) attachment for each vertex.
    mobility : numpy.ndarray
        Per-vertex deformation weight between zero and one.
    clearance : float
        Gap from the limb surface in centimetres.

    Returns
    -------
    numpy.ndarray
        Posed wearable positions after bounded contact correction.
    """
    axes = body.rotations[body.joint_names.index('c_spine3')]
    axes = axes / np.linalg.norm(axes[:, 0])
    points = vertices @ axes
    posed = body.posed_vertices @ axes
    movable = mobility > 0
    obstacles = [
        posed[faces]
        for faces in _limb_triangle_groups(body.triangles, body.skin_weights, body.joint_names)
    ]
    displacement = np.zeros(len(points))

    for _ in range(MAX_CONTACT_PASSES):
        samples = points[movable].copy()
        samples[:, 2] += (sides * displacement * mobility)[movable]
        contacts = np.zeros(len(samples))

        for faces in obstacles:
            contacts = np.maximum(
                contacts,
                _limb_penetration(samples, faces, sides[movable], clearance),
            )

        target = np.minimum(displacement[movable] + contacts, MAX_DISPLACEMENT_CM)
        changed = target > displacement[movable] + CONTACT_EPSILON_CM

        if not changed.any():
            break

        seeds = np.zeros(len(points))
        seeds[movable] = np.where(changed, target, 0)

        for side in (1, -1):
            active = movable & (sides == side)
            side_seeds = np.where(active, seeds, 0)

            if side_seeds.any():
                spread = _spread_displacement(vertices, triangles, side_seeds, active)
                displacement = np.maximum(displacement, spread)

    return vertices + (sides * displacement * mobility)[:, None] * axes[:, 2]
