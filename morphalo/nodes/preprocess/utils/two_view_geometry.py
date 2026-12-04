"""Reconstruct and inspect an object mesh from two registered depth surfaces."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

from morphalo.nodes.preprocess.utils.body_map import LANDMARK_COUNT, _label_markers
from morphalo.nodes.rendering.rasterize import rasterize_mesh


@dataclass(frozen=True)
class MeshTemplate:
    """
    Store a decoded template and its reconstruction guides.

    Attributes
    ----------
    rgb : numpy.ndarray
        RGB image of shape ``(H, W, 3)`` for depth inference. Blue guide
        pixels are black and green markers inherit nearby colors.
    surface : numpy.ndarray
        Boolean mask of object pixels of shape ``(H, W)``.
    blue : numpy.ndarray
        Boolean mask of seam guides of shape ``(H, W)``.
    landmarks : dict[str, numpy.ndarray]
        Marker centroids keyed by landmark name, in (x, y) pixel order.
    """

    rgb: np.ndarray
    surface: np.ndarray
    blue: np.ndarray
    landmarks: dict[str, np.ndarray]


@dataclass(frozen=True)
class Surface:
    """
    Store a triangulated depth view in the common object frame.

    Attributes
    ----------
    vertices : numpy.ndarray
        Object-space vertices of shape ``(V, 3)``.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    colors : numpy.ndarray
        RGB colors of shape ``(V, 3)`` in vertex order.
    seam_edges : numpy.ndarray
        Directed pairs of vertex indices of shape ``(E, 2)`` along the
        surface boundary near a blue guide.
    landmarks : dict
        Records keyed by landmark name, with the original ``pixel_xy``,
        registered ``xy``, and sampled ``xyz`` or ``None``.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    colors: np.ndarray
    seam_edges: np.ndarray
    landmarks: dict


def read_mesh_template(rgb: np.ndarray, side: str) -> MeshTemplate:
    """
    Read geometry and guides from one annotated RGB image.

    Black is background, white is an alignment scaffold, green marks
    landmarks, and blue marks seams. The guide masks account for small
    antialiasing fringes. Green pixels inherit the color and coverage of
    their nearest non-marker pixel. The body-map layout uses anatomical
    names when recognized. Other layouts use numbered markers ordered by
    row and then column.

    Parameters
    ----------
    rgb : numpy.ndarray
        Image of shape ``(H, W, 3)`` with RGB values in [0, 255].
    side : {'front', 'back'}
        View used to determine the anatomical side of each marker.

    Returns
    -------
    MeshTemplate
        Image prepared for depth inference, object and seam masks, and
        landmark centroids in the original pixel frame.

    Raises
    ------
    ValueError
        If the template has no object surface.
    """
    near_black = (rgb <= 8).all(axis=2)
    near_white = (rgb >= 247).all(axis=2)
    blue = (rgb[:, :, :2] <= 8).all(axis=2) & (rgb[:, :, 2] >= 247)

    if blue.any():
        # Antialiasing can blend the blue guide with hair or the scaffold.
        chroma = rgb[:, :, 2].astype(int) - rgb[:, :, :2].max(axis=2)
        blue |= (binary_dilation(blue, iterations=3) & (chroma > 30)) | (
            binary_dilation(blue, iterations=6) & (chroma > 55)
        )
    green = (rgb == (0, 255, 0)).all(axis=2)
    _, _, _, centers = cv2.connectedComponentsWithStats(
        green.astype(np.uint8),
        connectivity=8,
    )
    centers = centers[1:]
    surface = ~(near_black | near_white | blue | green)

    if not surface.any():
        raise ValueError(f'{side} template has no object surface')

    rgb = rgb.copy()
    rgb[blue] = 0

    if green.any():
        nearest = distance_transform_edt(
            green,
            return_distances=False,
            return_indices=True,
        )
        source = tuple(nearest[:, green])
        rgb[green] = rgb[source]
        surface[green] = surface[source]

    order = np.lexsort((centers[:, 0], centers[:, 1]))
    landmarks = {
        f'marker_{i}': centers[j] for i, j in enumerate(order, start=1)
    }

    if len(centers) == LANDMARK_COUNT:
        silhouette = near_white | surface

        try:
            landmarks = _label_markers(silhouette, centers, side)
        except ValueError:
            # Arbitrary objects can also contain 17 unlabeled markers.
            pass

    return MeshTemplate(rgb, surface, blue, landmarks)


def register_back(
    front: MeshTemplate,
    back: MeshTemplate,
) -> tuple[float, np.ndarray]:
    """
    Align the horizontally mirrored back to the front with a uniform scale.

    Fit the transform to shared anatomical landmarks when possible.
    Otherwise, use equal pixel scale and align the canvas centers.

    Parameters
    ----------
    front, back : MeshTemplate
        Decoded templates in their original image frames.

    Returns
    -------
    tuple[float, numpy.ndarray]
        Uniform scale and (x, y) translation in front-image pixels.
        Apply the scale and translation after mirroring the rear X coordinate.
    """
    front_shape = np.array(front.surface.shape[::-1])
    back_shape = np.array(back.surface.shape[::-1])
    names = sorted(front.landmarks.keys() & back.landmarks.keys())
    names = [name for name in names if not name.startswith('marker_')]

    if len(names) >= 2:
        target = np.stack([front.landmarks[name] for name in names])
        source = np.stack([back.landmarks[name] for name in names])
        source[:, 0] = back_shape[0] - 1 - source[:, 0]
        source_center = source.mean(axis=0)
        target_center = target.mean(axis=0)
        centered = source - source_center
        scale = (
            np.sum(centered * (target - target_center)) / np.sum(centered ** 2)
        )
        if np.isfinite(scale) and scale > 0:
            return float(scale), target_center - scale * source_center

    # Pixel-aligned templates can be cropped to different canvas sizes.
    return 1.0, (front_shape - back_shape) / 2


def _grid_triangles(grid: np.ndarray) -> np.ndarray:
    """Triangulate raster cells with at least three valid corner samples."""
    a, b, c, d = (item.ravel() for item in (
        grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:],
    ))
    regular = (b >= 0) & (c >= 0)

    candidates = np.concatenate((
        np.column_stack((a[regular], c[regular], b[regular])),
        np.column_stack((b[regular], c[regular], d[regular])),
        np.column_stack((a[~regular], d[~regular], b[~regular])),
        np.column_stack((a[~regular], c[~regular], d[~regular])),
    ))

    return candidates[(candidates >= 0).all(axis=1)]


def triangulate_view(
    template: MeshTemplate,
    depth: np.ndarray,
    *,
    side: str,
    frame: tuple[int, int],
    registration: tuple[float, np.ndarray],
    sample_step: int,
    thickness: float,
    relief: float,
) -> Surface:
    """
    Triangulate valid depth samples and locate blue-adjacent boundary edges.

    Use the 5th and 95th depth percentiles on the object to normalize
    relief. The front surface has positive depth and the rear surface
    has negative depth in the common object frame.

    Parameters
    ----------
    template : MeshTemplate
        Decoded image and guides for this view.
    depth : numpy.ndarray
        Depth map of shape ``(H, W)`` in template pixel order. Smaller
        positive values are closer to the camera for this view.
    side : {'front', 'back'}
        View that determines the horizontal reflection and sign of Z.
    frame : tuple[int, int]
        Front canvas size in (width, height) order. Its longest side
        defines one unit in the object frame.
    registration : tuple[float, numpy.ndarray]
        Scale and (x, y) translation applied after the view's reflection.
        The front uses unit scale and zero translation.
    sample_step : int
        Mesh sampling interval in template pixels.
    thickness : float
        Base separation between the two depth surfaces in object units.
    relief : float
        Additional depth range for this surface in object units.

    Returns
    -------
    Surface
        Triangulated view with a separate list of candidate seam edges.

    Raises
    ------
    ValueError
        If the depth map has the wrong shape, the object has no usable
        depth samples, or sampling produces no triangles.
    """
    mask = template.surface
    if depth.shape != mask.shape:
        raise ValueError(f'{side} depth must have shape {mask.shape}')

    usable = mask & np.isfinite(depth) & (depth > 0)
    if not usable.any():
        raise ValueError(f'{side} depth has no usable samples on the object')

    height, width = mask.shape
    # Anchor sampling to the silhouette so thin objects survive fixed strides.
    rows, cols = np.nonzero(usable)

    ys = np.arange(rows.min(), rows.max() + 1, sample_step)
    xs = np.arange(cols.min(), cols.max() + 1, sample_step)
    ys = np.unique(np.r_[ys, rows.max()])
    xs = np.unique(np.r_[xs, cols.max()])
    yy, xx = np.meshgrid(ys, xs, indexing='ij')

    valid = usable[yy, xx]

    grid = np.full(valid.shape, -1, dtype=np.int32)
    grid[valid] = np.arange(np.count_nonzero(valid))

    triangles = _grid_triangles(grid)
    pixels = np.column_stack((xx[valid], yy[valid]))

    if len(triangles):
        centers = np.rint(pixels[triangles].mean(axis=1)).astype(int)
        triangles = triangles[usable[centers[:, 1], centers[:, 0]]]

    if not len(triangles):
        raise ValueError(
            f'{side} surface is too small to triangulate at this sample_step'
        )

    kept, inverse = np.unique(triangles, return_inverse=True)
    pixels = pixels[kept]
    triangles = inverse.reshape(-1, 3).astype(np.int32)
    low, high = np.percentile(depth[usable], (5, 95))
    direction = 1 if side == 'front' else -1
    scale, offset = registration
    center = (np.array(frame) - 1) / 2
    unit = max(frame)

    def coordinates(xy):
        xy = np.array(xy, dtype=float, copy=True)

        if side == 'back':
            xy[..., 0] = width - 1 - xy[..., 0]

        return (xy * scale + offset - center) * (1, -1) / unit

    def depth_to_z(values):
        span = high - low
        amount = (
            np.clip((high - values) / span, 0, 1)
            if span > 1e-8 else np.full_like(values, 0.5, dtype=float)
        )

        return direction * (thickness / 2 + relief * amount)

    x, y = pixels.T
    z = depth_to_z(depth[y, x])
    vertices = np.column_stack((coordinates(pixels), z)).astype(np.float32)
    colors = template.rgb[y, x]

    edges = np.concatenate((
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ))
    _, indices, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True,
    )

    boundary = edges[indices[counts == 1]]
    seam_edges = boundary[:0]

    if template.blue.any():
        distance = distance_transform_edt(~template.blue)
        adjoining = distance[y, x] <= sample_step * 1.5
        seam_edges = boundary[adjoining[boundary].all(axis=1)]

    landmarks = {}

    for name, point in template.landmarks.items():
        px, py = np.rint(point).astype(int)
        xy = coordinates(point).tolist()
        xyz = None

        if usable[py, px]:
            xyz = [*xy, float(depth_to_z(depth[py, px]))]

        landmarks[name] = {'pixel_xy': point.tolist(), 'xy': xy, 'xyz': xyz}

    return Surface(vertices, triangles, colors, seam_edges, landmarks)


def _seam_paths(edges: np.ndarray) -> list[np.ndarray]:
    """Order directed boundary edges into chains, splitting at junctions."""
    outgoing = {}
    incoming = {}

    for start, end in edges:
        outgoing.setdefault(start, []).append(end)
        incoming[end] = incoming.get(end, 0) + 1

    paths, visited = [], set()
    starts = [
        vertex for vertex in outgoing
        if incoming.get(vertex, 0) != 1 or len(outgoing[vertex]) != 1
    ]

    for start in [*starts, *outgoing]:
        for end in outgoing[start]:
            path = [start]

            while (path[-1], end) not in visited:
                visited.add((path[-1], end))
                path.append(end)

                if incoming[end] != 1 or len(outgoing.get(end, ())) != 1:
                    break

                end = outgoing[end][0]

            if len(path) > 1:
                paths.append(np.array(path))

    return paths


def _rotate_seam(
    path: np.ndarray, points: np.ndarray, start: np.ndarray,
) -> np.ndarray:
    """Choose the start of a closed seam near the start of its opposite run."""
    if path[0] != path[-1]:
        return path

    index = np.argmin(np.linalg.norm(points[path[:-1]] - start, axis=1))

    return np.r_[path[index:-1], path[:index + 1]]


def _match_seam(front_xy, back_xy, front_path, back_path, tolerance):
    """
    Find the best contiguous correspondence between two ordered borders.

    Score pairs within the XY tolerance. Each step advances one vertex in
    either path, rewarding longer runs and penalizing wider matches.

    Parameters
    ----------
    front_xy, back_xy : numpy.ndarray
        Projected coordinates of the vertices of each surface.
    front_path, back_path : numpy.ndarray
        Ordered vertex indices of the border paths. The two paths run in
        the same direction in the common frame.
    tolerance : float
        Maximum XY distance between paired vertices.

    Returns
    -------
    tuple[float, list[tuple[int, int]]]
        Alignment score and matched front/rear vertex indices in path order.
        A valid match uses at least one edge from each side. Otherwise,
        return zero and an empty list.
    """
    front_path = _rotate_seam(front_path, front_xy, back_xy[back_path[0]])
    back_path = _rotate_seam(back_path, back_xy, front_xy[front_path[0]])

    a, b = front_xy[front_path], back_xy[back_path]
    neighbors = cKDTree(b).query_ball_point(a, tolerance)
    scores = {}
    parents = {}

    for i, indices in enumerate(neighbors):
        for j in sorted(indices):
            distance = np.linalg.norm(a[i] - b[j]) / tolerance
            steps = ((i - 1, j), (i, j - 1))
            previous = max(steps, key=lambda step: scores.get(step, -np.inf))
            score = scores.get(previous, -np.inf) + 1 - 0.75 * distance
            scores[i, j] = max(score, 0)

            if score > 0:
                parents[i, j] = previous

    if not parents:
        return 0, []

    pair = max(parents, key=scores.__getitem__)
    score = scores[pair]
    pairs = [pair]

    while pair in parents:
        pair = parents[pair]
        pairs.append(pair)

    if pairs[0][0] == pairs[-1][0] or pairs[0][1] == pairs[-1][1]:
        return 0, []

    return score, [(front_path[i], back_path[j]) for i, j in reversed(pairs)]


def _stitch(front: Surface, back: Surface, tolerance: float) -> np.ndarray:
    """
    Connect contiguous bilateral seams without requiring equal sample counts.

    Repeatedly triangulate the best remaining pair of border runs and
    remove the edges it consumes. Limit each cross-edge to two triangles.

    Parameters
    ----------
    front, back : Surface
        Triangulated views with directed candidate seam edges.
    tolerance : float
        Maximum projected distance between vertices from opposite views.

    Returns
    -------
    numpy.ndarray
        Bridge triangles of shape ``(T, 3)`` indexed into the concatenated
        front and back vertices.
    """
    front_edges = front.seam_edges
    back_edges = back.seam_edges[:, ::-1]
    offset = len(front.vertices)
    bridges = []
    link_usage = Counter()

    while len(front_edges) and len(back_edges):
        best_score, pairs = 0, []
        front_paths, back_paths = (
            _seam_paths(front_edges), _seam_paths(back_edges),
        )

        for a in front_paths:
            for b in back_paths:
                score, match = _match_seam(
                    front.vertices[:, :2], back.vertices[:, :2], a, b, tolerance,
                )
                # Each cross-edge is used by the adjacent bridge triangles.
                links = Counter(match[:-1]) + Counter(match[1:])

                if score > best_score and all(
                    link_usage[link] + usage <= 2 for link, usage in links.items()
                ):
                    best_score, pairs = score, match

        if not pairs:
            break

        used_front, used_back = set(), set()
        link_usage.update(pairs[:-1])
        link_usage.update(pairs[1:])

        for (a, b), (next_a, next_b) in zip(pairs, pairs[1:]):
            if a != next_a:
                used_front.add((a, next_a))
                bridges.append((next_a, a, b + offset))
            else:
                used_back.add((b, next_b))
                bridges.append((a, b + offset, next_b + offset))

        front_edges = np.array(
            [edge for edge in front_edges if tuple(edge) not in used_front]
        )
        back_edges = np.array(
            [edge for edge in back_edges if tuple(edge) not in used_back]
        )

    return np.array(bridges, dtype=np.int32).reshape(-1, 3)


def _bend_to_seam(surface: Surface, indices: np.ndarray, width: float, rim: float):
    """
    Curve the surface and its sampled landmarks toward the depth midplane.

    Parameters
    ----------
    surface : Surface
        Triangulated view in the common object frame.
    indices : numpy.ndarray
        Indices of vertices used in seam triangles.
    width : float
        Projected distance from the nearest seam vertex at which the
        original surface depth is restored.
    rim : float
        Maximum absolute depth at the seam.

    Returns
    -------
    tuple[numpy.ndarray, dict]
        Bent vertices and landmark records with updated sampled depths.
    """
    vertices = surface.vertices.copy()
    landmarks = surface.landmarks

    if len(indices):
        seam = cKDTree(vertices[indices, :2])

        def bend(xy, z):
            distance, _ = seam.query(xy)
            t = np.clip(distance / width, 0, 1)
            arc = np.sqrt(t * (2 - t))
            return np.sign(z) * (np.abs(z) * arc + np.minimum(np.abs(z), rim) * (1 - arc))

        vertices[:, 2] = bend(vertices[:, :2], vertices[:, 2])
        landmarks = {
            name: point if point['xyz'] is None else {
                **point, 'xyz': [*point['xy'], float(bend(point['xy'], point['xyz'][2]))],
            }
            for name, point in landmarks.items()
        }

    return vertices, landmarks


def join_surfaces(
    front: Surface,
    back: Surface,
    tolerance: float,
    bend_width: float,
):
    """
    Join matching blue border runs and round both surfaces into the seam.

    Advance along the ordered edges in each view so matching runs can use
    different numbers of samples. Bend vertices and sampled landmarks
    toward the depth midplane near the resulting bridges.

    Parameters
    ----------
    front, back : Surface
        Triangulated views in the same object frame.
    tolerance : float
        Maximum projected XY distance in object units between matched
        seam vertices.
    bend_width : float
        Distance from the seam in object units over which the original
        surface depth is restored.

    Returns
    -------
    tuple
        Combined vertices, triangles, and RGB vertex colors, followed by
        the landmark records keyed by view and the number of seam triangles.
    """
    count = len(front.vertices)
    seam = _stitch(front, back, tolerance)
    indices = np.unique(seam)
    rim = tolerance / 10

    front_vertices, front_landmarks = _bend_to_seam(
        front, indices[indices < count], bend_width, rim,
    )
    back_vertices, back_landmarks = _bend_to_seam(
        back, indices[indices >= count] - count, bend_width, rim,
    )
    vertices = np.concatenate((front_vertices, back_vertices))
    triangles = np.concatenate((front.triangles, back.triangles + count, seam))

    colors = np.concatenate((front.colors, back.colors))

    return vertices, triangles, colors, {'front': front_landmarks, 'back': back_landmarks}, len(seam)


VIEWS = {
    'front': ((1, 0, 0), (0, 1, 0)),
    'back': ((-1, 0, 0), (0, 1, 0)),
    'right': ((0, 0, -1), (0, 1, 0)),
    'left': ((0, 0, 1), (0, 1, 0)),
    'top': ((1, 0, 0), (0, 0, -1)),
    'bottom': ((1, 0, 0), (0, 0, 1)),
}


def render_mesh_views(
    vertices: np.ndarray,
    triangles: np.ndarray,
    colors: np.ndarray,
    size: int = 512,
):
    """
    Render six orthographic RGB previews with a shared framing scale.

    Parameters
    ----------
    vertices : numpy.ndarray
        Vertices of shape ``(V, 3)`` in the common object frame.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    colors : numpy.ndarray
        RGB colors of shape ``(V, 3)`` with values in [0, 255].
    size : int, optional
        Width and height in pixels of each square preview. Defaults to 512.

    Yields
    ------
    tuple[str, PIL.Image.Image]
        View name and shaded RGB preview for each of the six directions.
    """
    centered = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    scale = size * 0.88 / np.ptp(vertices, axis=0).max()
    corners = vertices[triangles]
    normals = np.cross(
        corners[:, 1] - corners[:, 0],
        corners[:, 2] - corners[:, 0]
    )
    averaged = np.zeros_like(vertices)

    for indices in triangles.T:
        np.add.at(averaged, indices, normals)

    averaged /= np.maximum(
        np.linalg.norm(averaged, axis=1, keepdims=True),
        1e-8
    )

    for name, (right, up) in VIEWS.items():
        toward = np.cross(right, up)
        xy = np.column_stack(
            (centered @ right, -(centered @ up))
        ) * scale + size / 2
        depth = -(centered @ toward)
        shading = 0.5 + 0.5 * np.abs(averaged @ toward)
        visible, rgb = rasterize_mesh(
            xy=xy,
            depth=depth,
            triangles=triangles,
            shape=(size, size),
            attributes=colors * shading[:, None]
        )
        rgb[~np.isfinite(visible)] = (44, 46, 52)

        yield name, Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8))
