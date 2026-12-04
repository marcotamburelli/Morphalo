"""Rasterize a camera-space body mesh into an RGBA conditioning image."""

from collections.abc import Callable

import numpy as np
from PIL import Image


NEAR_PLANE = 1e-4
CANVAS_MARGIN_FRACTION = 0.03


def _project_vertices(
    vertices: np.ndarray,
    *,
    width: int,
    height: int,
    focal: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel positions in the target frame and inverse depths."""
    inverse_z = 1.0 / np.maximum(vertices[:, 2], NEAR_PLANE)
    projected = vertices[:, :2] * (focal * inverse_z[:, None])
    projected += np.array((width / 2, height / 2), dtype=projected.dtype)

    return projected, inverse_z


def fit_body_canvas(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    width: int,
    height: int,
    focal: float,
) -> tuple[int, int, int, int]:
    """
    Determine how much to expand the target canvas for the projected mesh.

    Parameters
    ----------
    vertices : numpy.ndarray
        Mesh vertices in camera-space metres.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``. Only triangles in
        front of the near plane contribute to the projected bounds.
    width, height : int
        Original target dimensions in pixels.
    focal : float
        Target focal length in pixels.

    Returns
    -------
    tuple[int, int, int, int]
        Left, top, right, and bottom padding in pixels. A side that overflows
        also receives a margin of 3% of the full projected mesh height.
    """
    triangles_in_front = triangles[np.all(vertices[triangles, 2] >= NEAR_PLANE, axis=1)]

    if not triangles_in_front.size:
        return (0, 0, 0, 0)

    projected, _ = _project_vertices(
        vertices[np.unique(triangles_in_front)],
        width=width,
        height=height,
        focal=focal,
    )
    lower = projected.min(axis=0).astype(np.float64)
    upper = projected.max(axis=0).astype(np.float64)
    overflow = (*(-lower), *(upper - (width - 1, height - 1)))
    margin = CANVAS_MARGIN_FRACTION * (upper[1] - lower[1])
    left, top, right, bottom = (
        int(np.ceil(distance + margin)) if distance > 0 else 0
        for distance in overflow
    )

    return left, top, right, bottom


def trim_body_canvas(
    image: Image.Image,
    *,
    background_color: tuple[int, int, int] | None,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """
    Crop a mannequin render to its visible pixels and apply a background.

    Parameters
    ----------
    image : PIL.Image.Image
        RGBA render with a transparent background and opaque mesh pixels.
    background_color : tuple[int, int, int] or None
        RGB fill to apply after cropping. Use ``None`` for a transparent
        background.

    Returns
    -------
    tuple[PIL.Image.Image, tuple[int, int, int, int]]
        Cropped RGBA image and its ``(left, top, right, bottom)`` bounds
        in the original render canvas. Right and bottom are exclusive.

    Raises
    ------
    ValueError
        If the input contains no visible mesh pixels.
    """
    bbox = image.getchannel('A').getbbox()

    if bbox is None:
        raise ValueError('MHR render contains no visible pixels to trim')

    image = image.crop(bbox)

    if background_color is not None:
        background = Image.new('RGBA', image.size, (*background_color, 255))
        background.alpha_composite(image)
        image = background

    return image, bbox


def _vertex_shading(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """
    Compute a shading multiplier for each vertex in camera space.

    The cross product of each triangle's edges gives a normal whose magnitude
    is proportional to its area. Sum the incident triangle normals at each
    vertex and normalize the result to obtain a smooth vertex normal. The
    diffuse contribution is the clamped dot product with a light above and to
    the left of the camera. Half illumination preserves the base color.
    A vertex with a zero accumulated normal receives the shadow multiplier.

    Parameters
    ----------
    vertices : numpy.ndarray
        Floating-point mesh vertices of shape ``(V, 3)`` in camera space.
        X points right, Y points down, and Z increases away from the camera.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``, with consistent
        outward-facing winding.

    Returns
    -------
    numpy.ndarray
        Shading multipliers of shape ``(V,)`` in the range [0.8, 1.2].
        The renderer interpolates these values across each visible triangle
        before multiplying the base RGB color.
    """
    triangle_vertices = vertices[triangles]
    triangle_normals = np.cross(
        triangle_vertices[:, 1] - triangle_vertices[:, 0],
        triangle_vertices[:, 2] - triangle_vertices[:, 0],
    )
    normals = np.zeros_like(vertices)

    for corner in triangles.T:
        np.add.at(normals, corner, triangle_normals)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(norms, 1e-12)

    # Place the base color at the midpoint between shadows and highlights.
    light = np.array((-0.35, -0.45, -0.82), dtype=np.float32)
    diffuse = np.clip(normals @ light, 0, 1)

    return 1.0 + 0.4 * (diffuse - 0.5)


def _rasterize_triangles(
    projected: np.ndarray,
    vertex_depth: np.ndarray,
    triangles: np.ndarray,
    triangle_ids: np.ndarray,
    z_buffer: np.ndarray,
    *,
    left: int = 0,
    top: int = 0,
):
    """
    Rasterize selected triangles into a depth buffer.

    Update the buffer in place before yielding each triangle's visible
    pixels. Later triangles can replace pixels when they are closer.

    Parameters
    ----------
    projected : numpy.ndarray
        Vertex positions of shape ``(V, 2)`` in unpadded pixel coordinates.
    vertex_depth : numpy.ndarray
        Depth values of shape ``(V,)`` that interpolate linearly in screen
        space. Larger values are closer to the camera.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    triangle_ids : numpy.ndarray
        One-dimensional array of triangle indices in rasterization order.
    z_buffer : numpy.ndarray
        Writable depth buffer of shape ``(height, width)`` in canvas
        coordinates. The caller initializes it for the chosen depth metric.
    left, top : int, optional
        Pixel offsets from the unpadded projection to the output canvas.

    Yields
    ------
    tuple
        Triangle index, its three vertex indices, the bounding-box slices in
        the canvas, a boolean mask of pixels that passed the depth test,
        the three screen-space barycentric weights, and the interpolated
        depths within the bounding box.
    """
    height, width = z_buffer.shape
    # Sample in target coordinates and write into the padded canvas.
    pixel_x = np.arange(-left, width - left, dtype=np.float32)[None, :]
    pixel_y = np.arange(-top, height - top, dtype=np.float32)[:, None]

    for triangle_id in triangle_ids:
        indices = triangles[triangle_id]
        xy = projected[indices]
        x0 = max(0, int(np.ceil(xy[:, 0].min())) + left)
        x1 = min(width, int(np.floor(xy[:, 0].max())) + left + 1)
        y0 = max(0, int(np.ceil(xy[:, 1].min())) + top)
        y1 = min(height, int(np.floor(xy[:, 1].max())) + top + 1)

        if x0 >= x1 or y0 >= y1:
            continue

        edge_b, edge_c = xy[1:] - xy[0]
        area = edge_b[0] * edge_c[1] - edge_b[1] * edge_c[0]

        if abs(area) < 1e-8:
            continue

        x = pixel_x[:, x0:x1] - xy[0, 0]
        y = pixel_y[y0:y1] - xy[0, 1]
        b = (x * edge_c[1] - y * edge_c[0]) / area
        c = (edge_b[0] * y - edge_b[1] * x) / area
        a = 1 - b - c

        za, zb, zc = vertex_depth[indices]
        depth = a * za + b * zb + c * zc
        region = np.s_[y0:y1, x0:x1]
        nearer = (
            (a >= -1e-6)
            & (b >= -1e-6)
            & (c >= -1e-6)
            & (depth > z_buffer[region])
        )

        if not nearer.any():
            continue

        z_buffer[region][nearer] = depth[nearer]
        yield triangle_id, indices, region, nearer, (a, b, c), depth


def orthographic_triangle_ids(
    projected: np.ndarray,
    depth: np.ndarray,
    triangles: np.ndarray,
    *,
    width: int,
    height: int,
    depth_buffer: np.ndarray | None = None,
) -> np.ndarray:
    """
    Rasterize an orthographic projection to a map of visible mesh triangles.

    Interpolate triangle depth in screen space and select the closest
    surface at each pixel. The triangle IDs can be used to transfer a
    two-dimensional coverage mask back to the mesh.

    Parameters
    ----------
    projected : numpy.ndarray
        Orthographically projected vertices of shape ``(V, 2)`` in pixel
        coordinates, with X pointing right and Y pointing down.
    depth : numpy.ndarray
        Per-vertex depth values of shape ``(V,)``. Larger values are closer
        to the camera.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    width, height : int
        Output canvas dimensions in pixels.
    depth_buffer : numpy.ndarray or None, optional
        Writable float buffer of shape ``(height, width)``. When supplied,
        receives visible depths and negative infinity outside the mesh.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(height, width)``. Each covered pixel
        contains the row index of the nearest triangle in ``triangles``.
        Background pixels contain ``-1``.
    """
    if depth_buffer is None:
        depth_buffer = np.empty((height, width), dtype=np.float32)

    depth_buffer.fill(-np.inf)
    visible_triangle_ids = np.full((height, width), -1, dtype=np.int32)

    for triangle_id, _, region, nearer, _, _ in _rasterize_triangles(
        projected, depth, triangles, np.arange(len(triangles)), depth_buffer,
    ):
        visible_triangle_ids[region][nearer] = triangle_id

    return visible_triangle_ids


def render_body(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    width: int,
    height: int,
    focal: float,
    body_color: tuple[int, int, int],
    background_color: tuple[int, int, int] | None,
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    triangle_colors: np.ndarray | None = None,
    sample_colors: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> Image.Image:
    """
    Project and shade a mesh with a perspective camera.

    The principal point is centered in the original target frame. Padding
    translates that frame within the output canvas.
    An inverse-depth buffer selects the nearest surface at each pixel.
    The renderer skips triangles with any vertex at a depth below 0.1 mm.

    Parameters
    ----------
    vertices : numpy.ndarray
        Mesh vertices of shape ``(V, 3)`` in camera-space metres, with X
        rightward, Y downward, and Z increasing away from the camera.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    width, height : int
        Target dimensions in pixels, before padding.
    focal : float
        Target focal length in pixels.
    body_color : tuple[int, int, int]
        Base RGB color used for the whole mesh when ``triangle_colors`` is
        ``None``. Components are in [0, 255].
    background_color : tuple[int, int, int] or None
        Opaque RGB fill, or ``None`` for a transparent background.
    padding : tuple[int, int, int, int], optional
        Left, top, right, and bottom canvas extension in pixels.
    triangle_colors : numpy.ndarray or None, optional
        Base RGB colors of shape ``(T, 3)`` in the same row order as
        ``triangles``. Components are in [0, 255]. Each visible pixel uses the
        color of its nearest triangle, multiplied by the interpolated
        lighting. Defaults to ``None``.
    sample_colors : callable or None, optional
        Receives the visible triangle indices, perspective-correct
        barycentric weights, and base RGB colors in pixel order. Returns
        the base color to shade for each visible pixel.

    Returns
    -------
    PIL.Image.Image
        RGBA image with alpha 255 at visible mesh pixels.

    Raises
    ------
    ValueError
        If the projected mesh covers no pixel in the output frame.
    """
    triangle_ids_in_front = np.flatnonzero(
        np.all(vertices[triangles, 2] >= NEAR_PLANE, axis=1))
    projected, inverse_z = _project_vertices(
        vertices, width=width, height=height, focal=focal)
    left, top, right, bottom = padding
    width += left + right
    height += top + bottom
    shading = _vertex_shading(vertices, triangles)

    z_buffer = np.zeros((height, width), dtype=np.float32)
    illumination = np.zeros_like(z_buffer)
    visible_triangle_ids = None
    barycentric = None

    if triangle_colors is not None or sample_colors is not None:
        visible_triangle_ids = np.zeros((height, width), dtype=np.int32)

    if sample_colors is not None:
        barycentric = np.zeros((height, width, 3), dtype=np.float32)

    for triangle_id, indices, region, nearer, (a, b, c), depth in _rasterize_triangles(
        projected, inverse_z, triangles, triangle_ids_in_front, z_buffer, left=left, top=top,
    ):
        za, zb, zc = inverse_z[indices]
        # Perspective-correct interpolation across the winning triangle.
        shade_a, shade_b, shade_c = shading[indices]
        lit = (
            a[nearer] * za * shade_a
            + b[nearer] * zb * shade_b
            + c[nearer] * zc * shade_c
        )
        illumination[region][nearer] = lit / depth[nearer]

        if visible_triangle_ids is not None:
            visible_triangle_ids[region][nearer] = triangle_id

        if barycentric is not None:
            weights = np.column_stack((a[nearer] * za, b[nearer] * zb, c[nearer] * zc))
            barycentric[region][nearer] = weights / depth[nearer, None]

    visible = z_buffer > 0

    if not visible.any():
        raise ValueError(
            'MHR mesh does not cover any pixels in the target frame'
        )

    rgba = np.zeros((height, width, 4), dtype=np.uint8)

    if background_color is not None:
        rgba[:] = (*background_color, 255)

    colors = np.asarray(body_color)

    if triangle_colors is not None:
        colors = triangle_colors[visible_triangle_ids[visible]].astype(
            colors.dtype,
            copy=False
        )

    if sample_colors is not None:
        colors = sample_colors(
            visible_triangle_ids[visible],
            barycentric[visible],
            np.broadcast_to(colors, (np.count_nonzero(visible), 3)),
        )

    # Use one gain for all channels, including near-white highlights.
    highlight_limit = 255 / np.maximum(colors.max(axis=-1), 1)
    gain = np.minimum(illumination[visible], highlight_limit)
    rgba[visible, :3] = np.rint(gain[:, None] * colors).clip(0, 255).astype(np.uint8)
    rgba[visible, 3] = 255

    return Image.fromarray(rgba)
