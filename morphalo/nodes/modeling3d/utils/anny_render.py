"""Render projected Anny surfaces with the shared CPU rasterizer."""

import numpy as np

from morphalo.nodes.rendering.rasterize import rasterize_mesh


def shade_surface(normals: np.ndarray) -> np.ndarray:
    """Return float RGB intensities in [0, 255] for camera-space normals.

    The light comes from above and left of the camera. Orient normals
    toward negative Z so either triangle winding and pointmap gradients
    can be displayed with the same matte material.
    """
    unit = normals / \
        np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    unit = np.where(unit[..., 2:] > 0, -unit, unit)
    diffuse = np.clip(unit @ np.array([-.35, -.45, -.82], np.float32), 0., 1.)

    return (0.28 + .72 * diffuse[..., None]) * np.array([219, 228, 239], np.float32)


def render_mesh(xyz, uv, faces, shape):
    """
    Render a shaded mesh and its reference depth in the projection frame.

    Parameters
    ----------
    xyz, uv : np.ndarray
        Camera coordinates (V, 3) and matching full-frame pixels (V, 2).
    faces : np.ndarray
        Triangular vertex indices (F, 3).
    shape : tuple of int
        Image height and width, in that order.

    Returns
    -------
    rgb : np.ndarray
        Shaded uint8 RGB surface on a dark background.
    depth : np.ndarray
        Nearest triangle depth in mesh units, with NaN outside the mesh.
        Use this buffer independently of the fitting visibility mask.
    """
    valid = np.isfinite(uv).all(1) & np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
    faces = faces[valid[faces].all(1)]
    a, b, c = xyz[faces].transpose(1, 0, 2)

    # Unnormalized cross products weight incident faces by area.
    normals = np.zeros_like(xyz)
    face_normals = np.cross(b - a, c - a)

    for indices in faces.T:
        np.add.at(normals, indices, face_normals)

    depth, colors = rasterize_mesh(
        uv, xyz[:, 2], faces, shape, shade_surface(normals), perspective=True,
    )
    colors[~np.isfinite(depth)] = (30, 33, 38)

    return colors.astype(np.uint8), depth
