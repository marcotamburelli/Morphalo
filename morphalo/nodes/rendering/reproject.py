"""
Build inverse sampling maps between projected meshes and sample image texture.

The perspective path checks visibility on both meshes. The affine path
interpolates displacement on the destination mesh, which callers can extend
into enclosed openings before converting it to a sampling map.
"""

import cv2
import numpy as np
from numpy.typing import ArrayLike

from .rasterize import rasterize_mesh


def rasterize_perspective_correspondence(
    source_xy: np.ndarray,
    source_z: np.ndarray,
    destination_xy: np.ndarray,
    destination_z: np.ndarray,
    triangles: ArrayLike,
    shape: tuple[int, int],
    *,
    depth_tolerance: float,
    protection: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Map destination pixels to visible positions on a corresponding source mesh.

    Parameters
    ----------
    source_xy, destination_xy : numpy.ndarray
        Projected vertices in image pixels. Both arrays have shape ``(N, 2)``
        and use the same vertex order.
    source_z, destination_z : numpy.ndarray
        Positive camera-space vertex depths of shape ``(N,)``. Smaller values
        indicate surfaces closer to the camera.
    triangles : array_like
        Shared zero-based triangle indices of shape ``(T, 3)``.
    shape : tuple[int, int]
        Height and width of the common image frame.
    depth_tolerance : float
        Maximum amount by which the mapped surface may lie behind the
        visible source surface, in source camera-space depth units.
    protection : numpy.ndarray or None, optional
        Source-frame protection image of shape ``(H, W)``. A correspondence
        is rejected if bilinear sampling gives a nonzero protection value.

    Returns
    -------
    source_mask, destination_mask : numpy.ndarray
        Boolean coverage for each mesh, with shape ``(H, W)``.
    sample_xy : numpy.ndarray
        Float32 array of shape ``(H, W, 2)`` containing source X/Y coordinates.
        Locations without a projected sample contain ``(-1, -1)``.
    valid : numpy.ndarray
        Boolean mask of correspondences that pass the source depth, image
        bounds, and protection checks. Use this mask when sampling texture.

    Notes
    -----
    Source depth is sampled bilinearly at the mapped point. If the nearest
    raster neighborhood contains uncovered pixels and interpolation is
    undefined, the nearest depth sample is used.
    """
    source_depth, _ = rasterize_mesh(
        source_xy, source_z, triangles, shape, perspective=True,
    )

    # Interpolate homogeneous source positions with destination perspective
    # weights, then divide by source Z to project into the source image.
    attributes = np.column_stack((source_xy * source_z[:, None], source_z))
    destination_depth, samples = rasterize_mesh(
        destination_xy, destination_z, triangles, shape, attributes, perspective=True,
    )
    source_mask = np.isfinite(source_depth)
    destination_mask = np.isfinite(destination_depth)
    sample_xy = np.full((*shape, 2), -1, dtype=np.float32)
    positive = destination_mask & (samples[..., 2] > 0)
    sample_xy[positive] = samples[positive, :2] / samples[positive, 2, None]

    # Interpolate depth on the same subpixel grid as RGB. At the silhouette,
    # uncovered neighbors make the interpolated depth undefined.
    source_depth = source_depth.astype(np.float32)
    visible_depth = cv2.remap(
        source_depth, sample_xy, None, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float('nan'),
    )
    nearest_depth = cv2.remap(
        source_depth, sample_xy, None, cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float('nan'),
    )
    visible_depth = np.where(np.isfinite(visible_depth),
                             visible_depth, nearest_depth)
    valid = positive & (samples[..., 2] <= visible_depth + depth_tolerance)
    valid &= (
        (sample_xy[..., 0] >= 0) & (sample_xy[..., 0] <= shape[1] - 1)
        & (sample_xy[..., 1] >= 0) & (sample_xy[..., 1] <= shape[0] - 1)
    )

    if protection is not None:
        protected = cv2.remap(
            protection, sample_xy, None, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        valid &= protected == 0

    return source_mask, destination_mask, sample_xy, valid


def rasterize_displacement(
    source_xy: np.ndarray,
    destination_xy: np.ndarray,
    destination_z: np.ndarray,
    triangles: ArrayLike,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate affine displacement from destination to source.

    Parameters
    ----------
    source_xy, destination_xy : numpy.ndarray
        Corresponding projected vertices of shape ``(N, 2)`` in image pixels.
    destination_z : numpy.ndarray
        Relative vertex depths of shape ``(N,)``. At overlaps, the smallest
        interpolated destination depth determines the visible triangle.
    triangles : array_like
        Shared zero-based triangle indices of shape ``(T, 3)``.
    shape : tuple[int, int]
        Destination raster height and width.

    Returns
    -------
    coverage : numpy.ndarray
        Boolean mask of the visible destination surface, of shape ``(H, W)``.
    displacement : numpy.ndarray
        Float32 array of shape ``(H, W, 2)``. Adding each vector to its
        destination pixel position gives the corresponding source position.
        Pixels outside coverage have zero displacement.
    """
    depth, displacement = rasterize_mesh(
        destination_xy, destination_z, triangles, shape,
        source_xy - destination_xy,
    )

    return np.isfinite(depth), displacement


def displacement_to_coordinates(displacement: np.ndarray) -> np.ndarray:
    """
    Convert inverse displacement into absolute source sampling positions.

    Parameters
    ----------
    displacement : numpy.ndarray
        Array of shape ``(H, W, 2)`` with X/Y offsets in pixels, stored in the
        destination frame.

    Returns
    -------
    numpy.ndarray
        A copy with the destination pixel grid added to the offsets, in the
        same shape and dtype as the input.
    """
    height, width = displacement.shape[:2]
    coordinates = displacement.copy()
    coordinates[..., 0] += np.arange(width, dtype=np.float32)
    coordinates[..., 1] += np.arange(height, dtype=np.float32)[:, None]

    return coordinates


def sample_texture(
    image: np.ndarray,
    sample_xy: np.ndarray,
    coverage: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """
    Bilinearly sample an image into the coordinate map's output frame.

    Parameters
    ----------
    image : numpy.ndarray
        Source image in the coordinate frame addressed by the sampling map.
    sample_xy : numpy.ndarray
        Float32 array of shape ``(H, W, 2)`` containing source X/Y coordinates
        for each destination pixel. Out-of-bounds coordinates sample the
        nearest source edge.
    coverage : numpy.ndarray
        Boolean destination mask of shape ``(H, W)``. Pixels outside it
        are set to zero.
    valid : numpy.ndarray or None, optional
        Boolean mask of valid correspondences, also of shape ``(H, W)``.
        Invalid pixels within coverage use the fallback image when supplied
        and zero otherwise. By default all covered correspondences are used.
    fallback : numpy.ndarray or None, optional
        Image in the destination frame, indexed only at covered pixels
        marked invalid by ``valid``.

    Returns
    -------
    numpy.ndarray
        Image with the source dtype and the sampling map's height and width.
    """
    sampled = cv2.remap(
        image, sample_xy, None, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sampled[~coverage] = 0

    if valid is not None:
        missing = coverage & ~valid
        sampled[missing] = 0 if fallback is None else fallback[missing]

    return sampled


def fill_enclosed_holes(mask: np.ndarray) -> np.ndarray:
    """
    Fill uncovered regions enclosed by a coverage mask.

    Parameters
    ----------
    mask : numpy.ndarray
        Two-dimensional boolean or binary coverage mask. True or one marks
        a covered pixel.

    Returns
    -------
    numpy.ndarray
        Boolean coverage mask of the same shape. Uncovered pixels connected
        to the image boundary through their four neighbors remain uncovered.
    """
    binary = np.asarray(mask, dtype=np.uint8)
    padded = cv2.copyMakeBorder(
        binary,
        1,
        1,
        1,
        1,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    exterior = (1 - padded).copy()
    flood_mask = np.zeros(
        (exterior.shape[0] + 2, exterior.shape[1] + 2),
        dtype=np.uint8,
    )
    cv2.floodFill(exterior, flood_mask, (0, 0), 0)
    holes = exterior[1:-1, 1:-1] > 0

    return np.asarray(mask, dtype=bool) | holes


def interpolate_displacement_holes(
    displacement: np.ndarray, holes: np.ndarray,
) -> np.ndarray:
    """
    Fill masked displacement vectors from their surrounding values.

    Parameters
    ----------
    displacement : numpy.ndarray
        Float32 array of shape ``(H, W, 2)`` containing inverse displacement
        in X/Y pixel units.
    holes : numpy.ndarray
        Boolean mask of shape ``(H, W)`` marking pixels to fill.

    Returns
    -------
    numpy.ndarray
        Displacement with each component inpainted independently using
        OpenCV's Navier–Stokes method. Unmasked values are preserved.
        If the mask is empty, the original array is returned.
    """
    if not holes.any():
        return displacement

    mask = holes.astype(np.uint8) * 255

    return np.stack([
        cv2.inpaint(component.copy(), mask, 3.0, cv2.INPAINT_NS)
        for component in np.moveaxis(displacement, -1, 0)
    ], axis=-1)
