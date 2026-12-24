"""Per-source diagnostic views of the Anny reconstruction pipeline."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from .anny_body_fitting import project_vertices
from .local_chamfer import PointmapTransform
from .anny_render import render_mesh, shade_surface


@dataclass
class InitialGeometry:
    """Snapshot of the exact initialization used to calibrate visibility."""

    xyz: np.ndarray
    uv: np.ndarray
    visible: np.ndarray
    depth_tolerance: float

    @classmethod
    def capture(cls, xyz, uv, visible, grid):
        """Keep only the initial surface and the actual voxel selection."""
        return cls(xyz.cpu().numpy(), uv.cpu().numpy(), visible.cpu().numpy(),
                   grid.cell_depth)


def _draw_chain(canvas, points, color):
    """Connect successive finite joints, breaking the chain at missing points."""
    previous = None
    for point in points:
        if point is None or not np.isfinite(point).all():
            previous = None
            continue
        current = tuple(np.rint(point).astype(int))
        if previous is not None:
            cv2.line(canvas, previous, current, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, current, 4, color, -1, cv2.LINE_AA)
        previous = current


def _draw_anny_skeleton(image, joints):
    """Overlay the fitted rig in full-frame coordinates on a clean render copy."""
    canvas = image.copy()
    cyan = (0, 220, 255)
    _draw_chain(canvas, [joints[k] for k in ('root', 'spine05', 'spine04', 'spine03', 'spine02',
                                             'spine01', 'neck01', 'neck02', 'neck03', 'head')], cyan)
    for side in ('L', 'R'):
        _draw_chain(canvas, [joints['root']] + [joints[f'{k}.{side}'] for k in
                                                ('pelvis', 'upperleg01', 'lowerleg01', 'foot', 'toe1-1')], cyan)
        _draw_chain(canvas, [joints['spine01']] + [joints[f'{k}.{side}'] for k in
                                                   ('clavicle', 'shoulder01', 'upperarm01', 'lowerarm01', 'wrist')], cyan)

    return canvas


def _draw_mediapipe_skeleton(image, landmarks, origin):
    """Overlay observed landmarks after undoing the crop offset."""
    canvas = image.copy()
    pink, orange = (255, 65, 205), (255, 165, 40)
    # Break segments at missing landmarks instead of joining across gaps.
    xy = landmarks.xy + origin
    strong = getattr(landmarks, 'strong', landmarks.valid)

    for ids in ((11, 12, 24, 23, 11), (11, 13, 15), (12, 14, 16),
                (23, 25, 27, 31), (24, 26, 28, 32)):
        _draw_chain(canvas, [xy[i] if landmarks.valid[i]
                    else None for i in ids], pink)

    for point in xy[landmarks.valid & ~strong]:
        cv2.circle(canvas, tuple(np.rint(point).astype(int)), 4, orange, -1)

    return canvas


def _pointmap_views(points, mask):
    """Show near points in white and estimate normals inside continuous patches."""
    valid = mask & np.isfinite(points).all(-1)
    z = points[..., 2]
    low, high = np.percentile(z[valid], (2, 98))
    depth = np.zeros_like(z, dtype=np.uint8)
    depth[valid] = 230 - 200 * \
        np.clip((z[valid] - low) / max(high - low, 1e-8), 0, 1)
    # Ignore background and depth jumps when estimating tangent vectors.
    # A missing neighbour leaves ambient shading rather than a false edge.
    clean = np.where(valid[..., None], points, 0.)
    dx, dy = np.diff(clean, axis=1), np.diff(clean, axis=0)
    threshold = max(.08 * (high - low), 1e-6)
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
    ok &= (abs(dx[:-1, :, 2]) <= threshold) & (abs(dy[:, :-1, 2]) <= threshold)
    normals = np.zeros_like(clean)
    normals[:-1, :-1][ok] = np.cross(dx[:-1][ok], dy[:, :-1][ok])
    shaded = shade_surface(normals).astype(np.uint8)
    shaded[~valid] = 0

    return depth, shaded


def _overlay(rgb, render, depth):
    """Blend covered pixels only, preserving the original surroundings."""
    result = rgb.copy()
    covered = np.isfinite(depth)
    result[covered] = .45 * rgb[covered] + .55 * render[covered]

    return result


@torch.no_grad()
def save_source_debug(directory: Path, prefix, rgb, bbox, landmarks, pointmap,
                      mask, initial, fitted, model, alignment, preliminary_uv,
                      surface_level):
    """
    Save seventeen full-frame images before averaging and channel corrections.

    Parameters
    ----------
    directory, prefix : Path, str
        Existing debug directory and unique one-based source prefix.
    rgb, bbox : np.ndarray, tuple
        Original RGB image and actual exclusive crop bounds (x1, y1, x2, y2).
    landmarks, pointmap, mask : PoseLandmarksResult, np.ndarray, np.ndarray
        Observations in the same unscaled crop.
    initial : InitialGeometry
        Mesh and visibility selection captured before optimization.
    fitted, model : AnnyBody, Anny
        Per-image fitted parameters and their shared rig.
    alignment, preliminary_uv : SurfaceAlignment, np.ndarray
        Pre-fit registration and original landmark-camera projection.
        The input pointmap is still in its native units.
    surface_level : dict
        Last accepted surface-level record. Apply its depth correction
        after alignment, about the same pivot as the optimizer. The shaded
        field retains source pixel indexing. Overlays use reprojection.

    Returns
    -------
    dict
        Image paths keyed by diagnostic name for the source sidecar entry.
        The yellow crop box on the rotated view is a framing reference only.
    """
    x1, y1, x2, y2 = map(int, bbox)
    shape = rgb.shape[:2]
    paths = {}

    def save(name, image):
        canvas = Image.fromarray(image).convert('RGB')
        ImageDraw.Draw(canvas).rectangle(
            (x1, y1, x2 - 1, y2 - 1), outline=(255, 220, 0), width=2)
        path = directory / f'{prefix}_{name}.png'
        canvas.save(path)
        paths[name] = str(path)

    faces = model.get_triangular_faces().cpu().numpy()
    render, depth = render_mesh(initial.xyz, initial.uv, faces, shape)
    save('initial_pose', _draw_mediapipe_skeleton(render, landmarks, (x1, y1)))
    save('initial_overlay', _overlay(rgb, render, depth))

    # Plot exactly the vertices admitted by the voxel filter, including
    # possible false positives. Red flags a depth gap beyond one layer.
    selection = (render * .35).astype(np.uint8)
    pixels = np.rint(initial.uv[initial.visible]).astype(int)
    pixels = np.clip(pixels, 0, (shape[1] - 1, shape[0] - 1))
    reference = depth[pixels[:, 1], pixels[:, 0]]
    behind = initial.xyz[initial.visible,
                         2] > reference + initial.depth_tolerance
    colors = np.where(behind[:, None], (255, 55, 55), (40, 240, 130))
    colors[~np.isfinite(reference)] = (255, 165, 40)

    for i in np.argsort(behind):
        cv2.circle(
            selection,
            tuple(pixels[i]),
            1,
            tuple(colors[i].tolist()),
            -1
        )

    save('initial_visible', selection)

    # Put the crop back at its original offset without rescaling the XYZ field.
    for name, view in zip(('pointmap', 'pointmap_shaded'), _pointmap_views(pointmap, mask)):
        canvas = np.zeros_like(rgb)
        canvas[y1:y2, x1:x2] = view[..., None] if view.ndim == 2 else view
        save(name, canvas)

    # Outline the torso samples used to estimate relative depth.
    comparison = rgb.copy()
    corners = np.rint(alignment.diagnostics['region']).astype(np.int32)
    good = np.isfinite(preliminary_uv).all(1)
    from morphalo.nodes.rendering.rasterize import rasterize_mask
    silhouette = rasterize_mask(preliminary_uv, faces[good[faces].all(1)], shape)
    for binary, color in ((silhouette, (255, 135, 60)), (mask, (40, 235, 205))):
        contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        offset = (0, 0) if binary is silhouette else (x1, y1)
        cv2.drawContours(comparison, contours, -1, color, 2, offset=offset)
    cv2.polylines(comparison, [corners], True, (255, 255, 255), 2)
    save('alignment_region', comparison)

    # Reproject both surfaces with the same intrinsics. Drawing the
    # observation as translucent samples avoids inventing triangles
    # between disconnected depth layers on the rotated view.
    camera = alignment.camera
    pivot = np.asarray(alignment.diagnostics['pivot'])
    valid = mask.astype(bool) & np.isfinite(pointmap).all(2) & (pointmap[..., 2] > 0)
    observed = pointmap[valid] * alignment.scale

    def project(points):
        pixels = np.full((len(points), 2), np.nan)
        front = points[:, 2] > 0
        pixels[front] = (points[front, :2] / points[front, 2:]
                         * [camera.fx, camera.fy] + [camera.cx, camera.cy])
        return pixels

    def rotate(points):
        return (points - pivot)[:, [2, 1, 0]] * [1., 1., -1.] + pivot

    def overlay_samples(background, points):
        pixels = np.rint(project(points))
        u, v = pixels.T
        inside = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        u, v = pixels[inside].astype(int).T
        result = background.copy()
        result[v, u] = .45 * background[v, u] + .55 * np.array([20, 230, 195])
        return result

    def oblique_overlay(vertices, samples):
        # Use the same 45-degree rotation and pre-fit pivot for both views.
        half = np.sqrt(.5)
        rotation = np.array([[half, 0., half], [0., 1., 0.], [-half, 0., half]])
        oblique = (vertices - pivot) @ rotation.T + pivot
        background = render_mesh(oblique, project(oblique), faces, shape)[0]
        return overlay_samples(background, (samples - pivot) @ rotation.T + pivot)

    save('alignment_front', overlay_samples(render, observed))
    save('alignment_45', oblique_overlay(initial.xyz, observed))
    side = rotate(initial.xyz)
    side_render = render_mesh(side, project(side), faces, shape)[0]
    save('alignment_side', overlay_samples(side_render, rotate(observed)))

    output = model(**fitted.to_model_kwargs(model))
    root = output['bone_poses'][0, model.bone_labels.index('root'), :3, 3]
    camera = fitted.camera
    xyz, uv = project_vertices(output['vertices'][0], root, camera)
    xyz = xyz.cpu().numpy()
    render, depth = render_mesh(xyz, uv.cpu().numpy(), faces, shape)
    save('fitted', render)

    # Reuse the fitted forward pass. Project the bone heads through the
    # same camera and root as the surface without reapplying pose rotations.
    heads = output['bone_poses'][0, :, :3, 3]
    _, joint_uv = project_vertices(heads, root, camera)
    joints = dict(zip(model.bone_labels, joint_uv.cpu().numpy()))
    save('fitted_pose', _draw_anny_skeleton(render, joints))
    save('fitted_overlay', _overlay(rgb, render, depth))

    # Reuse the pre-fit pivot. Rotating about the new root would turn a
    # change of pivot into an apparent change in camera depth.
    side = rotate(xyz)
    side_render = render_mesh(side, project(side), faces, shape)[0]
    save('fitted_side', side_render)

    # Reuse the optimizer's Cartesian correction on the dense observation.
    # No extra translation belongs in the camera or the exported body.
    field = torch.as_tensor(pointmap * alignment.scale, dtype=torch.float32)
    correction = PointmapTransform(
        field.new_tensor(surface_level['pointmap_reference_z']),
        field.new_tensor(surface_level['pointmap_scale']),
        field.new_tensor(surface_level['pointmap_translation']),
    )
    corrected = correction.transform_points(field).numpy()
    samples = corrected[valid]
    save('fitted_alignment_front', overlay_samples(render, samples))
    save('fitted_alignment_side', overlay_samples(side_render, rotate(samples)))

    save('fitted_alignment_45', oblique_overlay(xyz, samples))

    canvas = np.zeros_like(rgb)
    canvas[y1:y2, x1:x2] = _pointmap_views(corrected, valid)[1]
    save('fitted_pointmap_shaded', canvas)

    return paths
