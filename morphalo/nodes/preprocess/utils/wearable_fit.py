"""Fit wearable meshes in neutral MHR space and carry them into target poses."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from morphalo.nodes.preprocess.utils.body_map import (
    CAMERA_AXES, HEAD_POINTS, body_skeleton_state, shaped_neutral_body,
)
from morphalo.nodes.preprocess.utils.body_render import orthographic_triangle_ids
from morphalo.nodes.preprocess.utils.wearable_collision import drape_over_posed_body


@dataclass
class WearableBody:
    """
    Store corresponding neutral and posed geometry for fitting wearables.

    MHR coordinates use centimetres, with X to the right in the front
    view, Y up, and Z toward the front of the body.

    Attributes
    ----------
    vertices, posed_vertices : numpy.ndarray
        Neutral and posed body vertices of shape ``(V, 3)`` in the same mesh
        order, before applying camera translation.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)`` for both body meshes.
    landmarks : dict[str, numpy.ndarray]
        Neutral body and head landmark positions keyed by anatomical name.
    skin_weights : numpy.ndarray
        Skinning weights of shape ``(V, J)`` for the body vertices and joints.
    rotations : numpy.ndarray
        Per-joint linear transforms of shape ``(J, 3, 3)`` that carry
        neutral offsets into the target pose, including relative scale.
    neutral_joints, posed_joints : numpy.ndarray
        Neutral and posed joint centers of shape ``(J, 3)``.
    joint_names : list[str]
        Names in the same order as the joint centers and transforms.
    translation : numpy.ndarray
        Target camera translation of shape ``(3,)`` in camera-space metres.
    """

    vertices: np.ndarray
    posed_vertices: np.ndarray
    triangles: np.ndarray
    landmarks: dict
    skin_weights: np.ndarray
    rotations: np.ndarray
    neutral_joints: np.ndarray
    posed_joints: np.ndarray
    joint_names: list[str]
    translation: np.ndarray


@torch.inference_mode()
def prepare_wearable_body(
    runtime,
    target,
    proportions,
    mesh,
    posed_vertices,
) -> WearableBody:
    """
    Prepare neutral geometry and joint transforms for the rendered body.

    Evaluate the same body mesh with a zero pose and zero camera
    translation so fitting uses the selected proportions and any configured
    body volume adjustments. Compute relative joint transforms from the
    neutral pose to the final target pose.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Supplies the MHR rig, parameter tables, and mesh topology.
    target : BodyEstimate
        Final pose and camera used for rendering.
    proportions : BodyProportions
        Shape and size coefficients used to render the mannequin.
    mesh : callable
        Accepts a body estimate and produces camera-space mesh vertices
        using the selected proportions and rest deformation.
    posed_vertices : numpy.ndarray
        Final body vertices of shape ``(V, 3)`` in camera-space metres.

    Returns
    -------
    WearableBody
        Geometry, anatomical landmarks, and joint data in MHR coordinates,
        together with the target camera translation in metres.
    """
    neutral_vertices, rest, names, landmarks = shaped_neutral_body(
        runtime, target, proportions, mesh,
    )
    landmarks.pop('c_neck')
    translation = target.camera_translation[0].numpy()
    character = runtime.rig.character_torch
    posed = body_skeleton_state(runtime, target, proportions)
    relative = (
        Rotation.from_quat(posed[:, 3:7])
        * Rotation.from_quat(rest[:, 3:7]).inv()
    )
    rotations = relative.as_matrix(
    ) * (posed[:, 7] / rest[:, 7])[:, None, None]

    skin = character.linear_blend_skinning
    weights = np.zeros((len(neutral_vertices), len(names)), dtype=np.float32)
    np.add.at(
        weights,
        (
            skin.vert_indices_flattened.numpy(),
            skin.skin_indices_flattened.numpy(),
        ),
        skin.skin_weights_flattened.numpy(),
    )

    return WearableBody(
        neutral_vertices,
        (posed_vertices - translation) / CAMERA_AXES,
        runtime.faces,
        landmarks,
        weights,
        rotations,
        rest[:, :3],
        posed[:, :3],
        names,
        translation,
    )


def load_wearable(path):
    """
    Load and validate a wearable mesh saved by TwoViewMesh.

    Parameters
    ----------
    path : str or pathlib.Path
        NPZ archive containing vertices, zero-based triangles, and RGB
        vertex colors.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Vertices of shape ``(V, 3)`` in template coordinates, triangle indices
        of shape ``(T, 3)``, and unsigned 8-bit RGB colors of shape
        ``(T, 3)``. Each triangle color is the mean of its vertex colors.

    Raises
    ------
    ValueError
        If an array is missing or has invalid dimensions, values, or indices.
    """
    with np.load(path, allow_pickle=False) as data:

        if not {'vertices', 'triangles', 'colors'} <= set(data.files):
            raise ValueError(
                f'{path}: expected vertices, triangles, and colors'
            )

        vertices, triangles, colors = (
            data[key] for key in ('vertices', 'triangles', 'colors')
        )

    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 3
        or vertices.dtype.kind not in 'iuf'
        or not np.isfinite(vertices).all()
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or not len(triangles)
        or triangles.dtype.kind not in 'iu'
        or (triangles < 0).any()
        or (triangles >= len(vertices)).any()
        or colors.shape != vertices.shape
        or colors.dtype.kind not in 'iuf'
        or not np.isfinite(colors).all()
        or (colors < 0).any()
        or (colors > 255).any()
    ):
        raise ValueError(f'{path}: invalid wearable mesh arrays')

    triangle_colors = np.rint(colors[triangles].mean(axis=1)).astype(np.uint8)

    return vertices.astype(np.float64), triangles, triangle_colors


def _template_anchors(landmarks, names):
    """
    Collect anatomical anchors from the registered template views.

    Average the XY positions when the same landmark appears in both
    views. Use the available position when it appears in only one.

    Parameters
    ----------
    landmarks : dict
        Landmark records by view and name, with registered XY coordinates.
    names : iterable of str
        Anatomical names to consider, in the desired output order.

    Returns
    -------
    dict[str, numpy.ndarray]
        Available XY anchors keyed by anatomical name.

    Raises
    ------
    ValueError
        If a supplied view, landmark record, or XY coordinate is invalid.
    """
    views = {side: landmarks.get(side, {}) for side in ('front', 'back')}

    if any(not isinstance(points, dict) for points in views.values()):
        raise ValueError(
            'expected landmark dictionaries for the front and back views'
        )

    anchors = {}

    for name in names:
        points = []

        for side, view in views.items():
            point = view.get(name)

            if point is None:
                continue

            if not isinstance(point, dict):
                raise ValueError(f'invalid {side} landmark {name}')

            xy = np.asarray(point.get('xy'), dtype=float)

            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError(
                    f'invalid XY coordinates for {side} landmark {name}'
                )

            points.append(xy)

        if points:
            anchors[name] = np.mean(points, axis=0)

    return anchors


def _fit_xy(xy, source, target):
    """
    Align template XY coordinates with an affine fit and a smooth correction.

    With more than three anchors, interpolate the residuals with a radial
    basis function. Reduce that correction farther from the landmarks.

    Parameters
    ----------
    xy : numpy.ndarray
        Wearable vertex positions of shape ``(V, 2)`` in template units.
    source, target : numpy.ndarray
        Corresponding landmark positions of shape ``(N, 2)`` in template
        units and neutral MHR centimetres, respectively.

    Returns
    -------
    tuple[numpy.ndarray, float]
        Fitted XY coordinates in MHR centimetres and a depth scale derived
        from the area scale of the affine transform.

    Raises
    ------
    ValueError
        If the template landmarks coincide or do not span two dimensions.
    """
    center = source.mean(axis=0)
    size = np.ptp(source, axis=0).max()

    if size <= 1e-8:
        raise ValueError('wearable landmarks coincide')

    control = (source - center) / size
    query = (xy - center) / size
    design = np.column_stack((control, np.ones(len(control))))
    affine, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)

    if rank != 3:
        raise ValueError(
            'wearable fitting requires three noncollinear landmarks'
        )

    mapped = query @ affine[:2] + affine[2]

    if len(control) > 3:
        residual = RBFInterpolator(
            control,
            target - design @ affine,
            smoothing=1e-5,
        )
        distance = np.linalg.norm(
            query[:, None] - control, axis=-1
        ).min(axis=1)
        mapped += residual(query) * np.exp(-2 * distance ** 2)[:, None]

    depth_scale = np.sqrt(abs(np.linalg.det(affine[:2]))) / size

    return mapped, depth_scale


def _surface_support(body: WearableBody, xy, sign):
    """
    Locate corresponding neutral and posed surface samples for wearable vertices.

    Rasterize the neutral body from each requested side. Outside the
    silhouette, use the nearest covered raster sample. Apply the same
    triangle indices and barycentric weights to the posed body.

    Parameters
    ----------
    body : WearableBody
        Neutral and posed body geometry in MHR centimetres.
    xy : numpy.ndarray
        Neutral wearable positions of shape ``(V, 2)`` in MHR centimetres.
    sign : numpy.ndarray
        Side of the body to sample for each vertex. Use ``1`` for front
        and ``-1`` for back.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Three vertex indices, three barycentric weights, a neutral point,
        and a posed point per wearable vertex. Each array has shape
        ``(V, 3)``.

    Raises
    ------
    ValueError
        If the selected neutral geometry has no projectable surface.
    """
    faces = body.triangles

    low = body.vertices[:, :2].min(axis=0)
    pixels = (body.vertices[:, :2] - low) * 3 + 1
    width, height = np.ceil(pixels.max(axis=0)).astype(int) + 2
    indices = np.empty((len(xy), 3), dtype=np.int64)
    bary = np.empty((len(xy), 3))

    for side in (1, -1):
        chosen = sign == side

        if not chosen.any():
            continue

        ids = orthographic_triangle_ids(
            pixels.astype(np.float32),
            body.vertices[:, 2] * side,
            faces,
            width=width,
            height=height,
        )

        if not (ids >= 0).any():
            raise ValueError(
                'the neutral body has no projectable surface for the wearable'
            )

        nearest = distance_transform_edt(
            ids < 0,
            return_distances=False,
            return_indices=True,
        )
        position = (xy[chosen] - low) * 3 + 1
        x, y = np.clip(
            np.rint(position).astype(int),
            (0, 0),
            (width - 1, height - 1),
        ).T
        missing = ids[y, x] < 0
        row, col = nearest[:, y[missing], x[missing]]
        x[missing], y[missing] = col, row
        indices[chosen] = faces[ids[y, x]]

        local = np.where(missing[:, None], np.column_stack((x, y)), position)
        triangle = pixels[indices[chosen]]
        a, b = triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]
        dx, dy = (local - triangle[:, 0]).T
        determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        u = (dx * b[:, 1] - dy * b[:, 0]) / determinant
        v = (a[:, 0] * dy - a[:, 1] * dx) / determinant
        blend = np.clip(np.column_stack((1 - u - v, u, v)), 0, 1)
        bary[chosen] = blend / blend.sum(axis=1, keepdims=True)

    rest = np.einsum('nt,ntc->nc', bary, body.vertices[indices])
    posed = np.einsum('nt,ntc->nc', bary, body.posed_vertices[indices])

    return indices, bary, rest, posed


def _pose_on_surface(body, fitted, support):
    """
    Carry each wearable vertex into the target pose using its surface support.

    Interpolate the body skinning weights and use the blended joint
    transforms to carry the offset from the supporting surface point.

    Parameters
    ----------
    body : WearableBody
        Skinning weights and relative joint transforms.
    fitted : numpy.ndarray
        Fitted neutral wearable positions of shape ``(V, 3)``.
    support : tuple
        Indices, barycentric weights, and neutral and posed points from
        ``_surface_support``, in vertex order.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Posed wearable positions of shape ``(V, 3)`` in MHR centimetres
        and blended joint transforms of shape ``(V, 3, 3)``.
    """
    indices, bary, rest, posed = support
    vertex_weights = np.einsum('nt,ntj->nj', bary, body.skin_weights[indices])
    blended = (
        vertex_weights @ body.rotations.reshape(-1, 9)
    ).reshape(-1, 3, 3)

    return (
        posed + np.einsum('nij,nj->ni', blended, fitted - rest),
        blended,
    )


def _head_shape(body):
    """
    Build a convex fitting hull from the neutral vertices above the neck.

    Parameters
    ----------
    body : WearableBody
        Neutral head geometry, neck joint, and ear landmarks.

    Returns
    -------
    tuple[ConvexHull, numpy.ndarray, numpy.ndarray]
        Head hull, an interior center for radial clearance, and the neutral
        head vertices in MHR centimetres.
    """
    neck = body.neutral_joints[body.joint_names.index('c_neck')]
    ears = np.stack([body.landmarks['l_ear'], body.landmarks['r_ear']])
    scalp = body.vertices[body.vertices[:, 1] >= neck[1] + 1.0]
    hull = ConvexHull(scalp)

    center = (scalp.min(axis=0) + scalp.max(axis=0)) / 2
    center[:2] = ears.mean(axis=0)[:2]

    if (hull.equations[:, :3] @ center + hull.equations[:, 3] >= 0).any():
        center = scalp.mean(axis=0)

    return hull, center, scalp


def _clear_head(points, hull, center, clearance):
    """
    Move points inside the expanded head hull outward along radial rays.

    Parameters
    ----------
    points : numpy.ndarray
        Neutral wearable vertices of shape ``(V, 3)`` in MHR centimetres.
    hull : ConvexHull
        Neutral head hull in the same frame.
    center : numpy.ndarray
        Origin of the rays, inside the head hull.
    clearance : float
        Distance in centimetres by which each hull plane is moved outward.

    Returns
    -------
    numpy.ndarray
        Copy of the vertices with those inside the expanded hull moved
        to its boundary.
    """
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    interior = -(normals @ center + offsets) + clearance
    result = points.copy()

    for start in range(0, len(points), 1024):
        subset = result[start:start + 1024]
        rays = subset - center
        near_center = np.linalg.norm(rays, axis=1) < 1e-7
        rays[near_center, 2] = 1e-7

        dots = rays @ normals.T
        ratios = np.divide(
            interior,
            dots,
            out=np.full_like(dots, np.inf),
            where=dots > 0,
        )
        factors = np.maximum(1, ratios.min(axis=1))
        subset[:] = center + rays * factors[:, None]

    return result


def _gravity_pose(neutral, rigid, pivot, rotation, mobility):
    """Align the hanging shape with the head's heading and world negative Y."""
    right = rotation[:, 0]
    yaw = (
        np.arctan2(-right[2], right[0])
        if np.linalg.norm(right[[0, 2]]) > 1e-8
        else np.arctan2(rotation[0, 2], rotation[2, 2])
    )
    heading = Rotation.from_euler('y', yaw).as_matrix() * np.linalg.norm(right)
    hanging = (neutral - pivot[0]) @ heading.T + pivot[1]

    return rigid + mobility[:, None] * (hanging - rigid)


def fit_wearable(
    vertices,
    landmarks,
    body: WearableBody,
    *,
    triangles,
    mode,
    clearance_cm,
):
    """
    Fit a wearable to the neutral mannequin and apply the final target pose.

    Align all vertices using the named template landmarks. Body wearables
    follow the sampled front or rear body surface. Head wearables clear
    the neutral head hull and follow the head joint. Hair keeps the crown
    and joined seams attached to the head while the free lengths hang
    along negative MHR Y and deflect where they contact the posed body.

    Parameters
    ----------
    vertices : numpy.ndarray
        Wearable vertices of shape ``(V, 3)`` in template coordinates.
        Positive Z points toward the front view.
    landmarks : dict
        Records keyed by view and anatomical name. Fitting uses the
        registered ``xy`` coordinates from the TwoViewMesh output.
    body : WearableBody
        Body geometry and joint transforms for this render.
    triangles : numpy.ndarray
        Wearable triangle indices for propagating drape offsets.
    mode : {'body', 'head', 'hair'}
        Attachment and pose transfer strategy.
    clearance_cm : float
        Requested gap in centimetres between the wearable and body.

    Returns
    -------
    tuple[numpy.ndarray, list[str]]
        Fitted vertices in camera-space metres, in the original vertex
        order, and the anatomical names used to align the mesh.

    Raises
    ------
    ValueError
        If there are fewer than three noncollinear anchors, if either
        ear landmark is missing in head or hair mode, or if the selected
        body surface cannot be projected.
    """
    names = HEAD_POINTS if mode == 'head' else body.landmarks
    anchors = _template_anchors(landmarks, names)

    if len(anchors) < 3:
        raise ValueError(
            'wearable fitting requires at least three named anatomical landmarks'
        )

    if mode in ('head', 'hair') and not {'l_ear', 'r_ear'} <= anchors.keys():
        raise ValueError('head and hair fitting require both ear landmarks')

    xy, scale = _fit_xy(
        vertices[:, :2],
        np.stack(list(anchors.values())),
        np.stack([body.landmarks[name][:2] for name in anchors]),
    )
    side = np.where(vertices[:, 2] >= 0, 1, -1)

    if mode == 'body':
        support = _surface_support(body, xy, side)
        surface = support[2]
        depth = surface[:, 2] + side * (
            clearance_cm + scale * np.abs(vertices[:, 2])
        )
        posed, _ = _pose_on_surface(
            body,
            np.column_stack((xy, depth)),
            support,
        )

    else:
        hull, center, scalp = _head_shape(body)
        source_ear_y = (anchors['l_ear'][1] + anchors['r_ear'][1]) / 2
        crown = np.abs(vertices[vertices[:, 1] >= source_ear_y, 2])
        source_depth = np.percentile(crown, 90) if crown.size else 0

        if source_depth > 1e-6:
            scale = (np.ptp(scalp[:, 2]) / 2 + clearance_cm) / source_depth

        head_z = center[2] + vertices[:, 2] * scale
        fitted = _clear_head(
            np.column_stack((xy, head_z)),
            hull,
            center,
            clearance_cm,
        )
        joint = body.joint_names.index('c_head')
        posed = (
            (fitted - body.neutral_joints[joint]) @ body.rotations[joint].T
            + body.posed_joints[joint]
        )

        if mode == 'hair':
            shoulders = (
                body.landmarks['l_uparm'][1] + body.landmarks['r_uparm'][1]
            ) / 2
            blend = np.clip(
                (center[1] - xy[:, 1]) / max(center[1] - shoulders, 1),
                0,
                1,
            )
            blend = blend ** 2 * (3 - 2 * blend)
            # Seam triangles connect the front and rear sheets at the blue
            # guides. Keep both sides of that attachment with the crown.
            seam = side[triangles]
            joined = (seam != seam[:, :1]).any(axis=1)
            blend[triangles[joined]] = 0

            head_center = (
                (center - body.neutral_joints[joint]) @ body.rotations[joint].T
                + body.posed_joints[joint]
            )
            hanging = _gravity_pose(
                neutral=fitted,
                rigid=posed,
                pivot=(center, head_center),
                rotation=body.rotations[joint],
                mobility=blend,
            )
            forward = body.rotations[body.joint_names.index('c_spine3'), [0, 2], 2]
            forward /= max(np.linalg.norm(forward), 1e-8)
            posed = drape_over_posed_body(
                gravity=hanging,
                neutral=fitted,
                triangles=triangles,
                mobility=blend,
                body_vertices=body.posed_vertices,
                body_triangles=body.triangles,
                clearance=clearance_cm,
                outward=side[:, None] * forward,
            )

    camera_vertices = posed * CAMERA_AXES + body.translation

    return camera_vertices.astype(np.float32), list(anchors)
