"""Transfer anatomical coverage maps onto the canonical MHR mesh."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.spatial import QhullError
import torch

from morphalo.nodes.common.io import load_init_image
from morphalo.nodes.preprocess.utils.body_pose_fit import HEAD_VERTICES
from morphalo.nodes.preprocess.utils.body_render import orthographic_triangle_ids
from morphalo.nodes.preprocess.wiring import BodyMapBundle, BodyMapSpec
from third_party.instanthmr.parameters import pack_body
from third_party.instanthmr.runtime import InstantHMRRuntime


LANDMARK_COLOR = (0, 255, 0)
JOINTS = ('uparm', 'lowarm', 'wrist', 'upleg', 'lowleg', 'foot')
HEAD_POINTS = ('nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear')
LANDMARK_COUNT = 2 * len(JOINTS) + len(HEAD_POINTS)
REFERENCE_HEIGHT = 1024
CONTOUR_SAMPLES = 9
HEAD_SUPERSAMPLING = 4
CAMERA_AXES = np.array((0.01, -0.01, -0.01), dtype=np.float32)


@dataclass(frozen=True)
class HeadProjection:
    """
    Store a higher-resolution projection of the head.

    Attributes
    ----------
    triangle_ids : numpy.ndarray
        Global triangle indices in the supersampled view, with ``-1``
        for background.
    bounds : tuple[int, int, int]
        Left, right, and bottom edges in the base view. The top edge is
        zero. Right and bottom are exclusive.
    depth : numpy.ndarray
        Visible depths in the supersampled view.
    """

    triangle_ids: np.ndarray
    bounds: tuple[int, int, int]
    depth: np.ndarray


@dataclass(frozen=True)
class ReferenceView:
    """
    Store one orthographic view of the canonical MHR mesh for map transfer.

    Attributes
    ----------
    triangle_ids : numpy.ndarray
        Mesh triangle index at each pixel. Background pixels contain ``-1``.
    control_points : numpy.ndarray
        Landmark and contour positions of shape ``(N, 2)`` in (x, y)
        pixel order, used to align the template to the view.
    projected : numpy.ndarray
        Reference vertex coordinates in (pixel X, pixel Y, depth) order.
    depth : numpy.ndarray
        Visible depths in the base view, with negative infinity for background.
    depth_tolerance : float
        Width of one reference pixel in the units of the depth buffer.
    head : HeadProjection or None
        Higher-resolution visibility samples for the small head triangles.
    """

    triangle_ids: np.ndarray
    control_points: np.ndarray
    projected: np.ndarray
    depth: np.ndarray
    depth_tolerance: float
    head: HeadProjection | None = None


def _map_masks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract coverage and landmarks from a body map image.

    Find connected blobs of pure green and replace each marker pixel in
    the masks with the label of its nearest non-marker pixel. Black is
    background, white is uncovered body, and other colors mark coverage.

    Parameters
    ----------
    rgb : numpy.ndarray
        Image of shape ``(height, width, 3)`` with RGB values in [0, 255].

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Boolean silhouette and coverage masks of shape ``(height, width)``,
        followed by 17 marker centroids in (x, y) pixel order.

    Raises
    ------
    ValueError
        If the image does not contain exactly 17 separate green blobs.
    """
    markers = (rgb == LANDMARK_COLOR).all(axis=2)
    count, _, _, centers = cv2.connectedComponentsWithStats(
        markers.astype(np.uint8), connectivity=8,
    )

    if count - 1 != LANDMARK_COUNT:
        raise ValueError(
            f'expected {LANDMARK_COUNT} separate green landmarks, found {count - 1}'
        )

    silhouette = np.any(rgb != 0, axis=2)
    coverage = silhouette & np.any(rgb != 255, axis=2)
    nearest = distance_transform_edt(
        markers,
        return_distances=False,
        return_indices=True,
    )
    nearest = tuple(nearest[:, markers])
    silhouette[markers] = silhouette[nearest]
    coverage[markers] = coverage[nearest]

    return silhouette, coverage, centers[1:]


def _label_markers(
    silhouette: np.ndarray,
    centers: np.ndarray,
    side: str,
) -> dict[str, np.ndarray]:
    """
    Assign anatomical joint names to the landmark centroids.

    Order the five uppermost markers across the face from ear to ear.
    Match the remaining body markers across the silhouette midpoint and
    classify each pair by height and distance from that midpoint.

    Parameters
    ----------
    silhouette : numpy.ndarray
        Boolean mask of the full body in an open-arm pose with legs apart.
    centers : numpy.ndarray
        Landmark centroids of shape ``(17, 2)`` in (x, y) pixel order.
    side : {'front', 'back'}
        Template view used to convert image sides into anatomical sides.

    Returns
    -------
    dict[str, numpy.ndarray]
        Pixel coordinates keyed by MHR joint name, such as ``l_uparm``.

    Raises
    ------
    ValueError
        If the body or head markers fail the expected anatomical ordering.
    """
    left_edge, right_edge = np.flatnonzero(silhouette.any(axis=0))[[0, -1]]
    axis = (left_edge + right_edge) / 2
    ordered_centers = centers[np.argsort(centers[:, 1])]
    head, centers = np.split(ordered_centers, [len(HEAD_POINTS)])
    head = head[np.argsort(head[:, 0])]

    if not (np.diff(head[:, 0]) > 0).all() or head[2, 1] <= head[[1, 3], 1].max():
        raise ValueError(
            'expected head landmarks ordered ear, eye, nose, eye, ear')

    left = centers[centers[:, 0] < axis]
    right = centers[centers[:, 0] > axis]

    if len(left) != 6 or len(right) != 6:
        raise ValueError(
            'expected six landmarks on each side of the silhouette'
        )

    reflected = left.copy()
    reflected[:, 0] = 2 * axis - reflected[:, 0]
    _, partners = linear_sum_assignment(
        np.linalg.norm(reflected[:, None] - right[None, :], axis=2),
    )
    pairs = np.stack((left, right[partners]), axis=1)
    heights = pairs[:, :, 1].mean(axis=1)
    widths = pairs[:, 1, 0] - pairs[:, 0, 0]
    shoulder, *middle, knee, ankle = np.argsort(heights)
    hip = min(middle, key=lambda index: widths[index])
    elbow, wrist = [index for index in middle if index != hip]
    arms = pairs[[shoulder, elbow, wrist]]
    legs = pairs[[hip, knee, ankle]]

    if (
        not (np.diff(arms[:, :, 1], axis=0) > 0).all()
        or not (np.diff(abs(arms[:, :, 0] - axis), axis=0) > 0).all()
        or not (np.diff(legs[:, :, 1], axis=0) > 0).all()
        or not (abs(pairs[hip, :, 0] - axis) < abs(pairs[elbow, :, 0] - axis)).all()
    ):
        raise ValueError(
            'ambiguous landmarks for the open-arm, separated-leg silhouette'
        )

    ordered = np.concatenate((arms, legs))
    image_sides = ('r', 'l') if side == 'front' else ('l', 'r')

    landmarks = {
        f'{anatomical_side}_{joint}': pair[column]
        for column, anatomical_side in enumerate(image_sides)
        for joint, pair in zip(JOINTS, ordered)
    }
    image_left, image_right = image_sides
    head_names = (
        f'{image_left}_ear', f'{image_left}_eye', 'nose',
        f'{image_right}_eye', f'{image_right}_ear',
    )
    landmarks.update(zip(head_names, head))
    return landmarks


def _outline(silhouette: np.ndarray) -> np.ndarray:
    """
    Extract the largest external contour of a silhouette.

    Parameters
    ----------
    silhouette : numpy.ndarray
        Boolean image mask with body pixels set to true.

    Returns
    -------
    numpy.ndarray
        Contour points of shape ``(N, 2)`` in (x, y) pixel order. Traversal
        runs downward along the left side of the image.

    Raises
    ------
    ValueError
        If the silhouette is empty.
    """
    contours, _ = cv2.findContours(
        silhouette.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        raise ValueError('empty body silhouette')

    contour = max(contours, key=cv2.contourArea)
    points = contour[:, 0, :].astype(np.float64)

    return points if cv2.contourArea(contour, oriented=True) < 0 else points[::-1]


def _crossing(contour: np.ndarray, point: np.ndarray, ray: np.ndarray) -> int:
    """
    Find the nearest contour crossing along a ray from a landmark.

    Parameters
    ----------
    contour : numpy.ndarray
        Ordered points of shape ``(N, 2)`` in (x, y) pixel order.
    point : numpy.ndarray
        Landmark position in (x, y) pixel order.
    ray : numpy.ndarray
        Nonzero two-component direction of the ray.

    Returns
    -------
    int
        Index of the contour vertex closest to the first crossing along
        the ray. An intersection between two vertices is snapped to one
        of its endpoints.

    Raises
    ------
    ValueError
        If the ray does not intersect the specified contour.
    """
    ray = ray / np.linalg.norm(ray)
    offset = contour - point
    across = offset @ np.array((-ray[1], ray[0]))
    beyond = offset @ ray
    edges = np.flatnonzero((across > 0) != (np.roll(across, -1) > 0))
    ends = (edges + 1) % len(contour)
    fraction = across[edges] / (across[edges] - across[ends])
    distance = beyond[edges] + fraction * (beyond[ends] - beyond[edges])
    valid = np.flatnonzero(distance >= 0)

    if not valid.size:
        raise ValueError(
            'a landmark does not intersect the expected silhouette edge'
        )

    hit = valid[distance[valid].argmin()]

    return int((edges[hit] + round(fraction[hit])) % len(contour))


def _arc(start: int, end: int, size: int) -> np.ndarray:
    """
    Return the inclusive indices of an arc on a closed contour.

    Parameters
    ----------
    start, end : int
        First and last contour indices in forward traversal order.
    size : int
        Number of points on the contour.

    Returns
    -------
    numpy.ndarray
        Forward index sequence, wrapping from ``size - 1`` to zero as needed.
    """
    return np.arange(start, start + (end - start) % size + 1) % size


def _highest(contour: np.ndarray, start: int, end: int) -> int:
    """
    Locate the crotch or an armpit on a contour arc.

    Parameters
    ----------
    contour : numpy.ndarray
        Ordered points of shape ``(N, 2)`` with Y increasing down the image.
    start, end : int
        Inclusive contour indices delimiting the arc to search.

    Returns
    -------
    int
        Contour index at the midpoint of the longest contiguous run of
        points at the minimum Y coordinate on the arc.

    Raises
    ------
    ValueError
        If the selected point coincides with either endpoint of the arc.
    """
    arc = _arc(start, end, len(contour))
    heights = contour[arc, 1]
    peaks = np.flatnonzero(heights == heights.min())
    runs = np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1)
    run = max(runs, key=len)
    anchor = int(arc[run[len(run) // 2]])

    if anchor in (start, end):
        raise ValueError(
            'could not locate the crotch or armpit inside its contour arc'
        )

    return anchor


def _limb_outline(
    contour: np.ndarray,
    joints: list[np.ndarray],
    outward: int,
    *,
    include_start: bool,
) -> tuple[list[int], list[int]]:
    """
    Locate outline crossings on either side of an arm or leg.

    Parameters
    ----------
    contour : numpy.ndarray
        Ordered contour points in (x, y) pixel order.
    joints : list[numpy.ndarray]
        Three joint positions in order from the torso to the extremity.
    outward : int
        Image-side sign. Use ``-1`` on the left and ``1`` on the right.
    include_start : bool
        Whether to include the outer crossing at the first joint.

    Returns
    -------
    tuple[list[int], list[int]]
        Outer and inner contour indices in joint order. Both lists
        include the middle and end joints.
    """
    start, middle, end = joints
    sections = [(middle, end - start), (end, end - middle)]
    outer, inner = [], []

    if include_start:
        dx, dy = middle - start
        outer.append(_crossing(contour, start, np.array((dy, -dx)) * outward))

    for point, direction in sections:
        dx, dy = direction
        ray = np.array((dy, -dx)) * outward
        outer.append(_crossing(contour, point, ray))
        inner.append(_crossing(contour, point, -ray))

    return outer, inner


def _side_outline(
    contour: np.ndarray,
    joints: dict[str, np.ndarray],
    side: str,
    outward: int,
) -> tuple[list[int], int]:
    """
    Locate the contour anchors on one side of the body.

    Parameters
    ----------
    contour : numpy.ndarray
        Ordered contour points in (x, y) pixel order.
    joints : dict[str, numpy.ndarray]
        Landmark coordinates keyed by MHR joint name.
    side : {'l', 'r'}
        Anatomical side used to select the joints.
    outward : int
        Image-side sign. Use ``-1`` on the left and ``1`` on the right.

    Returns
    -------
    tuple[list[int], int]
        A list of contour indices from the shoulder to the inner knee,
        followed by the inner knee index used to delimit the crotch arc.
    """
    arm = [joints[f'{side}_{name}'] for name in JOINTS[:3]]
    leg = [joints[f'{side}_{name}'] for name in JOINTS[3:]]
    arm_outer, arm_inner = _limb_outline(
        contour=contour,
        joints=arm,
        outward=outward,
        include_start=True,
    )
    leg_outer, leg_inner = _limb_outline(
        contour=contour,
        joints=leg,
        outward=outward,
        include_start=False,
    )
    hip = _crossing(contour, leg[0], np.array((outward, 0)))
    elbow_inner, wrist_inner = arm_inner
    axilla_start, axilla_end = (
        (wrist_inner, hip) if outward < 0 else (hip, wrist_inner)
    )
    axilla = _highest(contour, axilla_start, axilla_end)
    anchors = [
        *arm_outer, wrist_inner, elbow_inner, axilla, hip,
        *leg_outer, *reversed(leg_inner),
    ]

    return anchors, leg_inner[0]


def _control_points(
    silhouette: np.ndarray,
    joints: dict[str, np.ndarray],
    side: str,
) -> np.ndarray:
    """
    Build corresponding landmarks and outline samples for the warp.

    Sample each contour arc at equal distances along the outline between
    anatomical anchors. The template and reference view use the same
    number and order of samples for each arc.

    Parameters
    ----------
    silhouette : numpy.ndarray
        Boolean mask of the body and head.
    joints : dict[str, numpy.ndarray]
        Landmark coordinates keyed by anatomical name.
    side : {'front', 'back'}
        View used to select anatomical sides in contour traversal order.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(N, 2)`` in (x, y) pixel order. The 17 anatomical
        landmarks come first, followed by samples around the outline.

    Raises
    ------
    ValueError
        If an anatomical anchor cannot be found or the anchors do not
        follow the expected contour order.
    """
    contour = _outline(silhouette)
    left_side, right_side = ('r', 'l') if side == 'front' else ('l', 'r')
    left, left_knee = _side_outline(contour, joints, left_side, -1)
    right, right_knee = _side_outline(contour, joints, right_side, 1)
    crotch = _highest(contour, left_knee, right_knee)
    crown = _highest(contour, right[0], left[0])
    right_head = _arc(right[0], crown, len(contour))[1:-1]
    left_head = _arc(crown, left[0], len(contour))[1:-1]

    if not right_head.size or not left_head.size:
        raise ValueError(
            'head contour must extend from both shoulders to the crown')

    right_ear = right_head[np.linalg.norm(
        contour[right_head] - joints[f'{right_side}_ear'], axis=1,
    ).argmin()]
    left_ear = left_head[np.linalg.norm(
        contour[left_head] - joints[f'{left_side}_ear'], axis=1,
    ).argmin()]
    anchors = [*left, crotch, *reversed(right), right_ear, crown, left_ear]
    lengths = np.diff([*anchors, anchors[0]]) % len(contour)

    if (lengths == 0).any() or lengths.sum() != len(contour):
        raise ValueError(
            'landmarks do not follow the expected anatomical contour order'
        )

    body_names = [f'{anatomy}_{joint}' for anatomy in (
        'l', 'r') for joint in JOINTS]
    points = [np.stack([joints[name] for name in (*body_names, *HEAD_POINTS)])]

    for start, end in zip(anchors, anchors[1:] + anchors[:1]):
        arc = contour[_arc(start, end, len(contour))]
        distances = np.r_[
            0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))
        ]
        samples = np.linspace(
            0,
            distances[-1],
            CONTOUR_SAMPLES,
            endpoint=False,
        )
        points.append(
            np.column_stack(
                [np.interp(samples, distances, coord) for coord in arc.T]
            )
        )

    return np.concatenate(points)


def _rig_landmarks(names, joints, vertices):
    """Read the body-map landmarks and neck joint from one MHR pose."""
    wanted = [f'{side}_{joint}' for side in ('l', 'r') for joint in JOINTS]
    wanted.append('c_neck')
    landmarks = {name: joints[names.index(name), :3] for name in wanted}
    landmarks.update(zip(HEAD_POINTS, vertices[HEAD_VERTICES]))

    return landmarks


@torch.inference_mode()
def body_skeleton_state(runtime, estimate, proportions) -> np.ndarray:
    """
    Evaluate the MHR joint state for a pose and the selected proportions.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Runtime supplying the MHR rig and parameter tables.
    estimate : BodyEstimate
        Supplies the pose coefficients.
    proportions : BodyProportions
        Shape and size coefficients for the body.

    Returns
    -------
    numpy.ndarray
        MHR state in joint order with positions in centimetres, XYZW
        quaternions, and joint scales.
    """
    character = runtime.rig.character_torch
    params = pack_body(estimate.pose, proportions, runtime.tables)
    params = torch.cat((params, torch.zeros_like(proportions.shape)), dim=1)
    joints = character.model_parameters_to_joint_parameters(params)

    return character.joint_parameters_to_skeleton_state(joints)[0].numpy()


@torch.inference_mode()
def shaped_neutral_body(runtime, target, proportions, mesh):
    """
    Evaluate the configured body in the neutral open-arm pose.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Runtime supplying the MHR rig and parameter tables.
    target : BodyEstimate
        Estimate used to construct the neutral pose and zero camera translation.
    proportions : BodyProportions
        Shape and size coefficients supplied to the rig.
    mesh : callable
        Mesh evaluator bound to the selected proportions and volume adjustments.

    Returns
    -------
    tuple
        Neutral mesh vertices in centimetres, MHR joint state, joint names
        in rig order, and anatomical landmark positions keyed by name.
    """
    neutral = replace(
        target,
        pose=torch.zeros_like(target.pose),
        camera_translation=torch.zeros_like(target.camera_translation),
    )
    vertices = mesh(neutral) / CAMERA_AXES
    state = body_skeleton_state(runtime, neutral, proportions)
    names = list(runtime.rig.get_joint_names())

    return vertices, state, names, _rig_landmarks(names, state, vertices)


@torch.inference_mode()
def _neutral_geometry(
    runtime: InstantHMRRuntime,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Evaluate the MHR rig in its symmetric open-arm bind pose.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Loaded InstantHMR runtime supplying the canonical rig.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, numpy.ndarray]]
        Vertices of shape ``(V, 3)`` in mesh order and anatomical landmarks
        keyed by name. The neck joint delimits the supersampled head region.
        Both arrays use MHR coordinates in centimetres.
    """
    rig = runtime.rig
    rest = rig.character_torch.mesh.rest_vertices
    shape = rest.new_zeros((1, rig.get_num_identity_blendshapes()))
    params = rest.new_zeros(
        (1, rig.get_parameter_transform().shape[-1] - shape.shape[1])
    )
    vertices, state = rig(shape, params, rest.new_zeros((1, 72)), False)
    names = list(rig.get_joint_names())
    vertices = vertices[0].numpy()
    landmarks = _rig_landmarks(names, state[0].numpy(), vertices)

    return vertices, landmarks


def render_body_map_template(
    vertices: np.ndarray,
    triangles: np.ndarray,
    landmarks: dict[str, np.ndarray],
    long_side: int = REFERENCE_HEIGHT,
) -> tuple[Image.Image, dict[str, list[int]]]:
    """
    Render a front orthographic body map ready for manual annotation.

    Parameters
    ----------
    vertices : numpy.ndarray
        Neutral MHR mesh vertices of shape ``(V, 3)`` in centimetres.
    triangles : numpy.ndarray
        Body triangles of shape ``(T, 3)``.
    landmarks : dict[str, numpy.ndarray]
        Anatomical MHR positions in the same frame as the vertices.
    long_side : int, optional
        Longer dimension of the output PNG. Defaults to 1024 pixels.

    Returns
    -------
    tuple[PIL.Image.Image, dict[str, list[int]]]
        An RGB silhouette with exact white, black, and green pixels, and
        its 17 named marker centers in (x, y) pixel order.

    Raises
    ------
    ValueError
        If the projected markers cannot be recognized by the body-map parser.
    """
    margin = max(1, round(long_side / 80))
    radius = max(1, round(long_side / 320))

    if long_side <= 2 * margin + 1:
        raise ValueError('generate_map needs a larger long_side to place 17 landmarks')

    axes = np.array((1, -1), dtype=np.float32)
    xy = vertices[:, :2] * axes
    origin = xy.min(axis=0)
    extent = np.ptp(xy, axis=0)
    scale = (long_side - 1 - 2 * margin) / extent.max()
    width, height = np.minimum(
        np.ceil(extent * scale).astype(int) + 2 * margin + 1, long_side,
    )
    projected = ((xy - origin) * scale + margin).astype(np.float32)
    ids = orthographic_triangle_ids(
        projected, vertices[:, 2], triangles, width=width, height=height,
    )
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[ids >= 0] = 255

    pixels = {}

    for name, point in landmarks.items():
        if name == 'c_neck':
            continue

        x, y = np.rint((point[:2] * axes - origin) * scale + margin).astype(int)
        pixels[name] = [int(x), int(y)]
        cv2.circle(rgb, (int(x), int(y)), radius, LANDMARK_COLOR, thickness=-1)

    try:
        silhouette, _, centers = _map_masks(rgb)
        parsed = _label_markers(silhouette, centers, 'front')

        if any(not np.array_equal(parsed[name], xy) for name, xy in pixels.items()):
            raise ValueError('landmark names changed after rasterization')
    except ValueError as exc:
        raise ValueError(f'generated map landmarks are not readable: {exc}') from exc

    return Image.fromarray(rgb), pixels


def _head_projection(
    projected: np.ndarray,
    depth: np.ndarray,
    triangles: np.ndarray,
    neck_row: float,
) -> HeadProjection:
    """Rasterize the part of the view above the neck at subpixel resolution."""
    bottom = int(np.ceil(neck_row))

    ids = np.flatnonzero((projected[triangles, 1] < bottom).any(axis=1))

    x = projected[triangles[ids], 0]
    left = int(np.floor(x.min()))
    right = int(np.ceil(x.max())) + 1
    scale = HEAD_SUPERSAMPLING
    detailed_depth = np.empty((bottom * scale, (right - left) * scale), dtype=np.float32)

    # Align each block of subpixels to its nearest pixel in the base view.
    detailed = (projected - (left, 0) + 0.5) * scale - 0.5
    visible_ids = orthographic_triangle_ids(
        detailed.astype(np.float32),
        depth,
        triangles[ids],
        width=(right - left) * scale,
        height=bottom * scale,
        depth_buffer=detailed_depth,
    )
    visible = visible_ids >= 0
    visible_ids[visible] = ids[visible_ids[visible]]

    return HeadProjection(visible_ids, (left, right, bottom), detailed_depth)


def _reference_view(
    vertices: np.ndarray,
    joints: dict[str, np.ndarray],
    triangles: np.ndarray,
    side: str,
) -> ReferenceView:
    """
    Rasterize the canonical mesh from one side and sample its outline.

    Project the full mesh and its anatomical landmarks into the same
    frame. The rear view mirrors the front view's horizontal axis.

    Parameters
    ----------
    vertices : numpy.ndarray
        Neutral mesh vertices of shape ``(V, 3)`` in MHR coordinates.
    joints : dict[str, numpy.ndarray]
        Body and head landmarks in the same coordinate system.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    side : {'front', 'back'}
        Anatomical view that determines the camera direction.

    Returns
    -------
    ReferenceView
        Reference coordinates, visible depths, and warp control points.
    """
    direction = 1 if side == 'front' else -1
    axes = np.array((direction, -1), dtype=np.float32)
    xy = vertices[:, :2] * axes
    low = xy.min(axis=0)
    high = xy.max(axis=0)
    scale = (REFERENCE_HEIGHT - 2) / (high[1] - low[1])
    width = int(np.ceil((high[0] - low[0]) * scale)) + 3
    projected = ((xy - low) * scale + (1, 1)).astype(np.float32)
    vertex_depth = vertices[:, 2] * direction
    depth = np.empty((REFERENCE_HEIGHT, width), dtype=np.float32)
    ids = orthographic_triangle_ids(
        projected,
        vertex_depth,
        triangles,
        width=width,
        height=REFERENCE_HEIGHT,
        depth_buffer=depth,
    )
    visible = ids >= 0
    points = {
        name: (joint[:2] * axes - low) * scale + 1
        for name, joint in joints.items()
    }
    controls = _control_points(visible, points, side)
    head = _head_projection(projected, vertex_depth, triangles, points['c_neck'][1])

    return ReferenceView(
        ids, controls, np.column_stack((projected, vertex_depth)), depth, 1 / scale, head,
    )


def _warp_coverage(
    view: ReferenceView,
    silhouette: np.ndarray,
    coverage: np.ndarray,
    control_points: np.ndarray,
) -> np.ndarray:
    """
    Align a template coverage mask to a canonical view.

    Use a piecewise affine warp to locate each visible reference pixel in
    the template.

    Parameters
    ----------
    view : ReferenceView
        Canonical view supplying triangle IDs and reference control points.
    silhouette : numpy.ndarray
        Boolean template silhouette used to constrain samples near its outline.
    coverage : numpy.ndarray
        Boolean template mask of shape ``(height, width)``.
    control_points : numpy.ndarray
        Template pixel coordinates of shape ``(N, 2)`` in the same order
        as ``view.control_points``.

    Returns
    -------
    numpy.ndarray
        Boolean array in reference pixel coordinates with coverage clipped
        to the reference silhouette.

    Raises
    ------
    ValueError
        If the reference control points cannot be triangulated.
    """
    try:
        # Linear interpolation over a Delaunay triangulation gives a
        # piecewise-affine warp from the reference pixels back to the map.
        transform = LinearNDInterpolator(view.control_points, control_points)
    except QhullError as exc:
        raise ValueError('could not fit the anatomical warp') from exc

    rows, columns = np.nonzero(view.triangle_ids >= 0)
    xy = transform(np.column_stack((columns, rows)))
    covered = np.zeros(view.triangle_ids.shape, dtype=bool)
    mapped = np.isfinite(xy).all(axis=1)
    x, y = np.rint(xy[mapped]).astype(np.intp).T
    x = x.clip(0, coverage.shape[1] - 1)
    y = y.clip(0, coverage.shape[0] - 1)

    # Interpolating between contour samples can land just outside the
    # template. Snap to the outline while preserving interior holes.
    has_body = binary_fill_holes(silhouette)
    outside = ~has_body[y, x]
    if outside.any():
        nearest = distance_transform_edt(
            ~has_body, return_distances=False, return_indices=True,
        )
        y[outside], x[outside] = nearest[:, y[outside], x[outside]]

    covered[rows[mapped], columns[mapped]] = coverage[y, x]

    # Finite contour sampling can leave a narrow strip beyond the convex hull.
    if not mapped.all():
        missing = np.zeros_like(covered)
        missing[rows[~mapped], columns[~mapped]] = True
        valid = np.zeros_like(covered)
        valid[rows[mapped], columns[mapped]] = True
        nearest = distance_transform_edt(
            ~valid,
            return_distances=False,
            return_indices=True,
        )
        covered[missing] = covered[tuple(nearest[:, missing])]

    return covered


def _reference_samples(view, triangle_ids, indices, weights):
    """Locate binary mask pixels and test visibility at each neutral surface point."""
    points = np.einsum('ni,nij->nj', weights, view.projected[indices])
    x, y = np.rint(points[:, :2]).astype(np.intp).T
    height, width = view.depth.shape
    x = x.clip(0, width - 1)
    y = y.clip(0, height - 1)
    reference_ids = view.triangle_ids[y, x]
    reference_depth = view.depth[y, x]
    tolerance = np.full(len(x), view.depth_tolerance, dtype=np.float32)

    if view.head is not None:
        head = view.head
        left, right, bottom = head.bounds
        detailed = (
            (points[:, :2] - (left, 0) + 0.5) * HEAD_SUPERSAMPLING - 0.5
        )
        hx, hy = np.rint(detailed).astype(np.intp).T
        inside = (
            (hx >= 0) & (hy >= 0)
            & (hx < (right - left) * HEAD_SUPERSAMPLING)
            & (hy < bottom * HEAD_SUPERSAMPLING)
        )
        reference_ids[inside] = head.triangle_ids[hy[inside], hx[inside]]
        reference_depth[inside] = head.depth[hy[inside], hx[inside]]
        tolerance[inside] /= HEAD_SUPERSAMPLING

    missing = (view.triangle_ids[y, x] < 0) | (reference_ids < 0)

    if missing.any():
        # A silhouette point can round onto the background, especially
        # on a grazing triangle. Keep the nearest covered sample locally.
        nearest = distance_transform_edt(
            view.triangle_ids < 0, return_distances=False, return_indices=True,
        )
        near_y, near_x = nearest[:, y[missing], x[missing]]
        close = (near_y - y[missing]) ** 2 + (near_x - x[missing]) ** 2 <= 2
        repaired = np.flatnonzero(missing)[close]
        x[repaired], y[repaired] = near_x[close], near_y[close]

        unobserved = reference_ids[repaired] < 0
        fallback = repaired[unobserved]
        reference_ids[fallback] = view.triangle_ids[y[fallback], x[fallback]]
        reference_depth[fallback] = view.depth[y[fallback], x[fallback]]
        tolerance[fallback] = view.depth_tolerance

    visible = (reference_ids >= 0) & (
        (reference_ids == triangle_ids) | (points[:, 2] >= reference_depth - tolerance)
    )

    return y, x, visible


@dataclass(frozen=True)
class BodyMapProjection:
    """
    Store warped binary garment masks and the neutral projections used to sample them.

    Attributes
    ----------
    triangles : numpy.ndarray
        Vertex indices of shape ``(T, 3)`` in body mesh order.
    views : dict[str, ReferenceView]
        Neutral reference views used by the registered maps.
    layers : list[tuple[BodyMapSpec, dict[str, numpy.ndarray]]]
        Slot settings and warped masks keyed by view, in paint order.
    """

    triangles: np.ndarray
    views: dict[str, ReferenceView]
    layers: list[tuple[BodyMapSpec, dict[str, np.ndarray]]]

    def sample_colors(
        self, triangle_ids: np.ndarray, weights: np.ndarray, colors: np.ndarray,
    ) -> np.ndarray:
        """
        Paint visible body pixels using their corresponding neutral surface points.

        Parameters
        ----------
        triangle_ids : numpy.ndarray
            Winning triangle indices in render pixel order. Wearable
            triangles follow the body triangles in this index space.
        weights : numpy.ndarray
            Perspective-correct barycentric weights of shape ``(P, 3)``.
        colors : numpy.ndarray
            Base RGB colors of shape ``(P, 3)``, including wearable colors.

        Returns
        -------
        numpy.ndarray
            Per-pixel RGB colors. Layers choose a single base color at
            each pixel, in declaration and depth order.
        """
        body = triangle_ids < len(self.triangles)

        if not body.any():
            return colors

        ids = triangle_ids[body]
        indices = self.triangles[ids]
        weights = weights[body]
        samples = {
            side: _reference_samples(view, ids, indices, weights)
            for side, view in self.views.items()
        }
        painted = colors[body]
        hidden_layers = {}

        for spec, masks in self.layers:
            hidden = hidden_layers.setdefault((spec.depth, spec.color), {})

            for side, mask in masks.items():
                y, x, visible = samples[side]
                covered = mask[y, x]
                painted[covered & visible] = spec.color
                hidden_coverage = covered & ~visible
                if side in hidden:
                    hidden[side] |= hidden_coverage
                else:
                    hidden[side] = hidden_coverage

            if 'front' in hidden and 'back' in hidden:
                painted[hidden['front'] & hidden['back']] = spec.color

        result = colors.copy()
        result[body] = painted

        return result


def prepare_body_maps(runtime: InstantHMRRuntime, maps: BodyMapBundle) -> BodyMapProjection:
    """
    Align garment templates to neutral reference views for per-pixel painting.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Loaded runtime supplying the neutral rig and mesh topology.
    maps : BodyMapBundle
        Template paths and projection settings in paint order.

    Returns
    -------
    BodyMapProjection
        Binary masks and neutral projections for point sampling at render time.

    Raises
    ------
    ValueError
        If a template cannot be loaded or aligned.
    """
    vertices, joints = _neutral_geometry(runtime)
    views = {}
    layers = []

    for spec, path in maps.layers:
        try:
            rgb = np.asarray(load_init_image(path))
            sides = ('front', 'back') if spec.side == 'both' else (spec.side,)
            masks = {}

            for side in sides:
                if side not in views:
                    views[side] = _reference_view(vertices, joints, runtime.faces, side)

                pixels = rgb[:, ::-1] if spec.side == 'both' and side == 'back' else rgb
                silhouette, coverage, centers = _map_masks(pixels)
                landmarks = _label_markers(silhouette, centers, side)
                controls = _control_points(silhouette, landmarks, side)
                masks[side] = _warp_coverage(views[side], silhouette, coverage, controls)

        except (OSError, ValueError) as exc:
            raise ValueError(f'{spec.input_id} ({path}, {spec.side}): {exc}') from exc

        layers.append((spec, masks))

    return BodyMapProjection(runtime.faces, views, layers)
