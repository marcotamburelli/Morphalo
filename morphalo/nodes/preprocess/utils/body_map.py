"""Transfer anatomical coverage maps onto the canonical MHR mesh."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.spatial import QhullError
import torch

from morphalo.nodes.common.io import load_init_image
from morphalo.nodes.preprocess.utils.body_render import orthographic_triangle_ids
from morphalo.nodes.preprocess.wiring import BodyMapBundle
from third_party.instanthmr.runtime import InstantHMRRuntime


LANDMARK_COLOR = (0, 255, 0)
JOINTS = ('uparm', 'lowarm', 'wrist', 'upleg', 'lowleg', 'foot')
REFERENCE_HEIGHT = 896
CONTOUR_SAMPLES = 9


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
    visible_counts : numpy.ndarray
        Number of visible pixels per triangle, in mesh triangle order.
    triangle_centers : numpy.ndarray
        Projected triangle centers of shape ``(T, 2)`` in (x, y) pixel
        order, including triangles hidden from this view. Triangles
        excluded by the neck cut use ``(-1, -1)``.
    """

    triangle_ids: np.ndarray
    control_points: np.ndarray
    visible_counts: np.ndarray
    triangle_centers: np.ndarray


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
        followed by 12 marker centroids in (x, y) pixel order.

    Raises
    ------
    ValueError
        If the image does not contain exactly 12 separate green blobs.
    """
    markers = (rgb == LANDMARK_COLOR).all(axis=2)
    count, _, _, centers = cv2.connectedComponentsWithStats(
        markers.astype(np.uint8), connectivity=8,
    )

    if count != 13:
        raise ValueError(
            f'expected 12 separate green landmarks, found {count - 1}'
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

    Match markers across the silhouette's horizontal midpoint and classify
    each pair by height and distance from that midpoint.

    Parameters
    ----------
    silhouette : numpy.ndarray
        Boolean mask of the headless body in an open-arm pose with legs apart.
    centers : numpy.ndarray
        Landmark centroids of shape ``(12, 2)`` in (x, y) pixel order.
    side : {'front', 'back'}
        Template view used to convert image sides into anatomical sides.

    Returns
    -------
    dict[str, numpy.ndarray]
        Pixel coordinates keyed by MHR joint name, such as ``l_uparm``.

    Raises
    ------
    ValueError
        If either half has a marker count other than six or the matched
        pairs fail the expected anatomical ordering.
    """
    left_edge, right_edge = np.flatnonzero(silhouette.any(axis=0))[[0, -1]]
    axis = (left_edge + right_edge) / 2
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

    return {
        f'{anatomical_side}_{joint}': pair[column]
        for column, anatomical_side in enumerate(image_sides)
        for joint, pair in zip(JOINTS, ordered)
    }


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
        Boolean mask of the headless body.
    joints : dict[str, numpy.ndarray]
        Landmark coordinates keyed by MHR joint name.
    side : {'front', 'back'}
        View used to select anatomical sides in contour traversal order.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(N, 2)`` in (x, y) pixel order. The 12 anatomical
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
    anchors = [*left, crotch, *reversed(right)]
    lengths = np.diff([*anchors, anchors[0]]) % len(contour)

    if (lengths == 0).any() or lengths.sum() != len(contour):
        raise ValueError(
            'landmarks do not follow the expected anatomical contour order'
        )

    points = [
        np.stack(
            [
                joints[f'{anatomy}_{joint}']
                for anatomy in ('l', 'r')
                for joint in JOINTS
            ]
        )
    ]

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
        Vertices of shape ``(V, 3)`` in mesh order and joint centers keyed
        by MHR joint name. Both use MHR coordinates in centimetres.
    """
    rig = runtime.rig
    rest = rig.character_torch.mesh.rest_vertices
    shape = rest.new_zeros((1, rig.get_num_identity_blendshapes()))
    params = rest.new_zeros(
        (1, rig.get_parameter_transform().shape[-1] - shape.shape[1])
    )
    vertices, state = rig(shape, params, rest.new_zeros((1, 72)), False)
    names = list(rig.get_joint_names())
    wanted = [
        f'{side}_{joint}'
        for side in ('l', 'r')
        for joint in JOINTS
    ] + ['c_neck']
    joints = state[0, [names.index(name) for name in wanted], :3].numpy()

    return vertices[0].numpy(), dict(zip(wanted, joints))


def _reference_view(
    vertices: np.ndarray,
    joints: dict[str, np.ndarray],
    triangles: np.ndarray,
    shoulders: np.ndarray,
    side: str,
) -> ReferenceView:
    """
    Rasterize the canonical mesh from one side and sample its outline.

    Limit the silhouette to the base of the neck and retain the shoulder
    surface above that height where the rig assigns it to the shoulders.

    Parameters
    ----------
    vertices : numpy.ndarray
        Neutral mesh vertices of shape ``(V, 3)`` in MHR coordinates.
    joints : dict[str, numpy.ndarray]
        Joint centers in the same coordinates, including ``c_neck``.
    triangles : numpy.ndarray
        Zero-based vertex indices of shape ``(T, 3)``.
    shoulders : numpy.ndarray
        Boolean mask of triangles primarily influenced by shoulder bones.
    side : {'front', 'back'}
        Anatomical view that determines the camera direction.

    Returns
    -------
    ReferenceView
        Visible triangle IDs, warp control points, and pixel counts per triangle.
    """
    direction = 1 if side == 'front' else -1
    axes = np.array((direction, -1), dtype=np.float32)
    xy = vertices[:, :2] * axes
    neck = -joints['c_neck'][1]
    body_ids = np.flatnonzero((xy[triangles, 1] >= neck).any(axis=1) | shoulders)
    low = np.array((xy[:, 0].min(), xy[triangles[body_ids], 1].min()), dtype=np.float32)
    high = xy.max(axis=0)
    scale = (REFERENCE_HEIGHT - 2) / (high[1] - low[1])
    width = int(np.ceil((high[0] - low[0]) * scale)) + 3
    projected = (xy - low) * scale + (1, 1)
    ids = orthographic_triangle_ids(
        projected.astype(np.float32),
        vertices[:, 2] * direction,
        triangles[body_ids],
        width=width,
        height=REFERENCE_HEIGHT,
    )
    visible = ids >= 0
    ids[visible] = body_ids[ids[visible]]
    neck_row = (neck - low[1]) * scale + 1
    above_neck = np.arange(REFERENCE_HEIGHT)[:, None] < neck_row
    ids[visible & above_neck & ~shoulders[ids]] = -1
    ids[0] = -1
    visible = ids >= 0
    points = {
        name: (joint[:2] * axes - low) * scale + 1
        for name, joint in joints.items()
    }
    controls = _control_points(visible, points, side)
    counts = np.bincount(ids[visible], minlength=len(triangles))
    centers = projected[triangles].mean(axis=1)
    centers[(centers[:, 1] < neck_row) & ~shoulders] = -1

    return ReferenceView(ids, controls, counts, centers)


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


def _shoulder_triangles(runtime: InstantHMRRuntime) -> np.ndarray:
    """
    Identify the shoulder surface using MHR skinning weights.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Loaded rig supplying the skinning weights and mesh topology.

    Returns
    -------
    numpy.ndarray
        Boolean array in mesh triangle order. A triangle belongs to the
        shoulders when its mean clavicle and upper-arm weight exceeds 0.5.
    """
    joints, weights = (tensor.numpy() for tensor in runtime.rig.get_lbsw())
    shoulder_bones = np.array([
        name.startswith(('l_clavicle', 'r_clavicle', 'l_uparm', 'r_uparm'))
        for name in runtime.rig.get_joint_names()
    ])
    shoulder_weights = (weights * shoulder_bones[joints]).sum(axis=1)
    return shoulder_weights[runtime.faces].mean(axis=1) > 0.5


def _hidden_coverage(view: ReferenceView, covered: np.ndarray) -> np.ndarray:
    """
    Sample coverage for triangles without visible pixels in one view.

    Projected centers at the silhouette edge can use a neighboring body
    pixel to account for subpixel rasterization.

    Parameters
    ----------
    view : ReferenceView
        Canonical projection with triangle centers and visibility counts.
    covered : numpy.ndarray
        Warped boolean coverage mask in reference pixel coordinates.

    Returns
    -------
    numpy.ndarray
        Boolean array in mesh triangle order, true where an unobserved
        triangle's projected center falls inside the garment coverage.
    """
    x, y = np.rint(view.triangle_centers).astype(np.intp).T
    height, width = covered.shape
    valid = (view.visible_counts == 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    hidden = np.zeros(len(x), dtype=bool)
    hidden[valid] = covered[y[valid], x[valid]]
    background = view.triangle_ids < 0
    indices = np.flatnonzero(valid)
    along_outline = indices[background[y[indices], x[indices]]]

    if along_outline.size:
        # A grazing triangle can project between pixel centers at the
        # silhouette. Allow an adjacent pixel to supply its coverage.
        distances, nearest = distance_transform_edt(background, return_indices=True)
        rows, columns = y[along_outline], x[along_outline]
        hidden[along_outline] = (
            (distances[rows, columns] <= np.sqrt(2))
            & covered[tuple(nearest[:, rows, columns])]
        )

    return hidden


def body_map_triangle_colors(
    runtime: InstantHMRRuntime,
    maps: BodyMapBundle,
    body_color: tuple[int, int, int],
) -> np.ndarray:
    """
    Transfer coverage maps to the canonical mesh and assign triangle colors.

    Fit each template to the orthographic view specified by its slot.
    A map with ``side='both'`` uses the original image at the front and
    its horizontal mirror at the back. Apply layers in the bundle's
    paint order so later layers take precedence on overlapping triangles.
    Front and back maps at the same depth and color also cover hidden
    triangles where both projections agree.
    The resulting colors use the same triangle indices as the posed mesh.

    Parameters
    ----------
    runtime : InstantHMRRuntime
        Loaded runtime supplying the MHR rig and mesh topology.
    maps : BodyMapBundle
        Resolved template images and their projection and color settings.
    body_color : tuple[int, int, int]
        Base RGB color for uncovered triangles, with components in [0, 255].

    Returns
    -------
    numpy.ndarray
        RGB colors of shape ``(T, 3)`` and dtype ``uint8``, in the same
        triangle order as ``runtime.faces``.

    Raises
    ------
    ValueError
        If a template cannot be loaded or aligned. The error includes
        its slot ID, file path, and projection mode.
    """
    vertices, joints = _neutral_geometry(runtime)
    shoulders = _shoulder_triangles(runtime)
    colors = np.full((len(runtime.faces), 3), body_color, dtype=np.uint8)
    views: dict[str, ReferenceView] = {}
    hidden_layers: dict[tuple[int, tuple[int, int, int]], dict[str, np.ndarray]] = {}

    for spec, path in maps.layers:
        try:
            silhouette, coverage, centers = _map_masks(
                np.asarray(load_init_image(path))
            )
            sides = ('front', 'back') if spec.side == 'both' else (spec.side,)
            hidden = hidden_layers.setdefault((spec.depth, spec.color), {})

            for side in sides:
                if side not in views:
                    views[side] = _reference_view(
                        vertices,
                        joints,
                        runtime.faces,
                        shoulders,
                        side,
                    )

                if spec.side == 'both' and side == 'back':
                    # The rear camera reverses screen-left and screen-right.
                    silhouette = silhouette[:, ::-1]
                    coverage = coverage[:, ::-1]
                    centers = centers.copy()
                    centers[:, 0] = silhouette.shape[1] - 1 - centers[:, 0]

                landmarks = _label_markers(silhouette, centers, side)
                controls = _control_points(silhouette, landmarks, side)
                view = views[side]
                covered = _warp_coverage(view, silhouette, coverage, controls)
                counts = np.bincount(view.triangle_ids[covered], minlength=len(colors))
                colors[2 * counts > view.visible_counts] = spec.color

                # Extend a matching garment across gaps hidden in both views.
                sampled = _hidden_coverage(view, covered)
                hidden[side] = hidden[side] | sampled if side in hidden else sampled
                if 'front' in hidden and 'back' in hidden:
                    colors[hidden['front'] & hidden['back']] = spec.color
        except (OSError, ValueError) as exc:
            raise ValueError(
                f'{spec.input_id} ({path}, {spec.side}): {exc}'
            ) from exc

    return colors
