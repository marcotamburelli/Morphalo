"""Geometric initialization of a neutral Anny skeleton from MediaPipe."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from morphalo.nodes.modeling3d.utils.anny_model import AnnyPose

if TYPE_CHECKING:
    from anny import Anny
    from morphalo.nodes.vision.human import PoseLandmarksResult


def _unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v)

    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('Missing or degenerate anatomical direction.')

    return v / length


def _frame(left: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build a right-handed frame from the hip axis and torso direction."""
    # X points from the anatomical right hip to the left hip. The torso
    # direction may lean along X. Taking X cross Y below reconstructs an
    # orthogonal Z axis from the component of 'up' perpendicular to X.
    # The columns map coordinates in this torso frame to global coordinates.
    x = _unit(left)
    y = _unit(np.cross(_unit(up), x))

    return np.column_stack((x, y, np.cross(x, y)))


def _swing(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a shortest rotation, choosing a stable axis for opposite vectors."""
    # Only direction matters here. The source and target can have different
    # lengths because the mannequin retains its own bone lengths. Two joint
    # positions do not constrain twist around the segment's long axis.
    a, b = _unit(source), _unit(target)

    # For unit vectors the cross product gives the rotation axis scaled
    # by sin(theta), and the dot product gives cos(theta). atan2 recovers
    # the angle in [0, pi]. Dividing the axis by sine gives a unit axis.
    axis = np.cross(a, b)

    sine = np.linalg.norm(axis)
    cosine = a @ b

    if sine < 1e-8:
        if cosine > 0:
            return np.eye(3)

        # At 180 degrees the cross product vanishes. Pick the coordinate
        # axis least aligned with a to construct a stable perpendicular u.
        # A half-turn preserves the component along u and reverses the
        # other two components, hence R = 2 u u.T - I.
        axis = _unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))

        return 2 * np.outer(axis, axis) - np.eye(3)

    return Rotation.from_rotvec(axis * (np.arctan2(sine, cosine) / sine)).as_matrix()


def estimate_initial_pose(
    model: Anny,
    landmarks: PoseLandmarksResult,
    neutral_bone_poses: np.ndarray,
) -> AnnyPose:
    """
    Orient a neutral Anny body from MediaPipe world-space joint directions.

    Parameters
    ----------
    model : Anny
        Standard Anny rig configured with the local-bone parameterization.
    landmarks : PoseLandmarksResult
        MediaPipe Pose observations in anatomical order. Only valid, finite
        world_xyz rows participate. Pixel coordinates and crop offsets are
        irrelevant to this stage.
    neutral_bone_poses : np.ndarray
        Neutral forward output in model bone order, shape (J, 4, 4).
        Use model()['bone_poses'][0].detach().cpu().numpy() once per rig.

    Returns
    -------
    AnnyPose
        Sparse local rotation vectors in radians. The root follows the hips
        and torso. Each limb follows its observed segment directions while
        preserving the neutral skeleton's segment lengths.

    Raises
    ------
    ValueError
        If the model or input dimensions are incompatible, or the torso
        lacks a reliable geometric frame.

    Notes
    -----
    Map MediaPipe axes to Anny axes as (x, z, -y). This convention assumes
    an unmirrored camera view. The camera projection must use the matching
    inverse convention. The torso is rigid in this first approximation.
    A missing segment inherits its parent's motion. No axial twist, joint
    limits, hand, foot or head orientation is estimated independently.
    """
    if model.pose_parameterization != 'local-bone':
        raise ValueError('Expected local-bone pose parameters.')

    # Each neutral bone pose is a homogeneous transform [R t; 0 1].
    # The columns of R are the bone's local axes in the global Anny frame.
    # The last column gives the bone head t, the origin of that local frame.
    # A local point p maps to R @ p + t. For a direction, translation
    # cancels when subtracting the endpoints, so only R acts on it.
    bones = np.asarray(neutral_bone_poses, dtype=float)

    if bones.shape != (len(model.bone_labels), 4, 4):
        raise ValueError('Expected one neutral 4x4 transform per bone.')

    xyz = np.asarray(landmarks.world_xyz, dtype=float)
    valid = np.asarray(landmarks.valid, dtype=bool)

    if xyz.shape != (33, 3) or valid.shape != (33,):
        raise ValueError('Expected 33 MediaPipe Pose landmarks.')

    valid = valid & np.isfinite(xyz).all(axis=1)

    if not valid[[11, 12, 23, 24]].all():
        raise ValueError('Initial pose requires both hips and both shoulders.')

    # Express all 33 MediaPipe world landmarks in Anny's global axes.
    # Select columns X, Z, Y, then negate the last one: (x, y, z) maps
    # to (x, z, -y). This is a -90 degree rotation about X, preserving
    # handedness. Image-down becomes -Z and depth becomes Y. These are
    # 3D body-relative positions, so no pixel crop offset is applied.
    points = xyz[:, [0, 2, 1]] * [1., 1., -1.]
    index = {name: i for i, name in enumerate(model.bone_labels)}
    joints = bones[:, :3, 3]
    hips = joints[[index['upperleg01.L'], index['upperleg01.R']]]
    shoulders = joints[[index['upperarm01.L'], index['upperarm01.R']]]
    rest = _frame(hips[0] - hips[1], shoulders.mean(0) - hips.mean(0))

    observed = _frame(
        points[23] - points[24],
        points[[11, 12]].mean(0) - points[[23, 24]].mean(0),
    )
    # rest.T resolves a global direction along the neutral torso axes.
    # observed maps those components onto the measured torso axes.
    # The resulting rotation moves the whole skeleton as a rigid body
    # before any limb bends. The root has no parent to compensate for.
    root = observed @ rest.T
    rotations = {'root': root}

    # MediaPipe interleaves anatomical left and right landmarks.
    # Arms use shoulder, elbow, wrist (11, 13, 15 on the left).
    # Legs use hip, knee, ankle (23, 25, 27). Add one for the right side.
    for side, offset in (('L', 0), ('R', 1)):
        for chain, start in (
            (('upperarm01', 'lowerarm01', 'wrist'), 11),
            (('upperleg01', 'lowerleg01', 'foot'), 23),
        ):
            # Start each limb independently. inherited accumulates only the
            # global rotations applied to its ancestors since the neutral pose.
            # A skipped joint contributes no additional local rotation.
            inherited = root

            for k in range(2):
                a = start + offset + 2 * k
                b = a + 2

                if not (valid[a] and valid[b]):
                    continue

                target = points[b] - points[a]

                if np.linalg.norm(target) < 1e-6:
                    continue

                name = f'{chain[k]}.{side}'
                i = index[name]
                j = index[f'{chain[k + 1]}.{side}']

                # Measure the entire segment across both numbered rig bones.
                # For example, upperarm01 to lowerarm01 spans shoulder to elbow.
                # The intermediate upperarm02 keeps its neutral local rotation.
                # By the time we reach the forearm, the shoulder has already
                # rotated it. Align its CURRENT direction to the global target
                # to avoid counting the shoulder rotation twice.
                direction = inherited @ (joints[j] - joints[i])
                swing = _swing(direction, target)

                # Express the world correction in the current bone frame.
                # B is the current orientation of this bone before its own swing.
                # Anny applies a local delta D on the right of B. Our global
                # swing S acts on the left. Both must give the same orientation:
                # B @ D = S @ B, so D = B.T @ S @ B because B is orthonormal.
                # This changes the axes used to express the same correction.
                basis = inherited @ bones[i, :3, :3]
                rotations[name] = basis.T @ swing @ basis
                # Carry the global swing forward, leaving the next bone free
                # to use its own neutral basis. Matrix order matters in 3D.
                inherited = swing @ inherited

    # Store each local delta as axis times angle in radians. Anny
    # reconstructs the joint positions from the rig during posing.
    return AnnyPose(rotations={
        name: tuple(Rotation.from_matrix(matrix).as_rotvec().tolist())
        for name, matrix in rotations.items()
    })
