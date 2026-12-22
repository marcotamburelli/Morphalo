"""Fit an articulated prior before matching the observed surface."""

from dataclasses import replace

import numpy as np
import roma
import torch
from torch.nn.functional import normalize

from .anny_body_fitting import _SKELETON_CHANGES, project_vertices
from .anny_model import AnnyBody, AnnyPose


# The order below defines the comparison tensor independently of the order
# stored in Anny's weights. Left and right always refer to the subject.
_BODY = ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')
_PARTS = (*_BODY, 'eye', 'ear', 'heel', 'big_toe', 'small_toe')
_LABELS = [f'{side}_{part}' for part in _PARTS for side in ('left', 'right')]
_MP = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
       2, 5, 7, 8, 29, 30, 31, 32, 0]


def _comparison_points(coco, indices):
    """Gather paired body, face and foot observations followed by the nose."""
    ordered = coco[indices]
    # MediaPipe provides one foot index per side without specifying the
    # exact location across the toes. This 75/25 interpolation is a
    # heuristic biased towards the big toe. Tune it against real images
    # if systematic offsets remain after fitting the ankle and heel.
    toes = .75 * ordered[18:20] + .25 * ordered[20:22]

    return torch.cat((ordered[:18], toes, ordered[22:23]))


@torch.enable_grad()
def fit_skeleton(
    model, regressor, initial_body: AnnyBody, landmarks, *,
    bbox: tuple[int, int, int, int], anny_to_mp_scale: float,
    diagnostics: dict | None = None,
) -> AnnyBody:
    """
    Refine an analytic pose against MediaPipe Pose before surface fitting.

    Parameters
    ----------
    model, regressor : Anny, KeypointsRegressor
        Cached rig and its matching COCO vertex regressor.
    initial_body : AnnyBody
        Initial pose and skeletal proportions with calibrated pointmap
        intrinsics. Only the camera translation can change here.
    landmarks : PoseLandmarksResult
        Crop pixels and body-relative 3D observations. Invalid samples
        are discarded independently for each representation.
    bbox : tuple of int
        Exclusive full-frame crop bounds. Only image pixels need the offset.
    anny_to_mp_scale : float
        MediaPipe world units per Anny unit, fixed to remove global scale
        ambiguity while refining the seven bilateral skeletal modifiers.
    diagnostics : dict, optional
        Receives initial and final mean pixel errors on the same anchors.

    Returns
    -------
    AnnyBody
        An independent starting point for the surface optimizer. No landmark
        term survives in the final Chamfer objective.

    Notes
    -----
    Fit torso placement first, then limb geometry, then distal orientation.
    Robust residuals limit the leverage of mismatched anatomical definitions.
    The 3D term is hip-relative so it cannot pull the camera towards the
    arbitrary origin of MediaPipe world coordinates. Fingers stay fixed.
    """
    if not np.isfinite(anny_to_mp_scale) or anny_to_mp_scale <= 0:
        raise ValueError('Expected positive MediaPipe units per Anny unit.')

    camera = initial_body.camera
    shape = initial_body.anthropometry
    bones = model.bone_labels
    root = bones.index('root')
    indices = [regressor.labels.index(k) for k in (*_LABELS, 'nose')]
    changes = [model.local_change_labels.index(k) for k in _SKELETON_CHANGES]

    def tensor(value):
        return torch.as_tensor(value, dtype=model.dtype, device=model.device)

    xy = np.asarray(landmarks.xy, dtype=float) + bbox[:2]
    world = np.asarray(landmarks.world_xyz, dtype=float) / anny_to_mp_scale
    confidence = np.clip(landmarks.visibility * landmarks.presence, 0., 1.)
    valid = np.asarray(landmarks.valid) \
        & np.isfinite(confidence)\
        & (confidence > 0)
    valid2 = valid & np.isfinite(xy).all(1)
    valid3 = valid & np.isfinite(world).all(1)

    if not valid2[[11, 12, 23, 24]].all() or not valid3[[23, 24]].all():
        raise ValueError('Skeletal fitting requires valid torso anchors.')

    # Normalize errors by torso length rather than image resolution.
    def torso(points):
        return np.linalg.norm(points[[11, 12]].mean(0) - points[[23, 24]].mean(0))

    size = max(torso(xy), 1.)
    length = max(torso(world), .05) if valid3[[11, 12]].all() else .5
    target2 = tensor(np.nan_to_num(xy[_MP]))
    target3 = tensor(np.nan_to_num(world[_MP] - world[[23, 24]].mean(0)))
    # Avoid letting a cluster of five face landmarks dominate the torso.
    weights = confidence[_MP] * np.array([2., 2., 1., 1., 1., 1., 2., 2.,
                                         1., 1., 1., 1., .35, .35, .35, .35,
                                         .55, .55, .55, .55, .6])
    weights = tensor(np.nan_to_num(weights))
    all_pixels = np.flatnonzero(valid2[_MP]).tolist()

    # Wrist-to-finger directions give the palm a longitudinal axis and
    # constrain its roll. Relative vectors do not constrain finger lengths.
    hands = []

    for side, offset in (('L', 0), ('R', 1)):
        for finger, tip in ((2, 19), (5, 17), (1, 21)):
            a, b = 15 + offset, tip + offset

            if valid3[a] and valid3[b]:
                direction = world[b] - world[a]

                if np.linalg.norm(direction) > 1e-5:
                    hands.append((
                        bones.index(f'wrist.{side}'),
                        bones.index(f'finger{finger}-3.{side}'),
                        tensor(direction / np.linalg.norm(direction)),
                        float(min(confidence[a], confidence[b]))
                    ))

    base = initial_body.pose.to_pose_parameters(model).detach()
    local = tensor([shape.local_changes.get(k, 0.)
                   for k in model.local_change_labels])
    t0 = tensor(camera.translation)
    dr, dc, dt = params = [torch.zeros_like(x, requires_grad=True)
                           for x in (base[0, :, :3, 0], local[changes], t0)]
    axes = tensor([1., -1., 1.])

    def evaluate():
        # Compose local rotations on the right, matching Anny local-bone.
        pose = base.clone()
        pose[0, :, :3, :3] = base[0, :, :3, :3] @ roma.rotvec_to_rotmat(dr)
        adjusted = local.clone()
        adjusted[changes] = local[changes] + dc
        output = model(phenotype_kwargs=shape.phenotypes or None,
                       local_changes_kwargs=adjusted[None], pose_parameters=pose)
        heads = output['bone_poses'][0, :, :3, 3]
        points = _comparison_points(regressor(output)[0], indices)
        xyz, uv = project_vertices(
            points, heads[root], camera, translation=t0 + dt)

        return xyz, uv, heads, pose

    def robust(delta, ids):
        if not ids:
            return delta.new_zeros(())

        # Smooth L1-like penalty with a transition at 4% of torso length.
        dist = (delta[ids].square().sum(1) + .04 ** 2).sqrt() - .04

        return (weights[ids] * dist).sum() / weights[ids].sum().clamp_min(1e-6)

    stages = (
        (12, .012, ('root', 'spine'), [0, 1, 6, 7]),
        (20, .012, ('upperarm01.', 'lowerarm01.',
         'upperleg01.', 'lowerleg01.'), range(12)),
        (32, .009, ('neck', 'head', 'wrist.', 'foot.'), range(len(_MP))),
    )
    active = ()

    for stage, (steps, rate, extra, subset) in enumerate(stages):
        active += extra
        enabled = tensor([name.startswith(active) for name in bones])[:, None]
        ids2 = [i for i in subset if valid2[_MP[i]]]
        ids3 = [i for i in subset if valid3[_MP[i]]]
        optimizer = torch.optim.Adam(params, lr=rate)
        best = float('inf')

        for step in range(steps + 1):
            xyz, uv, heads, pose = evaluate()

            if diagnostics is not None and stage == step == 0:
                diagnostics['before_px'] = float(
                    (uv[all_pixels] - target2[all_pixels]).detach().norm(dim=1).mean())

            centered = xyz - xyz[6:8].mean(0)
            loss = robust((uv - target2) / size, ids2)
            loss = loss + .35 * robust((centered - target3) / length, ids3)
            loss = loss + .004 * dr.square().sum() + .015 * dc.square().sum()

            if stage == 2 and hands:
                for wrist, tip, direction, weight in hands:
                    delta = (heads[tip] - heads[wrist])[[0, 2, 1]] * axes
                    error = normalize(delta, dim=0) - direction
                    loss = loss + .04 * weight * error.square().sum() / len(hands)

            value = loss.detach().item()

            if not np.isfinite(value):
                if step:
                    break
                raise FloatingPointError(
                    'Invalid initial skeletal projection.')

            if value < best:
                best = value
                saved = [p.detach().clone() for p in params]

            if step == steps:
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            dr.grad.mul_(enabled)

            if stage == 0:
                dc.grad.zero_()

            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()

            with torch.no_grad():
                dc.clamp_(-1. - local[changes], 1. - local[changes])
                dr.div_((dr.norm(dim=1, keepdim=True) / .8).clamp_min(1.))

        # Restore the best iterate before changing the objective.
        with torch.no_grad():
            for parameter, checkpoint in zip(params, saved):
                parameter.copy_(checkpoint)

    with torch.no_grad():
        _, uv, _, pose = evaluate()

        if diagnostics is not None:
            diagnostics['after_px'] = float(
                (uv[all_pixels] - target2[all_pixels]).norm(dim=1).mean())
            diagnostics['valid_points'] = len(all_pixels)

        rotations = dict(initial_body.pose.rotations)
        vectors = roma.rotmat_to_rotvec(pose[0, :, :3, :3]).tolist()
        rotations.update({
            k: tuple(v)
            for k, v in zip(bones, vectors)
            if k.startswith(active)
        })
        updated = dict(shape.local_changes)
        updated.update(zip(_SKELETON_CHANGES, (local[changes] + dc).tolist()))

        return AnnyBody(
            replace(shape, local_changes=updated),
            AnnyPose(rotations),
            replace(camera, translation=tuple((t0 + dt).tolist())),
        )
