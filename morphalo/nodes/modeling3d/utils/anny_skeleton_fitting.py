"""Fit an articulated prior before matching the observed surface."""

from dataclasses import replace

import numpy as np
import roma
import torch
from tqdm.auto import tqdm
from torch.nn.functional import normalize

from .anny_body_fitting import _SKELETON_CHANGES, _region_masks, project_vertices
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


def _hand_targets(bones, landmarks, tensor):
    """Reuse reliable wrist-to-finger directions across both skeletal fits."""
    if getattr(landmarks, 'world_xyz', None) is None:
        return []
    world = np.asarray(landmarks.world_xyz, dtype=float)
    confidence = np.clip(landmarks.visibility * landmarks.presence, 0., 1.)
    valid3 = (np.asarray(landmarks.valid) & np.isfinite(world).all(1)
              & np.isfinite(confidence) & (confidence > 0))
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

    return hands


def _hand_loss(heads, hands, axes):
    """Measure hand direction in camera axes independently of finger length."""
    loss = heads.new_zeros(())
    for wrist, tip, direction, weight in hands:
        delta = (heads[tip] - heads[wrist])[[0, 2, 1]] * axes
        error = normalize(delta, dim=0) - direction
        loss = loss + weight * error.square().sum()
    return loss / len(hands)


def _progress(name, stage, steps, show):
    """Count evaluations, including the incoming state at step zero."""
    prefix = 'D' if name == 'depth' else 'S'
    return tqdm(range(steps + 1), desc=f'Anny {name} {prefix}{stage}',
                unit='eval', dynamic_ncols=True, leave=True,
                disable=None if show is None else not show)


@torch.enable_grad()
def fit_skeleton(
    model, regressor, initial_body: AnnyBody, landmarks, *,
    bbox: tuple[int, int, int, int], anny_to_mp_scale: float,
    diagnostics: dict | None = None, show_progress: bool | None = None,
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
    show_progress : bool or None, optional
        Force or suppress stage progress. None detects interactive output.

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

    hands = _hand_targets(bones, landmarks, tensor)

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

    # SCHEDULE S0-S2 | Fit MediaPipe landmarks before surface contact.
    # Each row gives the update budget, Adam rate, newly unlocked rotation
    # prefixes and the COMPLETE set of comparison rows for this stage.
    # Row i pairs _comparison_points()[i] with MediaPipe landmark _MP[i].
    stages = (
        # S0 | Align shoulders and hips using trunk and shoulder girdle
        # rotations plus XYZ placement. Keep skeletal dimensions fixed.
        (12, .012, ('root', 'spine', 'clavicle.', 'shoulder01.'), [0, 1, 6, 7]),
        # S1 | Add elbows, wrists, knees and ankles. Unlock limb rotations
        # and all seven skeletal dimensions, including shoulder and hip widths.
        (20, .012, ('upperarm01.', 'lowerarm01.',
         'upperleg01.', 'lowerleg01.'), range(12)),
        # S2 | Add face and foot landmarks to orient the head and feet.
        # Wrist rotations also get a hand direction cue when available.
        (32, .009, ('neck', 'head', 'wrist.', 'foot.'), range(len(_MP))),
    )
    active = ()

    # S STAGE LOOP | Accumulate rotations, but select 2D and 3D evidence
    # independently for each stage. A missing world landmark need not
    # discard a useful pixel observation. Translation stays free throughout.
    # Adam starts fresh from the previous best parameters at each stage.
    for stage, (steps, rate, extra, subset) in enumerate(stages):
        active += extra
        enabled = tensor([name.startswith(active) for name in bones])[:, None]
        ids2 = [i for i in subset if valid2[_MP[i]]]
        ids3 = [i for i in subset if valid3[_MP[i]]]
        optimizer = torch.optim.Adam(params, lr=rate)
        best = float('inf')

        # S UPDATE LOOP | Evaluate the incoming state before the first
        # update and the final candidate after the last update.
        for step in _progress('landmarks', stage, steps, show_progress):
            xyz, uv, heads, pose = evaluate()

            if diagnostics is not None and stage == step == 0:
                diagnostics['before_px'] = float(
                    (uv[all_pixels] - target2[all_pixels]).detach().norm(dim=1).mean())

            centered = xyz - xyz[6:8].mean(0)
            loss = robust((uv - target2) / size, ids2)
            loss = loss + .35 * robust((centered - target3) / length, ids3)
            # These priors pull rotations and dimensions towards the input
            # of fit_skeleton, even in S2. They trade landmark accuracy for
            # smaller corrections. Translation has no such penalty here.
            loss = loss + .004 * dr.square().sum() + .015 * dc.square().sum()

            if stage == 2 and hands:
                loss = loss + .04 * _hand_loss(heads, hands, axes)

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

            # Bound each rotation correction relative to the original S input
            # (0.8 radians per bone), independently of the soft priors above.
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


def _depth_targets(landmarks, depth, mask):
    """Read robust crop-space surface depths for the twelve paired joints."""
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError('Expected registered depth and mask crops.')

    h, w = depth.shape
    targets = np.full(12, np.nan)

    for i, index in enumerate(_MP[:12]):
        pixel = landmarks.xy[index]

        if (not landmarks.valid[index] or not np.isfinite(pixel).all()
                or not landmarks.visibility[index] >= .65
                or not landmarks.presence[index] >= .5):
            continue

        x, y = np.rint(pixel).astype(int)

        if not (0 <= x < w and 0 <= y < h and mask[y, x]):
            continue

        # Reject isolated foreground pixels and ambiguous depth edges.
        # Never borrow an observation across the silhouette.
        patch = np.s_[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        values = depth[patch]
        valid = values[mask[patch] & np.isfinite(values) & (values > 0)]

        if len(valid) >= 5 and np.ptp(np.percentile(valid, [20, 80])) < .08:
            targets[i] = np.median(valid)

    return targets


@torch.no_grad()
def _joint_faces(model, faces):
    """Restrict each ray to adjacent segments on the anatomical side."""
    masks = _region_masks(model)
    weights = model.vertex_bone_weights
    ids = model.vertex_bone_indices
    dominant = ids.gather(1, weights.argmax(1, keepdim=True)).flatten()
    sides = [torch.tensor([name.endswith(suffix) for name in model.bone_labels],
                          device=weights.device)[dominant] for suffix in ('.L', '.R')]
    eligible = []

    for a, b in (('trunk', 'upperarms'), ('upperarms', 'lowerarms'),
                 ('lowerarms', 'hands'), ('trunk', 'upperlegs'),
                 ('upperlegs', 'lowerlegs'), ('lowerlegs', 'feet')):
        for side in sides:
            # The central trunk has no side suffix. Spatial proximity to
            # the joint disambiguates its left and right surface patches.
            allowed = (masks[a] | masks[b]) & (side | masks['trunk'])
            eligible.append(allowed[faces].sum(-1) >= 2)

    return torch.stack(eligible)


def _contact_depth(xyz, uv, joints, pixels, faces, eligible):
    """
    Sample the front of each joint along its current projected camera ray.

    Parameters
    ----------
    xyz, uv : torch.Tensor
        Camera-space vertices and corresponding full-frame pixels.
    joints, pixels : torch.Tensor
        Current regressed joint centres in camera and image coordinates.
    faces, eligible : torch.Tensor
        Triangle indices (F, 3) and anatomical eligibility (J, F).

    Returns
    -------
    torch.Tensor
        Camera depth at each local surface hit. A missed ray uses the
        nearest projected corner in the same anatomical neighborhood.

    Notes
    -----
    Select the nearest 256 eligible triangle centres in 3D to avoid
    matching another fold of the same limb. Rebuild correspondences on
    each evaluation. Freeze the selected material point during backward
    so the depth term cannot improve simply by sliding the ray sideways.
    """
    with torch.no_grad():
        centres = xyz[faces].mean(1)
        distance = (centres[None] - joints[:, None]).square().sum(-1)
        scores, ids = distance.masked_fill(~eligible, torch.inf).topk(
            min(256, len(faces)), largest=False)
        triangles = faces[ids]
        relative = uv[triangles] - pixels[:, None, None]
        a, b, c = relative.unbind(2)

        def cross(u, v):
            return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

        area = torch.stack((cross(b, c), cross(c, a), cross(a, b)), -1)
        bary = area / area.sum(-1, keepdim=True)
        depths = xyz[triangles, 2]
        hit = (scores.isfinite() & (bary >= -1e-5).all(-1)
               & bary.isfinite().all(-1) & (depths > 0).all(-1))
        # Perspective-correct interpolation uses reciprocal camera depth.
        coeff = bary / depths
        inverse = coeff.sum(-1)
        best, column = inverse.masked_fill(~hit, -torch.inf).max(1)
        row = torch.arange(len(joints), device=xyz.device)
        choice = triangles[row, column]
        weights = coeff[row, column] / best[:, None]

        # A joint can project just beyond its local silhouette. Retain
        # a depth gradient without switching to an unrelated body part.
        gap = relative.square().sum(-1).masked_fill(~scores.isfinite()
                                                    [..., None], torch.inf)
        corner = gap.nan_to_num(nan=torch.inf).flatten(1).argmin(1)
        fallback = triangles.flatten(1)[row, corner]

    depth = (xyz[choice, 2] * weights.nan_to_num()).sum(-1)

    return torch.where(best > 0, depth, xyz[fallback, 2])


@torch.enable_grad()
def refine_skeleton_depth(
    model, regressor, initial_body: AnnyBody, landmarks, *,
    bbox: tuple[int, int, int, int], depth: np.ndarray, mask: np.ndarray,
    diagnostics: dict | None = None, show_progress: bool | None = None,
) -> AnnyBody:
    """
    Bring joint surfaces into contact with the aligned dense observation.

    Parameters
    ----------
    model, regressor : Anny, KeypointsRegressor
        Rig and corresponding COCO regressor used by fit_skeleton.
    initial_body : AnnyBody
        First skeletal fit after scale alignment and root placement.
    landmarks : PoseLandmarksResult
        MediaPipe crop pixels, validity, visibility and presence.
    bbox : tuple of int
        Crop bounds in the image. Only projected coordinates need the offset.
    depth, mask : np.ndarray
        Dense aligned camera Z in mesh units and foreground validity, both
        shaped (H, W) in the original crop before voxel sampling.
    diagnostics : dict, optional
        Receives per-joint depth and pixel residuals and stage checkpoints.
    show_progress : bool or None, optional
        Display stage evaluation counts. None follows terminal detection.

    Returns
    -------
    AnnyBody
        Best pose, skeletal dimensions and camera translation. No usable
        depth anchors leaves the incoming body unchanged.

    Notes
    -----
    An observation lies on skin or clothing. Its depth constrains the
    surface at the projected joint, while the joint centre itself only
    receives a pixel target. The two rays converge as reprojection improves.
    D0 unlocks both shoulder girdles. D3 retains body contacts and adds
    facial and foot reprojection and available hand directions. Finger
    rotations remain fixed. The depth samples still end at the ankles.
    Visibility is a heuristic and cannot guarantee anatomical identity.
    """
    targets = _depth_targets(landmarks, depth, mask)
    anchor = np.isfinite(targets)
    report = {}

    if diagnostics is not None:
        diagnostics['depth_refinement'] = report

    report['anchors'] = dict(zip(np.asarray(_LABELS[:12])[anchor].tolist(),
                                 targets[anchor].tolist()))
    if not anchor.any():
        report['status'] = 'no_depth'

        return initial_body

    camera = initial_body.camera
    shape = initial_body.anthropometry
    bones = model.bone_labels
    root = bones.index('root')
    indices = [regressor.labels.index(k) for k in (*_LABELS, 'nose')]
    changes = [model.local_change_labels.index(k) for k in _SKELETON_CHANGES]
    faces = model.get_triangular_faces().to(model.device)
    eligible = _joint_faces(model, faces)
    base = initial_body.pose.to_pose_parameters(model).detach()

    def tensor(value):
        return torch.as_tensor(value, dtype=model.dtype, device=model.device)

    # The first twelve rows carry surface contacts. D3 adds pixel
    # targets only, so hair and shoes cannot supply extra depth anchors.
    xy = np.asarray(landmarks.xy)[_MP] + bbox[:2]
    scores = (landmarks.visibility * landmarks.presence)[_MP]
    valid = (np.asarray(landmarks.valid)[_MP] & np.isfinite(xy).all(1)
             & np.isfinite(scores) & (scores > 0))
    target = tensor(np.nan_to_num(xy))
    observed = tensor(np.nan_to_num(targets))
    confidence = tensor(np.nan_to_num(scores)).clamp(0, 1)
    hands = _hand_targets(bones, landmarks, tensor)
    axes = tensor([1., -1., 1.])
    local = tensor([
        shape.local_changes.get(k, 0.)
        for k in model.local_change_labels
    ])
    t0 = tensor(camera.translation)
    dr, dc, dt = params = [
        torch.zeros_like(x, requires_grad=True)
        for x in (base[0, :, :3, 0], local[changes], t0)
    ]

    def evaluate():
        pose = base.clone()
        pose[0, :, :3, :3] = base[0, :, :3, :3] @ roma.rotvec_to_rotmat(dr)
        adjusted = local.clone()
        adjusted[changes] += dc
        output = model(phenotype_kwargs=shape.phenotypes or None,
                       local_changes_kwargs=adjusted[None], pose_parameters=pose)
        heads = output['bone_poses'][0, :, :3, 3]
        pivot = heads[root]
        points = _comparison_points(regressor(output)[0], indices)
        joints, pixels = project_vertices(points, pivot, camera, translation=t0 + dt)
        xyz, uv = project_vertices(
            output['vertices'][0],
            pivot,
            camera,
            translation=t0 + dt
        )
        contact = _contact_depth(xyz, uv, joints[:12], pixels[:12], faces, eligible)

        return pixels, contact, pose, heads

    with torch.no_grad():
        pixels, contact, _, heads = evaluate()
        # Fix the conversion for all stages so changing camera placement
        # cannot reduce the cost by changing its normalization.
        per_pixel = float(
            np.median(targets[anchor])) / np.sqrt(camera.fx * camera.fy)

    def errors(pixels, contact):
        return {
            name: dict(
                px=float((pixels[i] - target[i]).norm()),
                dz=float(contact[i] - observed[i])
            ) for i, name in enumerate(_LABELS[:12]) if anchor[i]
        }

    if diagnostics is not None:
        report['before'] = errors(pixels, contact)

    report['stages'] = []
    # Track the pixel residuals that D3 can correct independently of Z.
    distal = [i for i in range(12, len(_MP)) if valid[i]]

    def distal_errors(pixels):
        labels = [*_LABELS[:18], 'left_toes', 'right_toes', 'nose']
        return {labels[i]: float((pixels[i] - target[i]).norm()) for i in distal}

    if diagnostics is not None:
        report['distal_before_px'] = distal_errors(pixels)
    active = ()
    subset = []
    # SCHEDULE D0-D3 | Refine the aligned body against observed depth.
    # Each row gives the update budget, new rotation prefixes, NEW
    # comparison rows and NEW indices into _SKELETON_CHANGES.
    # Unlike S, all three selections accumulate. XYZ placement stays free.
    stages = (
        # D0 | Anchor shoulders and hips. Adjust trunk, pelvis and shoulder
        # girdle rotations, shoulder span, hip width and torso height.
        (16, ('root', 'spine', 'pelvis', 'clavicle.', 'shoulder01.'), (0, 1, 6, 7), (0, 1, 2)),
        # D1 | Add elbow and knee contacts. Unlock upper arm and thigh
        # rotations and lengths so the proximal segments can reach them.
        (24, ('upperarm01.', 'upperleg01.'), (2, 3, 8, 9), (3, 5)),
        # D2 | Add wrist and ankle contacts. Unlock forearm and lower leg
        # rotations and lengths while retaining the proximal contacts.
        (24, ('lowerarm01.', 'lowerleg01.'), (4, 5, 10, 11), (4, 6)),
        # Restore distal orientations after their parents have moved.
        # D3 | Face and foot landmarks add pixel constraints only.
        # Keep all earlier depth contacts and use hand directions if available.
        (24, ('neck', 'head', 'wrist.', 'foot.'), range(12, len(_MP)), ()),
    )
    enabled_lengths = torch.zeros_like(dc)

    # D STAGE LOOP | ids selects valid image observations. Only hits
    # also have a depth target, limited to the first twelve body rows.
    # A stage without contacts skips optimization but its selections
    # carry forward, so a later valid contact can still move its parents.
    for stage, (steps, extra, added, lengths) in enumerate(stages):
        active += extra
        subset.extend(added)
        enabled_lengths[list(lengths)] = 1.
        ids = [i for i in subset if valid[i]]
        hits = [i for i in subset if i < len(anchor) and anchor[i]]

        if not hits:
            continue

        enabled = tensor([name.startswith(active) for name in bones])[:, None]
        optimizer = torch.optim.Adam([
            {'params': [dr], 'lr': .009}, {'params': [dc], 'lr': .003},
            {'params': [dt], 'lr': .002},
        ])
        best = float('inf')

        # D UPDATE LOOP | Recompute the mesh surface depth at the moving
        # joint projections. Compare that surface, rather than the buried
        # joint centre, with the fixed observed foreground depth.
        for step in _progress('depth', stage, steps, show_progress):
            pixels, contact, _, heads = evaluate()
            # Smooth absolute errors in common mesh units. Limit the
            # leverage of wrong depth layers and large landmark outliers.

            def robust(squared, rows):
                weights = confidence[rows]
                return ((squared + .015 ** 2).sqrt() - .015).mul(weights).sum() / weights.sum().clamp_min(1e-6)

            xy_loss = robust(
                squared=(
                    (pixels[ids] - target[ids]) * per_pixel
                ).square().sum(1),
                rows=ids
            )
            z_loss = robust((contact[hits] - observed[hits]).square(), hits)
            # All three penalties resist departures from the aligned body
            # received by refine_skeleton_depth. Restoring a stage checkpoint
            # does not reset this reference. Unlike S, D also penalizes XYZ drift.
            loss = (xy_loss + z_loss + .002 * dr.square().sum()
                    + .01 * dc.square().sum() + .02 * dt.square().sum())
            if stage == 3 and hands:
                # The depth objective uses mesh lengths, unlike the
                # dimensionless landmark fit. Scale the angular prior down.
                loss = loss + .015 * _hand_loss(heads, hands, axes)
            value = loss.detach().item()

            if not np.isfinite(value):
                if not step:
                    raise FloatingPointError(
                        'Invalid skeletal depth objective.')
                break

            if value < best:
                best = value
                saved = [p.detach().clone() for p in params]
                retained = step

            if step == steps:
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            dr.grad.mul_(enabled)
            dc.grad.mul_(enabled_lengths)
            optimizer.step()

            # Hard limits apply across the entire D pass. Keep coefficients
            # in range and within 0.1 of their input values, and cap each
            # local rotation correction at 0.4 radians.
            with torch.no_grad():
                dc.clamp_(-1. - local[changes], 1. - local[changes])
                dc.clamp_(-.1, .1)
                dr.div_((dr.norm(dim=1, keepdim=True) / .4).clamp_min(1.))

        # Start the next stage from the lowest total loss in this stage,
        # including its priors. Losses across stages use different evidence.
        with torch.no_grad():
            for parameter, checkpoint in zip(params, saved):
                parameter.copy_(checkpoint)

        report['stages'].append(
            dict(stage=stage, label=f'D{stage}', best_step=retained, loss=best))

    with torch.no_grad():
        pixels, contact, pose, _ = evaluate()

        if diagnostics is not None:
            report['after'] = errors(pixels, contact)
            report['distal_after_px'] = distal_errors(pixels)

        rotations = dict(initial_body.pose.rotations)
        vectors = roma.rotmat_to_rotvec(pose[0, :, :3, :3]).tolist()
        rotations.update({
            k: tuple(v) for k, v in zip(bones, vectors)
            if k.startswith(active)
        })
        updated = dict(shape.local_changes)
        updated.update(zip(_SKELETON_CHANGES, (local[changes] + dc).tolist()))

        return AnnyBody(
            anthropometry=replace(shape, local_changes=updated),
            pose=AnnyPose(rotations),
            camera=replace(camera, translation=tuple((t0 + dt).tolist()))
        )
