"""Initialize and fit a posed Anny body to an observed surface."""

from __future__ import annotations

from dataclasses import replace
import roma
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from morphalo.nodes.modeling3d.utils.anny_model import AnnyAnthropometry, AnnyCamera, AnnyPose
import torch
from scipy.optimize import least_squares
from .anny_model import AnnyBody
from .local_chamfer import LocalChamfer
from .pointmap_pyramid import PointmapLevel
from .voxel_visibility import VisibilityGrid, select_visible_vertices

if TYPE_CHECKING:
    from anny import Anny
    from morphalo.nodes.vision.human import PoseLandmarksResult


def _unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v)

    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('Missing or degenerate anatomical direction.')

    return v / length


# Keep the same order for the observed lengths and calibration columns.
_SKELETON_CHANGES = (
    'measure-shoulder-dist-incr',
    'hip-scale-horiz-incr',
    'torso-scale-vert-incr',
    'measure-upperarm-length-incr',
    'measure-lowerarm-length-incr',
    'measure-upperleg-height-incr',
    'measure-lowerleg-height-incr',
)

_MAX_JOINT_ROTATION_CORRECTION = 0.6


def _lengths(joints: np.ndarray) -> np.ndarray:
    """Measure paired joints ordered as shoulders, elbows, wrists, hips, knees, ankles."""
    shoulders, elbows, wrists, hips, knees, ankles = joints.reshape(6, 2, 3)

    return np.array([
        np.linalg.norm(shoulders[0] - shoulders[1]),
        np.linalg.norm(hips[0] - hips[1]),
        np.linalg.norm(shoulders.mean(0) - hips.mean(0)),
        *np.linalg.norm(shoulders - elbows, axis=1),
        *np.linalg.norm(elbows - wrists, axis=1),
        *np.linalg.norm(hips - knees, axis=1),
        *np.linalg.norm(knees - ankles, axis=1),
    ])


@torch.no_grad()
def calibrate_raw_skeleton(model: Anny) -> np.ndarray:
    """
    Calibrate the skeletal response of Anny to local morphological changes.

    This function experimentally determines how selected anthropometric
    modifiers affect the skeletal dimensions of the neutral Anny model.

    Anny exposes dimensionless morphological coefficients rather than
    physical measurements. Consequently, the numerical value required
    to obtain a particular anatomical length cannot be directly inferred
    from the coefficient name or its permitted range.

    For example, increasing an upper arm length modifier by 0.5 does not
    necessarily increase the corresponding anatomical length by 50 percent.
    Furthermore, positive and negative deformations may have different
    amplitudes, and a single modifier may affect multiple skeletal
    measurements simultaneously.

    To characterize these relationships, the function generates a batch
    of neutral body configurations in which each selected modifier is
    independently evaluated at both extremes of its permitted range,
    while all remaining modifiers retain their default values.

    The resulting skeletal measurements are collected into a calibration
    matrix that can subsequently be used to approximate the relationship
    between morphological coefficients and anatomical dimensions without
    repeatedly evaluating the Anny model during preliminary fitting.

    Parameters
    ----------
    model : Anny
        An initialized Anny model providing the standard skeletal rig
        and supporting all local morphological modifiers listed in
        ``_SKELETON_CHANGES``.

        The model configuration, topology, rig and morphological defaults
        must remain consistent with those used during subsequent skeletal
        reconstruction.

    Returns
    -------
    np.ndarray
        Calibration matrix with dtype float64 and shape
        ``(2 * N + 1, 11)``, where ``N`` is the number of morphological
        modifiers defined in ``_SKELETON_CHANGES``.

        With the current seven modifiers, the resulting matrix has shape
        ``(15, 11)``.

        Each row represents the anatomical measurements obtained from
        a particular morphological configuration.

        Row organization:

        - Row 0: neutral morphology, with all local modifiers set to zero.
        - Rows 1 through N: individual modifiers set to +1.
        - Rows N+1 through 2*N: individual modifiers set to -1.

        Within each group, modifier ordering follows
        ``_SKELETON_CHANGES``.

        Each column represents one Euclidean distance measured between
        skeletal joint positions, expressed in the model's native
        spatial units.

        Column organization:

        - 0: shoulder width.
        - 1: hip width.
        - 2: distance between shoulder and hip midpoints.
        - 3: left upper arm length.
        - 4: right upper arm length.
        - 5: left forearm length.
        - 6: right forearm length.
        - 7: left thigh length.
        - 8: right thigh length.
        - 9: left lower leg length.
        - 10: right lower leg length.

        Bilateral measurements are retained separately, even when the
        corresponding morphological modifier affects both sides of the
        body simultaneously. This allows subsequent fitting to account
        for differences in landmark availability and confidence between
        the anatomical sides.

    Notes
    -----
    Let F(a) represent the function mapping a vector of N morphological
    coefficients to the corresponding vector of skeletal measurements.

    The calibration procedure evaluates this function at the following
    configurations::

        F(0)
        F(+e_1), F(+e_2), ..., F(+e_N)
        F(-e_1), F(-e_2), ..., F(-e_N)

    where e_i is the i-th canonical basis vector of the morphological
    parameter space.

    The neutral configuration provides the reference measurements.
    The positive and negative configurations provide independent
    estimates of the skeletal deformation produced by each modifier
    in either direction.

    These measurements support a piecewise-linear approximation of
    the skeletal response around the neutral morphology.

    Given a coefficient vector a, the skeletal measurements can be
    approximated as::

        F(a) ~ F(0)
               + sum(max(a_i, 0) * (F(+e_i) - F(0)))
               + sum(max(-a_i, 0) * (F(-e_i) - F(0)))

    This approximation assumes that the individual morphological
    contributions are approximately additive. It accounts for the
    influence of individual modifiers on multiple skeletal dimensions,
    but does not explicitly model nonlinear interactions between
    simultaneously applied modifiers.

    The calibration is intended exclusively for preliminary skeletal
    initialization. The resulting anthropometric coefficients are
    subsequently evaluated through the actual Anny model before pose
    estimation and geometric refinement.

    Calibration depends exclusively on the model configuration and
    selected modifiers. It is independent of the source image, detected
    landmarks and subject pose. Consequently, it should be performed
    once before processing a collection of input images.

    Gradient tracking is disabled because calibration produces constant
    reference measurements for the subsequent numerical optimization.

    See Also
    --------
    _lengths : Compute anatomical measurements from skeletal joint positions.
    prepare_raw_skeleton : Estimate preliminary anthropometric coefficients
        using observed landmarks and the calibration matrix.
    estimate_initial_pose : Estimate skeletal rotations after adapting
        the neutral body proportions.

    Examples
    --------
    Generate the calibration matrix for an initialized Anny model.

    >>> calibration = calibrate_raw_skeleton(model)
    >>> calibration.shape
    (15, 11)

    Retrieve the neutral skeletal measurements.

    >>> neutral_lengths = calibration[0]

    Inspect the effect of the upper arm length modifier on the left
    upper arm.

    >>> i = _SKELETON_CHANGES.index('measure-upperarm-length-incr')
    >>> n = len(_SKELETON_CHANGES)
    >>> neutral_length = calibration[0, 3]
    >>> maximum_length = calibration[1 + i, 3]
    >>> minimum_length = calibration[1 + n + i, 3]
    """

    # Select the bones whose origins correspond to the anatomical
    # joints used for preliminary anthropometric measurements.
    #
    # Anny represents each long limb segment using multiple bones.
    # Selecting the first bone of each segment allows us to measure
    # the complete anatomical length between consecutive joint origins,
    # independently of the intermediate bones used by the rig.
    names = (
        'upperarm01',
        'lowerarm01',
        'wrist',
        'upperleg01',
        'lowerleg01',
        'foot',
    )

    # Resolve bone indices dynamically from the model's skeletal rig.
    #
    # Interleave anatomical left and right sides so that the resulting
    # joint ordering matches the convention expected by _lengths():
    #
    #   shoulders, elbows, wrists, hips, knees, ankles
    #
    # Each anatomical joint contributes two positions, one per side,
    # resulting in twelve selected skeletal joints.
    indices = [
        model.bone_labels.index(f'{name}.{side}')
        for name in names for side in ('L', 'R')
    ]

    n = len(_SKELETON_CHANGES)

    # Construct the canonical basis of the morphological parameter
    # space. Each row of the identity matrix represents a configuration
    # in which exactly one modifier is set to +1 while all remaining
    # modifiers are zero.
    #
    # For N modifiers, the resulting tensor has shape (N, N).
    eye = torch.eye(n, dtype=model.dtype, device=model.device)

    # Build all calibration configurations in a single batch:
    #
    #   - One zero vector representing the neutral morphology.
    #   - N positive basis vectors representing maximum positive changes.
    #   - N negative basis vectors representing maximum negative changes.
    #
    # Both directions must be evaluated independently because Anny's
    # positive and negative blend shapes may produce asymmetric
    # anatomical deformations.
    #
    # Each row represents a complete morphological configuration.
    # Each column represents a particular morphological modifier.
    #
    # Shape: (2 * N + 1, N), currently (15, 7).
    probes = torch.cat((torch.zeros_like(eye[:1]), eye, -eye))

    # Convert the calibration matrix into Anny's named and batched
    # local-change parameter representation.
    #
    # Each dictionary entry contains the values of one modifier across
    # all calibration configurations. Anny interprets the leading
    # dimension of each tensor as the batch dimension.
    changes = {
        name: probes[:, i]
        for i, name in enumerate(_SKELETON_CHANGES)
    }

    # Evaluate all morphological configurations in a single forward pass.
    #
    # No explicit phenotype or pose parameters are supplied. Therefore,
    # global phenotypes retain their default values and every generated
    # skeleton remains in its rest pose.
    #
    # The complete forward pass also generates mesh vertices, but only
    # the skeletal transformation matrices are required for calibration.
    #
    # Shape: (2 * N + 1, bone_count, 4, 4).
    poses = model(local_changes_kwargs=changes)['bone_poses']

    # Extract the global origin of each selected bone from its
    # homogeneous transformation matrix.
    #
    # A homogeneous skeletal transformation contains the bone's
    # orientation in its upper-left 3x3 block and the position of its
    # origin in the first three elements of its final column.
    #
    # The following indexing selects:
    #
    #   :        All calibration configurations.
    #   indices  The twelve anatomical joints selected above.
    #   :3       The X, Y and Z coordinate rows.
    #   3        The translation column.
    #
    # Transfer the resulting coordinates to the CPU and convert them
    # to float64 for subsequent NumPy and SciPy computations.
    #
    # Shape: (2 * N + 1, 12, 3).
    heads = poses[:, indices, :3, 3].cpu().double().numpy()

    # Compute the eleven anatomical measurements for every generated
    # skeleton, including measurements outside the anatomical region
    # directly associated with the active modifier.
    #
    # This preserves secondary effects, such as a shoulder width
    # modifier also changing the distance between the shoulder and
    # hip midpoints.
    #
    # Stack the measurement vectors into the final calibration matrix.
    #
    # Shape: (2 * N + 1, 11), currently (15, 11).
    return np.stack([_lengths(row) for row in heads])


def prepare_raw_skeleton(
    landmarks: PoseLandmarksResult,
    calibration: np.ndarray,
) -> tuple[AnnyAnthropometry, float]:
    """
    Estimate preliminary body proportions from MediaPipe skeletal landmarks.

    This function estimates a subset of Anny's local morphological
    coefficients by comparing anatomical measurements extracted from
    MediaPipe world-space landmarks with the skeletal measurements
    produced by the calibrated Anny model.

    The objective is to generate an initial body morphology whose skeletal
    proportions approximately match those of the observed subject before
    estimating joint rotations and performing subsequent geometric fitting.

    MediaPipe landmarks and Anny skeletal joints do not necessarily
    represent identical anatomical locations. Moreover, MediaPipe's
    estimated world coordinates may contain inaccuracies in both absolute
    scale and individual joint positions.

    Consequently, the fitting procedure operates primarily on relative
    skeletal proportions, accounts for landmark confidence and introduces
    a regularization term to discourage excessive morphological changes.

    The optimization uses a piecewise-linear approximation of Anny's
    skeletal response obtained from a previously computed calibration
    matrix. This avoids repeated evaluation of the complete Anny model
    during preliminary anthropometric estimation.

    Parameters
    ----------
    landmarks : PoseLandmarksResult
        MediaPipe pose observations containing three-dimensional
        world-space landmark coordinates, visibility scores, presence
        scores and landmark validity flags.

        The following anatomical landmarks are used:

        - 11, 12: left and right shoulders.
        - 13, 14: left and right elbows.
        - 15, 16: left and right wrists.
        - 23, 24: left and right hips.
        - 25, 26: left and right knees.
        - 27, 28: left and right ankles.

        Both shoulders and both hips must be available because they
        provide the anatomical reference frame required by the subsequent
        pose estimation procedure.

        Missing or unreliable limb landmarks are excluded from the
        corresponding measurements. When only one side of a bilateral
        anatomical region is available, the remaining side can still
        contribute to the estimation of the shared morphological
        coefficient.

    calibration : np.ndarray
        Skeletal calibration matrix produced by
        ``calibrate_raw_skeleton`` for the same Anny model configuration.

        The expected shape is ``(2 * N + 1, 11)``, where ``N`` is the
        number of morphological modifiers defined in
        ``_SKELETON_CHANGES``.

        The first row contains the neutral skeletal measurements.
        The following N rows contain measurements obtained by activating
        each modifier individually at +1. The final N rows contain the
        corresponding measurements at -1.

        Measurement ordering must match the ordering produced by
        ``_lengths``.

    Returns
    -------
    anthropometry : AnnyAnthropometry
        Preliminary anthropometric configuration containing the estimated
        local morphological coefficients.

        The current implementation estimates seven signed coefficients
        controlling the following anatomical characteristics:

        - Shoulder width.
        - Hip width.
        - Torso length.
        - Upper arm length.
        - Forearm length.
        - Thigh length.
        - Lower leg length.

        Each coefficient is constrained to the interval [-1, 1].

        Global phenotypes and all remaining local morphological
        coefficients retain their model defaults.

        The resulting anthropometric configuration should be evaluated
        through the Anny model to reconstruct the corresponding unposed
        skeleton before estimating local joint rotations.

    anny_to_mp_scale : float
        Estimated MediaPipe units per Anny unit for camera initialization.
        This conversion is specific to the current view.

    Raises
    ------
    ValueError
        If either shoulder or hip is missing, if the shoulder width,
        hip width or torso length is geometrically degenerate, or if
        no reliable skeletal measurements are available.

    RuntimeError
        If the numerical least-squares optimizer fails to converge
        successfully.

    Notes
    -----
    Anatomical measurements
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Eleven Euclidean distances are extracted from twelve MediaPipe
    world-space landmarks.

    Shoulder width and hip width are measured between the corresponding
    left and right joint positions.

    Torso length is approximated by the straight-line distance between
    the shoulder midpoint and the hip midpoint. This measurement is
    retained even when the subject's torso is flexed or curved.

    Consequently, the preliminary morphology may underestimate the
    anatomical torso length in strongly flexed poses. Subsequent
    geometric fitting is expected to refine both torso morphology
    and spinal articulation.

    Limb lengths are measured independently for the left and right
    anatomical sides, although the corresponding Anny modifiers are
    shared bilaterally.

    Measurement confidence
    ~~~~~~~~~~~~~~~~~~~~~~
    The confidence of each landmark is estimated as the product of its
    visibility and presence scores.

    The confidence assigned to an anatomical measurement is the minimum
    confidence of the landmarks required to compute it.

    Bilateral measurement weights are normalized whenever their combined
    confidence exceeds one. This prevents anatomical regions represented
    by two independent measurements from automatically receiving twice
    the influence of regions represented by a single measurement.

    Invalid, non-finite or geometrically degenerate measurements are
    excluded from the optimization.

    Scale normalization
    ~~~~~~~~~~~~~~~~~~~
    Let O_j be an observed anatomical measurement and N_j the corresponding
    measurement of the neutral Anny skeleton.

    The initial relative measurement is defined as::

        r_j = O_j / N_j

    A common scale factor is estimated from the weighted average of all
    reliable relative measurements::

        s = sum(w_j * r_j) / sum(w_j)

    The normalized target measurements are then defined as::

        t_j = r_j / s

    This removes the initial global size difference between the observed
    skeleton and the neutral Anny skeleton while retaining differences
    in relative anatomical proportions.

    A further scalar correction is optimized jointly with the morphological
    coefficients to accommodate changes in the overall skeletal dimensions
    introduced by the estimated morphology.

    Neither scale factor is intended to recover the subject's physical
    height or distance from the camera.

    Morphological approximation
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    For each morphological modifier, the calibration matrix provides
    independent measurements of its positive and negative effects.

    These measurements are converted into relative deviations from
    the neutral skeleton::

        P_ij = C_positive_ij / N_j - 1
        Q_ij = C_negative_ij / N_j - 1

    Given a vector of morphological coefficients a, the predicted
    relative skeletal measurements are approximated as::

        F_j(a) = 1
                 + sum(max(a_i, 0) * P_ij)
                 + sum(max(-a_i, 0) * Q_ij)

    This formulation preserves the potentially asymmetric response of
    positive and negative morphological changes and accounts for the
    influence of each modifier on multiple anatomical measurements.

    The approximation assumes that individual morphological contributions
    are approximately additive. Nonlinear interactions between modifiers
    are left to subsequent geometric refinement using the actual Anny
    model.

    Optimization
    ~~~~~~~~~~~~
    The morphological coefficients and a common scale correction c
    are estimated by minimizing a regularized weighted least-squares
    objective::

        E(a, c) = sum(w_j * (F_j(a) - c * t_j)^2)
                  + lambda^2 * sum(a_i^2)

    where lambda is currently set to 0.05.

    The first term measures the discrepancy between predicted and
    observed skeletal proportions.

    The second term penalizes deviations from the neutral morphology,
    reducing the tendency to introduce extreme anatomical changes in
    response to inaccurate or incomplete landmark observations.

    Optimization starts from the neutral configuration, with all
    morphological coefficients set to zero and the scale correction
    initialized to one.

    This procedure provides an initial approximation for subsequent
    pose estimation and surface-based fitting. MediaPipe measurements
    are not intended to permanently constrain the final morphology.

    See Also
    --------
    calibrate_raw_skeleton : Measure the skeletal response of Anny's
        morphological modifiers.
    _lengths : Compute anatomical measurements from joint positions.
    estimate_initial_pose : Estimate local skeletal rotations using
        the reconstructed preliminary morphology.
    AnnyAnthropometry : Persistent representation of morphological
        coefficients.

    Examples
    --------
    Calibrate the Anny model and estimate an initial morphology from
    previously extracted MediaPipe landmarks.

    >>> calibration = calibrate_raw_skeleton(model)
    >>> anthropometry, scale = prepare_raw_skeleton(landmarks, calibration)

    Generate the corresponding unposed skeleton and estimate its
    preliminary articulation.

    >>> with torch.no_grad():
    ...     neutral = model(**anthropometry.to_model_kwargs())
    ...     bone_poses = neutral['bone_poses'][0].cpu().numpy()
    >>> pose = estimate_initial_pose(model, landmarks, bone_poses)
    """

    # Select MediaPipe landmarks corresponding to the anatomical joints
    # used during Anny skeletal calibration.
    #
    # The ordering must match the joint ordering expected by _lengths():
    #
    #   shoulders, elbows, wrists, hips, knees, ankles
    #
    # Each consecutive pair contains the left and right anatomical sides.
    ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

    # Extract world-space coordinates rather than image-space landmarks.
    #
    # Euclidean distances are invariant under rigid rotations and
    # translations. Consequently, the conversion between MediaPipe and
    # Anny coordinate axes is unnecessary at this stage.
    #
    # Shape: (12, 3).
    xyz = np.asarray(landmarks.world_xyz, dtype=float)[ids]

    # A landmark must have passed MediaPipe's validity checks and must
    # contain three finite world-space coordinates.
    #
    # Shape: (12,).
    valid = np.asarray(landmarks.valid, dtype=bool)[
        ids
    ] & np.isfinite(xyz).all(1)

    # After selecting the twelve landmarks, positions 0 and 1 correspond
    # to the shoulders, while positions 6 and 7 correspond to the hips.
    #
    # These four landmarks are mandatory because they define the torso
    # geometry and the anatomical frame used during pose initialization.
    if not valid[[0, 1, 6, 7]].all():
        raise ValueError(
            'Skeleton initialization requires both hips and shoulders.'
        )

    # Compute the same eleven anatomical measurements used to calibrate
    # the Anny skeleton. Using a shared measurement function guarantees
    # consistent ordering and distance definitions across both models.
    #
    # Shape: (11,).
    observed = _lengths(xyz)

    # Shoulder width, hip width and torso length must be non-degenerate.
    # A near-zero distance would indicate an unusable anatomical reference.
    if np.any(observed[:3] < 1e-6):
        raise ValueError('Degenerate shoulder, hip or torso measurement.')

    # Combine visibility and presence into a single confidence score for
    # each landmark. A landmark should contribute strongly only when both
    # its presence and visibility are considered reliable.
    #
    # This product is a heuristic confidence weight.
    confidence = np.asarray(
        landmarks.visibility
    )[ids] * np.asarray(landmarks.presence)[ids]

    # Remove invalid or non-finite confidence values and ensure that all
    # remaining weights belong to the normalized interval [0, 1].
    confidence = np.where(
        valid & np.isfinite(confidence),
        np.clip(confidence, 0, 1),
        0,
    )

    # Group landmark confidences into anatomical left/right pairs.
    #
    #   s: shoulders
    #   e: elbows
    #   w: wrists
    #   h: hips
    #   k: knees
    #   a: ankles
    #
    # Each variable contains two confidence values.
    s, e, w, h, k, a = confidence.reshape(6, 2)

    # Assign a confidence weight to each anatomical measurement.
    #
    # A distance is only as reliable as its least reliable endpoint.
    # Torso length depends on both shoulders and both hips, so its
    # confidence is determined by the weakest of all four landmarks.
    #
    # Limb measurements retain independent left and right weights,
    # allowing one side to compensate for an occluded opposite side.
    #
    # Shape: (11,), following the measurement ordering of _lengths().
    weights = np.array([
        min(s),                        # Shoulder width.
        min(h),                        # Hip width.
        min(*s, *h),                   # Torso length.
        *np.minimum(s, e),             # Upper arms.
        *np.minimum(e, w),             # Forearms.
        *np.minimum(h, k),             # Thighs.
        *np.minimum(k, a),             # Lower legs.
    ], dtype=float)

    # Exclude missing, non-finite and geometrically degenerate distances
    # from both scale estimation and morphological optimization.
    weights[(observed < 1e-6) | ~np.isfinite(observed)] = 0

    # The first three measurements describe the torso, while the
    # remaining eight measurements form four bilateral anatomical pairs.
    #
    # Reshape these eight weights into a (4, 2) view of the original
    # array so that in-place normalization also updates 'weights'.
    pairs = weights[3:].reshape(4, 2)

    # Limit the total contribution of each bilateral region to one.
    #
    # For example, two fully reliable arms would otherwise contribute
    # twice as much as a fully reliable shoulder width measurement.
    #
    # Dividing by max(1, pair_sum) preserves low-confidence measurements
    # without artificially increasing their influence.
    pairs /= np.maximum(1., pairs.sum(axis=1, keepdims=True))

    # Select only reliable measurements before performing arithmetic.
    #
    # Explicit selection is necessary because multiplying NaN by zero
    # would still produce NaN and contaminate the optimization.
    use = weights > 0

    if not use.any():
        raise ValueError('No reliable skeletal measurements.')

    # Retrieve the neutral Anny measurements corresponding to the
    # available MediaPipe observations.
    #
    # From this point onward, M denotes the number of usable measurements,
    # with M <= 11.
    #
    # Shape: (M,).
    neutral = calibration[0, use]

    # Express observed lengths as ratios relative to the neutral skeleton.
    #
    # A value of 1.0 indicates equal anatomical lengths, while 1.2
    # indicates an observed segment 20 percent longer than its neutral
    # Anny counterpart.
    #
    # Relative measurements also prevent longer anatomical segments
    # from dominating the objective solely because of their physical size.
    relative = observed[use] / neutral

    # Convert the calibrated positive and negative configurations into
    # relative deviations from the neutral skeletal measurements.
    #
    # Subtracting one transforms length ratios into signed variations:
    #
    #   1.20 -> +0.20    A 20 percent increase.
    #   0.85 -> -0.15    A 15 percent decrease.
    #
    # The calibration rows are divided into two independent response
    # matrices because positive and negative morphological deformations
    # may have different amplitudes.
    #
    # Each row represents one modifier and each column represents one
    # anatomical measurement.
    #
    # Shapes: (N, M) and (N, M).
    positive, negative = np.split(
        calibration[1:, use] / neutral - 1.,
        2,
    )

    # Estimate the common size difference between MediaPipe and Anny
    # using the weighted average of all reliable measurement ratios.
    #
    # Using multiple anatomical measurements avoids making the entire
    # normalization dependent on a single potentially inaccurate segment,
    # such as a strongly flexed torso.
    scale = np.average(relative, weights=weights[use])

    # Remove the estimated common scale while preserving differences in
    # relative body proportions.
    #
    # For example, if every observed segment is exactly 20 percent longer
    # than its neutral counterpart, scale will be 1.2 and all normalized
    # target measurements will become 1.0.
    #
    # Such a subject therefore requires no proportional modification.
    target = relative / scale

    # scipy.optimize.least_squares minimizes the sum of squared residuals.
    #
    # To obtain a weighted squared error w * error^2, each residual must
    # be multiplied by sqrt(w) before being passed to the optimizer:
    #
    #   (sqrt(w) * error)^2 = w * error^2
    #
    # Multiplying directly by w would unintentionally square the weights.
    importance = np.sqrt(weights[use])

    def residual(params: np.ndarray) -> np.ndarray:
        """
        Compute weighted measurement and regularization residuals.

        Parameters
        ----------
        params : np.ndarray
            Optimization vector of length N + 1.

            The first N entries contain the signed morphological
            coefficients. The final entry contains a non-negative
            correction to the initial scale normalization.

        Returns
        -------
        np.ndarray
            Residual vector of length M + N containing the weighted
            discrepancies of the M reliable anatomical measurements,
            followed by N morphological regularization residuals.
        """
        changes = params[:-1]

        # Approximate the skeletal response by combining the independently
        # calibrated contributions of all morphological modifiers.
        #
        # A positive coefficient selects the corresponding positive
        # calibration response. A negative coefficient selects the
        # negative response using its absolute magnitude.
        #
        # For example:
        #
        #   changes                 = [+0.4, -0.2, 0.0]
        #   maximum(changes, 0)     = [ 0.4,  0.0, 0.0]
        #   maximum(-changes, 0)    = [ 0.0,  0.2, 0.0]
        #
        # The matrix products accumulate the contribution of every
        # modifier to every anatomical measurement.
        #
        # The constant 1.0 represents the neutral relative length.
        #
        # Shape: (M,).
        predicted = (
            1.
            + np.maximum(changes, 0.) @ positive
            + np.maximum(-changes, 0.) @ negative
        )

        # The final optimization parameter adjusts the common scale of
        # the normalized observations.
        #
        # This allows the optimizer to distinguish differences in overall
        # skeletal size from differences in anatomical proportions.
        #
        # Anatomical measurement residuals are weighted according to
        # their reliability.
        measurement_residuals = importance * (
            predicted - params[-1] * target
        )

        # Penalize large morphological deviations from the neutral body.
        #
        # This reduces overfitting to noisy MediaPipe measurements and
        # favours conservative solutions when several morphological
        # configurations explain similar skeletal proportions.
        #
        # A coefficient at either extreme (-1 or +1) introduces the same
        # squared penalty as a 5 percent measurement residual with unit
        # confidence.
        #
        # The penalty is applied independently to each modifier.
        regularization_residuals = 0.05 * changes

        # Return individual residuals rather than their squared sum.
        # The least-squares solver performs the squaring and aggregation.
        return np.r_[measurement_residuals, regularization_residuals]

    n = len(_SKELETON_CHANGES)

    # Initialize the optimization from the neutral skeletal morphology:
    #
    #   - N morphological coefficients initialized to zero.
    #   - One global scale correction initialized to one.
    #
    # Constrain every morphological coefficient to [-1, 1] and prevent
    # negative scale corrections.
    #
    # The optimizer evaluates the inexpensive calibrated approximation
    # during each iteration, avoiding repeated Anny forward passes.
    result = least_squares(
        residual,
        np.r_[np.zeros(n), 1.],
        bounds=(
            np.r_[-np.ones(n), 0.],
            np.r_[np.ones(n), np.inf],
        ),
    )

    if not result.success:
        raise RuntimeError(
            f'Skeletal initialization failed: {result.message}'
        )

    # Convert the optimized morphological coefficients into Anny's named
    # local-change representation.
    #
    # Fitted lengths approximate correction * observed / scale.
    # Invert that relation to convert from Anny to MediaPipe units.
    correction = float(result.x[-1])
    if correction <= 1e-8:
        raise RuntimeError('Degenerate skeletal scale correction.')
    anthropometry = AnnyAnthropometry(
        local_changes=dict(zip(_SKELETON_CHANGES, result.x[:-1].tolist()))
    )
    return anthropometry, float(scale / correction)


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
        Use the unposed bone matrices for this image's fitted proportions.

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


def estimate_initial_camera(
    landmarks: PoseLandmarksResult,
    *,
    image_size: tuple[int, int],
    bbox: tuple[int, int, int, int],
    anny_to_mp_scale: float,
    root_to_hips: np.ndarray,
    focal_px: float | None = None,
    intrinsics: AnnyCamera | None = None,
) -> AnnyCamera:
    """
    Fit a full-frame pinhole camera to paired MediaPipe 3D and 2D observations.

    Parameters
    ----------
    landmarks : PoseLandmarksResult
        Crop-local pixel coordinates and corresponding hip-relative world
        points. Use the same twelve anatomical anchors as the skeleton fit.
        The assumed camera axes are right, down and away from the viewer.
    image_size : tuple of int
        Width and height of the EXIF-corrected image before cropping.
    bbox : tuple of int
        Exclusive (x1, y1, x2, y2) bounds of the unscaled MediaPipe crop.
    anny_to_mp_scale : float
        MediaPipe units per Anny unit, returned by prepare_raw_skeleton.
    root_to_hips : np.ndarray
        Vector from the posed Anny root to its hip midpoint, in Anny axes
        and units. Supply zeros only if the two origins coincide.
    focal_px : float, optional
        Known focal length in full-frame pixels. When omitted, estimate
        a shared focal length for both axes if depth variation permits.
    intrinsics : AnnyCamera, optional
        Fixed pointmap calibration. Only translation is estimated in this
        mode. The supplied camera must match the full image dimensions.

    Returns
    -------
    AnnyCamera
        Camera with supplied intrinsics or a centred square-pixel estimate.
        Translation places the Anny root in camera coordinates, in mesh units.

    Raises
    ------
    ValueError
        If the input geometry is invalid or too few usable anchors remain.
    RuntimeError
        If the nonlinear reprojection fit fails.

    Notes
    -----
    The initial pose already includes global body orientation. Fitting an
    extra camera rotation here would duplicate that degree of freedom.
    With centred pixels and hip-relative coordinates the projection is
    u = f * (X + tx) / (Z + tz), with an analogous expression for v.

    For a nearly planar subject only the ratio f / tz is well constrained.
    In that case fix f to the longer image dimension unless supplied.
    This fallback is an initialization heuristic, not a sensor calibration.
    """
    width, height = image_size
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('Invalid crop bounds for the original frame.')

    if not np.isfinite(anny_to_mp_scale) or anny_to_mp_scale <= 0:
        raise ValueError('Expected a positive Anny-to-MediaPipe scale.')

    offset = np.asarray(root_to_hips, dtype=float)

    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('Expected a finite root-to-hips vector.')
    size = float(max(image_size))
    focal = size if focal_px is None else float(focal_px)

    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('Expected a positive focal length in pixels.')

    ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    xyz = np.asarray(landmarks.world_xyz, dtype=float)[ids]
    uv = np.asarray(landmarks.xy, dtype=float)[ids]
    weight = (np.asarray(landmarks.visibility, dtype=float)[ids]
              * np.asarray(landmarks.presence, dtype=float)[ids])
    use = (np.asarray(landmarks.valid, dtype=bool)[ids]
           & np.isfinite(xyz).all(1) & np.isfinite(uv).all(1)
           & np.isfinite(weight) & (weight > 0))

    if use.sum() < 4 or not use[6:8].all():
        raise ValueError(
            'Camera fitting requires both hips and at least four anchors.')

    # Align the coordinate origins explicitly. Cropping translates pixel
    # coordinates only. The focal length stays in full-resolution pixels.
    cx, cy = width / 2., height / 2.
    focal_xy = np.array([focal, focal])
    if intrinsics is not None:
        if focal_px is not None or (intrinsics.width, intrinsics.height) != image_size:
            raise ValueError('Expected matching intrinsics without a focal override.')
        cx, cy = intrinsics.cx, intrinsics.cy
        focal_xy = np.array([intrinsics.fx, intrinsics.fy])
        focal = focal_xy.mean()
    pixels = uv[use] + [x1 - cx, y1 - cy]
    points = (xyz[use] - xyz[6:8].mean(0)) / anny_to_mp_scale
    xy, z = points[:, :2], points[:, 2]
    w = np.clip(weight[use], 0., 1.)
    mean_xy = np.average(xy, axis=0, weights=w)
    mean_uv = np.average(pixels, axis=0, weights=w)

    # Weak perspective supplies a starting magnification in pixels per
    # mesh unit. Centring both sets removes the unknown image translation.
    spread = np.sum(w[:, None] * (xy - mean_xy) ** 2)

    if spread < 1e-10:
        raise ValueError('Insufficient spatial extent for camera estimation.')

    magnification = np.sum(w[:, None] * (xy - mean_xy)
                           * (pixels - mean_uv)) / spread

    if magnification <= 1e-6:
        raise ValueError('Inconsistent 2D and 3D landmark directions.')

    # Estimate focal length only if perspective has measurable leverage.
    # Require roughly 3% relative depth range at the provisional distance.
    depth_floor = max(0., -z.min()) + 1e-5
    depth = max(
        focal / magnification - np.average(z, weights=w),
        depth_floor * 1.1
    )
    fit_focal = intrinsics is None and focal_px is None and np.ptp(z) > 0.03 * depth
    start = [*(mean_uv / magnification - mean_xy), depth]
    lower = [-np.inf, -np.inf, depth_floor]
    upper = [np.inf, np.inf, np.inf]

    if fit_focal:
        # Broad heuristic bounds prevent a nearly orthographic solution
        # from sending both focal length and camera distance to infinity.
        start.append(focal)
        lower.append(0.25 * size)
        upper.append(5. * size)

    def residual(params: np.ndarray) -> np.ndarray:
        # Prevent individual joints with poor 2D/3D agreement from
        # dominating the fit. Return one weighted residual per pixel axis.
        f = params[3] if fit_focal else focal_xy
        projected = f * (xy + params[:2]) / (z + params[2])[:, None]
        return ((projected - pixels) * np.sqrt(w[:, None])).ravel()

    result = least_squares(
        residual, start, bounds=(lower, upper), x_scale='jac',
        loss='soft_l1', f_scale=max(1., 0.005 * max(x2 - x1, y2 - y1)),
    )

    if not result.success:
        raise RuntimeError(f'Camera initialization failed: {result.message}')

    # MediaPipe world landmarks are expressed relative to the midpoint
    # between the left and right hips. Consequently, the translation
    # estimated by the optimization (result.x[:3]) represents the
    # position of that hip midpoint in camera coordinates.
    #
    # Anny, however, uses the skeleton root as its reference point.
    # The root and the hip midpoint do not necessarily coincide.
    # Their relative displacement depends on the mannequin's current
    # anthropometry and pose.
    #
    # The supplied offset is the vector from the Anny root to the hip
    # midpoint, expressed in the posed mannequin's coordinate system:
    #
    #     offset = hip_midpoint - root
    #
    # Before subtracting this vector from the estimated hip position,
    # convert it from Anny's axis convention to the camera convention:
    #
    #     Camera X =  Anny X    (right)
    #     Camera Y = -Anny Z    (down)
    #     Camera Z =  Anny Y    (forward, away from the camera)
    #
    # The offset already incorporates the mannequin's estimated global
    # orientation, so no additional pose rotation is required.
    #
    # Both quantities are now expressed in camera axes and Anny mesh
    # units, allowing us to recover the root position:
    #
    #     root_camera = hip_midpoint_camera - offset_camera
    #
    # This position defines where the mannequin's root must be placed
    # in the camera coordinate system during fitting and rendering.
    hip_midpoint_camera = result.x[:3]
    offset_camera = offset[[0, 2, 1]] * [1., -1., 1.]

    root = hip_midpoint_camera - offset_camera

    if intrinsics is not None:
        return replace(intrinsics, translation=tuple(root.tolist()))

    f = float(result.x[3]) if fit_focal else focal

    return AnnyCamera(width, height, f, f, cx, cy, tuple(root.tolist()))


def estimate_pointmap_camera(
    pointmap: np.ndarray,
    subject_mask: np.ndarray,
    *,
    initial_camera: AnnyCamera | None = None,
    image_size: tuple[int, int] | None = None,
    bbox: tuple[int, int, int, int],
) -> AnnyCamera:
    """
    Estimate full-frame pinhole intrinsics from a cropped XYZ observation.

    Parameters
    ----------
    pointmap : np.ndarray
        Camera-space coordinates of shape (H, W, 3), with X pointing right,
        Y down and positive Z away from the viewer. The array must already
        match the original crop resolution after removal of model padding.
    subject_mask : np.ndarray
        Foreground mask of shape (H, W). Only finite foreground points
        with positive depth participate in the regression.
    image_size : tuple of int, optional
        Full-frame width and height when calibrating before root placement.
        The returned translation is then zero.
    initial_camera : AnnyCamera, optional
        Supplies the original image size and the preliminary Anny root
        translation. Its focal lengths and principal point are replaced.
    bbox : tuple of int
        Crop bounds (left, top, right, bottom) in full-frame pixels,
        with exclusive right and bottom edges.

    Returns
    -------
    AnnyCamera
        A new camera with independent horizontal and vertical focal lengths
        and a principal point in full-frame pixels. The root translation is
        copied unchanged and still needs alignment to the scaled surface.

    Raises
    ------
    ValueError
        If crop geometry is inconsistent, either axis lacks sufficient
        variation or the estimated focal length is not positive.

    Notes
    -----
    Each XYZ sample comes with its observed pixel. Under perspective
    projection, u = fx * X/Z + cx and v = fy * Y/Z + cy. A uniform change
    of XYZ units cancels in both ratios, so calibration can precede metric
    alignment. These equations alone cannot recover the Anny root position.
    """
    xyz = np.asarray(pointmap)
    mask = np.asarray(subject_mask, dtype=bool)
    left, top, right, bottom = bbox

    if initial_camera is None:
        if image_size is None:
            raise ValueError('Expected image_size or an initial camera.')
        initial_camera = AnnyCamera(*image_size, 1., 1., 0., 0., (0., 0., 0.))
    elif image_size is not None:
        raise ValueError('Supply only one source of image dimensions.')
    if not (0 <= left < right <= initial_camera.width
            and 0 <= top < bottom <= initial_camera.height
            and mask.shape == (bottom - top, right - left)
            and xyz.shape == (*mask.shape, 3)):
        raise ValueError('Inconsistent pointmap, mask or crop bounds.')

    rows, cols = np.nonzero(
        mask & np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0)
    )

    if rows.size < 3:
        raise ValueError('Insufficient valid pointmap observations.')

    # Pixel indices are local to the YOLO crop. Only the pixel coordinates
    # need the crop offset. XYZ already describes rays from the camera.
    x, y, z = xyz[rows, cols].astype(np.float64).T

    def fit_axis(ray, pixel):
        # Initialise from two widely separated groups of pixels. Medians
        # limit the influence of unreliable XYZ predictions at mask edges.
        low, high = np.percentile(pixel, [25, 75])

        if low == high:
            raise ValueError('Insufficient pixel spread for calibration.')

        a, b = pixel <= low, pixel >= high
        span = np.median(ray[b]) - np.median(ray[a])

        if not np.isfinite(span) or span <= 0:
            raise ValueError('Degenerate or reversed pointmap axis.')

        focal = (np.median(pixel[b]) - np.median(pixel[a])) / span
        center = np.median(pixel - focal * ray)

        # Refine the line using inliers. Reject large pixel residuals
        # before least squares because a near-zero Z can give a single
        # bad ray enough leverage to dominate the entire regression.
        for _ in range(3):
            error = np.abs(focal * ray + center - pixel)
            keep = error <= max(1., 4.5 * np.median(error))
            r, p = ray[keep], pixel[keep]

            if r.size < 3 or np.ptp(r) == 0 or np.ptp(p) == 0:
                raise ValueError('Insufficient pointmap spread among inliers.')

            delta = r - r.mean()
            focal = np.sum(delta * (p - p.mean())) / np.sum(delta ** 2)
            center = p.mean() - focal * r.mean()

        return float(focal), float(center)

    fx, cx = fit_axis(x / z, cols + left)
    fy, cy = fit_axis(y / z, rows + top)

    return replace(initial_camera, fx=fx, fy=fy, cx=cx, cy=cy)


def project_vertices(
    vertices: torch.Tensor,
    root: torch.Tensor,
    camera: AnnyCamera,
    *,
    translation: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Place a posed Anny mesh in camera space and project it onto the image.

    Parameters
    ----------
    vertices : torch.Tensor
        Floating-point vertex positions (V, 3) from one Anny forward pass.
        The mesh already includes the global rotation of the skeleton.
    root : torch.Tensor
        Posed root position (3,) from the same forward pass, in Anny axes
        and mesh units. Use the translation column of the root bone pose.
    camera : AnnyCamera
        Pinhole intrinsics in original image pixels and the desired root
        position in camera space, expressed in mesh units.
    translation : torch.Tensor, optional
        Current optimized root position (3,) in camera space. Overrides
        camera.translation so gradients can reach the trainable tensor.
        All tensor inputs must share the same device and floating dtype.

    Returns
    -------
    camera_vertices : torch.Tensor
        Camera-space XYZ coordinates (V, 3) in mesh units. Positive axes
        point right, down and away from the camera. Column 2 supplies the
        depth required by the visibility functions.
    uv : torch.Tensor
        Full-frame pixel coordinates (V, 2). Invalid vertices and those
        at or behind the camera plane receive NaN coordinates. Finite
        off-screen projections are retained for the visibility filter.

    Notes
    -----
    Both outputs preserve vertex order and gradients for valid geometry.
    Recompute the root and vertices together whenever shape or pose changes.
    For an unscaled crop, subtract its top-left pixel from uv and use the
    crop dimensions for visibility. Cropping leaves camera XYZ unchanged.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not vertices.is_floating_point():
        raise ValueError('Expected floating-point vertices shaped (V, 3).')

    if translation is None:
        translation = vertices.new_tensor(camera.translation)

    for name, vector in (('root', root), ('translation', translation)):
        if (vector.shape != (3,) or vector.device != vertices.device
                or vector.dtype != vertices.dtype):
            raise ValueError(
                f'Expected {name} shaped (3,) with vertex dtype and device.')

    # Place the posed root exactly at the requested camera position.
    # Subtracting it first cancels its original displacement in Anny space.
    # Only the axis convention changes here. Reapplying the root rotation
    # would rotate the already posed mannequin a second time.
    x, y, z = (vertices - root).unbind(dim=-1)
    camera_vertices = torch.stack((x, -z, y), dim=-1) + translation

    # Replace invalid operands BEFORE division. Masking the result alone
    # could leave a division by zero in the backward pass.
    depth = camera_vertices[:, 2:3]
    valid = torch.isfinite(camera_vertices).all(
        dim=1, keepdim=True) & (depth > 0)
    xy = torch.where(valid, camera_vertices[:, :2], 0.)
    safe_depth = torch.where(valid, depth, 1.)

    # Pinhole projection maps X/Z and Y/Z to full-frame pixel coordinates.
    focal = vertices.new_tensor((camera.fx, camera.fy))
    center = vertices.new_tensor((camera.cx, camera.cy))
    uv = (xy / safe_depth) * focal + center

    return camera_vertices, uv.masked_fill(~valid, float('nan'))


def _activation_resolution(label: str) -> float:
    """Unlock skeletal lengths before circumferences and smaller surface details."""

    if label in _SKELETON_CHANGES:
        return 32

    if label.startswith(('measure-', 'torso-scale-', 'hip-scale-')):
        return 64

    if label.startswith((
        'torso-', 'breast-', 'buttocks-', 'stomach-', 'pelvis-',
    )):
        return 128

    if label.startswith((
        'l-upperarm-', 'r-upperarm-',
        'l-lowerarm-', 'r-lowerarm-',
        'l-upperleg-', 'r-upperleg-',
        'l-lowerleg-', 'r-lowerleg-',
        'l-foot-scale-', 'r-foot-scale-',
    )):
        return 256

    # Keep redundant leg-length modifiers frozen. Their geometric
    # effects are already represented by measure-upperleg-height-incr
    # and measure-lowerleg-height-incr, activated at resolution 32.
    #
    # Foot translations and leg valgus modifiers remain frozen to
    # reduce ambiguity between morphology and skeletal pose.
    # Preserve unsupported and fine facial modifiers as well.
    return float('inf')


def _active_surface_joint(name: str, resolution: int) -> bool:
    """Select non-root rotations for one surface fitting level.

    Neck, head, wrists and ankles can compensate for rotations inherited
    from their parents from the first level. Finger and toe rotations
    remain at their incoming pose until the voxel grid is fine enough
    to attempt local refinement. The 128 threshold is heuristic.
    """
    if name.startswith(('finger', 'toe')):
        return resolution >= 128
    return name == 'head' or name.startswith((
        'spine', 'neck', 'upperarm01.', 'lowerarm01.', 'wrist.',
        'upperleg01.', 'lowerleg01.', 'foot.',
    ))


@torch.enable_grad()
def fit_body(
    model: Anny,
    initial_body: AnnyBody,
    visibility_grid: VisibilityGrid,
    pointmap_pyramid: tuple[PointmapLevel, ...],
    *,
    max_iterations: int = 40,
    patience: int = 6,
    learning_rate: float = 0.01,
) -> AnnyBody:
    """
    Refine an initialized body against a fixed multiresolution XYZ surface.

    Parameters
    ----------
    model : Anny
        Standard Anny rig with local-bone poses. Its weights are never
        optimized. All fitting tensors use the model device and dtype.
    initial_body : AnnyBody
        Initial proportions, local rotation vectors and camera placement.
        The camera intrinsics remain fixed. No landmarks enter the loss.
    visibility_grid : VisibilityGrid
        Full-frame grid estimated once from the initial projection.
        Visible vertex membership is recomputed at every evaluation.
    pointmap_pyramid : tuple of PointmapLevel
        Nonempty coarse-to-fine levels from build_pointmap_pyramid.
        Samples must already use the camera axes, origin and mesh units.
    max_iterations : int, optional
        Maximum Adam updates per level. Evaluate the final update too.
    patience : int, optional
        Stop a level after this many evaluations without a relative
        objective improvement of at least 0.1 percent.
    learning_rate : float, optional
        Initial Adam step for dimensionless shape coefficients, rotation
        vectors in radians and translation relative to the cloud extent.
        The step decreases with increasing grid resolution.

    Returns
    -------
    AnnyBody
        Independent serializable body from the best evaluation at the last
        level. Each level starts from the best state of the previous one.

    Notes
    -----
    Optimize the root, spine, limbs, neck, head, wrists and ankles from
    the first level. Enable finger and toe rotations at resolution 128.
    Unlock body phenotypes and skeletal changes at resolution 32,
    then circumferences and local shape details at 64, 128 and 256.
    Age, ancestry, facial detail and unselected bones remain fixed.

    Divide squared Chamfer distances by squared cloud extent to make the
    regularization weights independent of length units. Weak quadratic
    priors discourage excessive shape and joint changes. Bound non-root
    rotation-vector corrections to 0.6 radians around the initial values.
    This trust region is heuristic and does not enforce anatomical hinges.
    Advance when the bidirectional RMS error falls below half a voxel,
    the objective plateaus, or the iteration budget runs out.
    """
    camera = initial_body.camera
    if model.pose_parameterization != 'local-bone':
        raise ValueError('Expected local-bone pose parameters.')

    if (camera.width, camera.height) != (visibility_grid.width, visibility_grid.height):
        raise ValueError(
            'Visibility grid must use full-frame camera dimensions.')

    if not pointmap_pyramid or any(
        b.resolution <= a.resolution for a, b in zip(pointmap_pyramid, pointmap_pyramid[1:])
    ):
        raise ValueError('Expected a nonempty coarse-to-fine pyramid.')

    if max_iterations < 1 or patience < 1 or not 0 < learning_rate < float('inf'):
        raise ValueError('Expected positive optimizer settings.')

    initial_body.anthropometry.validate(model)
    initial_body.pose.validate(model)
    shape = initial_body.anthropometry
    bones = model.bone_labels
    root = bones.index('root')
    phenotypes = model.phenotype_labels
    changes = model.local_change_labels
    extent = pointmap_pyramid[0].cell_size * pointmap_pyramid[0].resolution

    def tensor(values):
        return torch.tensor(values, device=model.device, dtype=model.dtype)

    p0 = tensor([shape.phenotypes.get(k, .5) for k in phenotypes])
    c0 = tensor([shape.local_changes.get(k, 0.) for k in changes])
    r0 = tensor([initial_body.pose.rotations.get(k, (0., 0., 0.))
                for k in bones])
    t0 = tensor(camera.translation)
    # Optimize increments only. Inactive entries have zero gradient and
    # each level starts with fresh Adam moments to avoid stale momentum.
    dp, dc, dr, dt = params = [
        torch.zeros_like(base, requires_grad=True) for base in (p0, c0, r0, t0)
    ]
    base_pose = torch.eye(4, device=model.device,
                          dtype=model.dtype).repeat(1, len(bones), 1, 1)
    for level in pointmap_pyramid:
        match = LocalChamfer(level, t0)
        res = level.resolution
        # The same mask controls gradients, the existing local rotation
        # prior and the correction bound. Only the root is exempt.
        joints = tensor([_active_surface_joint(k, res) for k in bones])[:, None]
        movable = joints.clone()
        movable[root] = 1.
        active_p = tensor([res >= 32 and k in ('gender', 'weight', 'muscle', 'height', 'proportions')
                           or res >= 128 and k in ('cupsize', 'firmness') for k in phenotypes])
        active_c = tensor([res >= _activation_resolution(k) for k in changes])
        optimizer = torch.optim.Adam(
            params, lr=learning_rate * min(1., 32 / res))
        best = checkpoint = float('inf')
        stale = 0

        for step in range(max_iterations + 1):
            # Keep tensors connected to autograd all the way through skinning.
            # The serializable AnnyPose conversion would rebuild detached values.
            pose = base_pose.clone()
            pose[0, :, :3, :3] = roma.rotvec_to_rotmat(r0 + movable * dr)
            output = model(
                phenotype_kwargs=(p0 + active_p * dp)[None],
                local_changes_kwargs=(c0 + active_c * dc)[None],
                pose_parameters=pose,
            )
            xyz, uv = project_vertices(
                output['vertices'][0], output['bone_poses'][0, root, :3, 3],
                camera, translation=t0 + extent * dt,
            )
            visible = select_visible_vertices(uv, xyz[:, 2], visibility_grid)
            surface = xyz[visible]

            if not len(surface):
                if step:
                    break
                raise ValueError('Initial mesh has no visible vertices.')

            geometry = match(surface)
            # Sum increments so adding inactive coefficients cannot dilute
            # regularization. Root rotation and translation are unconstrained.
            prior = 1e-4 * (dp.square().sum() + dc.square().sum())
            prior = prior + 1e-5 * (joints * dr).square().sum()
            loss = geometry / extent ** 2 + prior
            value, error = torch.stack((loss, geometry)).detach().tolist()

            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite Anny fitting objective.')

            if value < best:
                best = value
                saved = [p.detach().clone() for p in params]

            if value < checkpoint * .999:
                stale = 0
                checkpoint = value
            else:
                stale += 1

            # Chamfer sums two means. Compare their average with the
            # squared half-cell threshold after at least one update.
            if step == max_iterations or stale >= patience or (step and error <= .5 * level.cell_size ** 2):
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()

            # Enforce parameter bounds after each optimization step.
            #
            # Anthropometric coefficients must remain within the ranges
            # supported by Anny: [0, 1] for phenotypes and [-1, 1] for
            # local changes.
            #
            # Limit the magnitude of each joint's cumulative rotation-vector
            # correction relative to the initial MediaPipe-based pose to
            # 0.6 radians (approximately 34.4 degrees).
            #
            # This heuristic assumes that the initial pose is reasonably
            # close to the observed pose. It prevents the optimizer from
            # introducing excessive joint rotations to compensate for
            # ambiguous surface correspondences, occlusions or inaccurate
            # pointmap observations.
            #
            # The limit applies independently to each active joint across
            # all optimization levels. The global root rotation remains
            # unrestricted.
            #
            # This is a geometric constraint on rotation-vector increments
            # and does not enforce physiological joint limits.
            #
            # Apply these corrections outside the computational graph,
            # since they project the updated parameters back into their
            # admissible ranges before the next optimization step.
            with torch.no_grad():
                dp.clamp_(-p0, 1. - p0)
                dc.clamp_(-1. - c0, 1. - c0)

                norm = dr.norm(dim=1, keepdim=True)
                dr.div_(torch.maximum(
                    torch.ones_like(norm),
                    joints * norm / _MAX_JOINT_ROTATION_CORRECTION,
                ))

        with torch.no_grad():
            for param, previous in zip(params, saved):
                param.copy_(previous)

    return AnnyBody(
        AnnyAnthropometry(
            dict(zip(phenotypes, (p0 + dp).detach().tolist())),
            dict(zip(changes, (c0 + dc).detach().tolist())),
        ),
        AnnyPose(dict(zip(bones, map(tuple, (r0 + dr).detach().tolist())))),
        replace(camera, translation=tuple(
            (t0 + extent * dt).detach().tolist())),
    )
