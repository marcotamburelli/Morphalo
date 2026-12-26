"""Initialize and fit a posed Anny body to an observed surface."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from tqdm.auto import tqdm
from weakref import WeakKeyDictionary
import roma
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt

from morphalo.nodes.modeling3d.utils.anny_model import AnnyAnthropometry, AnnyCamera, AnnyPose
import torch
from scipy.optimize import least_squares
from .anny_model import AnnyBody
from .local_chamfer import LocalChamfer, PointmapTransform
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
            raise ValueError(
                'Expected matching intrinsics without a focal override.')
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
    fit_focal = intrinsics is None and focal_px is None and np.ptp(
        z) > 0.03 * depth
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


class _ProjectedOrientation:
    """
    Compare projected directions with the first surface fitting evaluation.

    Parameters
    ----------
    model : Anny
        Rig used for both posed vertices and hand bone heads.
    tolerance_deg : float
        Angular dead zone in degrees. Changes inside it cost nothing.

    Notes
    -----
    The first call captures detached references before any Adam update.
    Keep one instance across all resolutions to avoid accumulating drift.
    No MediaPipe observations participate in this objective.
    """

    def __init__(self, model: Anny, tolerance_deg: float):
        from anny.keypoints import KeypointsRegressor

        self.regressor = KeypointsRegressor.coco(model).eval()
        parts = ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle',
                 'heel', 'big_toe', 'small_toe', 'eye', 'ear')
        names = [f'{side}_{part}' for part in parts for side in (
            'left', 'right')]
        self.indices = torch.tensor(
            [self.regressor.labels.index(k) for k in names + ['nose']],
            device=model.device,
        )
        # Knuckle positions follow the palm while remaining independent of
        # distal finger flexion when the fine levels unlock the fingers.
        self.hands = torch.tensor([
            model.bone_labels.index(f'{bone}.{side}')
            for bone in ('wrist', 'finger2-1', 'finger5-1') for side in ('L', 'R')
        ], device=model.device)
        self.cos_limit = float(np.cos(np.deg2rad(tolerance_deg)))
        self.reference = None

    def __call__(self, output, root, camera, translation):
        """Return a dimensionless scalar with gradients through current projections."""
        points = self.regressor(output)[0].index_select(0, self.indices)
        hands = output['bone_poses'][0, :, :3, 3].index_select(0, self.hands)
        _, uv = project_vertices(torch.cat((points, hands)), root, camera,
                                 translation=translation)
        shoulder, elbow, wrist, hip, knee, ankle, heel, big, small, eyes, ears = (
            uv[:22].reshape(11, 2, 2).unbind()
        )
        nose = uv[22]
        palm, index, pinky = uv[23:].reshape(3, 2, 2).unbind()
        # Match the heuristic used by fit_skeleton for MediaPipe foot index.
        toes = .75 * big + .25 * small
        torso = torch.stack((shoulder[0] - shoulder[1], hip[0] - hip[1],
                             shoulder.mean(0) - hip.mean(0)))
        face = torch.stack((eyes[0] - eyes[1], ears[0] - ears[1],
                            nose - eyes.mean(0)))
        vectors = torch.cat((torso, elbow - shoulder, wrist - elbow,
                             knee - hip, ankle - knee, toes - heel,
                             (index + pinky) * .5 - palm, face))

        # A near-axial segment has no reliable image direction. Weight by
        # its initial projected length and fade out collapsed projections.
        # Sanitize invalid projections before any differentiable norms.
        finite = torch.isfinite(vectors).all(dim=1)
        vectors = torch.where(finite[:, None], vectors, 0.)
        lengths = vectors.norm(dim=1)
        directions = vectors / lengths[:, None].clamp_min(1e-6)

        if self.reference is None:
            min_px = (.06 * lengths[2].detach()).clamp_min(2.)
            initial_span = lengths[-3].detach().clamp_min(min_px)
            self.nose_offset = vectors[-1].detach() / initial_span
            self.reference = (directions.detach(), lengths.detach(), min_px)

        initial, initial_lengths, min_px = self.reference
        confidence = (torch.minimum(initial_lengths,
                      lengths.detach()) / min_px).clamp_max(1.)
        cosine = (initial * directions).sum(dim=1).clamp(-1., 1.)
        angular = (self.cos_limit - cosine).clamp_min(0.)

        # A horizontal eye line alone cannot distinguish a frontal face
        # from a profile. Preserve the relative nose offset as a soft cue
        # for yaw and pitch, with a floor for foreshortened eye baselines.
        # The first call stores a fixed scale relative to the projected
        # face. Each subsequent offset is normalized by its own eye span.
        span = lengths[-3].clamp_min(min_px)
        offset = vectors[-1] / span
        drift = (offset - self.nose_offset).norm()
        face_weight = torch.minimum(confidence[-3], confidence[-1])

        # Gentle robust penalty beyond 10% of eye separation. This is a
        # tunable heuristic, separate from the angular tolerance.
        nose_loss = face_weight * \
            (drift - .1).clamp_min(0.).square() / (1. + drift)

        return ((confidence * angular).sum() + nose_loss) / confidence.sum().clamp_min(1.)


# See ../anny_body_reconstruction.md for the rationale and frozen inventory.
# Pass, resolutions, relative tolerances, minimum updates, budget, patience.
_PASSES = (
    ('P0', (16, 32, 64, 128), (1e-3, 5e-4, 1e-4, 5e-5), 10, 100, 8),
    ('P1', (32, 64, 128), (5e-4, 1e-4, 5e-5), 10, 80, 8),
    ('P2', (64, 128, 256), (5e-5, 1e-5, 1e-6), 15, 80, 12),
)

_REGIONS = {
    'trunk': ('root', 'pelvis', 'spine', 'clavicle', 'shoulder'),
    'head': ('neck', 'head', 'eye'),
    'upperlegs': ('upperleg',),
    'lowerlegs': ('lowerleg',),
    'feet': ('foot', 'toe'),
    'upperarms': ('upperarm',),
    'lowerarms': ('lowerarm',),
    'hands': ('wrist', 'metacarpal', 'finger'),
}
# Independent experiments. Both off isolates the cumulative forward fit.
XY_CONTAINMENT = True
Z_CONTAINMENT = True

_STEP_DECAY = .5
_STAGES = (
    ('trunk',),
    ('head', 'upperarms', 'upperlegs'),
    ('lowerarms', 'lowerlegs'),
    ('hands', 'feet'),
)
_MASK_CACHE = WeakKeyDictionary()


@torch.no_grad()
def _region_masks(model):
    """
    Partition vertices by summed regional skinning weight in schedule order.

    Parameters
    ----------
    model : Anny
        Fixed rig and topology. Cached tensors follow the model lifetime.

    Returns
    -------
    dict of str to torch.Tensor
        Boolean masks on the rig device. Recompute visibility separately
        for each pose. A modifier may move vertices outside its loss mask.
    """
    weights = model.vertex_bone_weights
    cached = _MASK_CACHE.get(model)

    if cached is not None and cached['trunk'].device == weights.device:
        return cached

    # An extra bin detects unclassified bones without rejecting padding.
    families = [
        next((
            i for i, prefixes in enumerate(_REGIONS.values())
            if bone.startswith(prefixes)
        ), len(_REGIONS))
        for bone in model.bone_labels]

    ids = torch.tensor(families, device=weights.device)[
        model.vertex_bone_indices
    ]
    scores = weights.new_zeros((len(weights), len(_REGIONS) + 1))
    scores.scatter_add_(1, ids, weights)

    if scores[:, -1].any():
        unknown = [
            name for name, family in zip(model.bone_labels, families)
            if family == len(_REGIONS)
        ]
        raise ValueError(
            f'Unmapped skinning weights for bones in {unknown!r}.'
        )

    if not (scores.sum(1) > 0).all():
        raise ValueError('Unassigned Anny vertices.')

    owner = scores.argmax(1)
    masks = {name: owner == i for i, name in enumerate(_REGIONS)}
    _MASK_CACHE[model] = masks

    return masks


# Each entry specifies the anatomical owner, base Adam rate, activation
# levels for P0/P1/P2 and model labels. None freezes the group. A negative
# level denotes a quarter-rate update from that resolution onwards.
# Keep the five unresolved controls disabled until their effects can be
# separated from pose and occlusion (see the technical specification).
_SHAPE_GROUPS = {
    'body.constitution': ('body', 0.003, (None, 32, None), (
        'gender', 'muscle',
        'proportions', 'weight',
    )),
    'trunk.volumes': ('trunk', 0.005, (16, -32, -64), (
        'hip-scale-depth-incr', 'measure-bust-circ-incr',
        'measure-hips-circ-incr', 'measure-underbust-circ-incr',
        'measure-waist-circ-incr', 'torso-scale-depth-incr',
        'torso-scale-horiz-incr',
    )),
    'trunk.skeleton': ('trunk', 0.002, (-32, -32, None), (
        'hip-scale-horiz-incr', 'measure-shoulder-dist-incr',
        'torso-scale-vert-incr',
    )),
    'trunk.proportions': ('trunk', 0.002, (-64, -64, None), (
        'hip-scale-vert-incr', 'hip-waist-up',
        'measure-napetowaist-dist-incr', 'measure-waisttohip-dist-incr',
    )),
    'trunk.contours': ('trunk', 0.005, (32, -32, 64), (
        'buttocks-volume-incr', 'measure-frontchest-dist-incr',
        'pelvis-tone-incr', 'stomach-tone-incr',
        'torso-vshape-incr',
    )),
    'trunk.cupsize': ('trunk', 0.005, (32, 32, 64), (
        'cupsize',
    )),
    'trunk.details': ('trunk', 0.003, (None, None, 128), (
        'breast-dist-incr', 'breast-point-incr',
        'breast-trans-up', 'breast-volume-vert-up',
        'torso-muscle-dorsi-incr', 'torso-muscle-pectoral-incr',
    )),
    'trunk.firmness': ('trunk', 0.003, (None, 64, 64), (
        'firmness',
    )),
    'trunk.navel': ('trunk', 0.003, (None, None, 256), (
        'stomach-navel-out', 'stomach-navel-up',
    )),
    'trunk.translations': ('trunk', 0.001, (None, None, -128), (
        'hip-trans-up', 'torso-trans-forward',
    )),
    'head.measure-neck-height': ('head', 0.002, (-64, -64, None), (
        'measure-neck-height-incr',
    )),
    'head.neck-scale-vert': ('head', 0.003, (-64, -64, None), (
        'neck-scale-vert-incr',
    )),
    'head.measure-neck-circ': ('head', 0.005, (32, -32, 64), (
        'measure-neck-circ-incr',
    )),
    'head.neck-width-depth': ('head', 0.003, (-64, -64, -64), (
        'neck-back-scale-depth-incr', 'neck-scale-depth-incr',
        'neck-scale-horiz-incr',
    )),
    'head.translations': ('head', 0.001, (None, None, -128), (
        'neck-trans-forward', 'neck-trans-up',
    )),
    'upperlegs.measure-thigh-circ': ('upperlegs', 0.005, (16, -32, -64), (
        'measure-thigh-circ-incr',
    )),
    'upperlegs.measure-upperleg-height': ('upperlegs', 0.002, (-32, -32, None), (
        'measure-upperleg-height-incr',
    )),
    'upperlegs.mass': ('upperlegs', 0.005, (32, -32, 64), (
        'l-upperleg-fat-incr', 'l-upperleg-muscle-incr',
        'r-upperleg-fat-incr', 'r-upperleg-muscle-incr',
    )),
    'upperlegs.width-depth': ('upperlegs', 0.003, (-64, -64, -64), (
        'l-upperleg-scale-depth-incr', 'l-upperleg-scale-horiz-incr',
        'r-upperleg-scale-depth-incr', 'r-upperleg-scale-horiz-incr',
    )),
    'upperlegs.upperleg-scale-vert': ('upperlegs', 0.003, (-64, -64, None), (
        'l-upperleg-scale-vert-incr', 'r-upperleg-scale-vert-incr',
    )),
    'upperlegs.leg-valgus': ('upperlegs', 0.002, (None, None, 128), (
        'l-leg-valgus-incr', 'r-leg-valgus-incr',
    )),
    'lowerlegs.measure-calf-circ': ('lowerlegs', 0.005, (16, -32, -64), (
        'measure-calf-circ-incr',
    )),
    'lowerlegs.measure-lowerleg-height': ('lowerlegs', 0.002, (-32, -32, None), (
        'measure-lowerleg-height-incr',
    )),
    'lowerlegs.mass': ('lowerlegs', 0.005, (32, -32, 64), (
        'l-lowerleg-fat-incr', 'l-lowerleg-muscle-incr',
        'measure-knee-circ-incr', 'r-lowerleg-fat-incr',
        'r-lowerleg-muscle-incr',
    )),
    'lowerlegs.width-depth': ('lowerlegs', 0.003, (-64, -64, -64), (
        'l-lowerleg-scale-depth-incr', 'l-lowerleg-scale-horiz-incr',
        'r-lowerleg-scale-depth-incr', 'r-lowerleg-scale-horiz-incr',
    )),
    'lowerlegs.lowerleg-scale-vert': ('lowerlegs', 0.003, (-64, -64, None), (
        'l-lowerleg-scale-vert-incr', 'r-lowerleg-scale-vert-incr',
    )),
    'feet.measure-ankle-circ': ('feet', 0.003, (-64, -64, -64), (
        'measure-ankle-circ-incr',
    )),
    'feet.foot-scale': ('feet', 0.003, (64, -64, -64), (
        'l-foot-scale-incr', 'r-foot-scale-incr',
    )),
    'feet.axes': ('feet', 0.002, (None, None, 128), (
        'l-foot-scale-depth-incr', 'l-foot-scale-horiz-incr',
        'l-foot-scale-vert-incr', 'r-foot-scale-depth-incr',
        'r-foot-scale-horiz-incr', 'r-foot-scale-vert-incr',
    )),
    'feet.translations': ('feet', 0.001, (None, None, -128), (
        'l-foot-trans-forward', 'l-foot-trans-out',
        'r-foot-trans-forward', 'r-foot-trans-out',
    )),
    'upperarms.measure-upperarm-circ': ('upperarms', 0.005, (16, -32, -64), (
        'measure-upperarm-circ-incr',
    )),
    'upperarms.measure-upperarm-length': ('upperarms', 0.002, (-32, -32, None), (
        'measure-upperarm-length-incr',
    )),
    'upperarms.mass': ('upperarms', 0.005, (32, -32, 64), (
        'l-upperarm-fat-incr', 'l-upperarm-muscle-incr',
        'r-upperarm-fat-incr', 'r-upperarm-muscle-incr',
    )),
    'upperarms.width-depth': ('upperarms', 0.003, (-64, -64, -64), (
        'l-upperarm-scale-depth-incr', 'l-upperarm-scale-horiz-incr',
        'r-upperarm-scale-depth-incr', 'r-upperarm-scale-horiz-incr',
    )),
    'upperarms.upperarm-scale-vert': ('upperarms', 0.003, (-64, -64, None), (
        'l-upperarm-scale-vert-incr', 'r-upperarm-scale-vert-incr',
    )),
    'upperarms.upperarm-shoulder-muscle': ('upperarms', 0.003, (None, None, 128), (
        'l-upperarm-shoulder-muscle-incr', 'r-upperarm-shoulder-muscle-incr',
    )),
    'lowerarms.measure-lowerarm-length': ('lowerarms', 0.002, (-32, -32, None), (
        'measure-lowerarm-length-incr',
    )),
    'lowerarms.mass': ('lowerarms', 0.005, (32, -32, 64), (
        'l-lowerarm-fat-incr', 'l-lowerarm-muscle-incr',
        'r-lowerarm-fat-incr', 'r-lowerarm-muscle-incr',
    )),
    'lowerarms.width-depth': ('lowerarms', 0.003, (-64, -64, -64), (
        'l-lowerarm-scale-depth-incr', 'l-lowerarm-scale-horiz-incr',
        'r-lowerarm-scale-depth-incr', 'r-lowerarm-scale-horiz-incr',
    )),
    'lowerarms.lowerarm-scale-vert': ('lowerarms', 0.003, (-64, -64, None), (
        'l-lowerarm-scale-vert-incr', 'r-lowerarm-scale-vert-incr',
    )),
    'hands.measure-wrist-circ': ('hands', 0.003, (-64, -64, -64), (
        'measure-wrist-circ-incr',
    )),
    'hands.hand-scale': ('hands', 0.003, (64, -64, -64), (
        'l-hand-scale-incr', 'r-hand-scale-incr',
    )),
}

# Pose ownership describes which joint moves a segment. Skinning ownership
# describes where we observe it. Twist helpers remain fixed.
_POSE_GROUPS = {
    'root': ('trunk', .001),
    'spine': ('trunk', .001),
    'neck': ('head', .001),
    'hips': ('upperlegs', .003),
    'knees': ('lowerlegs', .003),
    'ankles': ('feet', .002),
    'toes': ('feet', .003),
    'shoulders': ('upperarms', .003),
    'elbows': ('lowerarms', .003),
    'wrists': ('hands', .002),
    'fingers': ('hands', .003),
}


def _joint_group(name):
    """Select independent local rotations for both sides of each chain."""
    if name in ('root', 'head'):
        return 'root' if name == 'root' else 'neck'

    for prefix, group in (
        ('spine', 'spine'), ('neck', 'neck'), ('upperleg01.', 'hips'),
        ('lowerleg01.', 'knees'), ('foot.', 'ankles'), ('toe', 'toes'),
        ('upperarm01.', 'shoulders'), ('lowerarm01.', 'elbows'),
        ('wrist.', 'wrists'), ('finger', 'fingers'),
    ):
        if name.startswith(prefix):
            return group

    return None


def _surface_rates(phase, region, resolution, scale, *, deform_pointmap=False):
    """Resolve the schedule for a regional block or the whole-body P1 pass."""
    rates = {}
    if deform_pointmap and phase != 'P2':
        rates['pointmap_scale'] = .003 * scale
        rates['pointmap_translation'] = .001 * scale

    for key, (owner, base, levels, _) in _SHAPE_GROUPS.items():
        start = levels[int(phase[1])]
        if (region in ('body', owner) and start is not None
                and resolution >= abs(start)):
            rates[key] = base * scale * (.25 if start < 0 else 1.)

    for key, (owner, base) in _POSE_GROUPS.items():
        if region not in ('body', owner):
            continue
        if key in ('toes', 'fingers'):
            if phase == 'P2' and resolution >= 128:
                rates[key] = base * scale
        else:
            rates[key] = base * scale * (1. if phase == 'P0' else .25)
    if 'root' in rates:
        rates['translation'] = rates['root']
    return rates


def _stage_rates(phase, stage, resolution, scale, deform_pointmap):
    """Reset decay at each resolution and retain every eligible ancestor."""
    if phase == 'P1':
        return _surface_rates(
            phase=phase,
            region='body',
            resolution=resolution,
            scale=scale,
            deform_pointmap=deform_pointmap
        )

    rates = {}

    for index, regions in enumerate(_STAGES[:stage + 1]):
        for region in regions:
            rates.update(_surface_rates(
                phase, region, resolution, scale * _STEP_DECAY ** (stage - index)))

    # Observation parameters belong to the whole cloud, independent of anatomy.
    if deform_pointmap and phase == 'P0':
        rates.update(
            pointmap_scale=.003 * scale,
            pointmap_translation=.001 * scale
        )

    return rates


def _containment(silhouette, depth, origin, camera, reference, extent):
    """
    Prepare optional one-sided penalties once per aligned image.

    Parameters
    ----------
    silhouette, depth : array_like
        Foreground mask and aligned positive camera Z in crop pixels.
        Invalid depth does not remove a pixel from the silhouette.
    origin : tuple of int
        Crop top left in full-frame pixel coordinates, ordered X then Y.
    camera : AnnyCamera
        Supplies focal lengths in pixels.
    reference : torch.Tensor
        Supplies device and precision.
    extent : float
        Cloud length used to normalize squared distances.

    Returns
    -------
    callable or None
        Evaluate XY and depth losses on all active vertices, including
        hidden ones. Disabled terms cost no image sampling. Depth uses
        the aligned observation before spatial subsampling.
    """
    if not (XY_CONTAINMENT or Z_CONTAINMENT):
        return None

    mask = np.asarray(silhouette, dtype=bool)

    if mask.ndim != 2 or not mask.any():
        raise ValueError('Containment requires a nonempty foreground mask.')

    h, w = mask.shape
    offset = reference.new_tensor(origin)
    size = reference.new_tensor((w, h))
    outside = observed = None

    if XY_CONTAINMENT:
        # A halo keeps the interpolation gradient defined even at pixel zero.
        padded = np.pad(mask, 2, constant_values=False)
        outside = reference.new_tensor(
            distance_transform_edt(~padded)
        )[None, None]

    if Z_CONTAINMENT:
        if np.shape(depth) != mask.shape:
            raise ValueError('Depth and silhouette must use the same crop.')
        valid = mask & np.isfinite(depth) & (depth > 0)

        if not valid.any():
            raise ValueError(
                'Depth containment requires valid foreground depth.'
            )

        observed = reference.new_tensor(
            np.stack((np.where(valid, depth, 0), valid))
        )[None]

    def penalties(xyz, uv):
        # project_vertices marks points behind the camera with NaN.
        # Never pass invalid coordinates to grid_sample, even for masked rows.
        valid_projection = torch.isfinite(uv).all(-1) & (xyz[:, 2] > 0)
        pixels = torch.where(valid_projection[:, None], uv - offset, 0.)
        # align_corners=False places pixel centres half a pixel inside the grid.

        def sample(image, coords, dimensions):
            grid = ((coords + .5) * 2 / dimensions - 1)[None, None]
            return torch.nn.functional.grid_sample(
                image, grid, padding_mode='border', align_corners=False)[0, :, 0]

        xy = z = xyz.new_zeros(())
        if outside is not None:
            # Border sampling alone would give a flat loss outside the crop.
            edge = torch.minimum(pixels.clamp_min(-1), size)
            distance = sample(outside, edge + 2, size +
                              4)[0] + (pixels - edge).norm(dim=-1)
            # Detach the pixel scale so reducing Z cannot cheaply shrink XY cost.
            scale = xyz[:, 2].detach().abs() / (camera.fx * camera.fy) ** .5
            excess = (distance - 1).relu() * scale / extent
            xy = torch.where(valid_projection, excess.square(), 0.).mean()
        if observed is not None:
            value, support = sample(observed, pixels, size)
            inside = ((pixels >= 0) & (pixels <= size - 1)).all(-1)
            # Reject mixed foreground/background samples at occlusion edges.
            usable = valid_projection & inside & (support >= .99999)
            excess = (value - xyz[:, 2]) / extent - .003
            z = torch.where(usable, excess.relu().square(), 0.).mean()
        return xy, z

    return penalties


def _shape_parameters(labels, initial, n_phenotypes):
    """
    Compile compact Adam parameters into Anny's dense coefficient order.

    Parameters
    ----------
    labels : sequence of str
        Phenotypes followed by local changes, in model order.
    initial : torch.Tensor
        Concatenated incoming values. They may already be asymmetric.

    n_phenotypes : int
        Leading entries bounded below by zero. Local changes start at -1.

    Returns
    -------
    groups : dict
        One leaf vector per group present on this rig.
    bounds : dict
        Intersected increment limits for each vector.
    expand : callable
        Gather dense increments. Both sides contribute gradients to the
        same scalar. A permanent zero slot represents frozen labels.
    """
    groups, bounds = {}, {}
    lower = -initial.clone()
    lower[n_phenotypes:] -= 1.
    slots = {}
    indices = {name: i for i, name in enumerate(labels)}

    for group, (_, _, _, names) in _SHAPE_GROUPS.items():
        pairs = {}

        for name in names:
            if name in indices:
                key = name[2:] if name.startswith(('l-', 'r-')) else name
                pairs.setdefault(key, []).append(name)

        if not pairs:
            continue

        first, last = [], []
        offset = 1 + sum(len(v) for v in groups.values())

        for slot, members in enumerate(pairs.values(), offset):
            first.append(indices[members[0]])
            last.append(indices[members[-1]])

            for name in members:
                slots[name] = slot

        left, right = initial[first], initial[last]
        groups[group] = torch.zeros_like(left)
        bounds[group] = (torch.maximum(lower[first], lower[last]),
                         1. - torch.maximum(left, right))

    order = torch.tensor([slots.get(k, 0)
                         for k in labels], device=initial.device)
    zero = initial.new_zeros(1)

    def expand():
        return torch.cat((zero, *groups.values())).index_select(0, order)

    return groups, bounds, expand


# Only the retained front layer can trigger an early move to a finer grid.
_NEXT_COVERAGE = .90


def _optimize_level(active, rates, evaluate, project, minimum, budget, patience, tolerance,
                    *, max_restarts=3, on_step=None):
    """
    Minimize one fixed objective and restore the best evaluated state.

    Parameters
    ----------
    active : dict
        Trainable leaf tensors for this level only.
    rates : dict
        Initial Adam rates keyed by active group name.
    evaluate : callable
        Return scalar loss and detached component values, or None when
        the proposed mesh has left the camera's field of view.
    project : callable
        Enforce bounds after each update with autograd disabled.
    minimum, budget, patience : int
        Earliest plateau check, total update cap and stale update count.
        Restarts share the cap. Evaluation zero is the incoming body.
    tolerance : float
        Relative improvement required to reset patience. Small gains
        accumulate against the last significant checkpoint.
    max_restarts : int, optional
        Zero stops at the first plateau in partial stages.
    on_step : callable, optional
        Receive the update count, budget and best loss after evaluation.
        Step zero is the incoming state. Restarts share the same budget.

    Returns
    -------
    dict
        Update counts, stop reason and losses before and after rollback.
        Select the lowest total loss including priors. Only loss plateaus trigger restarts. Lookahead coverage
        can shorten a level after the minimum number of updates.
    """
    params = list(active.values())
    reductions = stale = 0
    peak = 0.
    best = float('inf')

    def restart():
        return torch.optim.Adam([
            {'params': [param], 'lr': rates[key] * .5 ** reductions}
            for key, param in active.items()
        ])

    def restore():
        with torch.no_grad():
            for param, previous in zip(params, saved):
                param.copy_(previous)

    optimizer = restart()

    for step in range(budget + 1):
        result = evaluate()

        if result is None:
            if not step:
                return dict(updates=0, best_step=0, stop_reason='no_observations',
                            visible_vertices=0, matched_vertices=0,
                            final_coverage=None, next_coverage=None, forced_advance=False)
            reason = 'lost_observations'
            break

        loss, metrics = result
        value = metrics['total']

        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite Anny fitting objective.')

        peak = max(peak, metrics.get('coverage', 0.))
        if not step:
            initial = metrics
        if value < best:
            best, best_step, retained = value, step, metrics
            saved = [p.detach().clone() for p in params]

        # A tiny improvement still wins the checkpoint, even if it is
        # too small to reset patience. Never compare across resolutions.
        if not step or checkpoint - best > tolerance * max(abs(checkpoint), 1e-12):
            checkpoint, stale = best, 0
        else:
            stale += 1
        if on_step is not None:
            on_step(step, budget, best)

        following = retained.get('next_coverage')

        if step >= minimum and following is not None and following >= _NEXT_COVERAGE:
            reason = 'next_coverage'
            break

        if step == budget:
            reason = 'budget'
            break

        if step >= minimum and stale >= patience:
            if reductions == max_restarts:
                reason = 'plateau'
                break

            restore()
            reductions += 1
            optimizer = restart()
            checkpoint, stale = best, 0

            # Rebuild the graph at the restored body before taking a step.
            loss, _ = evaluate()

        optimizer.zero_grad(set_to_none=True)
        loss.backward(inputs=params)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()

        with torch.no_grad():
            project()

    restore()
    loss_keys = ('total', 'chamfer', 'shape', 'pose',
                 'orientation', 'pointmap', 'xy', 'z')

    return dict(
        **{k: retained[k] for k in (
            'matched_vertices', 'region_coverage', 'unmatched_vertices') if k in retained},
        updates=step,
        best_step=best_step,
        reductions=reductions,
        stop_reason=reason,
        initial_coverage=initial.get('coverage'),
        peak_coverage=peak,
        final_coverage=retained.get('coverage'),
        next_coverage=retained.get('next_coverage'),
        forced_advance=(retained.get('next_coverage') is not None
                        and reason != 'next_coverage'),
        visible_vertices=retained.get('visible_vertices'),
        supplementary_vertices=retained.get('supplementary_vertices'),
        initial_loss={k: v for k, v in initial.items() if k in loss_keys},
        best_loss={k: v for k, v in retained.items() if k in loss_keys},
    )


@torch.enable_grad()
def fit_body(
    model: Anny,
    initial_body: AnnyBody,
    visibility_grid: VisibilityGrid,
    pointmap_pyramid: tuple[PointmapLevel, ...],
    *,
    max_iterations: int | None = None,
    patience: int | None = None,
    learning_rate: float = 0.01,
    orientation_weight: float = .003,
    orientation_tolerance_deg: float = 10.,
    silhouette: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    crop_origin: tuple[int, int] = (0, 0),
    deform_pointmap: bool = False,
    show_progress: bool | None = None,
    diagnostics: list[dict] | None = None,
) -> AnnyBody:
    """
    Refine an initialized body against an aligned pointmap.

    Parameters
    ----------
    model : Anny
        Standard Anny rig with local-bone poses. Its weights are never
        optimized. All fitting tensors use the model device and dtype.
    initial_body : AnnyBody
        Initial proportions, local rotation vectors and camera placement.
        The camera intrinsics remain fixed. No external landmarks enter the loss.
    visibility_grid : VisibilityGrid
        Full-frame grid estimated once from the initial projection.
        Visible vertex membership is recomputed at every evaluation.
    pointmap_pyramid : tuple of PointmapLevel
        Nonempty coarse-to-fine levels from build_pointmap_pyramid.
        Samples must already use the camera axes, origin and mesh units.
    max_iterations : int, optional
        Override the per-level update budget including restarts.
        Defaults to 100, 80 and 80 in successive passes.
    patience : int, optional
        Override patience (5 for partial stages, otherwise 8, 8, 12).
        Partial stages stop on their first eligible plateau. For full stages,
        after at least 10, 10 or 15 updates respectively, restore
        the best body and halve rates on each plateau, up to three
        times. A fourth plateau ends the level.
    learning_rate : float, optional
        Global rate reference. The default .01 preserves the table.
        Translation increments are relative to the point cloud extent.
    silhouette, depth : np.ndarray, optional
        Full-resolution crop mask for either containment switch and
        aligned Z for Z_CONTAINMENT. Both switches default to False.
    crop_origin : tuple of int, optional
        Full-image coordinates of the top-left crop pixel.
    deform_pointmap : bool, optional
        By default keep aligned observations fixed and optimize the root
        translation in XYZ. True restores XY-only placement and learns a
        shared pointmap depth scale and offset during P0 and P1. The two
        depth offsets are mutually exclusive to avoid an ambiguous fit.
    show_progress : bool or None, optional
        Display a tqdm bar for each pass. None detects interactive output.
        Each bar counts region-resolution levels, with the current Adam
        step and its maximum shown separately because levels can end early.
    diagnostics : list of dict, optional
        Append one record per level with active step sizes, attempted and
        retained update counts and changes from the start of that level.
        Rotation values are rotation-vector increments in radians. Root
        translations are reported in mesh units. Elapsed seconds measure
        the optimizer loop, excluding the node and debug rendering.
    orientation_weight : float, optional
        Weight of projected direction drift relative to normalized Chamfer.
        The initial value is experimental. Zero skips the regressor and
        restores the original objective.
    orientation_tolerance_deg : float, optional
        Free angular deviation in [0, 180] degrees relative to the fitted
        skeleton. A separate nose offset term helps constrain head turns.
        Neither term penalizes camera-space depth directly.

    Returns
    -------
    AnnyBody
        Independent serializable body from the best evaluation at the last
        level. Each level starts from the best state of the previous one.

    Notes
    -----
    P0 and P2 expand from trunk to proximal, intermediate and distal
    segments at each resolution. Each expansion halves earlier rates.
    P1 fits the entire body. The returned camera stores the accepted XYZ
    placement. Observation corrections are reported only in diagnostics.

    Rebuild global visibility before masking each region. Match within
    27 cells and restore the minimum total loss at each level. Coverage
    at the next resolution can advance the pass early. At the final
    resolution it is diagnostic only. Missing observations at entry
    leave the incoming state unchanged. See anny_body_reconstruction.md.

    Divide squared Chamfer distances by squared cloud extent to make the
    regularization weights independent of length units. Weak quadratic
    priors discourage excessive shape and joint changes. Bound non-root
    rotation-vector corrections to 0.6 radians around the initial values.
    This trust region is heuristic and does not enforce anatomical hinges.
    Monitor relative progress on the total objective within each level.
    A small average surface error can still hide large local errors.
    """
    if deform_pointmap and Z_CONTAINMENT:
        raise ValueError('Z containment requires a fixed aligned pointmap.')

    if not np.isfinite(orientation_weight) or orientation_weight < 0:
        raise ValueError('Expected a finite nonnegative orientation weight.')

    if not 0 <= orientation_tolerance_deg <= 180:
        raise ValueError(
            'Expected an angular tolerance between 0 and 180 degrees.')

    camera = initial_body.camera

    if model.pose_parameterization != 'local-bone':
        raise ValueError('Expected local-bone pose parameters.')

    if (camera.width, camera.height) != (visibility_grid.width, visibility_grid.height):
        raise ValueError(
            'Visibility grid must use full-frame camera dimensions.')

    if not pointmap_pyramid or pointmap_pyramid[-1].resolution < 16 or any(
        b.resolution <= a.resolution for a, b in zip(pointmap_pyramid, pointmap_pyramid[1:])
    ):
        raise ValueError(
            'Expected a coarse-to-fine pyramid reaching at least 16.')

    if ((max_iterations is not None and max_iterations < 1)
            or (patience is not None and patience < 1)
            or not 0 < learning_rate < float('inf')):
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
    containment = _containment(
        silhouette=silhouette,
        depth=depth,
        origin=crop_origin,
        camera=camera,
        reference=t0,
        extent=extent
    )
    labels = [*phenotypes, *changes]
    shape_groups, bounds, expand = _shape_parameters(
        labels, torch.cat((p0, c0)), len(p0))
    groups = dict(shape_groups)

    # A zero row covers every bone outside the pose schedule.
    slots = {}
    rotation_groups = {}

    for key in _POSE_GROUPS:
        members = [name for name in bones if _joint_group(name) == key]

        if members:
            slots.update(
                {
                    name: len(slots) + i + 1 for i, name in enumerate(members)
                }
            )

            rotation_groups[key] = r0.new_zeros((len(members), 3))
    order = torch.tensor([slots.get(k, 0) for k in bones], device=model.device)
    zero = r0.new_zeros((1, 3))
    groups.update(rotation_groups)
    # Avoid two independent global Z offsets explaining the same residual.
    shift = groups['translation'] = t0.new_zeros(2 if deform_pointmap else 3)
    log_scale = groups['pointmap_scale'] = t0.new_zeros(())
    depth_offset = groups['pointmap_translation'] = t0.new_zeros(())
    # A single pivot makes every accepted correction transferable across
    # levels despite their different sets of representative samples.
    reference_z = tensor(float(np.median(pointmap_pyramid[-1].points[:, 2])))

    def depth_transform():
        return PointmapTransform(reference_z, log_scale.exp(), extent * depth_offset)

    def placement():
        if deform_pointmap:
            return torch.cat((t0[:2] + extent * shift, t0[2:]))
        return t0 + extent * shift

    base_pose = torch.eye(4, device=model.device,
                          dtype=model.dtype).repeat(1, len(bones), 1, 1)
    # Capture the incoming fit_skeleton reference exactly once, before P0.
    orientation = (
        _ProjectedOrientation(model, orientation_tolerance_deg)
        if orientation_weight
        else None
    )

    def increments():
        dp, dc = expand().split((len(p0), len(c0)))
        dr = torch.cat((zero, *rotation_groups.values())
                       ).index_select(0, order)
        return dp, dc, dr

    def evaluate():
        # Always include the cumulative corrections, including frozen ones.
        dp, dc, dr = increments()
        pose = base_pose.clone()
        pose[0, :, :3, :3] = roma.rotvec_to_rotmat(r0 + dr)
        output = model(
            phenotype_kwargs=(p0 + dp)[None],
            local_changes_kwargs=(c0 + dc)[None],
            pose_parameters=pose,
        )
        pivot = output['bone_poses'][0, root, :3, 3]
        translation = placement()
        xyz, uv = project_vertices(
            output['vertices'][0],
            pivot,
            camera,
            translation=translation,
        )
        visible = select_visible_vertices(uv, xyz[:, 2], visibility_grid)
        # Visibility always belongs to the whole body. Restrict additional
        # vertices after cell expansion as well, including at limb contacts.
        front_mask = visible & active_mask
        front = xyz[front_mask]

        if not len(front):
            return None

        transform = depth_transform()
        match = original_match.transformed(transform)\
            if deform_pointmap \
            else original_match
        selected, _ = match.select_surface(xyz, front_mask)

        surface_mask = selected & active_mask
        surface = xyz[surface_mask]

        if full:
            geometry = match(
                surface,
                visible=visible[surface_mask],
            )
            matched_vertices = len(surface)
        else:
            result = match.regional_loss(surface)

            if result is None:
                return None

            geometry, matched_vertices = result

        geometry = geometry / extent ** 2

        xy = z = geometry.new_zeros(())

        if containment is not None:
            xy, z = containment(xyz[active_mask], uv[active_mask])

        with torch.no_grad():
            evaluation = match

            if next_match is not None:
                evaluation = next_match.transformed(
                    transform) if deform_pointmap else next_match

            coverage = evaluation.occupied(front).float().mean()

        shape_prior = 1e-4 * (dp.square().sum() + dc.square().sum())
        pose_prior = 1e-5 * (dr[:root].square().sum() +
                             dr[root + 1:].square().sum())
        drift = geometry.new_zeros(())

        if orientation is not None:
            drift = orientation_weight * \
                orientation(output, pivot, camera, translation)

        # Weak priors favour the input observation. At a 2x stretch the
        # scale penalty is about 4.8e-6. A 10% extent offset costs 1e-6.
        pointmap_prior = 1e-5 * log_scale.square() + 1e-4 * depth_offset.square()
        loss = (geometry + xy + z +
                shape_prior + pose_prior + drift + pointmap_prior)
        values = torch.stack((loss, geometry, shape_prior, pose_prior, drift,
                              pointmap_prior, coverage, xy, z))
        metrics = dict(zip(('total', 'chamfer', 'shape', 'pose', 'orientation',
                            'pointmap', 'coverage', 'xy', 'z'),
                           values.detach().tolist()))
        metrics['coverage'] = round(metrics['coverage'], 7)
        metrics['next_coverage'] = metrics['coverage'] if next_match else None
        metrics.update(
            visible_vertices=len(front),
            supplementary_vertices=len(surface) - len(front),
            matched_vertices=matched_vertices,
            unmatched_vertices=len(surface) - matched_vertices
        )

        if diagnostics is not None:
            with torch.no_grad():
                hits = evaluation.occupied(xyz[visible])
                membership = memberships[:, visible]
                counts = membership.sum(1)
                supported = (membership & hits).sum(1)
                metrics['region_coverage'] = {
                    name: hit / n if n else None
                    for name, hit, n in zip(masks, supported.tolist(), counts.tolist())
                }

        return loss, metrics

    def project():
        for key, param in active.items():
            if key in bounds:
                param.clamp_(*bounds[key])
            elif key == 'pointmap_scale':
                # Experimental limits on cumulative depth correction.
                param.clamp_(float(np.log(.5)), float(np.log(2.)))
            elif key == 'pointmap_translation':
                param.clamp_(-.15 / extent, .15 / extent)
            elif key in rotation_groups and key != 'root':
                # Bound cumulative corrections around the initial skeleton
                # to 0.6 rad (~34 degrees) per joint. This heuristic limits
                # compensation for occlusion and bad matches. It does not
                # model anatomical hinges or restrict global orientation.
                norm = param.norm(dim=1, keepdim=True)
                param.div_(
                    (norm / _MAX_JOINT_ROTATION_CORRECTION).clamp_min(1.))

    masks = _region_masks(model)

    if diagnostics is not None:
        memberships = torch.stack(list(masks.values()))

    grids = {level.resolution: LocalChamfer(
        level, t0) for level in pointmap_pyramid}

    for phase, resolutions, tolerances, minimum, cap, window in _PASSES:
        levels = [level for level in pointmap_pyramid
                  if resolutions[0] <= level.resolution
                  and (phase == 'P2' or level.resolution <= resolutions[-1])]

        if not levels:
            continue

        stages = (len(_STAGES) - 1,) if phase == 'P1' else range(len(_STAGES))

        with tqdm(total=len(stages) * len(levels), desc=f'Anny {phase}',
                  unit='level', dynamic_ncols=True,
                  disable=None if show_progress is None else not show_progress) as progress:

            last_display = 0.

            def display_step(step, budget, best):
                # The callback runs synchronously inside this region and
                # resolution. Throttle redraws without extra device reads.
                nonlocal last_display

                if step and perf_counter() - last_display < .2:
                    return

                last_display = perf_counter()
                progress.set_postfix_str(
                    f'{label} res={res} step={step}/{budget} best={best:.3g}'
                )

            for index, level in enumerate(levels):
                res = level.resolution
                active_mask = torch.zeros_like(masks['trunk'])

                for stage in stages:
                    full = stage == len(_STAGES) - 1
                    region = 'body' if full else f'G{stage}'
                    label = 'global' if phase == 'P1' else f'G{stage}'

                    if full:
                        active_mask.fill_(True)
                    else:
                        for name in _STAGES[stage]:
                            active_mask |= masks[name]

                    # Coverage can advance only a completed anatomical sweep.
                    following_level = levels[index + 1] \
                        if full and index + 1 < len(levels) \
                        else None
                    next_match = grids[following_level.resolution] if following_level else None
                    column = max(
                        i for i, size in enumerate(resolutions)
                        if size <= res
                    )
                    rates = _stage_rates(
                        phase, stage, res, learning_rate / .01, deform_pointmap
                    )
                    active = {k: v for k, v in groups.items() if k in rates}

                    if not active:
                        progress.update()
                        continue

                    for key, param in groups.items():
                        param.requires_grad_(key in active)

                    original_match = grids[res]

                    if diagnostics is not None:
                        start = {k: v.detach().clone()
                                 for k, v in active.items()}
                        before = expand().detach()

                    started = perf_counter()
                    report = _optimize_level(
                        active, rates, evaluate, project, minimum, max_iterations or cap,
                        patience or (
                            window if full else 5), tolerances[column],
                        max_restarts=3 if full else 0,
                        on_step=None if progress.disable else display_step,
                    )

                    if not progress.disable:
                        progress.set_postfix_str(
                            f'{label} res={res} steps={report["updates"]}',
                            refresh=False
                        )

                    progress.update()

                    if diagnostics is not None:
                        report.update(
                            region=region, elapsed_seconds=perf_counter() - started)
                        with torch.no_grad():
                            delta = {
                                k: (v - start[k]).abs().max().item()
                                for k, v in active.items()
                            }

                            if 'translation' in delta:
                                delta['translation'] *= float(extent)

                            # Report the restored solution, never the last rejected step.
                            accepted = depth_transform()
                            if 'pointmap_translation' in delta:
                                delta['pointmap_translation'] *= float(extent)
                                delta['pointmap_scale'] = abs(
                                    accepted.depth_scale.item() - start['pointmap_scale'].exp().item())
                            dp, dc = (
                                expand() - before).split((len(p0), len(c0)))
                            diagnostics.append({
                                **report, 'phase': phase, 'resolution': int(res),
                                'stage': label,
                                'xy_containment': XY_CONTAINMENT, 'z_containment': Z_CONTAINMENT,
                                'next_resolution': (int(following_level.resolution)
                                                    if following_level is not None else None),
                                'deform_pointmap': deform_pointmap,
                                'root_translation': placement().tolist(),
                                'pointmap_scale': accepted.depth_scale.item(),
                                'pointmap_translation': accepted.depth_translation.item(),
                                'pointmap_reference_z': reference_z.item(),
                                'voxel_depth': float(level.cell_size) * accepted.depth_scale.item(),
                                'samples': len(level.points), 'tolerance': tolerances[column],
                                'learning_rates': {k: rates[k] for k in active},
                                'max_abs_delta': delta,
                                'phenotype_delta': dict(zip(phenotypes, dp.tolist())),
                                'local_delta': {k: v for k, v in zip(changes, dc.tolist()) if v},
                            })

    with torch.no_grad():
        dp, dc, dr = increments()
        translation = placement().tolist()

        if deform_pointmap:
            # Preserve the input depth exactly across the float32 round trip.
            translation[2] = camera.translation[2]

    return AnnyBody(
        AnnyAnthropometry(
            dict(zip(phenotypes, (p0 + dp).detach().tolist())),
            dict(zip(changes, (c0 + dc).detach().tolist())),
        ),
        AnnyPose(dict(zip(bones, map(tuple, (r0 + dr).detach().tolist())))),
        replace(camera, translation=tuple(translation)),
    )
