"""Named, JSON-compatible parameters for a single Anny body.

These records store fitted values. Keep trainable tensors in the fitting
loop and convert them to Python numbers only when exporting a solution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, Self

import roma
import torch

if TYPE_CHECKING:
    from anny import Anny


type Vector3 = tuple[float, float, float]
type Modifiers = dict[str, dict[str, float]]


def _number(name: str, value: float) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f'{name} must be a finite number, got {value!r}.')
    return float(value)


def _vector(name: str, values: Vector3) -> Vector3:
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError(f'{name} must contain three coordinates.')
    x, y, z = values
    return _number(name, x), _number(name, y), _number(name, z)


def _check_names(values: dict, labels: list[str], group: str) -> None:
    unknown = values.keys() - set(labels)
    if unknown:
        raise ValueError(f'Unknown {group} labels: {unknown}.')


def _bounded(name: str, value: float, lower: float) -> float:
    value = _number(name, value)
    if not lower <= value <= 1.0:
        raise ValueError(f'{name} must be in [{lower}, 1], got {value}.')
    return value


def _operation(name: str, operation: dict) -> tuple[str, object]:
    """Require one unambiguous operation per modified value."""
    if not isinstance(operation, dict) or len(operation) != 1:
        raise ValueError(
            f'{name} requires exactly one set or adjust operation.')

    key, value = next(iter(operation.items()))

    if key not in ('set', 'adjust'):
        raise ValueError(f'Unknown operation {key!r} for {name}.')

    return key, value


def _modified(values: dict[str, float], changes: Modifiers | None,
              lower: float, default: float) -> dict[str, float]:
    result = values.copy()

    for name, operation in (changes or {}).items():
        key, value = _operation(name, operation)

        if key == 'set':
            result[name] = _bounded(name, value, lower)
        elif key == 'adjust':
            p = _bounded(name, value, -1.0)
            x = _bounded(name, result.get(name, default), lower)
            limit = 1.0 if p >= 0 else lower
            result[name] = x + abs(p) * (limit - x)

    return result


@dataclass
class AnnyAnthropometry:
    """
    Represent the anthropometric characteristics of a human body using
    Anny's parametric morphology model.

    An anthropometric configuration describes the shape and proportions
    of a body independently of its pose, spatial orientation and camera
    projection.

    Anny generates the body geometry by combining two complementary
    families of morphological parameters:

    - Phenotypes, which determine general anthropometric characteristics
      through combinations of phenotype-dependent blend shapes.
    - Local changes, which introduce more specific anatomical deformations
      through individual local blend shapes.

    Both parameter families contribute to the resulting body geometry.
    Depending on the affected anatomical region, morphological changes
    may also influence skeletal proportions, bone lengths and joint
    positions.

    Coefficients are stored as named Python floating-point values,
    independently of the underlying tensor representation, execution
    device and numerical precision used by the Anny model.

    This allows anthropometric configurations to be serialized, cached,
    transferred between nodes and reused to generate the same body
    morphology under different poses and camera configurations.

    Parameters
    ----------
    phenotypes : dict of str to float, optional
        Global morphological coefficients indexed by phenotype name.

        Phenotypes generally influence multiple anatomical regions and
        determine the overall morphology and proportions of the body.
        Some phenotypes affect more localized anatomical characteristics
        but are nevertheless part of Anny's phenotype parameterization.

        Morphalo restricts phenotype coefficients to the normalized
        interval [0, 1], with a default value of 0.5.

        When the Anny model is initialized with ``phenotypes='all'``,
        the following coefficients are available:

        ``gender``
            Interpolation between male (0.0) and female (1.0)
            morphological characteristics.

        ``age``
            Age-related morphological characteristics, including skeletal
            proportions, relative body dimensions and surface geometry.

        ``muscle``
            Overall muscular development, affecting the volume and shape
            of muscles across multiple anatomical regions.

        ``weight``
            Overall body mass and associated soft-tissue distribution.

        ``height``
            Overall body stature and associated skeletal dimensions.

        ``proportions``
            Relative body proportions according to Anny's predefined
            morphological variations.

        ``cupsize``
            Breast size.

        ``firmness``
            Breast firmness and associated shape characteristics.

        ``african``
            Contribution of the corresponding MakeHuman ancestry
            blend shapes.

        ``asian``
            Contribution of the corresponding MakeHuman ancestry
            blend shapes.

        ``caucasian``
            Contribution of the corresponding MakeHuman ancestry
            blend shapes.

        The last three coefficients are normalized jointly by Anny
        and therefore represent relative contributions rather than
        independent morphological dimensions.

        The complete list of phenotype names supported by a particular
        model instance can be retrieved from ``model.phenotype_labels``.

    local_changes : dict of str to float, optional
        Local morphological coefficients indexed by blend shape name.

        Local changes provide finer control over individual anatomical
        features, including dimensions, proportions, muscular development,
        volume distribution and relative positions.

        They can be used to refine a morphology established through
        global phenotypes or to introduce anatomical characteristics
        that cannot be adequately represented by global phenotypes alone.

        Morphalo restricts local change coefficients to the signed
        interval [-1, 1]:

        - ``-1.0`` represents the maximum permitted deformation in the
          negative direction.
        - ``0.0`` represents the absence of the local deformation.
        - ``1.0`` represents the maximum permitted deformation in the
          positive direction.

        The meaning of the positive and negative directions depends on
        the individual blend shape. For example, a negative coefficient
        applied to a circumference-increasing modifier generally reduces
        the corresponding circumference.

        Representative local changes include the following.

        Neck
            - ``measure-neck-circ-incr``: neck circumference.
            - ``measure-neck-height-incr``: neck height.
            - ``neck-scale-horiz-incr``: neck width.
            - ``neck-scale-depth-incr``: neck depth.
            - ``neck-scale-vert-incr``: vertical neck scaling.
            - ``neck-trans-forward``: forward neck displacement.

        Torso
            - ``torso-scale-horiz-incr``: torso width.
            - ``torso-scale-vert-incr``: torso height.
            - ``torso-scale-depth-incr``: torso depth.
            - ``torso-vshape-incr``: V-shaped torso development.
            - ``torso-muscle-pectoral-incr``: pectoral development.
            - ``torso-muscle-dorsi-incr``: dorsal muscle development.

        Waist and pelvis
            - ``measure-waist-circ-incr``: waist circumference.
            - ``measure-hips-circ-incr``: hip circumference.
            - ``measure-waisttohip-dist-incr``: waist-to-hip distance.
            - ``measure-napetowaist-dist-incr``: nape-to-waist distance.
            - ``buttocks-volume-incr``: buttock volume.

        Breasts
            - ``breast-dist-incr``: distance between the breasts.
            - ``breast-point-incr``: breast pointedness.
            - ``breast-volume-vert-up``: vertical volume distribution.
            - ``breast-trans-up``: vertical breast displacement.

        Arms
            - ``measure-upperarm-length-incr``: upper arm length.
            - ``measure-lowerarm-length-incr``: forearm length.
            - ``measure-upperarm-circ-incr``: upper arm circumference.
            - ``l-upperarm-muscle-incr``: left upper arm musculature.
            - ``r-upperarm-muscle-incr``: right upper arm musculature.
            - ``l-lowerarm-muscle-incr``: left forearm musculature.
            - ``r-lowerarm-muscle-incr``: right forearm musculature.
            - ``l-upperarm-fat-incr``: left upper arm fat distribution.
            - ``r-upperarm-fat-incr``: right upper arm fat distribution.

        Legs
            - ``measure-upperleg-height-incr``: thigh length.
            - ``measure-lowerleg-height-incr``: lower leg length.
            - ``measure-thigh-circ-incr``: thigh circumference.
            - ``measure-knee-circ-incr``: knee circumference.
            - ``measure-calf-circ-incr``: calf circumference.
            - ``measure-ankle-circ-incr``: ankle circumference.
            - ``upperlegs-height-incr``: upper leg height.
            - ``lowerlegs-height-incr``: lower leg height.
            - ``l-upperleg-muscle-incr``: left thigh musculature.
            - ``r-upperleg-muscle-incr``: right thigh musculature.
            - ``l-lowerleg-muscle-incr``: left calf musculature.
            - ``r-lowerleg-muscle-incr``: right calf musculature.
            - ``l-upperleg-fat-incr``: left thigh fat distribution.
            - ``r-upperleg-fat-incr``: right thigh fat distribution.
            - ``l-lowerleg-fat-incr``: left lower leg fat distribution.
            - ``r-lowerleg-fat-incr``: right lower leg fat distribution.
            - ``l-upperleg-scale-horiz-incr``: left thigh width.
            - ``r-upperleg-scale-horiz-incr``: right thigh width.
            - ``l-upperleg-scale-depth-incr``: left thigh depth.
            - ``r-upperleg-scale-depth-incr``: right thigh depth.
            - ``l-upperleg-scale-vert-incr``: left thigh vertical scaling.
            - ``r-upperleg-scale-vert-incr``: right thigh vertical scaling.
            - ``l-lowerleg-scale-horiz-incr``: left lower leg width.
            - ``r-lowerleg-scale-horiz-incr``: right lower leg width.
            - ``l-lowerleg-scale-depth-incr``: left lower leg depth.
            - ``r-lowerleg-scale-depth-incr``: right lower leg depth.
            - ``l-lowerleg-scale-vert-incr``: left lower leg vertical scaling.
            - ``r-lowerleg-scale-vert-incr``: right lower leg vertical scaling.
            - ``l-leg-valgus-incr``: left leg valgus alignment.
            - ``r-leg-valgus-incr``: right leg valgus alignment.

        Feet
            - ``l-foot-scale-incr``: overall left foot scaling.
            - ``r-foot-scale-incr``: overall right foot scaling.
            - ``l-foot-scale-horiz-incr``: left foot width.
            - ``r-foot-scale-horiz-incr``: right foot width.
            - ``l-foot-scale-depth-incr``: left foot depth.
            - ``r-foot-scale-depth-incr``: right foot depth.
            - ``l-foot-scale-vert-incr``: left foot height.
            - ``r-foot-scale-vert-incr``: right foot height.
            - ``l-foot-trans-forward``: forward left foot displacement.
            - ``r-foot-trans-forward``: forward right foot displacement.
            - ``l-foot-trans-out``: lateral left foot displacement.
            - ``r-foot-trans-out``: lateral right foot displacement.
            - ``l-foot-trans-up``: upward left foot displacement.
            - ``r-foot-trans-up``: upward right foot displacement.

        Face
            - ``chin-width-incr``: chin width.
            - ``chin-height-incr``: chin height.
            - ``chin-prominent-incr``: chin prominence.
            - ``l-cheek-volume-incr``: left cheek volume.
            - ``r-cheek-volume-incr``: right cheek volume.

        This list is intentionally non-exhaustive. The complete set of
        supported local changes depends on the Anny model configuration
        and can be retrieved from ``model.local_change_labels``.

        Bilateral modifiers prefixed with ``l-`` and ``r-`` refer to
        anatomical sides according to Anny's naming convention.

    Notes
    -----
    Both dictionaries may contain a complete or partial anthropometric
    configuration. Missing coefficients are resolved using Anny's
    default values:

    - 0.5 for phenotypes.
    - 0.0 for local changes.

    Consequently, an instance initialized with empty dictionaries
    represents the default morphology of the underlying model.

    All coefficients are dimensionless model parameters. They do not
    directly represent physical measurements such as kilograms,
    centimetres, years or body fat percentages.

    Phenotypes are derived from predefined artistic morphological
    variations inherited from MakeHuman. Their interpretation should
    remain limited to the geometry produced by the model.

    Phenotypes and local changes are not necessarily geometrically
    independent. Modifying one coefficient may affect several anatomical
    measurements and influence the visible effect of other coefficients.

    The permitted numerical ranges are enforced by Morphalo to avoid
    extrapolating beyond the intended morphological parameter space.

    Construction does not automatically validate coefficient names
    against a particular Anny model. Use ``validate(model)`` to verify
    compatibility before generating a mesh.

    See Also
    --------
    neutral : Construct a complete default anthropometric configuration.
    validate : Validate coefficient names and numerical ranges.
    modified : Create a customized copy of an existing configuration.
    to_model_kwargs : Convert the configuration into Anny model arguments.
    to_dict : Export the configuration for serialization.
    from_dict : Restore a previously serialized configuration.

    Examples
    --------
    Create a complete default anthropometric configuration.

    >>> anthropometry = AnnyAnthropometry.neutral(model)

    Create a partial configuration describing an athletic morphology.

    >>> anthropometry = AnnyAnthropometry(
    ...     phenotypes={
    ...         'gender': 1.0,
    ...         'muscle': 0.8,
    ...         'weight': 0.45,
    ...         'height': 0.7,
    ...     },
    ...     local_changes={
    ...         'measure-waist-circ-incr': -0.15,
    ...         'measure-neck-circ-incr': -0.1,
    ...         'measure-hips-circ-incr': 0.1,
    ...     },
    ... )

    Validate the configuration and generate the corresponding mesh
    in the model's rest pose.

    >>> anthropometry.validate(model)
    >>> output = model(**anthropometry.to_model_kwargs())
    >>> vertices = output['vertices']
    """

    phenotypes: dict[str, float] = field(default_factory=dict)
    local_changes: dict[str, float] = field(default_factory=dict)

    @classmethod
    def neutral(cls, model: Anny) -> Self:
        """Return explicit defaults for all labels enabled on the given model."""
        return cls(
            dict.fromkeys(model.phenotype_labels, 0.5),
            dict.fromkeys(model.local_change_labels, 0.0),
        )

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Restore independent coefficient maps from a JSON object."""
        return cls(**{key: dict(values) for key, values in d.items()})

    def validate(self, model: Anny) -> None:
        """Raise ValueError for unsupported labels or out-of-range values."""
        _check_names(self.phenotypes, model.phenotype_labels, 'phenotype')
        _check_names(self.local_changes,
                     model.local_change_labels, 'local change')

        for name, value in self.phenotypes.items():
            _bounded(name, value, 0.0)

        for name, value in self.local_changes.items():
            _bounded(name, value, -1.0)

    def modified(
        self,
        phenotypes: Modifiers | None = None,
        local_changes: Modifiers | None = None,
    ) -> Self:
        """
        Return a customized copy of the current anthropometric configuration.

        Apply absolute or relative modifications to selected morphological
        coefficients while preserving all remaining characteristics of
        the original configuration.

        This method is intended to support morphological customization
        after anthropometric reconstruction, allowing multiple body
        variations to be generated from the same fitted identity without
        repeating the fitting process.

        Global phenotypes and local anatomical changes can be modified
        independently or simultaneously.

        Parameters
        ----------
        phenotypes : dict of str to dict of str to float, optional
            Modifications to global morphological coefficients, such as
            gender, age, muscular development, weight, height and body
            proportions.

            Each key identifies a phenotype and maps to a dictionary
            containing exactly one modification operation.

            For example::

                {
                    'gender': {'set': 1.0},
                    'muscle': {'adjust': 0.25},
                    'weight': {'adjust': -0.1},
                }

            Absolute coefficient values must belong to [0, 1].
            Missing source coefficients default to 0.5.

            If omitted, all existing phenotype coefficients are preserved.

        local_changes : dict of str to dict of str to float, optional
            Modifications to individual anatomical features, such as
            waist circumference, neck width, limb length or regional
            muscular development.

            Each key identifies a local blend shape and follows the same
            operation syntax as ``phenotypes``.

            For example::

                {
                    'measure-waist-circ-incr': {'adjust': -0.2},
                    'measure-neck-circ-incr': {'adjust': -0.15},
                    'measure-hips-circ-incr': {'set': 0.1},
                }

            Absolute coefficient values must belong to [-1, 1].
            Missing source coefficients default to 0.0.

            If omitted, all existing local change coefficients are
            preserved.

            See ``AnnyAnthropometry`` for a detailed description of both
            parameter families and their available coefficients.

        Returns
        -------
        AnnyAnthropometry
            A new anthropometric configuration containing the requested
            modifications.

            Both coefficient dictionaries are copied independently.
            The original instance remains unchanged, even when no
            modifications are requested.

            Existing coefficients that are not explicitly modified
            retain their original values. Newly referenced coefficients
            are added to the resulting configuration.

        Raises
        ------
        ValueError
            If a modification dictionary does not contain exactly one
            operation, specifies an unsupported operation, contains a
            non-finite numerical value or exceeds the permitted numerical
            range.

            Also raised when a relative adjustment is applied to an
            existing coefficient outside its permitted range.

        Notes
        -----
        Each coefficient accepts exactly one of the following mutually
        exclusive operations.

        ``set``
            Replace the current coefficient with an absolute value.

            The supplied value must belong to the numerical range of
            the corresponding coefficient family.

            For example::

                {'muscle': {'set': 0.8}}

            The resulting muscle coefficient is 0.8, independently of
            its previous value.

        ``adjust``
            Increase or decrease the current coefficient by a fraction
            of the remaining distance to its upper or lower bound.

            The adjustment must be a signed value in [-1, 1]:

            - ``-1.0`` moves the coefficient to its lower bound.
            - ``-0.5`` moves it halfway towards its lower bound.
            - ``0.0`` preserves its current value.
            - ``0.5`` moves it halfway towards its upper bound.
            - ``1.0`` moves it to its upper bound.

            Given the current coefficient ``x``, the adjustment ``p``
            and the permitted interval ``[lower, upper]``, the resulting
            coefficient is computed as follows::

                if p >= 0:
                    x_new = x + p * (upper - x)
                else:
                    x_new = x + p * (x - lower)

            The corresponding bounds are:

            - Phenotypes: ``lower=0.0``, ``upper=1.0``.
            - Local changes: ``lower=-1.0``, ``upper=1.0``.

            For example, given an initial coefficient of 0.4:

            - A phenotype adjustment of -0.5 produces 0.2.
            - A local change adjustment of -0.5 produces -0.3.
            - An adjustment of 0.5 produces 0.7 in both cases.

            This formulation allows relative modifications to be applied
            even when the initial coefficient is zero, while keeping the
            resulting value within its permitted interval.

        Relative adjustments operate in coefficient space. For example,
        an adjustment of 0.2 to a waist circumference modifier moves the
        coefficient by 20 percent of its remaining positive range.
        The resulting physical circumference depends on the underlying
        blend shape and the complete anthropometric configuration.

        Consecutive relative adjustments are cumulative and generally
        non-reversible. Applying an adjustment of 0.2 followed by -0.2
        does not necessarily restore the original coefficient.

        To generate independent morphological variations, apply each
        modification to the same original anthropometric configuration.

        This method operates exclusively on numerical coefficients.
        It does not instantiate an Anny model, generate vertices, perform
        anthropometric fitting or evaluate the resulting geometry.

        Parameter names are not checked against a specific Anny model.
        Call ``validate(model)`` on the resulting configuration to verify
        that all referenced coefficients are supported.

        See Also
        --------
        AnnyAnthropometry : Morphological parameters and their semantics.
        validate : Validate the resulting configuration against a model.

        Examples
        --------
        Create a more muscular variation of an existing identity while
        preserving its remaining morphological characteristics.

        >>> athletic = identity.modified(
        ...     phenotypes={
        ...         'muscle': {'adjust': 0.3},
        ...     },
        ... )

        Create a female warrior morphology from a reconstructed athletic
        identity, combining absolute phenotype assignments with relative
        anatomical adjustments.

        >>> warrior = identity.modified(
        ...     phenotypes={
        ...         'gender': {'set': 1.0},
        ...         'muscle': {'adjust': 0.15},
        ...         'weight': {'adjust': -0.1},
        ...         'cupsize': {'set': 0.65},
        ...         'firmness': {'set': 0.7},
        ...     },
        ...     local_changes={
        ...         'measure-waist-circ-incr': {'adjust': -0.2},
        ...         'measure-neck-circ-incr': {'adjust': -0.15},
        ...         'measure-hips-circ-incr': {'adjust': 0.1},
        ...     },
        ... )
        >>> warrior.validate(model)

        Generate the customized mesh while retaining the original
        identity for subsequent independent variations.

        >>> output = model(**warrior.to_model_kwargs())
        """
        return type(self)(
            _modified(self.phenotypes, phenotypes, 0.0, 0.5),
            _modified(self.local_changes, local_changes, -1.0, 0.0),
        )

    def to_model_kwargs(self) -> dict[str, dict[str, float]]:
        """
        Convert the anthropometric configuration into keyword arguments
        accepted by the Anny model's forward method.

        This method translates Morphalo's internal representation of
        anthropometric parameters into Anny's native calling convention,
        allowing the resulting dictionary to be unpacked directly into
        a model invocation.

        Returns
        -------
        dict of str to dict of str to float
            A dictionary containing two keyword arguments:

            ``phenotype_kwargs``
                A copy of the global phenotype coefficients stored in
                ``self.phenotypes``, indexed by phenotype name.

                These coefficients determine general morphological
                characteristics such as age, muscular development,
                weight, height and body proportions.

            ``local_changes_kwargs``
                A copy of the local morphological coefficients stored
                in ``self.local_changes``, indexed by blend shape name.

                These coefficients introduce localized anatomical
                deformations that refine the body geometry established
                by the global phenotypes.

            Both dictionaries contain plain Python numerical values.
            Their conversion into batched tensors is delegated to Anny,
            which uses the device and numerical precision of the
            underlying model.

        Notes
        -----
        Only explicitly stored coefficients are included in the returned
        dictionaries. Missing coefficients are resolved internally by
        Anny using its default values:

        - 0.5 for phenotypes.
        - 0.0 for local changes.

        Both coefficient dictionaries are copied to prevent subsequent
        modifications to the returned arguments from affecting the
        original anthropometric configuration.

        This method does not perform parameter validation, instantiate
        a model or generate any geometry. Use ``validate(model)`` before
        invoking the model to verify coefficient names and numerical
        ranges.

        The returned arguments describe body morphology exclusively.
        Pose parameters must be supplied separately when a particular
        skeletal configuration is required. If omitted, Anny generates
        the body in its default rest pose.

        Camera parameters are independent of mesh generation and are
        applied separately during projection and rendering.

        See Also
        --------
        validate : Validate the configuration against an Anny model.
        modified : Create a customized anthropometric configuration.
        to_dict : Export the configuration using Morphalo's serialization
            format.
        AnnyPose.to_pose_parameters : Convert skeletal rotations into
            Anny-compatible pose transformations.

        Examples
        --------
        Create an anthropometric configuration and inspect the resulting
        model arguments.

        >>> anthropometry = AnnyAnthropometry(
        ...     phenotypes={'muscle': 0.8, 'height': 0.7},
        ...     local_changes={'measure-waist-circ-incr': -0.15},
        ... )
        >>> kwargs = anthropometry.to_model_kwargs()
        >>> kwargs['phenotype_kwargs']
        {'muscle': 0.8, 'height': 0.7}
        >>> kwargs['local_changes_kwargs']
        {'measure-waist-circ-incr': -0.15}

        Generate the body mesh in its default rest pose.

        >>> anthropometry.validate(model)
        >>> output = model(**anthropometry.to_model_kwargs())
        >>> vertices = output['vertices']

        Generate the same body morphology under a different skeletal pose.

        >>> output = model(
        ...     **anthropometry.to_model_kwargs(),
        ...     pose_parameters=pose.to_pose_parameters(model),
        ... )
        """
        return {
            'phenotype_kwargs': self.phenotypes.copy(),
            'local_changes_kwargs': self.local_changes.copy(),
        }

    def to_dict(self) -> dict:
        """Return a detached copy suitable for JSON serialization."""
        return asdict(self)


@dataclass
class AnnyPose:
    """Store local-bone rotations independently of bone lengths.

    Parameters
    ----------
    rotations : dict of str to tuple, optional
        Bone labels mapped to rotation vectors in radians. Direction gives
        the axis and magnitude gives the angle. A zero vector leaves the
        bone in its rest orientation. Include root orientation here and
        keep root translation in AnnyCamera.
    """

    rotations: dict[str, Vector3] = field(default_factory=dict)

    @classmethod
    def neutral(cls, model: Anny) -> Self:
        """Return the rest pose with an explicit zero vector for every bone."""
        return cls(dict.fromkeys(model.bone_labels, (0.0, 0.0, 0.0)))

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Restore rotation tuples from JSON arrays."""
        return cls({name: _vector(name, v) for name, v in d['rotations'].items()})

    def validate(self, model: Anny) -> None:
        """Check the rig convention, bone names and finite vector components."""
        if model.pose_parameterization != 'local-bone':
            raise ValueError('AnnyPose requires a local-bone model.')
        _check_names(self.rotations, model.bone_labels, 'bone')
        for name, vector in self.rotations.items():
            _vector(name, vector)

    def modified(self, rotations: dict[str, dict[str, Vector3]]) -> Self:
        """
        Return a copy with selected local bone rotations edited.

        Parameters
        ----------
        rotations : dict
            Map each bone label to one set or adjust operation with a
            three-component rotation vector in radians. Set replaces the
            rotation. Adjust rotates about the currently posed local axes.
            Missing source rotations start at identity.

        Returns
        -------
        AnnyPose
            Independent pose. Call validate(model) to check bone labels.
        """
        from scipy.spatial.transform import Rotation

        result = self.rotations.copy()

        for bone, operation in rotations.items():
            key, value = _operation(bone, operation)
            vector = _vector(bone, value)

            if key == 'adjust' and any(vector):
                # Compose in the bone frame. Adding rotation vectors would
                # give a different result for rotations about distinct axes.
                current = Rotation.from_rotvec(result.get(bone, (0., 0., 0.)))
                delta = Rotation.from_rotvec(vector)
                vector = tuple((current * delta).as_rotvec().tolist())
            elif key == 'adjust':
                vector = result.get(bone, vector)

            result[bone] = vector

        return type(self)(result)

    def to_pose_parameters(self, model: Anny) -> torch.Tensor:
        """
        Convert named skeletal rotations into homogeneous transformation
        matrices compatible with Anny's pose parameterization.

        Each skeletal rotation stored in this configuration is represented
        by a three-dimensional rotation vector expressed in radians.
        The direction of the vector determines the rotation axis, while
        its magnitude determines the rotation angle.

        Anny operates on batched skeletal transformations represented
        internally as PyTorch tensors. This method converts the named
        rotation vectors into rotation matrices and embeds them into
        homogeneous transformation matrices, following the bone order
        expected by the supplied model.

        Parameters
        ----------
        model : Anny
            Anny model defining the skeletal structure, bone ordering,
            execution device and floating-point precision.

            The model must use the ``local-bone`` pose parameterization,
            in which rotations are expressed relative to the local
            coordinate system of each bone.

        Returns
        -------
        torch.Tensor
            A tensor of shape ``(1, bone_count, 4, 4)`` containing one
            homogeneous transformation matrix for each bone.

            The tensor dimensions represent:

            - The batch dimension, containing a single body pose.
            - The skeletal dimension, following ``model.bone_labels``.
            - The rows and columns of each homogeneous transformation.

            Each transformation has the following structure::

                [ R00  R01  R02  0 ]
                [ R10  R11  R12  0 ]
                [ R20  R21  R22  0 ]
                [  0    0    0   1 ]

            The upper-left 3x3 block contains the rotation matrix derived
            from the corresponding rotation vector.

            Translation components are zero because this configuration
            describes rotational pose offsets exclusively. Anny derives
            skeletal joint locations and bone relationships from the
            underlying body morphology and rig.

            Bones without an explicitly defined rotation receive an
            identity transformation, preserving their rest orientation
            relative to the skeletal hierarchy.

            The returned tensor uses the same device and floating-point
            precision as the supplied model.

        Raises
        ------
        ValueError
            If the model uses an incompatible pose parameterization,
            a rotation references an unknown bone, or a rotation vector
            does not contain exactly three finite numerical components.

        Notes
        -----
        Rotation vectors are converted into rotation matrices using
        ``roma.rotvec_to_rotmat``. This conversion supports differentiable
        PyTorch operations and avoids the rotational singularities
        associated with Euler angle parameterizations.

        The tensor representation allows Anny to perform batched skeletal
        transformations, forward kinematics and mesh skinning using
        PyTorch operations on the selected execution device.

        During differentiable pose fitting, gradients can propagate from
        geometric observations, such as projected landmarks or surface
        positions, through the generated mesh and skeletal transformations
        back to optimizable rotation parameters.

        This method, however, constructs a new tensor from serialized
        Python numerical values. The resulting tensor does not retain
        any computational graph associated with a previous optimization
        process and does not require gradients by default.

        Differentiable fitting must operate directly on trainable rotation
        tensors and preserve their computational graph throughout the
        conversion into homogeneous transformations.

        This method is primarily intended for reconstructing previously
        estimated poses, generating meshes for rendering and initializing
        subsequent optimization processes.

        Global body orientation is represented by the root bone rotation.
        Global body translation is managed separately through the camera
        configuration.

        See Also
        --------
        neutral : Construct a skeletal pose with identity rotations.
        validate : Validate bone names and rotation vectors.
        AnnyAnthropometry.to_model_kwargs : Convert morphological
            coefficients into Anny-compatible model arguments.

        Examples
        --------
        Generate the transformation tensor corresponding to the rest pose.

        >>> pose = AnnyPose.neutral(model)
        >>> transforms = pose.to_pose_parameters(model)
        >>> transforms.shape == (1, model.bone_count, 4, 4)
        True

        Generate a posed mesh using an existing anthropometric
        configuration.

        >>> output = model(
        ...     **anthropometry.to_model_kwargs(),
        ...     pose_parameters=pose.to_pose_parameters(model),
        ... )
        >>> vertices = output['vertices']
        """
        self.validate(model)

        vectors = torch.tensor(
            [
                self.rotations.get(name, (0., 0., 0.)) for name in model.bone_labels
            ],
            dtype=model.dtype,
            device=model.device,
        )

        transforms = torch.eye(4, dtype=model.dtype, device=model.device)
        transforms = transforms.repeat(1, len(model.bone_labels), 1, 1)
        transforms[0, :, :3, :3] = roma.rotvec_to_rotmat(vectors)

        return transforms

    def to_dict(self) -> dict:
        """Return named rotations suitable for JSON serialization."""
        return asdict(self)


@dataclass
class AnnyCamera:
    """
    Store pinhole camera intrinsics and mannequin placement in camera space.

    The camera coordinate system has its origin at the optical center
    of the camera and follows the conventional computer vision axes:

    - Positive X points to the right.
    - Positive Y points downwards.
    - Positive Z points forward, away from the camera.

    The mannequin's global orientation is defined by the root rotation
    stored in ``AnnyPose``. Its spatial position relative to the camera
    is defined by ``translation``.

    Together, these quantities determine the placement of the posed
    mannequin in the three-dimensional scene.

    Parameters
    ----------
    width, height : int
        Positive dimensions of the original image frame, in pixels.
    fx, fy : float
        Positive horizontal and vertical focal lengths, in pixels.
    cx, cy : float
        Coordinates of the principal point, in pixels. The principal
        point may lie outside the visible frame after cropping.
    translation : tuple of float
        Three-dimensional position (X, Y, Z) of the mannequin's skeleton
        root relative to the camera optical center, expressed in Anny
        mesh units and camera axes.

        This vector specifies the desired absolute position of the
        root in camera space. Applying it directly to the original
        mesh vertices would incorrectly assume that the posed root
        coincides with the origin of the Anny coordinate system.

    Notes
    -----
    Anny generates posed vertices in its own coordinate system.
    To express a vertex in camera coordinates, perform the following
    operations in order:

    1. Subtract the current position of the posed skeleton root from
       the vertex, obtaining root-relative coordinates.
    2. Convert the resulting vector from Anny axes (X, Y, Z) to camera
       axes (X, -Z, Y).
    3. Add ``translation`` to place the root at its desired position
       in camera space.

    In mathematical terms:

        vertex_camera = C(vertex_anny - root_anny) + translation

    where C is the fixed axis conversion described above.

    The global rotation defined by ``AnnyPose`` is already incorporated
    into the posed vertices generated by Anny and must not be applied
    a second time.

    During body reconstruction, the initial translation is estimated
    from MediaPipe landmarks, accounting for the displacement between
    the hip midpoint and the mannequin's skeleton root. It may subsequently
    be refined during geometric fitting.

    Camera-space vertices can be compared directly with an observed
    XYZ pointmap when both representations share compatible coordinate
    conventions and measurement units.

    The intrinsic parameters are required to project camera-space
    vertices onto the two-dimensional image plane.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    translation: Vector3

    def __post_init__(self) -> None:
        for name in ('width', 'height'):
            value = getattr(self, name)

            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')

        for name in ('fx', 'fy', 'cx', 'cy'):
            _number(name, getattr(self, name))

        if self.fx <= 0 or self.fy <= 0:
            raise ValueError('Focal lengths must be positive.')

        self.translation = _vector('translation', self.translation)

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Restore camera parameters and validate the frame geometry."""
        return cls(**d)

    def modified(self, changes: dict) -> Self:
        """
        Return a camera with selected parameters replaced or offset.

        Parameters
        ----------
        changes : dict
            Map fx, fy, cx or cy to a set or adjust operation in pixels.
            Translation uses an XYZ vector in camera axes and mesh units.
            Set replaces the value and adjust adds a signed displacement.

        Returns
        -------
        AnnyCamera
            Validated copy with the original frame dimensions.
        """
        _check_names(
            changes,
            ['fx', 'fy', 'cx', 'cy', 'translation'],
            'camera'
        )
        updates = {}

        for name, operation in changes.items():
            key, value = _operation(name, operation)

            if name == 'translation':
                vector = _vector(name, value)
                if key == 'adjust':
                    vector = tuple(
                        x + dx for x,
                        dx in zip(self.translation, vector)
                    )
                updates[name] = vector
            else:
                number = _number(name, value)
                updates[name] = number if key == 'set' \
                    else getattr(self, name) + number

        return replace(self, **updates)

    def to_dict(self) -> dict:
        """Return camera parameters suitable for JSON serialization."""
        return asdict(self)


@dataclass
class AnnyBody:
    """Combine a fitted identity, target pose and target camera for one view."""

    anthropometry: AnnyAnthropometry
    pose: AnnyPose
    camera: AnnyCamera

    def to_model_kwargs(self, model: Anny) -> dict:
        """Validate and assemble arguments for model(**body.to_model_kwargs(model)).

        Camera placement belongs to the renderer and is intentionally
        excluded from the skeletal transforms.
        """
        self.anthropometry.validate(model)
        return {
            **self.anthropometry.to_model_kwargs(),
            'pose_parameters': self.pose.to_pose_parameters(model),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Restore all three component records from a JSON object."""
        return cls(
            AnnyAnthropometry.from_dict(d['anthropometry']),
            AnnyPose.from_dict(d['pose']),
            AnnyCamera.from_dict(d['camera']),
        )

    def to_dict(self) -> dict:
        """Return a nested snapshot of the complete fitted view."""
        return asdict(self)
