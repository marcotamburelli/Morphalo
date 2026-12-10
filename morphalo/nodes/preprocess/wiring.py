"""
Declare and resolve attachments for preprocessing nodes.

Registries describe the inputs and their roles while a DAG is built.
Bundles resolve the payloads supplied to those inputs at runtime.
"""

import json
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

from morphalo.dag import AttachmentSink, NodeRef
from morphalo.nodes.preprocess.utils.color_ops import parse_color
from morphalo.nodes.preprocess.utils.crop_border import CropBorder, parse_crop_border
from morphalo.nodes.sdxl_resolve import resolve_image_paths


FACE_SOURCE_CHANNELS = ('identity', 'expression', 'color', 'jaw-span')


@dataclass(frozen=True)
class AnnotationMaskSpec:
    """
    Describe one mask slot and its contour settings.

    Attributes
    ----------
    index : int
        Unique slot index. Higher indices are drawn above lower indices.
    border : CropBorder
        Color and width of the mask contour.
    """

    index: int
    border: CropBorder

    @property
    def input_id(self) -> str:
        """Return the DAG input identifier, of the form ``mask:<index>``."""
        return f'mask:{self.index}'


class AnnotationMaskRegistry:
    """
    Declare mask attachments for an annotation node during DAG construction.

    Access the registry through ``annotated.masks``. Use :meth:`add` to
    declare each slot and obtain an attachment sink. At runtime,
    :class:`AnnotationMaskBundle` resolves the wired masks.

    Parameters
    ----------
    owner : NodeRef
        DAG node that receives the declared masks.

    Attributes
    ----------
    specs : tuple[AnnotationMaskSpec, ...]
        Snapshot of the registered slots in declaration order.
    """

    def __init__(self, owner: NodeRef):
        self._owner = owner
        self._specs: dict[int, AnnotationMaskSpec] = {}

    @property
    def specs(self) -> tuple[AnnotationMaskSpec, ...]:
        """Return the registered slots in declaration order."""
        return tuple(self._specs.values())

    def add(
        self,
        index: int,
        *,
        border_color: str = '#FF0000',
        border_width: int | None = None,
    ) -> AttachmentSink:
        """
        Declare a mask slot and return its attachment sink.

        Connect a mask provider to the returned sink with ``>>``. Each slot
        accepts one upstream edge whose payload resolves to a single image
        through ``image``, ``images``, or ``path``. The mask must match the
        dimensions and coordinate frame of the base image.

        Parameters
        ----------
        index : int
            Unique nonnegative slot index within the node. Contours are
            drawn in ascending index order, so higher indices are drawn over
            lower indices where their strokes overlap.
        border_color : str, optional
            RGB contour color in ``'#RRGGBB'`` format. Default is ``'#FF0000'``.
        border_width : int or None, optional
            Stroke width as an integer from 1 to 32767 pixels. The default
            ``None`` uses 0.4% of the longer base image side, rounded to the
            nearest pixel with a minimum of 2 pixels.

        Returns
        -------
        AttachmentSink
            Sink for a single mask under ``mask:<index>``.

        Raises
        ------
        ValueError
            If the index is a boolean, a negative or non-integer value, or
            already registered. Also raised if the color format or width
            is invalid.

        Notes
        -----
        This method records the slot during DAG construction.
        :class:`AnnotationMaskBundle` resolves the wired paths at runtime.
        The annotation node extracts external contours from mask pixels
        at or above 128 on the 8-bit grayscale scale. An empty selection or
        a size mismatch raises an error that identifies the slot.

        Examples
        --------
        Draw a hand mask in red and a shirt mask in blue on the same image.

        .. code-block:: python

            original >> annotated
            hand_mask >> annotated.masks.add(0, border_color='#FF0000')
            shirt_mask >> annotated.masks.add(1, border_color='#00BFFF', border_width=6)
        """
        node_id = self._owner.id
        if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
            raise ValueError(f"'{node_id}': mask index must be a nonnegative integer")
        if index in self._specs:
            raise ValueError(f"'{node_id}': duplicate mask index {index}")

        border = parse_crop_border(
            color=border_color,
            width=border_width,
            node_id=f'{node_id}: mask:{index}',
        )
        spec = AnnotationMaskSpec(index=int(index), border=border)
        sink = AttachmentSink(name=spec.input_id, target=self._owner, input_id=spec.input_id)
        self._specs[spec.index] = spec

        return sink


class AnnotationMaskBundle:
    """
    Resolve declared annotation masks and order them for drawing.

    Parameters
    ----------
    specs : tuple[AnnotationMaskSpec, ...]
        Registered mask slots. At least one slot is required.
    node_id : str
        Identifier of the owning node, included in errors.
    input : dict or None
        Runtime payloads keyed by ``mask:<index>``. Each slot must resolve
        to one image path under ``image``, ``images``, or ``path``.

    Attributes
    ----------
    layers : list[tuple[AnnotationMaskSpec, pathlib.Path]]
        Mask settings and resolved paths in ascending index order.

    Raises
    ------
    ValueError
        If there are no slots or a slot fails to resolve to one path.
    FileNotFoundError
        If a supplied path does not point to an existing file.
    """

    def __init__(
        self,
        specs: tuple[AnnotationMaskSpec, ...],
        *,
        node_id: str,
        input: dict | None,
    ):
        if not specs:
            raise ValueError(f"'{node_id}': declare at least one mask with masks.add()")

        self.layers: list[tuple[AnnotationMaskSpec, Path]] = []
        for spec in sorted(specs, key=lambda spec: spec.index):
            paths = resolve_image_paths(
                node_id=node_id,
                path=None,
                input=input,
                input_key=spec.input_id,
            )
            if len(paths) != 1:
                raise ValueError(f"'{node_id}': {spec.input_id} requires exactly one image")

            self.layers.append((spec, paths[0]))


@dataclass(frozen=True)
class FaceSourceSpec:
    """
    Describe a face source slot declared on a reconstruction node.

    Attributes
    ----------
    key : str
        Slot identifier, unique within the owning node.
    channels : tuple[str, ...]
        Transfer channels assigned to every image arriving through the slot.
    """

    key: str
    channels: tuple[str, ...]

    @property
    def input_id(self) -> str:
        """Return the DAG input identifier, of the form ``source:<key>``."""
        return f'source:{self.key}'


class FaceSourceRegistry:
    """
    Registry for face source inputs associated with a reconstruction node.

    Access the registry through ``reconstruction.source``. During DAG
    construction, :meth:`add` records a slot and returns an attachment sink
    that connects it to an upstream image provider. Each slot specifies
    which aspects of the face its images can contribute to. At runtime,
    :class:`FaceSourceBundle` resolves the wired images and combines their
    channel assignments.

    Parameters
    ----------
    owner : NodeRef
        DAG node that receives the declared face source inputs.

    Attributes
    ----------
    specs : tuple[FaceSourceSpec, ...]
        Snapshot of the registered slots in declaration order, used to
        build the runtime bundle.
    """

    def __init__(self, owner: NodeRef):
        self._owner = owner
        self._specs: dict[str, FaceSourceSpec] = {}
        self._counter = 0

    @property
    def specs(self) -> tuple[FaceSourceSpec, ...]:
        """Return the registered slots in declaration order."""
        return tuple(self._specs.values())

    def add(
        self,
        channels: list[str],
        *,
        key: str | None = None
    ) -> AttachmentSink:
        """
        Declare a face source slot and return its attachment sink.

        Connect an upstream image provider to the returned sink with ``>>``.
        The DAG supplies the provider's output under ``source:<key>``. A slot
        accepts one upstream edge, whose payload may contain a single image
        or a collection of images. Every image in that payload is assigned
        to every channel listed for the slot.

        Parameters
        ----------
        channels : list[str]
            Nonempty list of distinct, case-sensitive transfer channels.

            - ``'identity'``: average identity coefficients across assigned views.
            - ``'expression'``: average expression coefficients across assigned views.
            - ``'color'``: estimate skin chroma from the assigned images.
            - ``'jaw-span'``: fit the jaw prior using the most frontal assigned view.

            Identity and expression use the target coefficients when their
            respective channels supply no usable face. An expression-only
            slot can supply all the source inputs for a reconstruction.
        key : str or None, optional
            Unique slot identifier within the node. A supplied key must be
            nonempty and free of leading or trailing whitespace. With
            ``None`` (the default), generate incremental keys such as
            ``'source1'`` and ``'source2'``, skipping keys already in use.

        Returns
        -------
        AttachmentSink
            Sink bound to the owning node and the slot's ``source:<key>``
            input.

        Raises
        ------
        ValueError
            If ``channels`` is not a list, is empty, or contains unsupported,
            non-string, or duplicate entries. Also raised if a supplied key
            has an invalid type or format, or is already in use.

        Notes
        -----
        This method records the declaration at DAG construction time.
        The bundle resolves paths at runtime and merges channel assignments
        when multiple slots refer to the same file.

        Examples
        --------
        Use a group of views for identity and jaw shape. Supply a separate
        photograph for the expression, which may depict another person::

            face_refs >> reconstruction.source.add(
                ['identity', 'jaw-span'], key='face_refs',
            )
            smile_ref >> reconstruction.source.add(
                ['expression'], key='smile',
            )

        Keep the target identity and use an automatically generated slot
        key for the expression reference::

            smile_ref >> reconstruction.source.add(['expression'])
        """
        if not isinstance(channels, list) or not channels:
            raise ValueError('Face source channels must be a nonempty list')

        if any(not isinstance(channel, str) or channel not in FACE_SOURCE_CHANNELS
               for channel in channels):
            allowed = ', '.join(FACE_SOURCE_CHANNELS)
            raise ValueError(f'Face source channels must be one of: {allowed}')

        if len(set(channels)) != len(channels):
            raise ValueError(
                'Face source channels must be distinct within a slot'
            )

        if key is None:
            while key is None or key in self._specs:
                self._counter += 1
                key = f'source{self._counter}'
        elif not isinstance(key, str) or not key.strip() or key != key.strip():
            raise ValueError(
                'Face source key must be a nonempty string without surrounding whitespace'
            )
        elif key in self._specs:
            raise ValueError(f'Duplicate face source key: {key!r}')

        slot = FaceSourceSpec(key=key, channels=tuple(channels))

        sink = AttachmentSink(
            name=slot.input_id,
            target=self._owner,
            input_id=slot.input_id
        )

        self._specs[key] = slot

        return sink


class FaceSourceBundle:
    """
    Runtime bundle of wired image paths and their face transfer channels.

    Resolve every declared slot through its ``source:<key>`` input. Store
    each resolved path once, with the union of the channels from the slots
    that supplied it. The reconstruction node uses this mapping to analyze
    each image once and aggregate views independently per channel.

    Parameters
    ----------
    specs : tuple[FaceSourceSpec, ...]
        Registered slots from :attr:`FaceSourceRegistry.specs`. At least
        one slot is required.
    node_id : str
        Identifier of the owning node, included in errors.
    input : dict or None
        Runtime DAG inputs keyed by input identifier. Each declared slot
        requires a payload containing one or more paths under ``image``,
        ``images``, or ``path``. A missing payload fails path resolution.

    Attributes
    ----------
    channels : set[str]
        Union of channels declared across the slots.
    views : dict[pathlib.Path, set[str]]
        Resolved image files mapped to their assigned channels. Iteration
        follows first appearance across slot declarations and payloads.

    Raises
    ------
    ValueError
        If there are no slots, a slot has no usable image paths, or a path
        entry has an invalid type.
    FileNotFoundError
        If a supplied path does not point to an existing file.
    """

    def __init__(
        self,
        specs: tuple[FaceSourceSpec, ...],
        *,
        node_id: str,
        input: dict | None,
    ):
        if not specs:
            raise ValueError(
                f"'{node_id}': declare at least one face source with source.add()"
            )

        self.channels = {
            channel for spec in specs for channel in spec.channels}
        self.views: dict[Path, set[str]] = {}

        for spec in specs:
            paths = resolve_image_paths(
                node_id=node_id,
                path=None,
                input=input,
                input_key=spec.input_id,
            )

            for path in paths:
                self.views.setdefault(path, set()).update(spec.channels)


@dataclass(frozen=True)
class BodyMapSpec:
    """
    Describe a coverage map slot on a mannequin render node.

    Attributes
    ----------
    key : str
        Slot identifier, unique within the owning node.
    depth : int
        Paint order. Higher values take precedence where coverage overlaps.
    side : str
        Projection mode, one of ``'front'``, ``'back'``, or ``'both'``.
    color : tuple[int, int, int]
        Render color as three RGB components in the range [0, 255].
    """

    key: str
    depth: int
    side: str
    color: tuple[int, int, int]

    @property
    def input_id(self) -> str:
        """Return the DAG input identifier, of the form ``body_map:<key>``."""
        return f'body_map:{self.key}'


class BodyMapRegistry:
    """
    Registry for coverage maps associated with a mannequin render node.

    Access the registry through ``body.maps``. During DAG construction,
    :meth:`add` declares a slot and returns an attachment sink for an
    upstream image provider. At runtime, :class:`BodyMapBundle` resolves
    the declared slots and orders them for rendering.

    Parameters
    ----------
    owner : NodeRef
        DAG node that receives the declared map inputs.

    Attributes
    ----------
    specs : tuple[BodyMapSpec, ...]
        Snapshot of the registered slots in declaration order, used to
        build the runtime bundle.
    """

    def __init__(self, owner: NodeRef):
        self._owner = owner
        self._specs: dict[str, BodyMapSpec] = {}
        self._counter = 0

    @property
    def specs(self) -> tuple[BodyMapSpec, ...]:
        """Return the registered slots in declaration order."""
        return tuple(self._specs.values())

    def add(
        self,
        *,
        depth: int,
        side: str,
        color: str | tuple[int, int, int] | list[int],
        key: str | None = None,
    ) -> AttachmentSink:
        """
        Declare a coverage map slot and return its attachment sink.

        Connect an upstream provider, such as ``FileImage``, with ``>>``.
        Each slot receives one image under ``body_map:<key>``. Use a
        white silhouette of the full body and head on black, with 17 green
        landmark blobs (``#00FF00``) at the shoulders, elbows, wrists, hips,
        knees, ankles, eyes, ears, and nose. On rear templates, use the
        mirrored positions of those same landmarks. Gray or other colors
        mark the area to paint.
        The renderer aligns this area to the neutral mannequin and samples
        its binary coverage at each visible body pixel.

        Parameters
        ----------
        depth : int
            Layer priority. Maps are applied in ascending depth order.
            Where maps cover the same surface point, the highest depth wins.
            At equal depth, the last declared slot takes precedence.
        side : {'front', 'back', 'both'}
            View used to project the coverage onto the mesh. Use
            ``'front'`` for a front template or ``'back'`` for a rear
            template. Use ``'both'`` with a single front template to paint
            the front and apply its horizontal mirror to the rear,
            keeping details on the same anatomical side.
        color : str or tuple[int, int, int] or list[int]
            Base render color for the covered area, supplied as a color
            name, a hex string, or three RGB integers in the range [0, 255].
            For example, a gray area in the template can render as navy.
        key : str or None, optional
            Unique slot identifier within the node. A supplied key must
            be nonempty and free of leading or trailing whitespace. With
            ``None`` (the default), generate incremental keys such as
            ``'map1'`` and ``'map2'``, skipping keys already in use.

        Returns
        -------
        AttachmentSink
            Sink bound to the owning node and the slot's ``body_map:<key>``
            input.

        Raises
        ------
        ValueError
            If depth is a boolean or any other non-integer value, if
            the side or color is invalid, or if the supplied key has
            an invalid type or format or is already in use.

        Examples
        --------
        Use a single trouser template for both views and a separate front
        map for a shirt that takes precedence at the waistband.

        .. code-block:: python

            trousers >> body.maps.add(
                depth=0, side='both', color='#353840', key='trousers',
            )
            shirt_front >> body.maps.add(
                depth=1, side='front', color='#93394f', key='shirt_front',
            )
        """
        node_id = self._owner.id

        if not isinstance(depth, Integral) or isinstance(depth, bool):
            raise ValueError(f"'{node_id}': body map depth must be an integer")

        if side not in ('front', 'back', 'both'):
            raise ValueError(
                f"'{node_id}': body map side must be front, back, or both")

        rgb = parse_color(color, node_id=f'{node_id}: body map color')

        if key is None:
            while key is None or key in self._specs:
                self._counter += 1
                key = f'map{self._counter}'
        elif not isinstance(key, str) or not key.strip() or key.strip() != key:
            raise ValueError(f"'{node_id}': invalid body map key {key!r}")
        elif key in self._specs:
            raise ValueError(f"'{node_id}': duplicate body map key {key!r}")

        spec = BodyMapSpec(key, int(depth), side, rgb)
        self._specs[key] = spec

        return AttachmentSink(name=spec.input_id, target=self._owner, input_id=spec.input_id)


class BodyMapBundle:
    """
    Runtime bundle of resolved image paths and their map settings.

    Each declared slot is resolved independently, allowing the same image
    to be used with different settings. An empty registry gives an empty
    bundle and the mannequin renders with its base body color.

    Parameters
    ----------
    specs : tuple[BodyMapSpec, ...]
        Registered slots from :attr:`BodyMapRegistry.specs` in declaration
        order.
    node_id : str
        Identifier of the owning node, included in errors.
    input : dict or None
        Runtime DAG inputs keyed by input identifier. Each declared slot
        requires a payload resolving to exactly one image path under
        ``image``, ``images``, or ``path``.

    Attributes
    ----------
    layers : list[tuple[BodyMapSpec, pathlib.Path]]
        Map settings and resolved paths in ascending depth order, with
        declaration order preserved for equal depths.

    Raises
    ------
    ValueError
        If a declared slot fails to resolve to exactly one image path.
    FileNotFoundError
        If a supplied path does not point to an existing file.
    """

    def __init__(
        self,
        specs: tuple[BodyMapSpec, ...],
        *,
        node_id: str,
        input: dict | None,
    ):
        self.layers: list[tuple[BodyMapSpec, Path]] = []

        for spec in sorted(specs, key=lambda spec: spec.depth):
            paths = resolve_image_paths(
                node_id=node_id, path=None, input=input, input_key=spec.input_id,
            )

            if len(paths) != 1:
                raise ValueError(
                    f"'{node_id}': {spec.input_id} requires exactly one image"
                )

            self.layers.append((spec, paths[0]))


@dataclass(frozen=True)
class WearableSpec:
    """
    Store the fitting settings for one wearable mesh slot.

    Attributes
    ----------
    key : str
        Slot identifier, unique within the owning mannequin node.
    mode : {'body', 'head', 'hair'}
        Strategy for fitting the mesh and carrying it into the target pose.
    clearance_cm : float
        Requested gap between the mesh and the mannequin, in centimetres.
    """

    key: str
    mode: str
    clearance_cm: float

    @property
    def input_id(self) -> str:
        """Return the DAG input identifier of the form ``wearable:<key>``."""
        return f'wearable:{self.key}'


class WearableRegistry:
    """
    Registry for wearable meshes attached to a mannequin render node.

    Access the registry through ``body.wearables``. During DAG construction,
    :meth:`add` declares a slot and returns a sink for an upstream mesh
    provider. At runtime, :class:`WearableBundle` resolves the mesh and its
    landmark records for each slot.

    Parameters
    ----------
    owner : NodeRef
        DAG node that receives the declared wearable inputs.

    Attributes
    ----------
    specs : tuple[WearableSpec, ...]
        Snapshot of the registered slots in declaration order.
    """

    def __init__(self, owner: NodeRef):
        self._owner = owner
        self._specs: dict[str, WearableSpec] = {}
        self._counter = 0

    @property
    def specs(self) -> tuple[WearableSpec, ...]:
        """Return the registered wearable slots in declaration order."""
        return tuple(self._specs.values())

    # TODO: Separate fitting region from rigid or deformable pose transfer.
    # Infer the region from the landmarks and mesh coverage when possible.
    # Account for mixed attachments such as long hair or articulated armor.
    def add(
        self,
        *,
        key: str | None = None,
        mode: str = 'body',
        clearance_cm: float = 0.6,
    ) -> AttachmentSink:
        """
        Declare a wearable mesh slot and return its attachment sink.

        Connect a ``TwoViewMesh`` node with ``>>``. To reuse a saved mesh,
        connect a ``FileImage`` pointing to its NPZ and keep the matching
        landmark JSON card beside it with the same filename stem.

        The renderer aligns the wearable to the neutral mannequin using
        the registered XY positions of at least three noncollinear named
        anatomical landmarks. The chosen mode determines how the fitted
        mesh follows the target pose. The renderer draws the wearable and
        body together, with depth determining which surface is visible.

        Parameters
        ----------
        key : str or None, optional
            Unique slot identifier within the mannequin node. A supplied
            key must be nonempty and free of leading or trailing whitespace.
            With ``None`` (the default), generate keys such as ``'mesh1'``
            and ``'mesh2'``, skipping keys already in use.
        mode : {'body', 'head', 'hair'}, optional
            Fitting and pose transfer strategy. Defaults to ``'body'``.

            - ``'body'`` fits the mesh to the front and rear body surfaces
              and follows their deformation in the target pose. Use it
              for wearables that move with the torso or limbs.
            - ``'head'`` fits the mesh around the head and moves it rigidly
              with the head joint. Use it for a hat or helmet. Fitting
              uses facial landmarks, including both ears.
            - ``'hair'`` anchors the crown and joined seams to the head.
              Free lengths fall along negative MHR Y. Contact moves entire
              bands outward, independently at the front and back, and lower
              bands inherit the displacement. Fitting uses the available
              body and facial landmarks and requires both ears.
        clearance_cm : float, optional
            Requested clearance from the fitted surface in centimetres.
            Must be finite and nonnegative. Defaults to 0.6 cm.

        Returns
        -------
        AttachmentSink
            Sink bound to the owning mannequin node and its
            ``wearable:<key>`` input.

        Raises
        ------
        ValueError
            If the mode or clearance is invalid, or if the key has an
            invalid type or format or is already in use.

        Examples
        --------
        Attach a reconstructed hair mesh and reuse a helmet saved with
        its landmark card.

        .. code-block:: python

            hair_mesh >> body.wearables.add(key='hair', mode='hair')
            helmet = FileImage(name='helmet_mesh', path='meshes/helmet.npz')
            helmet >> body.wearables.add(
                key='helmet', mode='head', clearance_cm=1.0,
            )
        """
        node_id = self._owner.id

        if mode not in ('body', 'head', 'hair'):
            raise ValueError(
                f"'{node_id}': wearable mode must be body, head, or hair"
            )

        if (
            not isinstance(clearance_cm, Real)
            or isinstance(clearance_cm, bool)
            or not isfinite(clearance_cm)
            or clearance_cm < 0
        ):
            raise ValueError(
                f"'{node_id}': wearable clearance_cm must be finite and nonnegative")
        if key is None:
            while key is None or key in self._specs:
                self._counter += 1
                key = f'mesh{self._counter}'
        elif not isinstance(key, str) or not key or key.strip() != key:
            raise ValueError(f"'{node_id}': invalid wearable key {key!r}")
        elif key in self._specs:
            raise ValueError(f"'{node_id}': duplicate wearable key {key!r}")

        spec = WearableSpec(key, mode, float(clearance_cm))
        self._specs[key] = spec

        return AttachmentSink(name=spec.input_id, target=self._owner, input_id=spec.input_id)


class WearableBundle:
    """
    Resolve wearable mesh paths and landmark records at runtime.

    For a ``TwoViewMesh`` payload, use the landmark records provided with
    the mesh path. If the records are absent, read them from the metadata
    card or the JSON file beside the NPZ. A saved mesh wired through
    ``FileImage`` uses the JSON file beside the NPZ.

    Parameters
    ----------
    specs : tuple[WearableSpec, ...]
        Slots declared in :attr:`WearableRegistry.specs`.
    node_id : str
        Identifier of the owning node, included in errors.
    input : dict or None
        Runtime payloads keyed by each slot's ``wearable:<key>`` identifier.

    Attributes
    ----------
    items : list[tuple[WearableSpec, pathlib.Path, dict]]
        Slot settings, resolved NPZ path, and landmark records keyed by
        view and anatomical name, in declaration order.

    Raises
    ------
    ValueError
        If a slot lacks a valid mesh path or landmark dictionary.
    FileNotFoundError
        If the mesh or required landmark card does not exist.
    json.JSONDecodeError
        If the landmark card contains invalid JSON.
    """

    def __init__(self, specs: tuple[WearableSpec, ...], *, node_id: str, input: dict | None):
        self.items: list[tuple[WearableSpec, Path, dict]] = []
        for spec in specs:
            label = f"'{node_id}': {spec.input_id}"
            payload = (input or {}).get(spec.input_id) or {}

            if not isinstance(payload, dict):
                raise ValueError(f'{label} requires a mesh payload')

            mesh = payload.get('mesh') or payload.get('image')

            if not isinstance(mesh, (str, Path)):
                raise ValueError(
                    f'{label} requires a TwoViewMesh output or one mesh NPZ')
            path = Path(mesh).expanduser().resolve()

            if path.suffix.lower() != '.npz':
                raise ValueError(
                    f'{label} requires a mesh NPZ, got {path.name}')

            if not path.is_file():
                raise FileNotFoundError(f'{label}: mesh not found: {path}')

            landmarks = payload.get('landmarks')

            if landmarks is None:
                card = Path(
                    payload.get('metadata')
                    or path.with_suffix('.json')
                )

                # FileImage writes a card of its own. A saved mesh has its landmarks
                # in the card beside the NPZ.
                if 'mesh' not in payload:
                    card = path.with_suffix('.json')

                with card.expanduser().open(encoding='utf-8') as file:

                    data = json.load(file)
                landmarks = data.get('landmarks') if isinstance(
                    data, dict) else None

            if not isinstance(landmarks, dict):
                raise ValueError(
                    f'{label} requires landmark data from TwoViewMesh')

            self.items.append((spec, path, landmarks))
