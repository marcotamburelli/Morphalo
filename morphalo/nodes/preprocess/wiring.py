"""
Declare and resolve image attachments for preprocessing nodes.

Registries describe the inputs and their roles while a DAG is built.
Bundles resolve the payloads supplied to those inputs at runtime.
"""

from dataclasses import dataclass
from pathlib import Path

from morphalo.dag import AttachmentSink, NodeRef
from morphalo.nodes.sdxl_resolve import resolve_image_paths


FACE_SOURCE_CHANNELS = ('identity', 'expression', 'color', 'jaw-span')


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
