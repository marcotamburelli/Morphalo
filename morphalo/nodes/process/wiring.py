"""
Declare and resolve attachments for image processing nodes.

Registries declare input slots during DAG construction. Bundles resolve
their upstream payloads at runtime.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from morphalo.dag import AttachmentSink, NodeRef
from morphalo.nodes.sdxl_resolve import resolve_image_paths


@dataclass(frozen=True)
class MaskSpec:
    """
    Describe one mask slot and its compositing operation.

    Attributes
    ----------
    key : str
        Slot identifier, unique within the owning node.
    operation : {'union', 'subtract'}
        Pixelwise operation applied to the accumulated mask.
    """

    key: str
    operation: Literal['union', 'subtract']

    @property
    def input_id(self) -> str:
        """Return the DAG input identifier, of the form ``mask:<key>``."""
        return f'mask:{self.key}'


class MaskRegistry:
    """
    Register mask operations for an image processing node.

    Use :meth:`add` during DAG construction to declare a mask slot and bind
    an upstream node to it. :class:`MaskBundle` resolves the slots at runtime.

    Parameters
    ----------
    owner : NodeRef
        DAG node that receives the declared mask inputs.

    Attributes
    ----------
    specs : tuple[MaskSpec, ...]
        Snapshot of the registered slots in declaration order.
    """

    def __init__(self, owner: NodeRef):
        self._owner = owner
        self._specs: dict[str, MaskSpec] = {}
        self._counter = 0

    @property
    def specs(self) -> tuple[MaskSpec, ...]:
        """Return the registered slots in declaration order."""
        return tuple(self._specs.values())

    def add(
        self,
        *,
        operation: Literal['union', 'subtract'],
        key: str | None = None,
    ) -> AttachmentSink:
        """
        Declare one mask operation and return its attachment sink.

        Connect an upstream mask provider to the sink with ``>>``. The base
        mask initializes the accumulated result. Each operation acts on that
        result in the order of the ``add()`` calls, regardless of the order
        in which the masks become available at runtime.

        Parameters
        ----------
        operation : {'union', 'subtract'}
            Let ``A`` be the accumulated grayscale value and ``B`` the
            incoming mask value at the same pixel. Both range from black
            (``0``) to white (``255``).

            - ``'union'`` uses ``max(A, B)``. Incoming black leaves ``A``
              unchanged and incoming white gives full coverage. At an
              overlap between two soft edges, the lighter gray wins.
              For example, ``A = 96`` and ``B = 160`` give ``160``.
            - ``'subtract'`` uses ``min(A, 255 - B)``. Incoming black
              leaves ``A`` unchanged and incoming white clears it to
              ``0``. A soft incoming edge is inverted and caps the
              remaining coverage. For example, ``B = 64`` caps the
              result at ``191``. A white accumulated pixel becomes
              ``191`` and an accumulated value of ``160`` stays at
              ``160``.
        key : str or None, optional
            Unique, nonempty slot identifier without leading or trailing
            whitespace. With ``None`` (the default), generate keys such
            as ``'mask1'`` and ``'mask2'``, skipping keys already in use.

        Returns
        -------
        AttachmentSink
            Sink bound to the owning node and its ``mask:<key>`` input.

        Raises
        ------
        ValueError
            If the operation is unsupported or the key is invalid or
            already in use.

        Notes
        -----
        Each upstream crop can use its own ``smoothing_radius`` when generating
        a mask. The operations use the resulting gray values directly.
        For example, if two adjacent masks both fade to gray at a shared
        boundary, their union can retain a gray seam. Subtraction can
        leave a hole with a soft edge. The composed mask keeps these
        details without applying another smoothing pass.

        Examples
        --------
        Extend a base mask and then subtract a protection mask.

        .. code-block:: python

            base >> combined
            extra >> combined.masks.add(operation='union')
            protected >> combined.masks.add(operation='subtract', key='protected')
        """
        node_id = self._owner.id

        if operation not in ('union', 'subtract'):
            raise ValueError(
                f'{node_id}: mask operation must be union or subtract, got {operation!r}'
            )

        if key is None:
            while key is None or key in self._specs:
                self._counter += 1
                key = f'mask{self._counter}'
        elif not isinstance(key, str) or not key or key.strip() != key:
            raise ValueError(f'{node_id}: invalid mask key {key!r}')
        elif key in self._specs:
            raise ValueError(f'{node_id}: duplicate mask key {key!r}')

        spec = MaskSpec(key=key, operation=operation)
        self._specs[key] = spec

        return AttachmentSink(
            name=spec.input_id, target=self._owner, input_id=spec.input_id,
        )


class MaskBundle:
    """
    Resolve one mask image per registered slot in declaration order.

    Parameters
    ----------
    specs : tuple[MaskSpec, ...]
        Slots from :attr:`MaskRegistry.specs`, in the order they were declared.
    node_id : str
        Identifier of the owning node, used in errors.
    input : dict or None
        Runtime payloads keyed by slot input identifier. Each payload must
        resolve to one image via its ``image``, ``images``, or ``path`` field.

    Attributes
    ----------
    layers : list[tuple[MaskSpec, pathlib.Path]]
        Slot settings and resolved paths, in the same order as ``specs``.

    Raises
    ------
    ValueError
        If a registered slot fails to resolve to exactly one image.
    FileNotFoundError
        If an input path does not point to an existing file.
    """

    def __init__(
        self,
        specs: tuple[MaskSpec, ...],
        *,
        node_id: str,
        input: dict[str, dict] | None,
    ):
        self.layers: list[tuple[MaskSpec, Path]] = []

        for spec in specs:
            paths = resolve_image_paths(
                node_id=node_id, path=None, input=input, input_key=spec.input_id,
            )

            if len(paths) != 1:
                raise ValueError(
                    f'{node_id}: {spec.input_id} requires exactly one image')

            self.layers.append((spec, paths[0]))
