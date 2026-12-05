from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageOps

from morphalo.core.paths import make_node_output_path
from morphalo.dag import NodeRef
from morphalo.nodes.common.io import write_json_sidecar
from morphalo.nodes.sdxl_resolve import resolve_single_image_path

from .wiring import MaskBundle, MaskRegistry


@dataclass
class CombineMasks(NodeRef):
    """
    Combine grayscale masks through a sequence of unions and subtractions.

    The upstream base mask initializes the result. Each operation applies to
    the accumulated result in the order of the ``masks.add()`` calls. A later
    union can restore coverage removed by an earlier subtraction.

    Parameters
    ----------
    name : str, optional
        Unique node identifier within the DAG.

    Attributes
    ----------
    masks : MaskRegistry
        Registry for additional masks. Declare each input with
        ``masks.add(operation='union')`` or ``masks.add(operation='subtract')``.
        An optional ``key`` identifies the slot in errors and metadata.

    Inputs
    ------
    default : dict
        Required base mask connected directly with ``base >> combined``.
    mask:<key> : dict
        One mask per registered slot.

    Both input types resolve a single image via the ``image``, ``images``,
    or ``path`` field. All masks must share dimensions and refer to the same
    image coordinate frame.

    Operations
    ----------
    Inputs are converted to 8-bit grayscale, with coverage ranging from
    black (``0``) to white (``255``). Let ``A`` be the accumulated value and
    ``B`` the incoming value at the same pixel.

    - ``union`` computes ``max(A, B)``. Black leaves the accumulated value
      unchanged, white sets it to ``255``, and overlapping gray values keep
      the higher coverage. Applying the same union twice gives the same
      result as applying it once.
    - ``subtract`` computes ``min(A, 255 - B)``. Black leaves the accumulated
      value unchanged and white sets it to ``0``. On a white base, a gray
      value of ``B = 64`` yields its inverse, ``191``. Where the accumulated
      coverage is already less than ``191``, it stays at that lower value.

    Smoothing
    ---------
    A crop node's ``smoothing_radius`` is applied upstream to its own mask.
    ``CombineMasks`` uses the resulting gray values directly and writes the
    pixelwise result at the base mask's size. An overlap may keep a gray seam
    or an internal band, and a subtraction may leave a hole with a soft edge.
    Those values are part of the composed mask and are written as-is.

    Outputs
    -------
    dict
        ``image`` is the output grayscale PNG path and ``input_image`` is
        the base mask path. ``input_size`` and ``output_size`` record
        ``[width, height]``. ``operations`` lists the applied slots, operation
        names, and mask paths in order. ``metadata`` points to the JSON sidecar.

    Raises
    ------
    ValueError
        If an input fails to resolve to exactly one image or a registered
        mask differs in size from the base mask.
    FileNotFoundError
        If an input path does not point to an existing file.

    Examples
    --------
    Extend a base mask, then exclude a protected region before inpainting.

    .. code-block:: python

        from morphalo.nodes.process import CombineMasks

        combined = CombineMasks(name='combined_mask')
        base >> combined
        extra >> combined.masks.add(operation='union')
        protected >> combined.masks.add(operation='subtract', key='protected')
        combined >> inpaint.mask()
    """

    masks: MaskRegistry = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.masks = MaskRegistry(owner=self)

    def run(
        self,
        output_dir: str | Path,
        input: dict[str, dict] | None = None,
    ) -> dict[str, Any]:
        base_path = resolve_single_image_path(
            node_id=self.id,
            path=None,
            input=input
        )
        masks = MaskBundle(self.masks.specs, node_id=self.id, input=input)

        with Image.open(base_path) as source:
            combined = source.convert('L')

        for spec, mask_path in masks.layers:
            with Image.open(mask_path) as source:
                if source.size != combined.size:
                    raise ValueError(
                        f'{self.id}: {spec.input_id} has size {source.size}, '
                        f'expected base mask size {combined.size}'
                    )

                mask = source.convert('L')

            if spec.operation == 'union':
                combined = ImageChops.lighter(combined, mask)
            else:
                combined = ImageChops.darker(combined, ImageOps.invert(mask))

        out_path = make_node_output_path(
            out_dir=output_dir, node_id=self.id, ext='png',
        )
        combined.save(out_path)

        out = {
            'ok': True,
            'node': self.op,
            'id': self.id,
            'input_image': str(base_path),
            'image': str(out_path),
            'input_size': list(combined.size),
            'output_size': list(combined.size),
            'operations': [
                {'key': spec.key, 'operation': spec.operation,
                    'image': str(mask_path)}
                for spec, mask_path in masks.layers
            ],
        }
        out['metadata'] = str(write_json_sidecar(out_path, out))

        return out
