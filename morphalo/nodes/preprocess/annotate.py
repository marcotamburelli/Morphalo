from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from morphalo.core.paths import make_node_output_path
from morphalo.dag import NodeRef
from morphalo.nodes.common.io import write_json_sidecar
from morphalo.nodes.preprocess.wiring import AnnotationMaskBundle, AnnotationMaskRegistry
from morphalo.nodes.sdxl_resolve import resolve_single_image_path


@dataclass
class Annotate(NodeRef):
    """
    Draw colored mask contours on an image.

    Each connected mask is converted to 8-bit grayscale. Pixels at or above
    128 form the selected region. Its external contours are drawn in ascending
    slot index order, with higher indices taking precedence where strokes
    overlap. The result is a full-frame RGB PNG in the base image's coordinates.

    Parameters
    ----------
    name : str, optional
        Unique node identifier within the DAG.
    path : str or Path, optional
        Base image path. If omitted, use the upstream default input.

    Attributes
    ----------
    masks : AnnotationMaskRegistry
        Registry for declaring mask inputs with ``masks.add()``. See
        :meth:`AnnotationMaskRegistry.add` for the slot settings.

    Inputs
    ------
    default : dict, optional
        Base image payload, required when ``path`` is omitted.
    mask:<index> : dict
        One mask image per slot declared via ``masks.add()``. At least one mask
        is required. Each mask must have the base image's dimensions and use
        the same coordinate frame.

    Both input types accept a single path under ``image``, ``images``, or
    ``path``. Use ``FileImage`` for masks already saved to disk. Use
    ``AlphaMask`` upstream to extract a mask from image transparency.

    Outputs
    -------
    dict
        ``image`` is the annotated PNG path and ``input_image`` is the base
        image path. ``input_size`` and ``output_size`` record ``[width, height]``.
        ``masks`` lists the slots, mask paths, and border settings in drawing
        order. ``metadata`` points to the JSON sidecar.

    Raises
    ------
    ValueError
        If an input is missing, resolves to multiple images, or supplies a
        mask with incompatible dimensions or no foreground at the threshold.

    Examples
    --------
    Draw two crop masks on the original image with distinct colors::

        original >> annotated
        original >> hand_mask >> annotated.masks.add(0, border_color='#FF0000')
        original >> shirt_mask >> annotated.masks.add(1, border_color='#00BFFF')
    """

    path: str | Path | None = None
    masks: AnnotationMaskRegistry = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.masks = AnnotationMaskRegistry(owner=self)

    def run(
        self,
        output_dir: str | Path,
        input: dict[str, dict] | None = None,
    ) -> dict[str, Any]:
        base_path = resolve_single_image_path(
            node_id=self.id,
            path=self.path,
            input=input,
        )
        masks = AnnotationMaskBundle(self.masks.specs, node_id=self.id, input=input)

        with Image.open(base_path) as source:
            annotated = source.convert('RGB')

        for spec, mask_path in masks.layers:
            with Image.open(mask_path) as source:
                if source.size != annotated.size:
                    raise ValueError(
                        f"'{self.id}': {spec.input_id} has size {source.size}, "
                        f'expected base image size {annotated.size}'
                    )
                mask = np.asarray(source.convert('L'))

            try:
                annotated = spec.border.draw(
                    rgb=np.asarray(annotated),
                    mask=mask
                )
            except ValueError as exc:
                raise ValueError(f"'{self.id}': {spec.input_id}: {exc}") from exc

        out_path = make_node_output_path(out_dir=output_dir, node_id=self.id)
        annotated.save(out_path)

        out = {
            'ok': True,
            'node': self.op,
            'id': self.id,
            'input_image': str(base_path),
            'image': str(out_path),
            'input_size': list(annotated.size),
            'output_size': list(annotated.size),
            'masks': [
                {'index': spec.index, 'image': str(mask_path), **spec.border.as_params()}
                for spec, mask_path in masks.layers
            ],
        }
        out['metadata'] = str(write_json_sidecar(out_path, out))

        return out
