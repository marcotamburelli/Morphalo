"""Build a reusable mesh from annotated front and rear images."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from PIL import Image

from morphalo.core.cuda_mem import CudaPostRunMixin
from morphalo.core.paths import make_node_output_path
from morphalo.dag import AttachmentSink, NodeRef
from morphalo.nodes.common.config_resolve import SpecInput, resolve_spec
from morphalo.nodes.common.device import is_cuda_device
from morphalo.nodes.common.io import load_init_image, write_json_sidecar
from morphalo.nodes.preprocess.utils.aux_annotator import build_aux_annotator
from morphalo.nodes.preprocess.utils.two_view_geometry import (
    join_surfaces,
    read_mesh_template,
    register_back,
    render_mesh_views,
    triangulate_view,
)
from morphalo.nodes.sdxl_resolve import resolve_single_image_path


@dataclass(frozen=True)
class Config:
    """
    Store the resolved depth inference and mesh reconstruction settings.

    Attributes
    ----------
    device : str
        Torch device used for ZoeDepth inference.
    sample_step : int
        Distance between mesh samples in template pixels.
    thickness : float
        Base separation between the two depth surfaces away from the seam.
    relief : float
        Additional depth range per surface. Both depth settings use the
        longest side of the front template as one unit.
    save_debug : bool
        Save six orthographic previews beside the mesh.
    """

    device: str
    sample_step: int
    thickness: float
    relief: float
    save_debug: bool


def _read_cfg(spec: dict, node_id: str) -> Config:
    model = spec.get('model', {})
    params = spec.get('params', {})
    debug = spec.get('debug', {})

    if not all(isinstance(section, dict) for section in (model, params, debug)):
        raise ValueError(
            f"'{node_id}': model, params, and debug must be objects"
        )

    step = params.get('sample_step', 3)

    if not isinstance(step, Integral) or isinstance(step, bool) or step < 1:
        raise ValueError(
            f"'{node_id}': params.sample_step must be a positive integer"
        )

    thickness = params.get('thickness', 0.075)
    relief = params.get('relief', 0.05)

    for name, value in (('thickness', thickness), ('relief', relief)):
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
            raise ValueError(
                f"'{node_id}': params.{name} must be a finite nonnegative number"
            )

    return Config(
        device=str(model.get('device', 'cuda')),
        sample_step=int(step),
        thickness=float(thickness),
        relief=float(relief),
        save_debug=bool(debug.get('save_debug', False)),
    )


@dataclass
class TwoViewMesh(CudaPostRunMixin, NodeRef):
    """
    Build a reusable mesh and landmark map from two opposite template views.

    ZoeDepth supplies floating-point depth estimates for the front and back.
    The node registers the views in an orthographic object frame and stitches
    boundary edges only where both templates mark the corresponding border
    in blue. The mesh remains in template coordinates for downstream fitting.

    Template format
    ---------------
    Use an RGB PNG for each view. Draw the object in its intended colors
    on a black background, with an optional white silhouette as a reference
    for placing landmarks. The reserved colors are

    - Black, ``#000000``, RGB ``(0, 0, 0)``. Background.
    - White, ``#FFFFFF``, RGB ``(255, 255, 255)``. Alignment silhouette.
    - Pure green, ``#00FF00``, RGB ``(0, 255, 0)``. Landmark blobs,
      with one point at the center of each blob.
    - Pure blue, ``#0000FF``, RGB ``(0, 0, 255)``. Optional seam guides
      placed just outside the borders to join. A seam forms where the
      corresponding borders touch blue in both the front and rear templates.

    Other colors define the object surface and supply its vertex colors.

    Parameters
    ----------
    name : str, optional
        Node identifier within the DAG.
    spec : dict or str or pathlib.Path or sequence, optional
        Configuration resolved by ``resolve_spec``.

        - ``model.device`` selects the ZoeDepth device and defaults to ``'cuda'``.
        - ``params.sample_step`` is the mesh sampling interval in template
          pixels. Defaults to 3.
        - ``params.thickness`` is the base separation of the two depth surfaces,
          away from the seam, in units of the front canvas's longest side.
          Defaults to 0.075. The surfaces curve toward the depth midplane
          along joined borders.
        - ``params.relief`` is the additional depth range per surface, in the
          same units. Defaults to 0.05.
        - ``debug.save_debug`` saves six orthographic PNGs under a debug
          directory beside the mesh. Defaults to false.

    Inputs
    ------
    default : dict
        One front PNG under ``image``, ``images``, or ``path``.
    back : dict
        Required rear PNG supplied through :meth:`back` under ``image``,
        ``images``, or ``path``. Supply a template drawn as seen from behind.
        Use matching framing and scale or include corresponding anatomical
        landmarks.

    Processing flow
    ---------------
    1. Read the object mask, green landmarks, and blue seam guides from each PNG.
    2. Run ZoeDepth on each preprocessed template and triangulate the object pixels.
       Mirror the rear view horizontally and align it to the front using shared
       anatomical landmarks when available.
    3. Stitch matching runs of blue-adjacent boundary edges, then curve the two
       surfaces and their sampled landmarks toward the seam.
    4. Save the mesh, its JSON card, and the optional orthographic previews.

    Outputs
    -------
    dict
        - ``mesh`` is the NPZ path. The file contains ``vertices`` of shape
          ``(V, 3)``, zero-based ``triangles`` of shape ``(T, 3)``, and RGB
          vertex ``colors`` of shape ``(V, 3)``.
        - ``landmarks`` maps each view and landmark name to the original
          ``pixel_xy``, registered object-space ``xy``, and ``xyz`` when sampled.
        - ``metadata`` is the path to the JSON card, which also records the
          input images, rear registration, reconstruction settings, and counts.
        - ``debug``, when enabled, contains the directory and paths for
          ``front``, ``back``, ``right``, ``left``, ``top``, and ``bottom``.

    Notes
    -----
    Small antialiasing fringes along the guides are also excluded from the
    surface. The 17-point body-map layout receives anatomical names. Generic
    layouts use per-view marker indices. A landmark on the alignment
    silhouette or background has 2D coordinates and no sampled Z.

    The object frame is centered on the front image and depth midplane.
    X points right in the front image, Y points up, and Z points toward the
    front camera. The longest side of the front image defines one unit.

    Examples
    --------
    Connect a pair of opposing templates.

    .. code-block:: python

        mesh = TwoViewMesh(name='hair_mesh', spec={'debug': {'save_debug': True}})
        front_png >> mesh
        back_png >> mesh.back()
    """

    spec: SpecInput = field(default_factory=dict)

    @property
    def uses_cuda(self) -> bool:
        """Return whether ZoeDepth is configured for CUDA."""
        return is_cuda_device(_read_cfg(resolve_spec(self.spec), self.id).device)

    def back(self) -> AttachmentSink:
        """
        Declare the attachment for the rear template image.

        Connect a PNG drawn as seen from behind. The node mirrors it
        horizontally to place its landmarks and outline in the same frame
        as the front template. If both PNGs were drawn using the front
        silhouette, mirror the rear PNG before wiring it here.

        Mark the areas immediately outside the edges to join with pure
        blue (RGB ``(0, 0, 255)``, hex ``#0000FF``) in both templates.
        After alignment, the node joins matching stretches of the two
        boundaries where both borders touch a blue guide. A stretch marked
        on only one view stays open. The blue pixels themselves are
        excluded from the mesh.

        Returns
        -------
        AttachmentSink
            Sink for one rear image payload under the ``back`` input.
        """
        return AttachmentSink(name=f'back:{self.id}', target=self, input_id='back')

    def run(self, output_dir: str | Path, input: dict | None = None) -> dict:
        cfg = _read_cfg(resolve_spec(self.spec), self.id)

        front_path = resolve_single_image_path(
            node_id=self.id, path=None, input=input,
        )
        back_path = resolve_single_image_path(
            node_id=self.id, path=None, input=input, input_key='back',
        )

        front = read_mesh_template(
            rgb=np.asarray(load_init_image(front_path)),
            side='front'
        )
        back = read_mesh_template(
            rgb=np.asarray(load_init_image(back_path)),
            side='back'
        )

        registration = register_back(front, back)
        frame = front.surface.shape[::-1]

        model = build_aux_annotator('depth_zoe', cfg.device).model

        surfaces = {}

        for side, template, alignment in (
            ('front', front, (1.0, np.zeros(2))), ('back', back, registration),
        ):
            depth = model.infer_pil(
                Image.fromarray(template.rgb), output_type='numpy',
            )
            surfaces[side] = triangulate_view(
                template, depth, side=side, frame=frame, registration=alignment,
                sample_step=cfg.sample_step, thickness=cfg.thickness, relief=cfg.relief,
            )

        tolerance = max(3 * cfg.sample_step, 0.02 * max(frame)) / max(frame)

        vertices, triangles, colors, landmarks, bridges = join_surfaces(
            surfaces['front'], surfaces['back'], tolerance,
            bend_width=max(1.2 * cfg.thickness, cfg.relief, tolerance),
        )

        mesh_path = make_node_output_path(
            out_dir=output_dir, node_id=self.id, ext='npz',
        )

        np.savez_compressed(
            mesh_path, vertices=vertices, triangles=triangles, colors=colors,
        )

        result = {
            'ok': True,
            'node': self.op,
            'id': self.id,
            'mesh': str(mesh_path),
            'front_image': str(front_path),
            'back_image': str(back_path),
            'landmarks': landmarks,
            'coordinate_system': {
                'x': 'right in the front image',
                'y': 'up',
                'z': 'toward the front camera',
                'origin': 'front image center at the depth midplane',
                'pixels_per_unit': max(frame),
            },
            'registration': {
                'back_scale': registration[0],
                'back_offset_xy': registration[1].tolist(),
            },
            'params': {
                'sample_step': cfg.sample_step, 'thickness': cfg.thickness, 'relief': cfg.relief,
            },
            'geometry': {
                'vertices': len(vertices),
                'triangles': len(triangles),
                'seam_triangles': bridges,
                'front_seam_edges': len(surfaces['front'].seam_edges),
                'back_seam_edges': len(surfaces['back'].seam_edges),
            },
        }

        if cfg.save_debug:
            directory = mesh_path.with_name(mesh_path.stem + '_debug')
            directory.mkdir(parents=True, exist_ok=True)
            views = {}

            for name, image in render_mesh_views(vertices, triangles, colors):
                path = directory / f'{name}.png'
                image.save(path)
                views[name] = str(path)

            result['debug'] = {
                'debug_directory': str(directory),
                'views': views
            }

        result['metadata'] = str(write_json_sidecar(mesh_path, result))

        return result
