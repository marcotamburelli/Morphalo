from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from morphalo.cache.models import get_mediapipe_face_landmarker
from morphalo.core.paths import make_node_output_path
from morphalo.dag import AttachmentSink, NodeRef
from morphalo.nodes.common.config_resolve import SpecInput, resolve_spec
from morphalo.nodes.common.io import write_json_sidecar
from morphalo.nodes.preprocess.utils.face_compositing import (
    FEATHER_RADIUS_FRACTION, INSERT_EROSION_RADIUS_PX, MIN_FEATHER_RADIUS_PX,
    compare_face_masks, composite_face, load_face_occlusion,
    read_occlusion_threshold, restore_face_occlusion, warp_face_background,
)
from morphalo.nodes.sdxl_resolve import resolve_image_paths, resolve_single_image_path
from morphalo.nodes.vision.face_geometry import (
    _draw_landmarks, _estimate_landmark_similarity, _transform_landmarks,
    draw_geometry_alignment, face_mesh_mask, fuse_source_landmarks,
    reproject_face_rgb, yaw_degrees_from_transform,
)
from morphalo.nodes.vision.face_landmarks import (
    mp_face_landmarks_xyz, mp_face_landmarks_xyz_with_transform,
)


@dataclass(frozen=True)
class Config:
    """Resolved face landmark, occlusion, and debug configuration."""

    device: str
    face_landmarker_task: str
    occlusion_threshold: float
    save_debug: bool


def _read_cfg(spec: dict, node_id: str) -> Config:
    """Validate the MediaPipe model path, warp threshold, and debug options."""
    model = spec.get('model', {})
    params = spec.get('params', {})
    debug = spec.get('debug', {})

    if not isinstance(model, dict):
        raise ValueError(f"'{node_id}': model must be an object")

    task = model.get('face_landmarker_task')

    if not isinstance(task, str) or not task:
        raise ValueError(
            f"'{node_id}': model.face_landmarker_task required (MediaPipe .task path)"
        )

    if not isinstance(debug, dict):
        raise ValueError(f"'{node_id}': debug must be an object")

    if not isinstance(params, dict):
        raise ValueError(f"'{node_id}': params must be an object")

    return Config(
        device=str(model.get('device', 'cpu')),
        face_landmarker_task=task,
        occlusion_threshold=read_occlusion_threshold(params, node_id),
        save_debug=bool(debug.get('save_debug', False)),
    )


def _load_image_rgb(path: Path) -> np.ndarray:
    """Load an 8-bit RGB image."""
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


@dataclass
class MediaPipeFaceReprojection(NodeRef):
    """
    Transfer source face geometry and render a composite with target RGB pixels.

    Source views supply facial proportions and expression. The target supplies
    pose, placement, scale, and photographic appearance. Use the RGB composite
    directly as an input to img2img, or feed it to ``ImgAuxMap`` to derive depth,
    Canny, or line-art conditioning. Several map branches can share one geometry
    transfer.

    Processing flow
    ---------------
    1. Resolve the target, source views, and optional target-space occlusion
       mask. Load the target RGB and the mask's continuous protection alpha.
    2. Detect MediaPipe XYZ landmarks in the target and each usable source.
       Record source yaw and any source views skipped after detection fails.
    3. Normalize source landmarks into the frame of the view with the smallest
       absolute yaw. Keep that view's X/Y coordinates and fuse Z across views
       using yaw-derived weights.
    4. Fit a 3D similarity transform from fused source geometry to the target.
       Reproject target RGB onto the transferred triangles. Resolve overlapping
       triangles by destination depth and interpolate displacement across
       enclosed mesh openings such as eyes and the inside of the mouth.
    5. Warp the target background where the silhouettes differ, feather the
       reprojected face, and restore protected target pixels as a final layer.
    6. Save the RGB composite and build its output payload.
    7. If enabled, save diagnostics alongside the composite. Write the JSON
       sidecar with the geometry, input provenance, and compositing settings.

    Parameters
    ----------
    name : str, optional
        Unique identifier within the DAG. The enclosing DAG assigns one when
        the name is omitted.
    spec : dict or str or pathlib.Path or sequence, optional
        Node configuration resolved by ``resolve_spec``. Accepts an in-memory
        dictionary, a HOCON path, or a sequence merged from left to right.

        ``model`` : dict
            ``face_landmarker_task`` : str
                Required path to the MediaPipe Face Landmarker ``.task`` file.

            ``device`` : str, optional
                Logical device used as part of the shared landmarker cache key.
                Default is ``'cpu'``.

        ``params`` : dict, optional
            ``occlusion_threshold`` : float, optional
                Block a radial warp ray when protection at its eroded insertion
                endpoint exceeds this value in ``[0, 1]``. Default is ``0.0``.
                The final RGB blend uses the continuous mask values.

        ``debug`` : dict, optional
            ``save_debug`` : bool, optional
                Save landmark overlays, normalized source views, masks, and
                compositing intermediates. Default is ``False``.

    Inputs
    ------
    default : dict
        A single target image under ``image`` or ``path``. It supplies the
        destination pose and the pixels used for the entire composite.
    source : dict
        One or more views of the same person under ``image``, ``images``, or
        ``path``, connected through :meth:`source`. Detection failures are
        recorded and skipped. At least one usable source is required.
    occlusion : dict, optional
        One mask image in target coordinates under ``image`` or ``path``,
        connected through :meth:`occlusion`. White preserves original target
        pixels, black permits changes, and gray blends proportionally.

    Outputs
    -------
    dict
        RGB composite and metadata for the geometry transfer.

        ``image`` / ``composite`` : str
            Path to the RGB PNG in the full target image frame.
        ``output_kind`` : str
            ``'face_geometry_composite'``.
        ``target_image`` : str
            Resolved path to the input target.
        ``occlusion_image`` : str, optional
            Resolved path to the supplied occlusion mask.
        ``source_images`` : list[str]
            Paths to the usable source views.
        ``rejected_source_images`` : list[dict]
            Path and rejection reason for each skipped view.
        ``source_views`` : list[dict]
            Per-source yaw, depth weight, and reference-view status. Debug
            paths are included when ``debug.save_debug`` is enabled.
        ``transform`` : list[list[float]]
            Homogeneous ``(4, 4)`` similarity transform from fused source
            landmarks to the target geometry.
        ``composition`` : dict
            Erosion and feather radii in pixels.
        ``model`` / ``params`` : dict
            Resolved landmarker settings and occlusion threshold.
        ``debug`` : dict, optional
            Diagnostic paths and statistics, including landmark alignment,
            warped RGB, mask geometry, and warp displacement when available.
        ``metadata`` : str
            Path to the JSON sidecar.

    Notes
    -----
    MediaPipe depth is relative. Fusion favors oblique source views up to
    60 degrees of absolute yaw and gives views at or beyond 80 degrees zero
    depth weight. With one view or zero total weight, depth comes from the
    reference view. The transferred expression follows the source landmarks.

    Changes in expression or pose can stretch target pixels near the eyes,
    lips, and self-occluded regions. The occlusion mask protects original
    target positions. Reprojection and warp can still sample occluder colors
    into neighboring areas.

    Examples
    --------
    Use the composite as img2img input and derive a map from the same image.

    .. code-block:: python

        geometry = MediaPipeFaceReprojection(
            name='face_geometry',
            spec={
                'model': {'face_landmarker_task': '/models/face_landmarker.task'},
                'debug': {'save_debug': True},
            },
        )
        depth_map = ImgAuxMap(name='face_depth', spec={'processor': 'depth_midas'})

        target >> geometry >> img2img
        source_views >> geometry.source()
        foreground_mask >> geometry.occlusion()
        geometry >> depth_map
    """

    spec: SpecInput = field(default_factory=dict)

    def source(self) -> AttachmentSink:
        """
        Declare the attachment supplying the facial shape and expression.

        Supply one image or several views of the same person through a single
        upstream payload. The view with the smallest absolute yaw supplies X/Y
        facial proportions. Additional views contribute relative depth where
        their yaw gives them positive weight. The default DAG input supplies
        the target image and its pose, framing, and RGB pixels.

        Examples
        --------
        Connect the target and an image provider that returns the source views.

        .. code-block:: python

            target_image >> geometry
            source_images >> geometry.source()

        Use one ``FileImage`` with a list of paths to supply several views.

        .. code-block:: python

            source_views = FileImage(
                name='face_references',
                path=['front.png', 'oblique.png'],
            )
            source_views >> geometry.source()

        Returns
        -------
        AttachmentSink
            Sink bound to the ``source`` input. The node resolves paths from
            ``image``, ``images``, or ``path`` and records detection failures
            per view.
        """
        return AttachmentSink(name=f'source:{self.id}', target=self, input_id='source')

    def occlusion(self) -> AttachmentSink:
        """
        Declare the target-space mask protecting foreground objects.

        Connect one mask under ``image`` or ``path`` with the same framing as
        the target image. The node resizes it with nearest neighbor when needed.
        Warp rays are blocked when the mask value at their eroded insertion
        endpoint exceeds ``params.occlusion_threshold``. After feathering the
        new face, the node restores the unwarped target as a separate layer
        using the original, continuous mask values as alpha.

        Returns
        -------
        AttachmentSink
            Sink bound to the ``occlusion`` input.

        Notes
        -----
        The mask protects pixels at their original positions in the composite.
        The warp and RGB reprojection can still sample occluder colors elsewhere.
        """
        return AttachmentSink(
            name=f'occlusion:{self.id}', target=self, input_id='occlusion',
        )

    def run(
        self,
        output_dir: str | Path,
        input: dict[str, dict] | None = None,
    ) -> dict:
        # 1. Resolve the inputs and load the target and optional protection mask.
        cfg = _read_cfg(resolve_spec(self.spec), node_id=self.id)
        target_path = resolve_single_image_path(
            node_id=self.id, path=None, input=input)
        source_paths = resolve_image_paths(
            node_id=self.id, path=None, input=input, input_key='source',
        )

        target_rgb = _load_image_rgb(target_path)

        occlusion_path, occlusion = None, None

        if input is not None and input.get('occlusion') is not None:
            occlusion_path = resolve_single_image_path(
                node_id=self.id, path=None, input=input, input_key='occlusion',
            )
            occlusion = load_face_occlusion(occlusion_path, target_rgb.shape)

        # 2. Detect source and target landmarks with the same cached landmarker.
        landmarker = get_mediapipe_face_landmarker(
            model_asset_path=cfg.face_landmarker_task,
            device=cfg.device,
            output_facial_transformation_matrixes=True,
        )

        source_landmarks, source_yaws, source_rgbs = [], [], []
        usable_paths, rejected_sources = [], []

        for path in source_paths:
            rgb = _load_image_rgb(path)

            try:
                xyz, transform = mp_face_landmarks_xyz_with_transform(
                    img_rgb=rgb, face_landmarker=landmarker,
                )
            except RuntimeError as exc:
                rejected_sources.append(
                    {'image': str(path), 'reason': str(exc)})
                continue

            usable_paths.append(path)
            source_landmarks.append(xyz)
            source_yaws.append(yaw_degrees_from_transform(transform))

            if cfg.save_debug:
                source_rgbs.append(rgb)

        if not source_landmarks:
            raise RuntimeError(
                f"MediaPipeFaceReprojection node '{self.id}': no source face could be detected"
            )

        target_xyz = mp_face_landmarks_xyz(
            img_rgb=target_rgb, face_landmarker=landmarker,
        )
        # 3. Normalize the source views and fuse depth in the frontal frame.
        fused, normalized, base_index, weights = fuse_source_landmarks(
            source_landmarks, source_yaws,
        )
        # 4. Transfer source geometry and reproject target RGB onto its mesh.
        matrix = _estimate_landmark_similarity(fused, target_xyz)
        transferred_xyz = _transform_landmarks(fused, matrix)

        target_mask = face_mesh_mask(target_rgb.shape, target_xyz[:, :2])
        face_rgb, insert_mask = reproject_face_rgb(
            target_rgb, target_xyz, transferred_xyz,
        )
        # 5. Fit the original silhouette under the insertion and blend in RGB.
        face_span = float(max(
            np.ptp(target_xyz[:, :2], axis=0).max(),
            np.ptp(transferred_xyz[:, :2], axis=0).max(),
        ))
        feather_radius = max(
            MIN_FEATHER_RADIUS_PX, int(
                round(face_span * FEATHER_RADIUS_FRACTION)),
        )

        # Coincident silhouettes already cover the original face everywhere.
        warped_rgb, displacement, warp = target_rgb, None, {}

        if not np.array_equal(target_mask, insert_mask) or not target_mask.any():
            blocked = None if occlusion is None else occlusion > cfg.occlusion_threshold
            warped_rgb, displacement, warp = warp_face_background(
                target_rgb, target_mask, insert_mask,
                face_span=face_span,
                erosion_radius=INSERT_EROSION_RADIUS_PX,
                occlusion_mask=blocked,
                collect_diagnostics=cfg.save_debug,
            )

        composed, alpha = composite_face(
            warped_rgb, face_rgb, insert_mask, feather_radius=feather_radius,
        )
        composed = restore_face_occlusion(target_rgb, composed, occlusion)

        # 6. Save the RGB composite and assemble its output payload.
        out_path = make_node_output_path(
            out_dir=output_dir, node_id=self.id, ext='png')

        Image.fromarray(composed).save(out_path)

        source_views = [
            {
                'image': str(path), 'yaw_degrees': yaw, 'depth_weight': weight,
                'is_base': i == base_index,
            }
            for i, (path, yaw, weight) in enumerate(
                zip(usable_paths, source_yaws, weights),
            )
        ]
        out = {
            'ok': True,
            'node': self.op,
            'id': self.id,
            'image': str(out_path),
            'composite': str(out_path),
            'output_kind': 'face_geometry_composite',
            'source_images': [str(path) for path in usable_paths],
            'rejected_source_images': rejected_sources,
            'target_image': str(target_path),
            'transform': matrix.tolist(),
            'source_views': source_views,
            'model': {
                'face_landmarker_task': cfg.face_landmarker_task,
                'device': cfg.device,
            },
            'composition': {
                'erosion_radius': INSERT_EROSION_RADIUS_PX,
                'feather_radius': feather_radius,
            },
            'params': {'occlusion_threshold': cfg.occlusion_threshold},
            **({'occlusion_image': str(occlusion_path)} if occlusion_path else {}),
        }

        # 7. Save optional diagnostics and persist the JSON sidecar.
        if cfg.save_debug:
            debug_dir = out_path.with_name(out_path.stem + '_debug')
            debug_dir.mkdir(parents=True, exist_ok=True)

            def save_image(name: str, image: np.ndarray) -> str:
                path = debug_dir / f'{name}.png'
                Image.fromarray(image).save(path)
                return str(path)

            base_canvas = np.zeros_like(source_rgbs[base_index])

            for i, (rgb, xyz, aligned) in enumerate(
                zip(source_rgbs, source_landmarks, normalized),
            ):
                source_views[i].update({
                    'debug_image': save_image(
                        f'source_{i + 1}',
                        _draw_landmarks(rgb, xyz[:, :2], color=(255, 255, 0)),
                    ),
                    'debug_normalized': save_image(
                        f'source_{i + 1}_norm',
                        _draw_landmarks(
                            base_canvas, aligned[:, :2], color=(255, 255, 255),
                        ),
                    ),
                })

            out['debug'] = {
                'debug_directory': str(debug_dir),
                'target_landmarks': save_image(
                    'target',
                    _draw_landmarks(
                        target_rgb, target_xyz[:, :2], color=(0, 255, 255)),
                ),
                'fused_source': save_image(
                    'source_result',
                    _draw_landmarks(
                        base_canvas, fused[:, :2], color=(255, 255, 255)),
                ),
                'geometry_alignment': save_image(
                    'geometry_alignment', draw_geometry_alignment(
                        target_rgb, target_xyz[:, :2], transferred_xyz[:, :2],
                        target_mask, insert_mask,
                    ),
                ),
                'face_rgb': save_image('face_rgb', face_rgb),
                'warped_background': save_image('warped_background', warped_rgb),
                'target_mask': save_image(
                    'target_mask', target_mask.astype(np.uint8) * 255,
                ),
                'insert_mask': save_image(
                    'insert_mask', insert_mask.astype(np.uint8) * 255,
                ),
                'blend_alpha': save_image(
                    'blend_alpha', np.rint(alpha * 255).astype(np.uint8),
                ),
                'warp': warp,
                'geometry_comparison': compare_face_masks(target_mask, insert_mask),
            }

            if occlusion is not None:
                out['debug']['occlusion_mask'] = save_image(
                    'occlusion_mask', np.rint(
                        occlusion * 255).astype(np.uint8),
                )

            if displacement is not None:
                out['debug']['warp_displacement'] = save_image(
                    'warp_displacement', np.rint(
                        displacement /
                        max(float(displacement.max()), 1e-6) * 255,
                    ).astype(np.uint8),
                )

        out['metadata'] = str(write_json_sidecar(out_path, out))

        return out
