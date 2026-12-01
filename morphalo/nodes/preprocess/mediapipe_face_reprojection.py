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

    Connect the reference views through :meth:`source` to supply facial
    proportions and expression. The default input supplies the target pose,
    placement, scale, and RGB pixels. Use :meth:`occlusion` to protect pixels
    in the target frame. The RGB composite can feed Img2Img and multiple
    ``ImgAuxMap`` conditioning branches.

    Processing flow
    ---------------
    1. Resolve the target, source views, and optional target-space mask.
       Load the target RGB and resize the protection mask to its frame.
    2. Detect source landmarks and facial transforms with the cached
       Face Landmarker. Derive yaw from each usable source transform and
       record sources skipped after a landmark or transform detection failure.
       Detect the target landmarks with the same landmarker.
    3. Choose the source with the smallest absolute yaw as the reference.
       Align the other views to it with 3D similarity transforms. Use its X/Y
       landmarks and fuse the aligned Z coordinates with yaw-based weights.
    4. Fit a 3D similarity transform from the fused source landmarks to the
       target. Rasterize the original silhouette and reproject target RGB onto
       the transferred triangles. Resolve overlaps by destination depth and
       interpolate displacement across enclosed eye and mouth openings.
    5. When the silhouettes differ, radially warp the target background so the
       original contour fits under the eroded insertion. The optional mask
       blocks rays according to ``params.occlusion_threshold``. Feather the
       face onto the background and restore the original target using the
       mask's continuous alpha.
    6. Save the RGB composite and optional diagnostics, then write the JSON
       sidecar with the transform, input provenance, and compositing settings.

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
                Cache-key label for the shared landmarker. Defaults to
                ``'cpu'``. Inference uses MediaPipe's default delegate.

        ``params`` : dict, optional
            ``occlusion_threshold`` : float, optional
                Threshold in ``[0, 1]`` for blocking radial warp rays. A ray is
                blocked when the protection value at its eroded insertion
                endpoint strictly exceeds the threshold. The default of 0
                blocks any positive sample, and 1 allows every ray. The
                final RGB blend uses the original grayscale alpha.

        ``debug`` : dict, optional
            ``save_debug`` : bool, optional
                Save landmark overlays, normalized and fused source landmarks,
                masks, and compositing intermediates. Include background warp
                diagnostics when available. Defaults to ``False``.

    Inputs
    ------
    default : dict
        One target image under ``image``, ``images``, or ``path``, connected
        with ``target >> geometry``. It supplies the destination pose and
        all RGB pixels for the composite.
    source : dict
        One upstream payload with one or more views of the same person under
        ``image``, ``images``, or ``path``, connected with
        ``references >> geometry.source()``. Views without usable landmarks
        or a usable facial transform are recorded and skipped. At least one
        usable source view is required.
    occlusion : dict, optional
        One mask image under ``image``, ``images``, or ``path``, connected
        with ``mask_provider >> geometry.occlusion()``. Use the target framing.
        A different image size is resized with nearest-neighbor sampling.
        White restores original target pixels, black allows the reconstruction,
        and gray blends the two proportionally.

    Outputs
    -------
    dict
        RGB composite and metadata for the geometry transfer. The payload
        is also written to a JSON sidecar.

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
            Each usable view's ``image``, ``yaw_degrees``, relative
            ``depth_weight`` before normalization, and ``is_base`` flag.
            Debug mode adds ``debug_image`` and ``debug_normalized``.
        ``transform`` : list[list[float]]
            Homogeneous ``(4, 4)`` matrix mapping fused source landmarks into
            the target frame with rotation, uniform scale, and translation.
        ``composition`` : dict
            Configured ``erosion_radius`` for the insertion during background
            warping and applied ``feather_radius``, both in pixels.
        ``model`` / ``params`` : dict
            Resolved landmarker settings and occlusion threshold.
        ``debug`` : dict, optional
            Present when ``debug.save_debug`` is enabled. Includes paths to the
            target and fused landmark overlays, geometry alignment, reprojected
            RGB face, warped background, the two silhouettes, and blend alpha.
            Also includes ``geometry_comparison`` and ``warp`` statistics,
            with ``warp`` empty when the warp is skipped. Includes
            ``occlusion_mask`` for a supplied mask and ``warp_displacement``
            when a displacement field is available.
        ``metadata`` : str
            Path to the JSON sidecar, added to the returned payload after writing.

    Notes
    -----
    MediaPipe depth is relative. Fusion favors oblique source views up to
    60 degrees of absolute yaw and gives views at or beyond 80 degrees zero
    depth weight. With one view or zero total weight, depth comes from the
    reference view. Ties in absolute yaw select the earliest usable view.
    The transferred expression follows the source landmarks.

    Changes in expression or pose can stretch target pixels near the eyes,
    lips, and self-occluded regions. The occlusion mask applies to radial
    warp directions and final compositing in the target frame. RGB sampling
    during reprojection and warping can carry occluder colors into neighboring
    unprotected areas.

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
        their yaw gives them positive weight after 3D alignment to that view.
        The default DAG input supplies the target image and its pose,
        framing, and RGB pixels.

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
            ``image``, ``images``, or ``path`` and records views whose
            landmarks or facial transform could not be detected.
        """
        return AttachmentSink(name=f'source:{self.id}', target=self, input_id='source')

    def occlusion(self) -> AttachmentSink:
        """
        Declare the target-space mask protecting foreground objects.

        Connect one mask under ``image``, ``images``, or ``path`` with the
        same framing as the target image. The node resizes it with nearest
        neighbor when needed. White restores the original pixel, black
        keeps the composite, and gray blends the two.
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

        Examples
        --------
        Attach an upstream grayscale mask.

        .. code-block:: python

            foreground_mask >> geometry.occlusion()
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
