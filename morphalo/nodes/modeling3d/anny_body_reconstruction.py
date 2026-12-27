from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Union

import numpy as np
import torch
from PIL import Image

from morphalo.cache.models import (get_anny_keypoints_regressor, get_anny_model,
                                   get_mediapipe_pose_landmarker,
                                   get_sapiens2_pointmap_estimator, get_yolo)
from morphalo.core.cuda_mem import CudaPostRunMixin
from morphalo.core.paths import make_node_output_path
from morphalo.dag import NodeRef
from morphalo.nodes.common.config_resolve import (SpecInput, resolve_dtype,
                                                  resolve_spec)
from morphalo.nodes.common.device import is_cuda_device
from morphalo.nodes.common.io import load_init_image, write_json_sidecar
from morphalo.nodes.modeling3d.utils.anny_alignment import align_surfaces
from morphalo.nodes.modeling3d.utils.anny_body_fitting import (
    calibrate_raw_skeleton, estimate_initial_camera, estimate_initial_pose,
    estimate_pointmap_camera, fit_body, prepare_raw_skeleton, project_vertices)
from morphalo.nodes.modeling3d.utils.anny_model import AnnyAnthropometry, AnnyBody
from morphalo.nodes.modeling3d.utils.anny_skeleton_fitting import (
    fit_skeleton, refine_skeleton_depth)
from morphalo.nodes.modeling3d.utils.pointmap_pyramid import (
    build_pointmap_pyramid, sample_pointmap)
from morphalo.nodes.modeling3d.utils.voxel_visibility import (
    estimate_visibility_grid, select_visible_vertices)
from morphalo.nodes.preprocess.utils.geometry import expand_clip_bbox
from morphalo.nodes.preprocess.utils.sapiens2_seg import (
    SAPIENS2_CLASSES, move_inputs_to_device, predict_segments)
from morphalo.nodes.sdxl_resolve import resolve_image_paths
from morphalo.nodes.vision.human import (PoseLandmarksResult,
                                         mp_pose_landmarks_full,
                                         person_bboxes_xyxy,
                                         select_person_bbox_xyxy)


if TYPE_CHECKING:
    from anny import Anny


@dataclass
class Config:
    device: str
    dtype: torch.dtype
    segment_model: str
    point_map_model: str
    pose_landmarker_task: str
    yolo_model: Optional[str]
    yolo_confidence: float
    yolo_expansion: float
    outputs: list[OutputParams]
    save_debug: bool = False


@dataclass
class OutputParams:
    channel: Literal['anthropometry', 'pose', 'camera']
    changes: Optional[dict[str, Any]] = None


def _read_output(o: dict | str, node_id: str) -> OutputParams:
    changes = None

    if isinstance(o, str):
        channel = o
    elif isinstance(o, dict):
        channel = o.get('channel')
        changes = o.get('changes')
    else:
        raise ValueError(
            f"'{node_id}': each entry in 'params.outputs' "
            f"must be a string or a dictionary, got {type(o).__name__}."
        )

    if channel not in ('anthropometry', 'pose', 'camera'):
        raise ValueError(
            f"'{node_id}': invalid output channel {channel!r}. "
            "Expected 'anthropometry', 'pose' or 'camera'."
        )

    if changes is not None:
        if not isinstance(changes, dict):
            raise ValueError(
                f"'{node_id}': {channel}.changes must be a dictionary.")
        if channel != 'camera':
            groups = {'rotations'} if channel == 'pose' else {
                'phenotypes', 'local_changes'}
            for group, values in changes.items():
                if group not in groups or not isinstance(values, dict):
                    raise ValueError(
                        f"'{node_id}': invalid {channel}.changes.{group}.")

    return OutputParams(
        channel=channel,
        changes=changes,
    )


def _read_cfg(spec: dict, node_id: str) -> Config:
    model = spec.get('model', {})
    params = spec.get('params', {})

    # Model
    device = str(model.get('device', 'cuda'))
    dtype = resolve_dtype(str(model.get('dtype', 'bfloat16')))

    segment_model = str(
        model.get('segment_model', 'facebook/sapiens2-seg-0.4b')
    )
    point_map_model = str(
        model.get('point_map_model', 'facebook/sapiens2-pointmap-0.4b')
    )

    pose_landmarker_task = model.get('pose_landmarker_task')

    if not pose_landmarker_task:
        raise ValueError(
            f"'{node_id}': 'model.pose_landmarker_task' is required")

    pose_landmarker_task = str(pose_landmarker_task)

    yolo_model_raw = model.get('yolo_model', 'yolov8n.pt')
    yolo_model = None if yolo_model_raw is None else str(yolo_model_raw)

    # Params
    yolo_confidence = float(params.get('yolo_confidence', 0.35))
    yolo_expansion = float(params.get('yolo_expansion', 0.35))

    # Outputs
    outputs_raw = params.get('outputs')

    if not isinstance(outputs_raw, list) or not outputs_raw:
        raise ValueError(
            f"'{node_id}': 'params.outputs' must be a non-empty list."
        )

    outputs = [
        _read_output(o, node_id=node_id) for o in outputs_raw
    ]

    channels = [o.channel for o in outputs]

    if len(channels) != len(set(channels)):
        raise ValueError(
            f"'{node_id}': duplicate output channels are not allowed."
        )

    debug = spec.get('debug', {})
    if not isinstance(debug, dict):
        raise ValueError(f"'{node_id}': debug must be an object")

    return Config(
        save_debug=bool(debug.get('save_debug', False)),
        device=device,
        dtype=dtype,
        segment_model=segment_model,
        point_map_model=point_map_model,
        pose_landmarker_task=pose_landmarker_task,
        yolo_model=yolo_model,
        yolo_confidence=yolo_confidence,
        yolo_expansion=yolo_expansion,
        outputs=outputs,
    )


def _extract_subject_landmarks(
    img_rgb: np.ndarray,
    *,
    cfg: Config,
    node_id: str,
) -> tuple[tuple[int, int, int, int], np.ndarray, PoseLandmarksResult]:
    """
    Locate the primary human subject and extract skeletal pose landmarks.

    When YOLO detection is enabled, the largest detected person bounding
    box is expanded by a configurable margin and clipped to the original
    image boundaries.

    The resulting region is used as the input for MediaPipe Pose,
    increasing the relative resolution of the subject and reducing
    interference from surrounding image content.

    When YOLO detection is disabled, the entire image is used as the
    subject search region.

    Parameters
    ----------
    img_rgb : np.ndarray
        Original RGB image with shape (H, W, 3) and dtype uint8.
    cfg : Config
        Node configuration defining the YOLO checkpoint, detection
        confidence, bounding box expansion, MediaPipe pose landmarker
        task and execution device.
    node_id : str
        Node identifier used for diagnostic and error messages.

    Returns
    -------
    bbox : tuple of int
        Expanded subject bounding box in original image coordinates,
        expressed as (x1, y1, x2, y2), with exclusive upper bounds.
    crop_rgb : np.ndarray
        Contiguous RGB image containing the selected subject region.
        The same crop can be reused for semantic segmentation and
        pointmap estimation to preserve spatial correspondence between
        the different observations.
    landmarks : PoseLandmarksResult
        MediaPipe skeletal landmarks, including image-space coordinates,
        relative depth, world-space coordinates, visibility, presence
        and landmark validity information.

        Image-space coordinates are expressed relative to the extracted
        crop. World-space coordinates retain their original MediaPipe
        reference system.

    Notes
    -----
    All subsequent image-space observations should use the same crop
    coordinate system during fitting.

    To recover original image coordinates, add the bounding box origin
    (x1, y1) to the valid image-space landmark coordinates.

    Relative depth and world-space coordinates must not receive the
    bounding box translation.

    The bounding box is retained to allow subsequent camera parameters
    and projected geometry to be expressed in the original image frame.
    """
    import cv2

    h, w = img_rgb.shape[:2]

    # Resolve the subject search region.
    if cfg.yolo_model is None:
        bbox = (0, 0, w, h)
    else:
        yolo = get_yolo(
            model_name=cfg.yolo_model,
            device=cfg.device,
        )

        # Ultralytics expects NumPy images in BGR order.
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        result = yolo.predict(
            img_bgr,
            classes=[0],
            conf=cfg.yolo_confidence,
            device=cfg.device,
            verbose=False,
        )[0]

        person_boxes = person_bboxes_xyxy(result, node_id)

        x1, y1, x2, y2 = select_person_bbox_xyxy(
            person_boxes,
            pose_xy=None,
        )

        bbox = expand_clip_bbox(
            x1,
            y1,
            x2,
            y2,
            w,
            h,
            cfg.yolo_expansion,
        )

    # Extract the common region used by all observation models.
    x1, y1, x2, y2 = bbox

    crop_rgb = np.ascontiguousarray(
        img_rgb[y1:y2, x1:x2, :]
    )

    # Estimate skeletal landmarks in crop-local coordinates.
    pose_landmarker = get_mediapipe_pose_landmarker(
        model_asset_path=cfg.pose_landmarker_task,
        device=cfg.device,
    )

    landmarks = mp_pose_landmarks_full(
        crop_rgb,
        pose_landmarker,
        min_visibility=0.35,
        min_presence=0.35,
    )

    return bbox, crop_rgb, landmarks


def _extract_surface_observations(
    crop_rgb: np.ndarray,
    *,
    cfg: Config,
    node_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract the observed subject silhouette and visible 3D surface.

    Both semantic segmentation and pointmap estimation operate on the
    same RGB crop used for MediaPipe landmark extraction, preserving
    spatial correspondence between all image-space observations.

    Semantic segmentation identifies the foreground region occupied
    by the subject, including visible clothing and accessories.

    Pointmap estimation associates each image pixel with a predicted
    three-dimensional surface position in the coordinate system of
    the underlying Sapiens2 model.

    Parameters
    ----------
    crop_rgb : np.ndarray
        RGB subject crop with shape (H, W, 3) and dtype uint8.
    cfg : Config
        Node configuration defining the segmentation and pointmap
        checkpoints, execution device and inference precision.
    node_id : str
        Node identifier used for diagnostic and error messages.

    Returns
    -------
    subject_mask : np.ndarray
        Boolean array of shape (H, W). True values identify pixels
        classified as belonging to the foreground subject.

    pointmap : np.ndarray
        Floating-point array of shape (H, W, 3) containing predicted
        XYZ surface coordinates for each pixel.

        Coordinates outside the subject mask must be excluded from
        subsequent surface fitting.

    Notes
    -----
    The pointmap represents only the surface visible from the original
    observation viewpoint. It contains no direct information about
    occluded or rear-facing anatomical surfaces.

    The predicted XYZ coordinates retain the native Sapiens2 coordinate
    convention. Geometric alignment with the Anny skeleton and camera
    coordinate system is performed separately.

    Gradient tracking is disabled during observation extraction because
    the resulting measurements remain constant throughout fitting.
    """
    image = Image.fromarray(crop_rgb)

    h, w = crop_rgb.shape[:2]

    # Estimate semantic labels at the original crop resolution.
    segments, _ = predict_segments(
        image,
        model_id=cfg.segment_model,
        device=cfg.device,
        dtype=cfg.dtype,
        error_prefix='AnnyBodyReconstruction',
    )

    # Retain all foreground classes regardless of their anatomical
    # or clothing-related semantic classification.
    subject_mask = segments != SAPIENS2_CLASSES['background']

    if not np.any(subject_mask):
        raise RuntimeError(
            f"'{node_id}': Sapiens2 returned an empty subject mask."
        )

    # Load the pointmap processor and estimation model.
    processor, model = get_sapiens2_pointmap_estimator(
        model_id=cfg.point_map_model,
        device=cfg.device,
        dtype=torch.float32,
    )

    model_dtype = next(model.parameters()).dtype

    inputs = processor(
        images=image,
        return_tensors='pt',
    )

    inputs = move_inputs_to_device(
        dict(inputs),
        device=cfg.device,
        dtype=model_dtype,
    )

    with torch.inference_mode():
        outputs = model(**inputs)

        # Remove preprocessing padding and restore the original crop
        # resolution. The processor also applies the predicted metric
        # scale when available.
        result = processor.post_process_pointmap_estimation(
            outputs,
            source_sizes=[(h, w)],
        )[0]

        # Convert channel-first XYZ coordinates into a pixel-indexed
        # representation so that pointmap[y, x] returns an XYZ vector.
        pointmap = (
            result['pointmap']
            .permute(1, 2, 0)
            .float()
            .cpu()
            .numpy()
        )

    if pointmap.shape != (h, w, 3):
        raise RuntimeError(
            f"'{node_id}': unexpected pointmap shape "
            f"{pointmap.shape}, expected {(h, w, 3)}."
        )

    return subject_mask, pointmap


def _reconstruct_body(
    model: Anny,
    initial_body: AnnyBody,
    pointmap: np.ndarray,
    subject_mask: np.ndarray,
    *,
    bbox: tuple[int, int, int, int],
    landmarks: PoseLandmarksResult,
    anny_to_mp_scale: float,
    debug_view: dict | None = None,
) -> AnnyBody:
    """
    Prepare fixed geometric observations and fit one initialized mannequin.

    Parameters
    ----------
    model : Anny
        Cached rig used to estimate the initial skeleton and pose.
    initial_body : AnnyBody
        Landmark-based initialization with full-frame camera intrinsics.
    pointmap : np.ndarray
        Crop-indexed XYZ samples (H, W, 3). Camera axes match Anny projection.
        The uniform conversion to mesh units is estimated here.
    subject_mask : np.ndarray
        Foreground mask (H, W) registered to the same image crop.

    bbox : tuple of int
        Exclusive bounds of the observed crop in the original frame.
    landmarks, anny_to_mp_scale : PoseLandmarksResult, float
        Paired pose observations and world units per Anny unit.
    debug_view : dict, optional
        Optional output dictionary. Its initial entry receives the
        projected geometry used for the first visibility selection.

    Returns
    -------
    AnnyBody
        Refined anthropometry, local pose and camera placement.

    Notes
    -----
    Visibility uses the original image frame throughout optimization.
    The crop only selects observed pixels. Its offset must never be
    added to the three-dimensional point coordinates.
    """
    # The analytic pose seeds the differentiable fit. Only the resulting
    # body and calibrated camera are passed to surface optimization.
    regressor = get_anny_keypoints_regressor(
        device=str(model.device), dtype=model.dtype,
    )
    initial_body = fit_skeleton(
        model, regressor,
        initial_body,
        landmarks,
        bbox=bbox,
        anny_to_mp_scale=anny_to_mp_scale,
        diagnostics=debug_view.setdefault('skeleton', {})
        if debug_view is not None
        else None,
    )
    camera = initial_body.camera

    with torch.no_grad():
        output = model(**initial_body.to_model_kwargs(model))
        root = output['bone_poses'][0, model.bone_labels.index('root'), :3, 3]

        xyz, uv = project_vertices(output['vertices'][0], root, camera)

        # The torso limits depth matching to the same anatomical region.
        # Both sets of rays already use the observation intrinsics.
        alignment = align_surfaces(
            xyz.cpu().numpy(), uv.cpu().numpy(),
            model.get_triangular_faces().cpu().numpy(), pointmap, subject_mask,
            initial_camera=camera, bbox=bbox,
            torso_xy=landmarks.xy[[11, 12, 24, 23]],
        )

        if debug_view is not None:
            debug_view['alignment'] = alignment
            debug_view['preliminary_uv'] = uv.cpu().numpy()

        camera = alignment.camera
        initial_body = replace(initial_body, camera=camera)
        silhouette = subject_mask.astype(bool)
        subject_mask = (
            silhouette
            & np.isfinite(pointmap).all(2)
            & (pointmap[..., 2] > 0)
        )
        pointmap = pointmap * alignment.scale

    # Only now do the measured depths share the rig's distance units.
    # Preserve the registration projection for the alignment-region debug.
    initial_body = refine_skeleton_depth(
        model, regressor, initial_body, landmarks, bbox=bbox,
        depth=pointmap[..., 2], mask=subject_mask,
        diagnostics=debug_view['skeleton'] if debug_view is not None else None,
    )
    camera = initial_body.camera

    # Rebuild both the visibility grid and the debug mesh from the pose
    # actually passed to fit_body, including the accepted root translation.
    with torch.no_grad():
        output = model(**initial_body.to_model_kwargs(model))
        root = output['bone_poses'][0, model.bone_labels.index('root'), :3, 3]
        xyz, uv = project_vertices(output['vertices'][0], root, camera)
        depth = xyz[:, 2]

        # Calibrate once. Front-layer membership changes at every iteration.
        grid = estimate_visibility_grid(
            uv, depth, model.get_triangular_faces(),
            image_size=(camera.width, camera.height),
            focal_px=camera.fx,
        )
        visible = select_visible_vertices(uv, depth, grid)
        target_count = int(visible.sum().item())

        if debug_view is not None:
            from .utils.anny_debug import InitialGeometry

            debug_view['initial'] = InitialGeometry.capture(
                xyz, uv, visible, grid,
            )

    if not target_count:
        raise ValueError('The initial mannequin has no visible vertices.')

    # Keep the aligned samples and voxel grid fixed. The surface fit
    # adjusts the mannequin root in camera space, including its depth.
    samples = sample_pointmap(
        pointmap,
        subject_mask,
        target_count=target_count
    )
    pyramid = build_pointmap_pyramid(samples)

    # Rebuild the mesh inside the fitting loop with gradient tracking.
    return fit_body(
        model=model,
        initial_body=initial_body,
        visibility_grid=grid,
        pointmap_pyramid=pyramid,
        silhouette=silhouette, depth=pointmap[..., 2], crop_origin=bbox[:2],
        diagnostics=debug_view.setdefault('surface_levels', [])
        if debug_view is not None else None,
    )


@dataclass
class AnnyBodyReconstruction(CudaPostRunMixin, NodeRef):
    """Fit one body per image and export the requested body parameters.

    The selected output channels are serialized into a PyTorch (.pt)
    artifact. A separate JSON sidecar records the artifact path, input
    images, model configuration and reconstruction parameters.

    Multiple images are interpreted as views of one identity. Only
    anthropometry can be requested in that case, with equal weight
    assigned to each view.

    Set debug.save_debug to True to export seventeen PNGs per input under
    debug.source_views in the sidecar. All use the original image size
    and a yellow outline of the actual crop. The preliminary pose shows
    MediaPipe in magenta and weak observations in orange. The fitted
    pose shows the final Anny skeleton in cyan. A separate fitted view
    preserves the same surface without any skeleton overlay.
    The initial visibility view shows selected vertices in green, possible
    occlusions in red and missing raster depth in orange. Pointmap views
    show relative depth (near is bright) and shaded surface normals.
    The comparison polygon covers the torso after skeletal fitting.
    The 0, 45 and 90 degree alignment views overlay the scaled observation
    in turquoise on the aligned mannequin before optimization.
    The final overlays use the same aligned pointmap at 0, 45 and 90
    degrees. Each debug.source_views.surface_levels entry reports the
    accepted XYZ root translation and the geometric loss components.
    The fitted render, both overlays and the rotated side view precede
    averaging and user changes. No debug images are produced by default.

    Each entry in params.outputs accepts a channel name or a dictionary
    with channel and optional changes. Edits apply once after fitting and
    multi-view averaging. Unspecified parameters retain their fitted values.
    Each operation contains exactly one key, set or adjust.

    - anthropometry: phenotypes and local_changes map coefficient names
      to operations. Adjust moves a fraction in [-1, 1] of the remaining
      distance toward the lower or upper bound. See AnnyAnthropometry.modified.
    - pose: rotations maps bone labels to rotation vectors in radians.
      Adjust composes a rotation in the currently posed bone frame.
      Quote dotted bone labels such as 'upperarm01.L' in HOCON.
    - camera: fx, fy, cx and cy use pixels. Translation uses the root
      position in camera axes and mesh units. Adjust adds a signed offset.

    Examples
    --------
    Valid entries for params.outputs include:

    >>> outputs = [
    ...     {'channel': 'anthropometry', 'changes': {
    ...         'phenotypes': {'muscle': {'adjust': 0.2}}}},
    ...     {'channel': 'pose', 'changes': {
    ...         'rotations': {'root': {'set': [0., 0., 0.]}}}},
    ...     {'channel': 'camera', 'changes': {
    ...         'translation': {'adjust': [0., 0., 0.1]}}},
    ... ]
    """

    path: Union[str, Path, List[Union[str, Path]]] = None
    spec: SpecInput = field(default_factory=dict)

    @property
    def uses_cuda(self) -> bool:
        spec = resolve_spec(self.spec)
        return is_cuda_device(spec.get('model', {}).get('device', 'cuda'))

    def run(self, output_dir, input: Optional[Dict[str, Dict]] = None) -> Dict[str, Any]:
        spec = resolve_spec(self.spec)

        node_id = self.id
        cfg = _read_cfg(spec, node_id=node_id)

        paths = resolve_image_paths(
            node_id=self.id,
            path=self.path,
            input=input
        )

        if len(paths) > 1:
            for o in cfg.outputs:
                if o.channel != 'anthropometry':
                    raise ValueError(
                        f"'{node_id}': only 'anthropometry' channel allows multi image input."
                    )

        # Load the Anny model shared across all input images.
        anny_model = get_anny_model(
            device=cfg.device,
            dtype=torch.float32,
        )

        # Calibrate the skeletal response once for all input images.
        calibration = calibrate_raw_skeleton(anny_model)

        out_path = make_node_output_path(
            out_dir=Path(output_dir),
            node_id=self.id,
            ext='pt',
        )

        debug_views = []

        if cfg.save_debug:
            debug_dir = out_path.with_name(out_path.stem + '_debug')
            debug_dir.mkdir(parents=True, exist_ok=True)

        fitted_bodies = []

        for index, path in enumerate(paths, start=1):
            image = load_init_image(
                path,
                apply_exif_orientation=True,
            )

            img_rgb = np.asarray(image)

            bbox, crop_rgb, landmarks = _extract_subject_landmarks(
                img_rgb,
                cfg=cfg,
                node_id=node_id,
            )

            # Estimate initial anthropometric proportions from landmarks.
            initial_anthropometry, anny_to_mp_scale = prepare_raw_skeleton(
                landmarks,
                calibration,
            )

            # # Experimental fixed gender for morphological fitting.
            # initial_anthropometry = initial_anthropometry.modified(
            #     phenotypes={
            #         'gender': {'set': 0.0},
            #     },
            # )


            # Rebuild the unposed skeleton after adjusting its proportions.
            # Both local bone axes and joint positions may have changed.
            with torch.no_grad():
                neutral = anny_model(
                    **initial_anthropometry.to_model_kwargs()
                )

                rest_bone_poses = neutral['rest_bone_poses']
                neutral_bone_poses = (
                    neutral['bone_poses'][0]
                    .cpu()
                    .numpy()
                )

                del neutral

            # Estimate local rotations using the adjusted skeleton.
            initial_pose = estimate_initial_pose(
                model=anny_model,
                landmarks=landmarks,
                neutral_bone_poses=neutral_bone_poses,
            )

            # Locate the hip midpoint relative to the posed root without
            # evaluating the skinned mesh again.
            with torch.no_grad():
                _, posed = anny_model.get_bone_transforms(
                    initial_pose.to_pose_parameters(
                        anny_model), rest_bone_poses,
                )
                labels = anny_model.bone_labels
                hips = [labels.index(f'upperleg01.{side}')
                        for side in ('L', 'R')]
                heads = posed[0, :, :3, 3]
                offset = heads[hips].mean(0) - heads[labels.index('root')]

            # Extract the observed silhouette and visible 3D surface.
            subject_mask, pointmap = _extract_surface_observations(
                crop_rgb,
                cfg=cfg,
                node_id=node_id,
            )

            intrinsics = estimate_pointmap_camera(
                pointmap, subject_mask, image_size=image.size, bbox=bbox,
            )
            initial_camera = estimate_initial_camera(
                landmarks,
                intrinsics=intrinsics,
                image_size=image.size,
                bbox=bbox,
                anny_to_mp_scale=anny_to_mp_scale,
                root_to_hips=offset.cpu().numpy(),
            )
            initial_body = AnnyBody(
                anthropometry=initial_anthropometry,
                pose=initial_pose,
                camera=initial_camera
            )

            debug_view = {} if cfg.save_debug else None

            fitted_bodies.append(_reconstruct_body(
                model=anny_model,
                initial_body=initial_body,
                pointmap=pointmap,
                subject_mask=subject_mask,
                bbox=bbox,
                landmarks=landmarks,
                anny_to_mp_scale=anny_to_mp_scale,
                debug_view=debug_view,
            ))

            if debug_view is not None:
                from .utils.anny_debug import save_source_debug

                files = save_source_debug(
                    directory=debug_dir,
                    prefix=f'source_{index}',
                    rgb=img_rgb,
                    bbox=bbox,
                    landmarks=landmarks,
                    pointmap=pointmap,
                    mask=subject_mask,
                    initial=debug_view['initial'],
                    alignment=debug_view['alignment'],
                    preliminary_uv=debug_view['preliminary_uv'],
                    fitted=fitted_bodies[-1],
                    model=anny_model,
                )
                # Retain paths only. Release image arrays between views.
                debug_views.append({
                    'image': str(path),
                    'bbox': list(map(int, bbox)),
                    'skeleton': debug_view['skeleton'],
                    'surface_levels': debug_view['surface_levels'],
                    'alignment': debug_view['alignment'].diagnostics,
                    'debug': files,
                })
                del debug_view

        # Average the observed identity first. Corrections belong to the
        # exported channel and must never feed back into the fitting loop.
        channels = {}
        for output in cfg.outputs:
            name = output.channel
            channel = getattr(fitted_bodies[0], name)

            if len(fitted_bodies) > 1:
                # The input validation above permits only anthropometry here.
                shapes = [body.anthropometry.to_dict()
                          for body in fitted_bodies]
                channel = AnnyAnthropometry.from_dict({
                    group: {
                        label: float(
                            np.mean([shape[group][label] for shape in shapes]))
                        for label in coefficients
                    }
                    for group, coefficients in shapes[0].items()
                })

            changes = output.changes

            if changes:
                try:
                    if name == 'anthropometry':
                        channel = channel.modified(**changes)
                        channel.validate(anny_model)
                    elif name == 'pose':
                        channel = channel.modified(changes['rotations'])
                        channel.validate(anny_model)
                    else:
                        channel = channel.modified(changes)
                except ValueError as exc:
                    raise ValueError(
                        f"'{node_id}': invalid {name}.changes: {exc}"
                    ) from exc

            channels[name] = channel.to_dict()

        torch.save(channels, out_path)

        out = {
            'ok': True,
            'node': self.op,
            'id': node_id,
            'body_params': str(out_path),
            'model': {
                'device': cfg.device,
                'dtype': str(cfg.dtype),
                'segment_model': cfg.segment_model,
                'point_map_model': cfg.point_map_model,
                'pose_landmarker_task': cfg.pose_landmarker_task,
                'yolo_model': cfg.yolo_model,
            },
            'params': {
                'yolo_confidence': cfg.yolo_confidence,
                'yolo_expansion': cfg.yolo_expansion,
                'outputs': [
                    {
                        'channel': o.channel,
                        **({'changes': o.changes} if o.changes is not None else {})
                    }
                    for o in cfg.outputs
                ]
            }
        }

        if len(paths) > 1:
            out['images'] = [str(p) for p in paths]
        else:
            out['image'] = str(paths[0])

        if cfg.save_debug:
            out['debug'] = {
                'debug_directory': str(debug_dir),
                'source_views': debug_views,
            }

        meta_path = write_json_sidecar(out_path, out)
        out['metadata'] = str(meta_path)

        return out
