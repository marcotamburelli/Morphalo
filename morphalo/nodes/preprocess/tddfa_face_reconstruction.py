from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from morphalo.cache.models import (
    get_face_reconstruction_model, get_mediapipe_face_landmarker,
)
from morphalo.core.cuda_mem import CudaPostRunMixin
from morphalo.core.paths import make_node_output_path
from morphalo.dag import AttachmentSink, NodeRef
from morphalo.nodes.common.config_resolve import SpecInput, resolve_spec
from morphalo.nodes.common.cuda_stat import cuda_mem_stats, cuda_prerun, cuda_sync
from morphalo.nodes.common.device import is_cuda_device
from morphalo.nodes.common.io import write_json_sidecar
from morphalo.nodes.preprocess.utils.face_color import (
    apply_skin_chroma, blend_albedo_chroma, estimate_skin_chroma,
)
from morphalo.nodes.preprocess.utils.face_compositing import (
    load_face_occlusion, read_occlusion_threshold,
)
from morphalo.nodes.preprocess.utils.tddfa_geometry import (
    AlignedFace, align_reconstruction_face, apply_jaw_prior, compose_reconstructed_face,
    fit_jaw_prior, match_projected_face_scale, mouth_boundary,
    rasterize_face_correspondence, reconstruction_to_image, render_reconstruction,
    reproject_face_texture, reproject_mouth_opening, transfer_reconstruction_parameters,
)
from morphalo.nodes.preprocess.wiring import (
    FACE_SOURCE_CHANNELS, FaceSourceBundle, FaceSourceRegistry,
)
from morphalo.nodes.sdxl_resolve import resolve_single_image_path
from morphalo.nodes.vision.face_landmarks import mp_face_landmarks_xyz
from morphalo.nodes.rendering.reproject import fill_enclosed_holes
from third_party.tddfa_v3.runtime import COEFFICIENT_SLICES


ASSET_REPOSITORY = 'Zidu-Wang/3DDFA-V3'


@dataclass(frozen=True)
class Config:
    """Resolved model, source-transfer, and diagnostic configuration."""

    device: str
    face_landmarker_task: str
    repo_id: str
    revision: str
    texture: str
    mix_percent: int
    occlusion_threshold: float
    save_debug: bool


def _read_cfg(spec: dict, node_id: str) -> Config:
    """
    Validate the model and reconstruction settings.

    Parameters
    ----------
    spec : dict
        Resolved node specification.
    node_id : str
        Identifier included in configuration errors.

    Returns
    -------
    Config
        Validated model, texture, occlusion, and diagnostic settings.

    Raises
    ------
    ValueError
        If configuration blocks or parameter selection are invalid.
    """
    model, params = spec.get('model', {}), spec.get('params', {})

    if not isinstance(model, dict) or not isinstance(params, dict):
        raise ValueError(f"'{node_id}': model and params must be objects")

    task = model.get('face_landmarker_task')

    if not isinstance(task, str) or not task:
        raise ValueError(f"'{node_id}': model.face_landmarker_task required")

    unknown = params.keys() - {'texture', 'occlusion_threshold'}
    if unknown:
        names = ', '.join(sorted(map(str, unknown)))
        raise ValueError(f"'{node_id}': unsupported params: {names}")

    texture = params.get('texture', 'pixel')
    mix_percent = 0
    if not isinstance(texture, str) or texture not in ('pixel', 'albedo'):
        mixed = (
            re.fullmatch(r'mixed(?::([0-9]{1,3}))?', texture)
            if isinstance(texture, str) else None
        )
        mix_percent = int(mixed[1] or '50') if mixed else 0
        if mixed is None or mix_percent > 100:
            raise ValueError(
                f"'{node_id}': params.texture must be 'pixel', 'albedo', 'mixed', "
                "or 'mixed:<percent>' with an integer from 0 to 100"
            )

    occlusion_threshold = read_occlusion_threshold(params, node_id)

    debug = spec.get('debug', {})

    if not isinstance(debug, dict):
        raise ValueError(f"'{node_id}': debug must be an object")

    device = str(model.get('device', 'cuda'))

    return Config(
        device=device,
        face_landmarker_task=task,
        repo_id=str(model.get('id', ASSET_REPOSITORY)),
        revision=str(model.get('revision', 'main')),
        texture=texture,
        mix_percent=mix_percent,
        occlusion_threshold=occlusion_threshold,
        save_debug=bool(debug.get('save_debug', False)),
    )


def _load_rgb(path: Path) -> np.ndarray:
    """Load a filesystem image as an independent uint8 RGB array."""
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def _save_reconstruction(
    debug_dir: Path,
    prefix: str,
    rgb: np.ndarray,
    alignment: AlignedFace,
    coefficients: np.ndarray,
    decoded: dict,
    triangles: np.ndarray,
    raster: dict,
    mapped: dict,
) -> dict:
    """
    Save one reconstruction's visual and numeric diagnostics without rerendering.

    Crop-space images show the network input, predicted-light color, and neutral
    studio shading. The overlay and mask use the full original image frame so
    alignment can be inspected. The NPZ archive retains coefficients, topology,
    vertex attributes, and coordinate transforms for numerical investigation.
    The caller invokes this helper only when debug output is enabled.

    Parameters
    ----------
    debug_dir : pathlib.Path
        Existing diagnostic directory.
    prefix : str
        Unique source/target/mixed artifact prefix.
    rgb : numpy.ndarray
        Original RGB image onto which the rendered crop is mapped.
    alignment : AlignedFace
        Input crop and original-image transforms.
    coefficients : numpy.ndarray
        Reconstruction parameters with shape ``(257,)``.
    decoded : dict
        Mesh and color data from the cached decoder.
    triangles : numpy.ndarray
        Shared mesh connectivity.
    raster : dict
        Color, neutral-shape, and mask renders in crop coordinates.
    mapped : dict
        Same renders mapped to the original image frame.

    Returns
    -------
    dict
        Diagnostic paths, alignment transforms, and coefficient groups.
    """
    overlay = rgb.copy()
    overlay[mapped['mask']] = np.rint(
        0.3 * rgb[mapped['mask']] + 0.7 * mapped['shape'][mapped['mask']],
    ).astype(np.uint8)
    images = {
        'crop': alignment.rgb,
        'render': raster['shape'],
        'color': raster['color'],
        'overlay': overlay,
        'mask': mapped['mask'].astype(np.uint8) * 255,
    }

    paths = {}

    for name, image in images.items():
        path = debug_dir / f'{prefix}_{name}.png'
        Image.fromarray(image).save(path)
        paths[name] = str(path)

    geometry = debug_dir / f'{prefix}_geometry.npz'
    # Projected vertices use the model's 224-pixel crop coordinates, regardless
    # of raster size. Add homogeneous coordinates to map them back to the image.
    screen = np.column_stack((
        decoded['screen_vertices'],
        np.ones(len(decoded['screen_vertices'])),
    ))
    original_xy = (screen @ alignment.crop_to_image.T)[:, :2]

    np.savez_compressed(
        geometry,
        coefficients=coefficients,
        triangles=triangles,
        canonical_vertices=decoded['canonical_vertices'],
        camera_vertices=decoded['camera_vertices'],
        screen_vertices=decoded['screen_vertices'],
        original_xy=original_xy,
        albedo=decoded['albedo'],
        colors=decoded['colors'],
        image_to_crop=alignment.image_to_crop,
        crop_to_image=alignment.crop_to_image,
    )

    paths['geometry'] = str(geometry)

    return {
        'debug': paths,
        'coefficients': {
            name: coefficients[indices].tolist()
            for name, indices in COEFFICIENT_SLICES.items()
        },
        'alignment': {
            'image_to_crop': alignment.image_to_crop.tolist(),
            'crop_to_image': alignment.crop_to_image.tolist(),
            'landmarks_five': alignment.landmarks.tolist(),
        },
    }


@dataclass
class TDDFAFaceReconstruction(CudaPostRunMixin, NodeRef):
    """
    Reconstruct a target face using independently wired 3DDFA-V3 references.

    The default input supplies the target image. Use ``source.add()`` to assign
    one or more references to identity, expression, skin chroma, or jaw span,
    and :meth:`occlusion` to protect pixels in the target frame.
    Each channel uses only its own references. Identity and expression come
    from the target when their channels have no usable views. The target also
    supplies rotation, translation, albedo, and illumination.

    The 3DDFA-V3 alignment routine uses five points derived from MediaPipe
    landmarks. A ResNet-50 regresses the morphable-model parameters from the
    aligned 224-by-224 RGB crop. Appearance comes from reprojected target
    pixels by default. The other modes use lit target albedo as the full
    render or as a guide for the skin chroma of the reprojected pixels.

    The output is an RGB reconstruction composite. Subsequent nodes can use
    it directly or derive conditioning maps from it.

    Processing flow
    ---------------
    1. Resolve the target, keyed source slots, and optional occlusion mask.
       Merge channel assignments for repeated source paths.
    2. Load the target and any protection mask. Detect and align the largest
       target face, then infer and decode its 3DDFA-V3 coefficients.
    3. Detect one face per distinct source path. Average identity and
       expression independently, collect skin chroma from color references,
       and select the most frontal jaw-span reference if available.
    4. Decode the mixed face using the target and transferred coefficients.
       Apply a jaw-span prior if the reference fit succeeds. Match the
       projected forehead-to-chin length around the mean of the mixed eye
       corners when the length differs from the target by more than 5%.
    5. Build the appearance from reprojected pixels, lit albedo, or both,
       according to ``params.texture``. Apply source skin chroma afterwards
       when a usable sample and visible skin correspondence are available.
       For an open mouth, try expression references in order of pose
       proximity to the target. Use target RGB when the expression comes
       from the target. Fill any opening without usable donor pixels.
    6. Radially warp the original silhouette beneath the eroded replacement,
       feather the reconstructed face onto the warped background, and restore
       protected target pixels using the optional occlusion alpha.
    7. Save the RGB composite and JSON card. In debug mode, also save
       source, target, and mixed reconstructions with numeric geometry.

    Parameters
    ----------
    name : str, optional
        Unique node identifier within the DAG. Assigned by the enclosing DAG
        when omitted.
    spec : dict or str or pathlib.Path or sequence of these, optional
        Node configuration resolved by ``resolve_spec``. Dictionaries and HOCON
        paths may be supplied together in a sequence, merged from left to right.

        Expected structure:

        ``model`` : dict
            ``face_landmarker_task`` : str
                Required path to a local MediaPipe Face Landmarker task.

            ``device`` : str, optional
                Torch device for coefficient inference and mesh decoding.
                Default: ``'cuda'``. Set ``'cpu'`` for CPU inference.
                MediaPipe landmark detection runs on CPU.

            ``id`` : str, optional
                Asset dataset repository. Default: ``'Zidu-Wang/3DDFA-V3'``.
                Alternatives must provide compatible versions of
                ``assets/net_recon.pth``, ``assets/face_model.npy``, and
                ``assets/similarity_Lm3D_all.mat``.

            ``revision`` : str, optional
                Dataset revision. Default: ``'main'``.

            External assets use the standard Hugging Face cache, normally
            ``~/.cache/huggingface/hub``, as other Morphalo weights do.

        ``params`` : dict, optional
            ``texture`` : str, optional
                Select the appearance of the reconstructed face.

                - ``'pixel'`` (default): reproject target RGB using corresponding
                  mesh triangles and camera depths. Where no visible
                  correspondence is available, use target RGB at that destination.
                - ``'albedo'``: render the mixed mesh using target albedo and
                  illumination.
                - ``'mixed'``: add 50% of the locally smoothed Lab a/b difference
                  between lit albedo and target pixels. The correction affects
                  visible skin and retains pixel lightness.
                - ``'mixed:<percent>'``: set the same correction to an integer
                  percentage from 0 to 100. ``'mixed:0'`` uses the pixel path
                  directly.

                All modes support skin chroma transfer and mouth-interior
                reprojection.

            ``occlusion_threshold`` : float, optional
                Threshold in [0, 1] for blocking radial warp directions.
                A ray is blocked when the protection value at its eroded
                destination endpoint strictly exceeds the threshold.
                The default of 0 blocks any positive sample, and 1 allows
                every ray. The final blend uses the original grayscale alpha.

        ``debug`` : dict, optional
            ``save_debug`` : bool, optional
                Save crop-space renders, full-frame overlays and masks,
                geometry archives, coefficients, and warp diagnostics.
                Defaults to ``False``.

    Attributes
    ----------
    source : FaceSourceRegistry
        Registry for declaring source slots. See :meth:`FaceSourceRegistry.add`
        for channel and slot-key validation.

    Inputs
    ------
    default : dict
        One target image path under ``image``, ``images``, or ``path``.
    source:<key> : dict
        Connect a provider with
        ``provider >> reconstruction.source.add(channels, key=...)``.
        Each slot receives one or more paths under ``image``, ``images``, or
        ``path`` and assigns all its images to every named channel. The
        optional ``key`` identifies the slot and defaults to a generated
        name such as ``'source1'``. At least one slot and one detected source
        face are required. Sources without landmarks are recorded and skipped.

        Supported channels are:

        - ``'identity'``: transfer mean identity coefficients.
        - ``'expression'``: transfer mean expression coefficients.
        - ``'jaw-span'``: fit the mandibular-width prior on the mixed identity
          using the view with the smallest norm of its wrapped rotation angles.
        - ``'color'``: estimate Lab a/b from the central forehead or nose
          bridge and transfer the median source chroma to visible skin.

    occlusion : dict, optional
        One target-space mask path under ``image``, ``images``, or ``path``,
        connected with ``mask_provider >> reconstruction.occlusion()``.
        White protects original pixels, black allows modification, and gray
        blends the original and the reconstruction. A different mask size
        is resized to the target by nearest-neighbor sampling.

    Outputs
    -------
    dict
        Primary payload, also written to a JSON sidecar. Operational fields are
        present independently of debug mode:

        ``image``, ``composite`` : str
            Two references to the same saved RGB composite.
        ``output_kind`` : str
            Output label ``'reconstruction_composite'``.
        ``source_images`` : list[str]
            Resolved paths of distinct source images with detected faces.
        ``source_views`` : list[dict]
            Records of detected source views, each containing its resolved
            image path. Numeric and visual diagnostics live under ``debug``.
        ``source_channels`` : dict[str, list[str]]
            Effective image paths by declared channel. For color, lists
            the usable samples when chroma transfer was applied. For jaw
            span, lists the selected reference when its fit succeeded.
        ``rejected_source_images`` : list[dict]
            Undetected source faces, with their image paths and failure reasons.
        ``target_image`` : str
            Resolved target image path.
        ``occlusion_image`` : str, optional
            Resolved input mask path, present only when an occlusion is wired.
        ``parameter_origins`` : dict[str, str]
            Origin of each coefficient group, either ``'source_mean'`` or
            ``'target'``. The applied jaw prior is reported in ``composition``.
        ``model``, ``params`` : dict
            Resolved model/assets, device, revision, and transfer configuration.
        ``composition`` : dict
            Destination-erosion and feathering radii in pixels, and the
            applied ``projected_scale``. Declared jaw-span and color channels
            add ``jaw_width`` and ``color`` respectively. A successful mouth
            reprojection adds the donor path and pixel count under
            ``mouth_texture``.
        ``timing`` : dict
            ``seconds`` measures processing after model loading, including all
            optional diagnostic renders and file writes. Writing the final JSON
            sidecar itself is excluded.
        ``cuda_mem`` : dict, optional
            CUDA memory statistics in GB, using the same helpers as img2img.
            Omitted on CPU.
        ``metadata`` : str
            Path to the JSON sidecar, added to the returned payload after writing.
        ``debug`` : dict, optional
            Present only with ``debug.save_debug=True``. Contains:

            ``debug_directory`` : str
                Directory containing the diagnostic PNG and NPZ files.
            ``source_views``, ``target``, ``mixed`` : list[dict] or dict
                Source/target/transferred reconstruction records, including
                image paths where applicable, coefficients by group, alignment
                transforms, and artifact paths in each record's ``debug`` field.
                Neutral renders use fixed studio lighting; color renders use
                each reconstruction's inferred lighting, with target lighting
                for the mixed face.
            ``mean_source_coefficients`` : dict[str, list[float]]
                Mean coefficient groups actually transferred from source
                views, keyed by identity or expression.
            ``jaw_prior`` : dict, optional
                Present when jaw-span transfer was requested. Records the
                width factor, with reference and fit diagnostics when available.
            ``warp`` : dict
                Shared radial center, ray count, transition width, maximum
                displacement, and minimum radial Jacobian; empty for an identity
                warp. Includes blocked-ray count when an active occlusion exists.
            ``occlusion_mask`` : str, optional
                PNG of the resized grayscale protection mask, retaining soft edges.
                Present only when an occlusion mask is connected.

    Notes
    -----
    Identity references should depict the same person. Expression references
    may depict another person. An image appearing in multiple slots is
    analyzed once among the sources and contributes at most once per selected
    channel. Color-only sources use landmarks and RGB samples. Debug mode
    also infers their coefficients and renders them for inspection.
    Debug color renders show model-lit albedo in all texture modes.

    Composition requires the mask-union center inside both silhouettes,
    including the eroded new face. Each ray uses the furthest original-boundary
    hit and the nearest eroded-destination hit to contain the old silhouette
    inside the replacement. Concave outlines can contribute multiple
    intersections. Invalid placement or missing intersections raise an error.

    The optional occlusion mask excludes protected target samples from face
    correspondence and target mouth reprojection. It also blocks radial
    warp directions whose eroded destination samples exceed the configured
    threshold. Neighboring directions taper toward identity. After pasting
    the full reconstruction, the original target is blended over it once
    with the grayscale protection alpha. The radial background warp can
    still sample protected colors into nearby unprotected pixels.

    Examples
    --------
    Connect the target, assign source channels, and optionally protect
    foreground occluders with a white-on-black mask.

    .. code-block:: python

        target >> reconstruction
        source_views >> reconstruction.source.add(
            ['identity', 'jaw-span', 'color'], key='identity_refs',
        )
        expression_ref >> reconstruction.source.add(
            ['expression'], key='expression_ref',
        )
        occlusion_mask >> reconstruction.occlusion()

    The model requires a local Face Landmarker task.

    .. code-block:: python

        spec = {
            'model': {
                'face_landmarker_task': '~/models/mediapipe/face_landmarker.task',
            },
        }
    """

    spec: SpecInput = field(default_factory=dict)
    source: FaceSourceRegistry = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.source = FaceSourceRegistry(owner=self)

    @property
    def uses_cuda(self) -> bool:
        """Return whether reconstruction uses CUDA."""
        cfg = _read_cfg(resolve_spec(self.spec), self.id)
        return is_cuda_device(cfg.device)

    def occlusion(self) -> AttachmentSink:
        """
        Declare an optional target-space mask of foreground occluders.

        Use a segmentation of the actual target image to protect regions such
        as clothes, shoulders, hands, or hair. White preserves original target
        pixels fully; black permits modification; gray provides proportional
        protection. Supply soft edges using smoothing in an upstream mask node.
        The mask must share the target framing. Differing sizes are resized by
        nearest neighbor, retaining the supplied grayscale levels.
        Positive mask samples are excluded from target texture correspondence
        and target mouth-interior sampling.

        The mask describes protected pixels, not an instruction to create an
        occlusion. For example, an upper-body segmentation behaves as follows:

        - If the body covers the chin in the target, its selected pixels remain
          in front of the replacement face. The reconstructed chin cannot be
          pasted over them: original body pixels are restored after blending.
        - If the selected body region does not overlap the replacement face,
          the face remains visible there. The body pixels are still protected;
          the mask does not force the chin behind a body that is elsewhere.
        - If a larger reconstructed face extends into the selected body region,
          the body also covers that new overlap, according to the supplied mask.

        Protection also matters near the face, outside the render's support.
        The background warp may reach a nearby shoulder or clothing even when
        it does not overlap the inserted face. Selected pixels remain unchanged
        rather than being carried along by that deformation.

        Geometric face masks remain complete for center and contour sampling.
        After sampling, a ray uses identity deformation only if its selected
        eroded-destination mask value exceeds ``params.occlusion_threshold``.
        The default 0 blocks every nonblack sample; raising the threshold ignores
        fainter portions of soft edges for ray blocking only. Neighboring valid
        directions taper toward blocked ones. An original contour point in
        the occlusion does not block the ray: the old face must still deform
        toward a free new contour, even when hair touches the original boundary.
        A protected region away from the destination endpoint does not by itself
        block the entire ray, but its own pixels are still preserved.

        Composition uses three layers in order: the warped target, the complete
        replacement face with its ordinary edge feathering, and the unwarped
        original target with this mask as alpha. The face is not cut by the
        occlusion mask. Protection alpha is applied only once, after pasting,
        independently of the ray-blocking threshold. Fully white regions are
        restored exactly; gray regions provide partial protection. Full geometry
        is still inferred; the mask controls visibility and warp directions.
        Incorrect segmentation remains the responsibility of the upstream mask.

        Notes
        -----
        This node uses the supplied mask directly; it does not classify selected
        pixels as body versus face or infer depth ordering. Protection applies to
        this node's composite, not automatically to downstream image generation.
        Restoring an occluder does not prevent inverse sampling from carrying
        some of its colors into other, unprotected pixels.

        Examples
        --------
        Connect a FileImage or another mask-producing node::

            foreground_mask >> reconstruction.occlusion()

        Returns
        -------
        AttachmentSink
            Sink bound to ``input_id='occlusion'``. Omit this connection to use
            the normal unoccluded composition path.
        """
        return AttachmentSink(
            name=f'occlusion:{self.id}',
            target=self,
            input_id='occlusion',
        )

    def run(self, output_dir: str | Path, input: Optional[dict] = None) -> dict:
        cfg = _read_cfg(resolve_spec(self.spec), self.id)

        target_path = resolve_single_image_path(
            node_id=self.id,
            path=None,
            input=input,
        )
        sources = FaceSourceBundle(self.source.specs, node_id=self.id, input=input)

        occlusion_path = None
        if input is not None and input.get('occlusion') is not None:
            occlusion_path = resolve_single_image_path(
                node_id=self.id, path=None, input=input, input_key='occlusion',
            )

        detector = get_mediapipe_face_landmarker(
            model_asset_path=cfg.face_landmarker_task, device='cpu',
        )
        runtime = get_face_reconstruction_model(
            device=cfg.device, repo_id=cfg.repo_id, revision=cfg.revision,
        )

        cuda_prerun(cfg.device)
        t0 = time.perf_counter()

        target_rgb = _load_rgb(target_path)
        occlusion = (
            load_face_occlusion(occlusion_path, target_rgb.shape)
            if occlusion_path is not None else None
        )
        target_landmarks = mp_face_landmarks_xyz(
            img_rgb=target_rgb, face_landmarker=detector,
        )

        out_path = make_node_output_path(
            out_dir=Path(output_dir), node_id=self.id, ext='png',
        )
        debug_dir = out_path.with_name(out_path.stem + '_debug')

        if cfg.save_debug:
            debug_dir.mkdir(parents=True, exist_ok=True)

        use_pixels = cfg.texture != 'albedo'
        render_mixed_color = not use_pixels or cfg.mix_percent > 0
        fit_jaw = 'jaw-span' in sources.channels
        transfer_color = 'color' in sources.channels
        target_fields = ('color', 'shape') if cfg.save_debug else ()

        # Both meshes share the target projection. The original silhouette
        # defines the region that must fit beneath the reconstructed face.
        target_alignment = align_reconstruction_face(
            target_rgb, target_landmarks, runtime.reference,
        )
        target_coefficients = runtime.infer(target_alignment.rgb)
        target_decoded = runtime.decode(
            target_coefficients, render_fields=target_fields,
        )
        if cfg.save_debug or not use_pixels:
            target_raster = render_reconstruction(
                target_decoded, runtime.triangles, render_fields=target_fields,
            )
            target_render = reconstruction_to_image(
                target_raster, target_alignment, target_rgb.shape,
            )

        target_view = {'image': str(target_path)}
        if cfg.save_debug:
            target_view.update(_save_reconstruction(
                debug_dir, 'target', target_rgb, target_alignment,
                target_coefficients, target_decoded, runtime.triangles,
                target_raster, target_render,
            ))

        source_views, rejected, source_debug_views = [], [], []
        source_channels = {
            channel: [] for channel in FACE_SOURCE_CHANNELS if channel in sources.channels
        }
        coefficients = {'identity': [], 'expression': []}
        expression_views = []
        source_chroma = []
        chroma_paths = []

        # Paths are deduplicated by the bundle. Each view is inferred at
        # most once, and only its assigned channels use that observation.
        jaw_reference = None
        jaw_reference_angle = np.inf
        for path, channels in sources.views.items():
            rgb = _load_rgb(path)

            try:
                landmarks = mp_face_landmarks_xyz(
                    img_rgb=rgb, face_landmarker=detector,
                )
            except RuntimeError as exc:
                rejected.append({'image': str(path), 'reason': str(exc)})
                continue

            view = {'image': str(path)}
            source_views.append(view)
            if 'color' in channels:
                chroma = estimate_skin_chroma(rgb, landmarks)
                if chroma is not None:
                    source_chroma.append(chroma)
                    chroma_paths.append(str(path))

            if channels == {'color'} and not cfg.save_debug:
                continue

            alignment = align_reconstruction_face(rgb, landmarks, runtime.reference)
            values = runtime.infer(alignment.rgb)
            for channel in coefficients:
                if channel in channels:
                    coefficients[channel].append(values)
                    source_channels[channel].append(str(path))

            if 'expression' in channels:
                rotation = COEFFICIENT_SLICES['rotation']
                delta = values[rotation] - target_coefficients[rotation]
                distance = np.linalg.norm(np.arctan2(np.sin(delta), np.cos(delta)))
                expression_views.append((distance, path, alignment, values))

            if 'jaw-span' in channels:
                angles = values[COEFFICIENT_SLICES['rotation']]
                angle = np.linalg.norm(np.arctan2(
                    np.sin(angles), np.cos(angles)))
                if angle < jaw_reference_angle:
                    jaw_reference_angle = angle
                    jaw_reference = (path, values, alignment, landmarks)

            if cfg.save_debug:
                decoded = runtime.decode(values)
                raster = render_reconstruction(decoded, runtime.triangles)
                mapped = reconstruction_to_image(raster, alignment, rgb.shape)
                source_debug_views.append({
                    **view,
                    **_save_reconstruction(
                        debug_dir, f'source_{len(source_views)}', rgb, alignment,
                        values, decoded, runtime.triangles, raster, mapped,
                    ),
                })

        if not source_views:
            raise RuntimeError(
                f"TDDFAFaceReconstruction node '{self.id}': no source face could be detected"
            )

        means, mixed = transfer_reconstruction_parameters(coefficients, target_coefficients)

        mixed_fields = ('color',) if render_mixed_color else ()
        if cfg.save_debug:
            mixed_fields = ('color', 'shape')
        mixed_decoded = runtime.decode(mixed, render_fields=mixed_fields)

        jaw_width = 1.0
        jaw_debug = {}

        if jaw_reference is not None:
            path, reference_values, alignment, landmarks = jaw_reference
            fit_values = reference_values.copy()
            identity = COEFFICIENT_SLICES['identity']
            fit_values[identity] = mixed[identity]
            fit = fit_jaw_prior(runtime, fit_values, alignment, landmarks)
            jaw_debug = {'image': str(path), 'measured': fit is not None}

            if fit is not None:
                jaw_width = fit.width
                source_channels['jaw-span'].append(str(path))
                mixed_decoded = apply_jaw_prior(
                    runtime=runtime,
                    decoded=mixed_decoded,
                    coefficients=mixed,
                    fit=fit,
                )
                jaw_debug.update(
                    error_before=fit.error_before,
                    error_after=fit.error_after,
                )

        # Scale in screen space so the color raster and warp mask share the
        # corrected silhouette. Camera depth still comes from the decoder.
        mixed_decoded['screen_vertices'], projected_scale = match_projected_face_scale(
            target_decoded['screen_vertices'], mixed_decoded['screen_vertices'],
            target_alignment.crop_to_image,
        )

        if cfg.save_debug or render_mixed_color:
            mixed_raster = render_reconstruction(
                mixed_decoded, runtime.triangles, render_fields=mixed_fields,
            )
            mixed_render = reconstruction_to_image(
                mixed_raster, target_alignment, target_rgb.shape,
            )

        if use_pixels or source_chroma:
            target_mask, mixed_mask, sample_xy, visible = rasterize_face_correspondence(
                target_decoded, mixed_decoded, runtime.triangles, target_alignment,
                target_rgb.shape, occlusion=occlusion,
            )

        if use_pixels:
            inserted = reproject_face_texture(target_rgb, mixed_mask, sample_xy, visible)
            if cfg.mix_percent > 0:
                inserted['color'] = blend_albedo_chroma(
                    inserted['color'], mixed_render['color'], target_landmarks,
                    sample_xy, mixed_mask & mixed_render['mask'] & visible,
                    cfg.mix_percent / 100, occlusion=occlusion,
                )
        else:
            target_mask = target_render['mask']
            inserted = mixed_render

        color_metadata = {'applied': False, 'source_views': 0}
        if source_chroma:
            color, color_metadata = apply_skin_chroma(
                inserted['color'], inserted['mask'], target_landmarks,
                sample_xy, visible, source_chroma, occlusion=occlusion,
            )
            inserted = {**inserted, 'color': color}

        mouth_patch = None
        mouth_donor = None
        openings = fill_enclosed_holes(inserted['mask']) & ~inserted['mask']
        boundary = mouth_boundary(runtime.triangles) if openings.any() else None
        if boundary is not None:
            # Try the expression views in order of pose proximity until a
            # visible aperture supplies pixels. Target expression uses target RGB.
            candidates = sorted(expression_views, key=lambda view: view[0])
            if not candidates:
                candidates = [(0.0, target_path, target_alignment, target_coefficients)]
            for _, path, alignment, values in candidates:
                is_target = path == target_path
                rgb = target_rgb if is_target else _load_rgb(path)
                decoded = target_decoded if is_target else runtime.decode(values, render_fields=())
                mouth_patch = reproject_mouth_opening(
                    rgb, decoded, alignment, mixed_decoded, target_alignment,
                    runtime.triangles, boundary, openings,
                    donor_occlusion=occlusion if is_target else None,
                )
                if mouth_patch is not None:
                    mouth_donor = path
                    break

        composite, composition = compose_reconstructed_face(
            target_rgb, target_mask, inserted,
            mouth_patch=mouth_patch,
            occlusion_mask=occlusion,
            occlusion_threshold=cfg.occlusion_threshold,
            collect_diagnostics=cfg.save_debug,
        )
        if mouth_patch is not None:
            composition['mouth_texture'] = {
                'image': str(mouth_donor), 'pixels': int(np.count_nonzero(mouth_patch.alpha)),
            }
        if transfer_color:
            composition['color'] = color_metadata
            if color_metadata['applied']:
                source_channels['color'] = chroma_paths

        Image.fromarray(composite).save(out_path)

        # Keep the warp statistics and the jaw fit's contour errors in debug.
        warp_diagnostics = composition.pop('warp')
        composition['projected_scale'] = projected_scale
        if fit_jaw:
            composition['jaw_width'] = jaw_width
        debug = {}
        if cfg.save_debug:
            om = {}
            if occlusion is not None:
                occlusion_debug_path = debug_dir / 'occlusion_mask.png'
                Image.fromarray(
                    np.rint(occlusion * 255).astype(np.uint8)
                ).save(occlusion_debug_path)
                om = {'occlusion_mask': str(occlusion_debug_path)}

            debug = {
                'debug': {
                    'debug_directory': str(debug_dir),
                    'source_views': source_debug_views,
                    'target': target_view,
                    'mixed': _save_reconstruction(
                        debug_dir, 'mixed', target_rgb, target_alignment, mixed,
                        mixed_decoded, runtime.triangles, mixed_raster, mixed_render,
                    ),
                    'warp': warp_diagnostics,
                    **({'jaw_prior': {'width': jaw_width, **jaw_debug}} if fit_jaw else {}),
                    'mean_source_coefficients': {
                        name: values.tolist() for name, values in means.items()
                    },
                    **om,
                }
            }

        # Stop after every diagnostic write, including the mixed NPZ/render.
        # Synchronization makes elapsed time include pending CUDA work.
        cuda_sync(cfg.device)
        dt_s = time.perf_counter() - t0
        mem = cuda_mem_stats(cfg.device)
        cuda_mem = {}
        if mem:
            cuda_mem = {'cuda_mem': mem}

        out = {
            'ok': True,
            'node': self.op,
            'id': self.id,
            'image': str(out_path),
            'output_kind': 'reconstruction_composite',
            'composite': str(out_path),
            'target_image': str(target_path),
            'source_images': [view['image'] for view in source_views],
            'source_views': source_views,
            'source_channels': source_channels,
            'rejected_source_images': rejected,
            'parameter_origins': {
                name: (
                    'source_mean'
                    if name in means else 'target'
                )
                for name in COEFFICIENT_SLICES
            },
            'model': {
                'id': cfg.repo_id,
                'revision': cfg.revision,
                'device': cfg.device,
                'face_landmarker_task': cfg.face_landmarker_task,
                'assets': {name: str(path) for name, path in runtime.assets.items()},
            },
            'params': {
                'texture': cfg.texture,
                'occlusion_threshold': cfg.occlusion_threshold,
            },
            'composition': composition,
            **({'occlusion_image': str(occlusion_path)} if occlusion_path is not None else {}),
            'timing': {'seconds': round(dt_s, 3)},
            **cuda_mem,
            **debug,
        }
        out['metadata'] = str(write_json_sidecar(out_path, out))

        return out
