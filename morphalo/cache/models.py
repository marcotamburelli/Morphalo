from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from morphalo.cache import CacheKey, ModelCache


@dataclass(frozen=True)
class FaceSwapperRuntime:
    """
    Cached sessions and preprocessing contract for a face swapper.

    Attributes
    ----------
    converter : Any
        ONNX Runtime session converting ArcFace embeddings to SimSwap space.
    swapper : Any
        ONNX Runtime session generating the swapped face crop.
    size : int
        Square input resolution expected by the swapper.
    mean : tuple[float, float, float]
        Per-channel RGB normalization mean.
    std : tuple[float, float, float]
        Per-channel RGB normalization standard deviation.
    """

    converter: Any
    swapper: Any
    size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]


_FACE_SWAPPER_MODELS = {
    'simswap_256': {
        'repo_id': 'facefusion/models-3.0.0',
        'filename': 'simswap_256.onnx',
        'size': 256,
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
    },
    'simswap_unofficial_512': {
        'repo_id': 'facefusion/models-3.0.0',
        'filename': 'simswap_unofficial_512.onnx',
        'size': 512,
        'mean': (0.0, 0.0, 0.0),
        'std': (1.0, 1.0, 1.0),
    },
}


def _checkpoint_key(checkpoint: Any) -> str:
    if checkpoint is None:
        return '<default>'
    if isinstance(checkpoint, dict):
        repo_id = checkpoint.get('id')
        weight_name = checkpoint.get('weight_name')
        return f'{repo_id}/{weight_name}'
    return str(checkpoint)


def _resolve_single_file_checkpoint(checkpoint: Any) -> Optional[str]:
    if checkpoint is None:
        return None

    if isinstance(checkpoint, dict):
        repo_id = checkpoint.get('id')
        weight_name = checkpoint.get('weight_name')
        if not repo_id or not weight_name:
            raise ValueError(
                "checkpoint dict must define both 'id' and 'weight_name'"
            )

        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=repo_id,
            filename=weight_name,
        )

    return str(checkpoint)


if TYPE_CHECKING:
    from third_party.instanthmr.runtime import InstantHMRRuntime
    from third_party.tddfa_v3.runtime import FaceReconstructionRuntime
    from diffusers import (AutoencoderKL, ControlNetModel, DiffusionPipeline,
                           OmniGenPipeline, QwenImageControlNetInpaintPipeline,
                           QwenImageControlNetModel, QwenImageEditPipeline,
                           QwenImageEditPlusPipeline, Flux2KleinPipeline,
                           StableDiffusionXLPipeline, T2IAdapter)
    from insightface.app import FaceAnalysis
    from transformers import (CLIPVisionModelWithProjection,
                              DPTForDepthEstimation, DPTImageProcessor,
                              SegformerForSemanticSegmentation,
                              SegformerImageProcessor)
    from transformers.pipelines.base import Pipeline
    from ultralytics import YOLO as YOLOModel

    from morphalo.nodes.sdxl_resolve import ResolvedModelRef
    from anny import Anny


def dtype_key(dtype: torch.dtype) -> str:
    # stable cache key string
    return str(dtype).replace('torch.', '')


def get_sdxl_base_pipe(
    *,
    model_ref: ResolvedModelRef,
    device: str,
    dtype: torch.dtype,
    vae_id: Optional[str] = None,
) -> StableDiffusionXLPipeline:
    from diffusers import StableDiffusionXLPipeline

    # include vae_id in the cache key to avoid mismatches
    extra = f'vae={vae_id}' if vae_id else 'vae=<default>'
    key = CacheKey(
        kind=f'sdxl_base_pipe:{model_ref.source}',
        ref=model_ref.ref,
        device=device,
        dtype=dtype_key(dtype),
        extra=extra
    )

    cached: StableDiffusionXLPipeline = ModelCache.get(key)
    if cached is not None:
        if hasattr(cached, 'unload_ip_adapter'):
            cached.unload_ip_adapter()

        return cached

    vae = get_vae(
        vae_id=vae_id,
        device=device,
        dtype=dtype
    ) if vae_id else None

    pipe_kwargs = {'torch_dtype': dtype}
    if vae is not None:
        pipe_kwargs['vae'] = vae

    if model_ref.source == 'single_file':
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_ref.ref,
            **pipe_kwargs,
        ).to(device)
    elif model_ref.source == 'pretrained_id':
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_ref.ref,
            **pipe_kwargs,
        ).to(device)
    else:
        raise ValueError(
            f"Invalid 'model_ref.source': {model_ref.source}"
        )

    return ModelCache.put(key, pipe)


def get_controlnet(*, model_id: str, device: str, dtype: torch.dtype) -> ControlNetModel:
    from diffusers import ControlNetModel

    key = CacheKey(
        kind='controlnet',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype)
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    cn = ControlNetModel.from_pretrained(
        model_id,
        torch_dtype=dtype
    ).to(device)

    return ModelCache.put(key, cn)


def get_vae(*, vae_id: str, device: str, dtype: torch.dtype) -> AutoencoderKL:
    from diffusers import AutoencoderKL

    key = CacheKey(
        kind='vae',
        ref=vae_id,
        device=device,
        dtype=dtype_key(dtype)
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    vae = AutoencoderKL.from_pretrained(
        vae_id,
        torch_dtype=dtype
    ).to(device)

    return ModelCache.put(key, vae)


def get_depth_estimator(*, model_id: str, device: str) -> Tuple[DPTImageProcessor, DPTForDepthEstimation]:
    from transformers import DPTForDepthEstimation, DPTImageProcessor

    proc_key = CacheKey(
        kind='depth_processor',
        ref=model_id,
        device='cpu',
        dtype='na'
    )
    mod_key = CacheKey(
        kind='depth_model',
        ref=model_id,
        device=device,
        dtype='na'
    )

    processor = ModelCache.get(proc_key)
    if processor is None:
        processor = ModelCache.put(
            proc_key, DPTImageProcessor.from_pretrained(model_id)
        )

    model = ModelCache.get(mod_key)
    if model is None:
        model = DPTForDepthEstimation.from_pretrained(model_id).to(device)
        model.eval()
        ModelCache.put(mod_key, model)

    return processor, model


def get_fashn_segmenter(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple[SegformerImageProcessor, SegformerForSemanticSegmentation]:
    from transformers import (SegformerForSemanticSegmentation,
                              SegformerImageProcessor)

    model_dtype = dtype if str(device).lower(
    ).startswith('cuda') else torch.float32

    proc_key = CacheKey(
        kind='fashn_segment_processor',
        ref=model_id,
        device='cpu',
        dtype='na',
    )
    mod_key = CacheKey(
        kind='fashn_segment_model',
        ref=model_id,
        device=device,
        dtype=dtype_key(model_dtype),
    )

    processor = ModelCache.get(proc_key)
    if processor is None:
        processor = ModelCache.put(
            proc_key,
            SegformerImageProcessor.from_pretrained(model_id),
        )

    model = ModelCache.get(mod_key)
    if model is None:
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
        ).to(device)
        model.eval()
        ModelCache.put(mod_key, model)

    return processor, model


def get_sapiens2_segmenter(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple[Any, Any]:
    """
    Load or retrieve a cached Sapiens2 semantic segmentation processor/model.

    The processor is cached on CPU because it is device-independent. The model
    is cached by model id, target device, and effective dtype. CUDA devices use
    the requested dtype, while non-CUDA devices are promoted to float32 for
    runtime compatibility with common PyTorch CPU kernels.

    Parameters
    ----------
    model_id : str
        Hugging Face model identifier for a Sapiens2 segmentation checkpoint.

    device : str
        Torch device where the model should run.

    dtype : torch.dtype
        Requested dtype for model weights on CUDA devices.

    Returns
    -------
    tuple[Any, Any]
        ``(processor, model)`` where ``processor`` is an
        ``AutoImageProcessor`` instance and ``model`` is a
        ``Sapiens2ForSemanticSegmentation`` instance in eval mode.
    """
    from transformers import AutoImageProcessor, Sapiens2ForSemanticSegmentation

    model_dtype = dtype if str(device).lower(
    ).startswith('cuda') else torch.float32

    proc_key = CacheKey(
        kind='sapiens2_segment_processor',
        ref=model_id,
        device='cpu',
        dtype='na',
    )
    mod_key = CacheKey(
        kind='sapiens2_segment_model',
        ref=model_id,
        device=device,
        dtype=dtype_key(model_dtype),
    )

    processor = ModelCache.get(proc_key)
    if processor is None:
        processor = ModelCache.put(
            proc_key,
            AutoImageProcessor.from_pretrained(model_id),
        )

    model = ModelCache.get(mod_key)
    if model is None:
        model = Sapiens2ForSemanticSegmentation.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
        ).to(device)
        model.eval()
        ModelCache.put(mod_key, model)

    return processor, model


def get_sapiens2_pose_estimator(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple[Any, Any]:
    """
    Load or retrieve a cached Sapiens2 top-down pose processor/model.

    Sapiens2 pose checkpoints require person boxes at preprocessing time. This
    helper only owns model caching; callers remain responsible for running a
    detector, passing boxes to the processor, and post-processing keypoints.
    """
    from transformers import AutoImageProcessor, Sapiens2ForPoseEstimation

    model_dtype = dtype if str(device).lower(
    ).startswith('cuda') else torch.float32

    proc_key = CacheKey(
        kind='sapiens2_pose_processor',
        ref=model_id,
        device='cpu',
        dtype='na',
    )
    mod_key = CacheKey(
        kind='sapiens2_pose_model',
        ref=model_id,
        device=device,
        dtype=dtype_key(model_dtype),
    )

    processor = ModelCache.get(proc_key)
    if processor is None:
        processor = ModelCache.put(
            proc_key,
            AutoImageProcessor.from_pretrained(model_id),
        )

    model = ModelCache.get(mod_key)
    if model is None:
        model = Sapiens2ForPoseEstimation.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
        ).to(device)
        model.eval()
        ModelCache.put(mod_key, model)

    return processor, model


def get_sapiens2_pointmap_estimator(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple[Any, Any]:
    """
    Load or retrieve a cached Sapiens2 pointmap estimation processor/model.

    Sapiens2 pointmap estimation predicts a dense three-dimensional
    representation of the visible human surface from a single RGB image.

    Each pixel of the resulting pointmap contains three coordinates
    describing the corresponding surface point in camera space.

    The image processor and the estimation model are cached independently.
    The processor is shared across execution devices and numerical
    precisions, while the model is cached according to its checkpoint,
    execution device and effective floating-point precision.

    Parameters
    ----------
    model_id : str
        Hugging Face model identifier or local checkpoint directory
        containing a Sapiens2 pointmap estimation model.

        For example, ``'facebook/sapiens2-pointmap-0.4b'``.

    device : str
        Execution device on which the estimation model is loaded,
        such as ``'cpu'``, ``'cuda'`` or ``'cuda:0'``.

    dtype : torch.dtype
        Requested floating-point precision for model inference.
        Non-CUDA devices use ``torch.float32`` regardless of the
        requested precision.

    Returns
    -------
    processor : AutoImageProcessor
        Image processor associated with the selected checkpoint,
        responsible for input preprocessing and pointmap post-processing.

    model : Sapiens2ForPointmapEstimation
        Cached pointmap estimation model initialized in evaluation mode
        on the requested device.

    Notes
    -----
    This function is responsible exclusively for loading and caching
    the processor and model.

    Image preprocessing, inference, pointmap post-processing, foreground
    masking and geometric alignment remain the responsibility of the
    caller.

    The processor's ``post_process_pointmap_estimation`` method can be
    used to remove preprocessing padding, restore the original image
    resolution and apply the predicted metric scale when available.
    """
    from transformers import AutoImageProcessor, Sapiens2ForPointmapEstimation

    model_dtype = dtype if str(device).lower().startswith(
        'cuda'
    ) else torch.float32

    proc_key = CacheKey(
        kind='sapiens2_pointmap_processor',
        ref=model_id,
        device='cpu',
        dtype='na',
    )
    mod_key = CacheKey(
        kind='sapiens2_pointmap_model',
        ref=model_id,
        device=device,
        dtype=dtype_key(model_dtype),
    )

    processor = ModelCache.get(proc_key)
    if processor is None:
        processor = ModelCache.put(
            proc_key,
            AutoImageProcessor.from_pretrained(model_id),
        )

    model = ModelCache.get(mod_key)
    if model is None:
        model = Sapiens2ForPointmapEstimation.from_pretrained(
            model_id,
            dtype=model_dtype,
        ).to(device)
        model.eval()
        ModelCache.put(mod_key, model)

    return processor, model


def get_ip_image_encoder(
    *,
    repo_id: str,
    subfolder: str,
    device: str,
    dtype: torch.dtype
) -> CLIPVisionModelWithProjection:
    from transformers import CLIPVisionModelWithProjection

    key = CacheKey(
        kind='ip_image_encoder',
        ref=f'{repo_id}:{subfolder}',
        device=device,
        dtype=dtype_key(dtype)
    )
    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    enc = CLIPVisionModelWithProjection.from_pretrained(
        repo_id,
        subfolder=subfolder,
        torch_dtype=dtype
    ).to(device)

    return ModelCache.put(key, enc)


def get_translator(
    *,
    model_id: str,
    source_lang: str,
    target_lang: str,
    device: str
) -> Pipeline:
    from transformers import pipeline

    key = CacheKey(
        kind='translator',
        ref=f'{model_id}:{source_lang}:{target_lang}',
        device=device,
        dtype='-'
    )
    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    translator = pipeline(
        task='translation',
        model=model_id,
        src_lang=source_lang,
        tgt_lang=target_lang,
        device=0 if device == 'cuda' else -1
    )

    return ModelCache.put(key, translator)


def get_t2i_adapter(*, model_id: str, device: str, dtype: torch.dtype) -> T2IAdapter:
    from diffusers import T2IAdapter

    key = CacheKey(
        kind='t2i_adapter',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype)
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    adapter = T2IAdapter.from_pretrained(
        model_id,
        torch_dtype=dtype
    ).to(device)

    return ModelCache.put(key, adapter)


def get_controlnet_aux_annotator(
        *,
        processor: str,
        cls: Any, device: str,
        repo_id: str = 'lllyasviel/Annotators'
):
    """
    Cache wrapper for controlnet-aux annotators that support .from_pretrained(repo_id).

    Note: This only covers "checkpoint=True" annotators (HED, Midas, Openpose, etc.).
    """
    key = CacheKey(
        kind='controlnet_aux_annotator',
        ref=f'{processor}:{repo_id}',
        device=device,
        dtype='na'
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    proc = cls.from_pretrained(repo_id).to(device)
    return ModelCache.put(key, proc)


def get_omnigen(*, model_id: str, device: str, dtype: torch.dtype) -> OmniGenPipeline:
    from diffusers import OmniGenPipeline

    key = CacheKey(
        kind='omnigen',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    omg = OmniGenPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )

    if device.startswith('cuda'):
        # Stable default optimization for GPU execution.
        #
        # This keeps only the active pipeline component on GPU and leaves the
        # others on CPU until needed. It is usually much faster than sequential
        # offload while still reducing VRAM pressure.
        #
        # Important: do not call `.to(device)` before/after this. Accelerate
        # installs hooks that move components between CPU and GPU as needed.
        omg.enable_model_cpu_offload()
    else:
        omg = omg.to(device)

    return ModelCache.put(key, omg)


def evict_omnigen(*, model_id: str, device: str, dtype: torch.dtype) -> OmniGenPipeline:
    key = CacheKey(
        kind='omnigen',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype)
    )

    return ModelCache.pop(key)


def get_qwen_image(
    *,
    model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
) -> DiffusionPipeline:
    """
    Load and cache a Qwen-Image Diffusers pipeline.

    Parameters
    ----------
    model_id : str
        Model identifier (e.g. "Qwen/Qwen-Image").
    dtype : torch.dtype
        Torch dtype for loading weights.
    device_map : str
        Accelerate device_map for dispatching modules. Typical values:
        "balanced", "auto", "cuda", "cpu".

    Returns
    -------
    DiffusionPipeline
        Cached pipeline instance.
    """
    from diffusers import DiffusionPipeline

    key = CacheKey(
        kind='qwen_image',
        ref=model_id,
        device=str(device_map),
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device_map,
    )

    return ModelCache.put(key, pipe)


def evict_qwen_image(
    *,
    model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
) -> DiffusionPipeline:
    key = CacheKey(
        kind='qwen_image',
        ref=model_id,
        device=str(device_map),
        dtype=dtype_key(dtype),
    )

    return ModelCache.pop(key)


def get_qwen_image21_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device: str = 'cuda',
    cpu_offload: bool = True,
    vae_tiling: bool = False,
) -> Any:
    """Load Qwen-Image-2.1 with model CPU offload on CUDA by default.

    Disable ``cpu_offload`` to move the full pipeline to ``device``. Cache
    ``vae_tiling`` enables tiled VAE encoding/decoding to reduce activation
    memory. Cache entries distinguish device, offload, and tiling settings.
    """
    key = CacheKey(
        kind='qwen_image21',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
        extra=f'cpu_offload={cpu_offload}|vae_tiling={vae_tiling}',
    )
    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    try:
        from diffusers import QwenImage21Pipeline
    except ImportError as exc:
        raise RuntimeError(
            'QwenImage21 requires Diffusers with QwenImage21Pipeline support '
            '(diffusers>=0.42.0) and transformers>=5.17.'
        ) from exc

    pipe = QwenImage21Pipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )
    if vae_tiling:
        pipe.vae.enable_tiling()

    if str(device).startswith('cuda') and cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe = pipe.to(device)

    return ModelCache.put(key, pipe)


def evict_qwen_image21_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device: str = 'cuda',
    cpu_offload: bool = True,
    vae_tiling: bool = False,
) -> Any:
    key = CacheKey(
        kind='qwen_image21',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
        extra=f'cpu_offload={cpu_offload}|vae_tiling={vae_tiling}',
    )
    return ModelCache.pop(key)


def get_qwen_image_edit_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
) -> QwenImageEditPipeline:
    """
    Load and cache a Qwen-Image-Edit Diffusers pipeline.
    """
    from diffusers import QwenImageEditPipeline

    key = CacheKey(
        kind='qwen_image_edit',
        ref=model_id,
        device=str(device_map),
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    pipe = QwenImageEditPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device_map,
    )

    return ModelCache.put(key, pipe)


def evict_qwen_image_edit_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
) -> QwenImageEditPipeline:
    key = CacheKey(
        kind='qwen_image_edit',
        ref=model_id,
        device=str(device_map),
        dtype=dtype_key(dtype),
    )

    return ModelCache.pop(key)


def get_qwen_image_inpaint_controlnet(
    *,
    model_id: str,
    dtype: torch.dtype,
    device: Optional[str] = None,
) -> QwenImageControlNetModel:
    """
    Load and cache a Qwen image inpainting ControlNet model.

    Parameters
    ----------
    model_id : str
        Hugging Face identifier or local path for the Qwen ControlNet weights.
    dtype : torch.dtype
        Torch dtype used for loading weights.
    device : str, optional
        Device used for the ControlNet module. ``QwenImageControlNetModel`` does
        not support Accelerate ``device_map``, so it is loaded normally and moved
        to this concrete device.

    Returns
    -------
    object
        Cached ``QwenImageControlNetModel`` instance.
    """
    from diffusers import QwenImageControlNetModel

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    key = CacheKey(
        kind='qwen_image_inpaint_controlnet',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    model = QwenImageControlNetModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device)

    return ModelCache.put(key, model)


def evict_qwen_image_inpaint_controlnet(
    *,
    model_id: str,
    dtype: torch.dtype,
    device: Optional[str] = None,
) -> Any:
    """
    Evict a cached Qwen image inpainting ControlNet model.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    key = CacheKey(
        kind='qwen_image_inpaint_controlnet',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
    )
    return ModelCache.pop(key)


def get_qwen_image_inpaint_pipe(
    *,
    model_id: str,
    controlnet_model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
) -> QwenImageControlNetInpaintPipeline:
    """
    Load and cache a Qwen image inpainting pipeline.

    Parameters
    ----------
    model_id : str
        Base Qwen-Image model identifier.
    controlnet_model_id : str
        Qwen inpainting ControlNet model identifier.
    dtype : torch.dtype
        Torch dtype used for loading weights.
    device_map : str, default='balanced'
        Accelerate device map passed to ``from_pretrained``.

    Returns
    -------
    object
        Cached ``QwenImageControlNetInpaintPipeline`` instance.
    """
    from diffusers import QwenImageControlNetInpaintPipeline

    controlnet_device = 'cuda' if torch.cuda.is_available() else 'cpu'

    key = CacheKey(
        kind='qwen_image_inpaint_pipe',
        ref=(
            f'{model_id}|controlnet={controlnet_model_id}'
            f'|controlnet_device={controlnet_device}'
        ),
        device=str(device_map),
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    controlnet = get_qwen_image_inpaint_controlnet(
        model_id=controlnet_model_id,
        dtype=dtype,
        device=controlnet_device,
    )

    pipe = QwenImageControlNetInpaintPipeline.from_pretrained(
        model_id,
        controlnet=controlnet,
        torch_dtype=dtype,
        device_map=device_map,
    )

    return ModelCache.put(key, pipe)


def evict_qwen_image_inpaint_pipe(
    *,
    model_id: str,
    controlnet_model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
) -> QwenImageControlNetInpaintPipeline:
    """
    Evict a cached Qwen image inpainting pipeline.
    """
    key = CacheKey(
        kind='qwen_image_inpaint_pipe',
        ref=(
            f'{model_id}|controlnet={controlnet_model_id}'
            f"|controlnet_device={'cuda' if torch.cuda.is_available() else 'cpu'}"
        ),
        device=str(device_map),
        dtype=dtype_key(dtype),
    )
    return ModelCache.pop(key)


def get_qwen_image_edit_plus_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
    checkpoint: Any = None,
    sampling_scheduler: Optional[str] = None,
) -> QwenImageEditPlusPipeline:
    """
    Load and cache a Qwen Image Edit Plus Diffusers pipeline.

    Parameters
    ----------
    model_id : str
        Hugging Face model identifier or local model directory.
    dtype : torch.dtype
        Torch dtype used to load model weights.
    device_map : str, default='balanced'
        Accelerate device map applied when constructing the complete pipeline.
    checkpoint : dict, str, or None, optional
        Experimental single-file transformer checkpoint override. When
        provided, the checkpoint replaces the transformer supplied by
        ``model_id`` while the remaining pipeline components are loaded from
        ``model_id``. This path is intended for probing fused checkpoints and
        may not work with every Diffusers device-map, offload, quantization, or
        adapter configuration. A dict uses
        ``{'id': repo_id, 'weight_name': filename}`` and is resolved via
        ``huggingface_hub.hf_hub_download``. A string is treated as a local path
        or direct URL.
    sampling_scheduler : str or None, optional
        Optional Qwen sampling scheduler profile. When provided, the resolved
        scheduler replaces the pipeline default.

    Returns
    -------
    QwenImageEditPlusPipeline
        Cached Qwen Image Edit Plus pipeline.
    """
    key = CacheKey(
        kind='qwen_image_edit_plus',
        ref=model_id,
        device=str(device_map),
        dtype=dtype_key(dtype),
        extra=(
            f'device_map={device_map if device_map is not None else "<none>"}'
            f'|checkpoint={_checkpoint_key(checkpoint)}'
            f'|sampling_scheduler={sampling_scheduler or "<default>"}'
        ),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    from diffusers import (
        QwenImageEditPlusPipeline,
        QwenImageTransformer2DModel,
    )
    from morphalo.cache.qwen_sampling import resolve_qwen_sampling_scheduler

    scheduler = resolve_qwen_sampling_scheduler(sampling_scheduler)

    kwargs = {
        'torch_dtype': dtype,
        'device_map': device_map,
    }

    checkpoint_path = _resolve_single_file_checkpoint(checkpoint)
    if checkpoint_path is not None:
        transformer = QwenImageTransformer2DModel.from_single_file(
            checkpoint_path,
            config=model_id,
            subfolder='transformer',
            torch_dtype=dtype,
            device_map=device_map,
        )
        kwargs['transformer'] = transformer

    if scheduler is not None:
        kwargs['scheduler'] = scheduler

    pipe = QwenImageEditPlusPipeline.from_pretrained(
        model_id,
        **kwargs,
    )

    return ModelCache.put(key, pipe)


def evict_qwen_image_edit_plus_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device_map: str = 'balanced',
    checkpoint: Any = None,
    sampling_scheduler: Optional[str] = None,
) -> QwenImageEditPlusPipeline:
    key = CacheKey(
        kind='qwen_image_edit_plus',
        ref=model_id,
        device=str(device_map),
        dtype=dtype_key(dtype),
        extra=(
            f'device_map={device_map if device_map is not None else "<none>"}'
            f'|checkpoint={_checkpoint_key(checkpoint)}'
            f'|sampling_scheduler={sampling_scheduler or "<default>"}'
        ),
    )

    return ModelCache.pop(key)


def get_flux2_klein_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device: str = 'cuda',
    cpu_offload: bool = True,
) -> Flux2KleinPipeline:
    """
    Load and cache a FLUX.2 Klein Diffusers pipeline.
    """
    key = CacheKey(
        kind='flux2_klein',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
        extra=f'cpu_offload={cpu_offload}',
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )

    if str(device).startswith('cuda') and cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)

    return ModelCache.put(key, pipe)


def evict_flux2_klein_pipe(
    *,
    model_id: str,
    dtype: torch.dtype,
    device: str = 'cuda',
    cpu_offload: bool = True,
) -> Flux2KleinPipeline:
    key = CacheKey(
        kind='flux2_klein',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
        extra=f'cpu_offload={cpu_offload}',
    )

    return ModelCache.pop(key)


def get_yolo(*, model_name: str, device: str) -> YOLOModel:
    from ultralytics import YOLO as YOLOModel

    key = CacheKey(
        kind='yolo',
        ref=model_name,
        device=device,
        dtype='na'
    )

    cached = ModelCache.get(key)

    if cached is not None:
        return cached

    models_home = Path.home() / 'models'
    model_path = models_home / 'yolo' / model_name

    m = YOLOModel(model_path)

    return ModelCache.put(key, m)


def get_sam(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
) -> tuple[Any, Any]:
    def _infer_sam_kind(model_id: str) -> str:
        model_id_l = model_id.lower()

        if 'sam-hq' in model_id_l or 'sam_hq' in model_id_l:
            return 'sam_hq'

        # NOTE: At the moment SAM2 is not supported
        # if 'sam2' in model_id_l or 'sam-2' in model_id_l:
        #     return 'sam2'

        if '/sam-vit-' in model_id_l or 'sam-vit-' in model_id_l:
            return 'sam'

        raise ValueError(
            f'Cannot infer SAM backend from model_id={model_id!r}. '
            "Expected a SAM, or SAM-HQ Hugging Face model id."
        )

    sam_kind = _infer_sam_kind(model_id)

    key = CacheKey(
        kind=f'sam:{sam_kind}',
        ref=model_id,
        device=device,
        dtype=str(dtype).replace('torch.', ''),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    if sam_kind == 'sam':
        from transformers import SamModel, SamProcessor
        processor_cls = SamProcessor
        model_cls = SamModel

    # NOTE: At the moment SAM2 is not supported
    # elif sam_kind == 'sam2':
    #     from transformers import Sam2Model, Sam2Processor
    #     processor_cls = Sam2Processor
    #     model_cls = Sam2Model

    elif sam_kind == 'sam_hq':
        from transformers import SamHQModel, SamHQProcessor
        processor_cls = SamHQProcessor
        model_cls = SamHQModel

    else:
        raise ValueError(f'Unsupported SAM backend: {sam_kind!r}')

    processor = processor_cls.from_pretrained(model_id)
    model = model_cls.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()

    return ModelCache.put(key, (processor, model))


def get_dinov2_encoder(
    model_id: str = 'facebook/dinov2-base',
    *,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> tuple[Any, Any]:
    """
    Load and cache a DINOv2 image encoder.

    The returned pair is ``(processor, model)`` and is intended for image
    feature extraction / visual similarity. The model is loaded through
    Transformers ``AutoImageProcessor`` and ``AutoModel``.

    Parameters
    ----------
    model_id : str, default='facebook/dinov2-base'
        Hugging Face model identifier for the DINOv2 checkpoint.
    device : str, default='cuda'
        Device where the model should run.
    dtype : torch.dtype, default=torch.float32
        Torch dtype used to load the model weights.

    Returns
    -------
    tuple[Any, Any]
        Cached ``(processor, model)`` pair.
    """
    from transformers import AutoImageProcessor, AutoModel

    key = CacheKey(
        kind='dinov2_encoder',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    return ModelCache.put(key, (processor, model))


def get_insightface(
    *,
    model_name: str,
    det_size: Tuple[int, int],
    device: str,
) -> FaceAnalysis:
    """
    Load and cache an InsightFace model pack.

    Notes
    -----
    Official pretrained packs are for non-commercial research only, separately
    from the MIT code license. See the `InsightFace licensing policy
    <https://github.com/deepinsight/insightface#license>`_.
    """
    from insightface.app import FaceAnalysis

    key = CacheKey(
        kind='insightface',
        ref=f'{model_name}:{int(det_size[0])}x{int(det_size[1])}',
        device=device,
        dtype='na'
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    if isinstance(device, str) and device.startswith('cuda'):
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        # ctx_id: -1 for CPU, 0..N for GPU index
        ctx_id = 0
        if ':' in device:
            try:
                ctx_id = int(device.split(':', 1)[1])
            except Exception:
                ctx_id = 0
    else:
        providers = ['CPUExecutionProvider']
        ctx_id = -1

    app = FaceAnalysis(
        name=model_name,
        providers=providers
    )
    app.prepare(
        ctx_id=ctx_id,
        det_size=(int(det_size[0]), int(det_size[1]))
    )

    return ModelCache.put(key, app)


def get_face_swapper(*, model_name: str, device: str) -> FaceSwapperRuntime:
    """
    Load or retrieve a cached SimSwap runtime.

    The selected swapper and its CrossFace embedding converter are downloaded
    from the corresponding FaceFusion model repositories. Sessions are cached
    together because they form one backend-specific inference contract.

    Parameters
    ----------
    model_name : str
        Supported SimSwap model identifier.
    device : str
        Runtime device, such as ``'cpu'`` or ``'cuda'``.

    Returns
    -------
    FaceSwapperRuntime
        Cached ONNX sessions, input size, and normalization parameters.

    Raises
    ------
    ValueError
        If ``model_name`` is not supported.
    RuntimeError
        If CUDA is requested but unavailable in ONNX Runtime.

    Notes
    -----
    The supported SimSwap weights are non-commercial; see `FaceFusion model
    licenses <https://docs.facefusion.io/introduction/licenses#simswap>`_ and
    the `SimSwap license <https://github.com/neuralchen/SimSwap#license>`_.
    The CrossFace converter is separately listed under OpenRAIL-M by FaceFusion;
    that license does not replace the swapper weights' terms.
    """
    try:
        model = _FACE_SWAPPER_MODELS[model_name]
    except KeyError as exc:
        supported = ', '.join(sorted(_FACE_SWAPPER_MODELS))
        raise ValueError(
            f'Unsupported face swapper {model_name!r}; expected one of: {supported}'
        ) from exc

    key = CacheKey(
        kind='face_swapper',
        ref=model_name,
        device=device,
        dtype='float32',
    )
    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    swapper_path = hf_hub_download(
        repo_id=model['repo_id'],
        filename=model['filename'],
    )
    converter_path = hf_hub_download(
        repo_id='facefusion/models-3.4.0',
        filename='crossface_simswap.onnx',
    )

    available = set(ort.get_available_providers())
    providers = ['CPUExecutionProvider']
    if str(device).lower().startswith('cuda'):
        if 'CUDAExecutionProvider' not in available:
            raise RuntimeError(
                'CUDA was requested for FaceSwap, but ONNX Runtime does not '
                'provide CUDAExecutionProvider'
            )
        providers.insert(0, 'CUDAExecutionProvider')

    runtime = FaceSwapperRuntime(
        converter=ort.InferenceSession(converter_path, providers=providers),
        swapper=ort.InferenceSession(swapper_path, providers=providers),
        size=int(model['size']),
        mean=model['mean'],
        std=model['std'],
    )
    return ModelCache.put(key, runtime)


def resolve_reconstruction_assets(
    *,
    repo_id: str,
    revision: str = 'main',
) -> dict[str, Path]:
    """
    Resolve three required assets through the standard Hugging Face cache.

    Parameters
    ----------
    repo_id : str
        Dataset repository holding the external assets.
    revision : str, optional
        Hugging Face asset revision. Default: ``'main'``.

    Returns
    -------
    dict[str, pathlib.Path]
        Required asset paths keyed by filename.

    Notes
    -----
    Cache location follows the same Hugging Face defaults and global environment
    settings as other Morphalo weights, normally ``~/.cache/huggingface/hub``.
    The node does not introduce a separate asset directory or cache override.
    """
    from huggingface_hub import hf_hub_download
    from third_party.tddfa_v3.runtime import ASSET_FILENAMES

    return {
        name: Path(hf_hub_download(
            repo_id=repo_id, repo_type='dataset', revision=revision,
            filename=f'assets/{name}',
        )) for name in ASSET_FILENAMES
    }


def get_face_reconstruction_model(
    *, device: str = 'cpu',
    repo_id: str, revision: str = 'main',
) -> FaceReconstructionRuntime:
    """
    Load or reuse the official ResNet-50 reconstruction checkpoint and bases.

    Parameters
    ----------
    device : str, optional
        Torch inference device. Default: ``'cpu'``.
    repo_id : str
        Asset dataset repository.
    revision : str, optional
        Asset revision used when downloading.

    Returns
    -------
    FaceReconstructionRuntime
        Cached network, decoder, five-point reference, and triangulation.
    """
    from third_party.tddfa_v3.runtime import FaceReconstructionRuntime

    paths = resolve_reconstruction_assets(repo_id=repo_id, revision=revision)
    signature = '|'.join(
        f'{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}'
        for path in paths.values()
    )
    key = CacheKey('tddfa_v3', signature, str(device), 'float32')
    cached = ModelCache.get(key)
    if cached is not None:
        return cached
    runtime = FaceReconstructionRuntime(assets=paths, device=device)
    return ModelCache.put(key, runtime)


def get_instanthmr_model(
    *,
    checkpoint: Path | dict[str, str],
    rig_path: Path,
    device: str,
) -> InstantHMRRuntime:
    """
    Load or reuse the InstantHMR network and MHR mesh decoder.

    Parameters
    ----------
    checkpoint : pathlib.Path or dict[str, str]
        Local safetensors path or a Hugging Face mapping with ``repo_id``,
        ``filename``, and optional ``revision``.
    rig_path : pathlib.Path
        Local MHR v1.0.1 LOD 1 TorchScript model.
    device : str
        Torch device for the InstantHMR network.

    Returns
    -------
    InstantHMRRuntime
        Runtime cached by device and both asset paths, sizes, and
        modification times.
    """
    from third_party.instanthmr.runtime import InstantHMRRuntime

    if isinstance(checkpoint, dict):
        from huggingface_hub import hf_hub_download

        checkpoint = Path(
            hf_hub_download(
                repo_id=checkpoint['repo_id'],
                filename=checkpoint['filename'],
                revision=checkpoint.get('revision'),
            )
        )

    signature = '|'.join(
        f'{path}:{path.stat().st_size}:{path.stat().st_mtime_ns}'
        for path in (checkpoint, rig_path)
    )
    key = CacheKey('instanthmr', signature, device, 'float32')
    cached = ModelCache.get(key)

    if cached is not None:
        return cached

    return ModelCache.put(key, InstantHMRRuntime(checkpoint, rig_path, device))


def get_mediapipe_face_landmarker(
    *,
    model_asset_path: str,
    device: str,
    output_facial_transformation_matrixes: bool = False,
):
    """
    Cached MediaPipe FaceLandmarker (Tasks API).

    Note:
    - Despite the historical function name, this loads a FaceLandmarker model
      (e.g. face_landmarker.task). It's used to get face landmarks (and derive a
      bbox from them), not FaceDetector.
    - `device` is kept for cache-key consistency with the rest of the project.
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = Path(str(model_asset_path)).expanduser().resolve()
    if not model_path.exists() or not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    key = CacheKey(
        kind=(
            'mediapipe_face_landmarker_with_transform'
            if output_facial_transformation_matrixes
            else 'mediapipe_face_landmarker'
        ),
        ref=str(model_path),
        device=str(device),
        dtype="na",
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))

    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=(
            output_facial_transformation_matrixes
        ),
    )

    landmarker = mp_vision.FaceLandmarker.create_from_options(options)
    return ModelCache.put(key, landmarker)


def get_mediapipe_pose_landmarker(
    *,
    model_asset_path: str,
    device: str,
):
    """
    Cached MediaPipe PoseLandmarker (Tasks API).

    Parameters
    ----------
    model_asset_path : str
        Path to the MediaPipe PoseLandmarker `.task` model file.
    device : str
        Logical device string kept for cache-key consistency with the rest
        of the project. MediaPipe Tasks does not currently use it here as
        an execution selector, but it is still part of the cache identity.

    Returns
    -------
    Any
        A cached MediaPipe `PoseLandmarker` instance configured for
        single-image inference.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.

    Notes
    -----
    This mirrors the caching strategy already used for
    `get_mediapipe_face_landmarker`.

    The landmarker is configured for image mode because `SubjectCrop`
    performs per-image analysis rather than video or live-stream inference.
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = Path(str(model_asset_path)).expanduser().resolve()
    if not model_path.exists() or not model_path.is_file():
        raise FileNotFoundError(f'MediaPipe model not found: {model_path}')

    key = CacheKey(
        kind='mediapipe_pose_landmarker',
        ref=str(model_path),
        device=str(device),
        dtype='na',
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))

    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        output_segmentation_masks=False,
    )

    landmarker = mp_vision.PoseLandmarker.create_from_options(options)
    return ModelCache.put(key, landmarker)


def get_mediapipe_hand_landmarker(
    *,
    model_asset_path: str,
    device: str,
):
    """
    Cached MediaPipe HandLandmarker (Tasks API).

    Parameters
    ----------
    model_asset_path : str
        Path to the MediaPipe HandLandmarker `.task` model file.
    device : str
        Logical device string kept for cache-key consistency with the rest
        of the project. MediaPipe Tasks does not currently use it here as
        an execution selector, but it is still part of the cache identity.

    Returns
    -------
    Any
        A cached MediaPipe `HandLandmarker` instance configured for
        single-image inference.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.

    Notes
    -----
    The landmarker is configured for image mode because the current scoring
    pipeline performs per-image analysis rather than video or live-stream
    inference.

    The configuration allows detecting up to two hands, which is the most
    natural choice for character images and portraits.
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = Path(str(model_asset_path)).expanduser().resolve()
    if not model_path.exists() or not model_path.is_file():
        raise FileNotFoundError(f'MediaPipe model not found: {model_path}')

    key = CacheKey(
        kind='mediapipe_hand_landmarker',
        ref=str(model_path),
        device=str(device),
        dtype='na',
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))

    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    landmarker = mp_vision.HandLandmarker.create_from_options(options)
    return ModelCache.put(key, landmarker)


def get_grounding_dino(
    model_id: str = "IDEA-Research/grounding-dino-tiny",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    key = CacheKey(
        kind='grounding_dino',
        ref=model_id,
        device=device,
        dtype=dtype_key(dtype),
    )

    cached = ModelCache.get(key)
    if cached is not None:
        return cached

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    return ModelCache.put(key, (processor, model))


def get_anny_model(
    *,
    device: str = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> Anny:
    """
    TODO
    """
    import anny

    key = CacheKey(
        kind='anny_model',
        ref='anny',
        device=device,
        dtype=dtype_key(dtype),
    )

    model: anny.Anny = ModelCache.get(key)

    if model is None:
        model = anny.Anny(
            rig='anny',
            topology='anny',
            phenotypes='all',
            local_changes='default',
            pose_parameterization='local-bone',
        ).to(device=device, dtype=dtype).eval()

        ModelCache.put(key, model)

    return model


def get_anny_keypoints_regressor(*, device: str = 'cpu', dtype: torch.dtype = torch.float32):
    """
    Return the COCO regressor for Morphalo's cached Anny topology.

    Parameters
    ----------
    device, dtype : str, torch.dtype
        Match the model whose posed vertices will be regressed.

    Returns
    -------
    anny.keypoints.KeypointsRegressor
        Fixed weights shared across sources. Calling the module on a model
        output preserves gradients to the vertices, pose and body shape.
    """
    from anny.keypoints import KeypointsRegressor

    key = CacheKey(kind='anny_keypoints', ref='anny-coco',
                   device=device, dtype=dtype_key(dtype))
    regressor = ModelCache.get(key)
    if regressor is None:
        model = get_anny_model(device=device, dtype=dtype)
        regressor = KeypointsRegressor.coco(model).eval()
        ModelCache.put(key, regressor)
    return regressor
