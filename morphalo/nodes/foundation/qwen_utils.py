from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from morphalo.nodes.common.config_resolve import resolve_dtype, resolve_seed


# For Qwen nodes that expose model.device_map, only Accelerate's 'balanced'
# placement is supported. Qwen-Image-2.1 uses device and CPU-offload settings.
ALLOWED_DEVICE_MAPS = {'balanced'}
DEFAULT_QWEN_IMAGE21_MODEL_ID = 'Qwen/Qwen-Image-2.1'
QWEN_IMAGE21_TURBO_MODEL_ID = 'Qwen/Qwen-Image-2.1-Turbo'


@dataclass(frozen=True)
class QwenModelConfig:
    """
    Resolved model/runtime settings shared by Qwen foundation nodes.
    """

    model_id: str
    checkpoint: Any
    dtype: torch.dtype
    device_map: str


@dataclass(frozen=True)
class QwenImage21ModelConfig:
    """Runtime settings that identify a cached Qwen-Image-2.1 pipeline."""

    model_id: str
    dtype: torch.dtype
    device: str
    cpu_offload: bool
    vae_tiling: bool


@dataclass(frozen=True)
class QwenImageParams:
    """
    Resolved inference parameters for the Qwen text-to-image node.
    """

    steps: int
    guidance_scale: Optional[float]
    true_cfg_scale: Optional[float]
    height: Optional[int]
    width: Optional[int]


@dataclass(frozen=True)
class QwenImageEditParams:
    """
    Resolved inference parameters for the single-image edit node.
    """

    steps: int
    true_cfg_scale: Optional[float]
    height: Optional[int]
    width: Optional[int]


@dataclass(frozen=True)
class QwenImageEditPlusParams:
    """
    Resolved inference parameters for the multi-image edit node.
    """

    steps: int
    true_cfg_scale: float
    height: Optional[int]
    width: Optional[int]
    max_images: Optional[int]


@dataclass(frozen=True)
class QwenImage21Params:
    """Resolved inference and PNG output settings for Qwen-Image-2.1."""

    steps: int
    inference_kwargs: dict[str, Any]
    output: str
    background_color: tuple[int, int, int] | None


def _model_section(spec: Any) -> Dict[str, Any]:
    return spec.get('model', {}) if isinstance(spec, dict) else {}


def _params_section(spec: Any) -> Dict[str, Any]:
    return spec.get('params', {}) if isinstance(spec, dict) else {}


def _optional_int(params: Dict[str, Any], key: str) -> Optional[int]:
    value = params.get(key, None)
    return None if value is None else int(value)


def _optional_float(params: Dict[str, Any], key: str) -> Optional[float]:
    value = params.get(key, None)
    return None if value is None else float(value)


def validate_qwen_device_map(
    device_map: str,
    *,
    node_name: str,
    supported_by: str,
) -> None:
    """
    Validate the restricted Qwen ``model.device_map`` contract.

    The current Qwen nodes intentionally support only ``'balanced'`` because
    that is the tested Diffusers placement mode for these pipelines in Morphalo.
    ``node_name`` and ``supported_by`` are kept separate so errors can name both
    the failing node and the underlying pipeline/feature that imposes the limit.
    """
    if device_map not in ALLOWED_DEVICE_MAPS:
        raise ValueError(
            f'{node_name} invalid model.device_map={device_map!r}. '
            f"Only 'balanced' is currently supported by {supported_by}."
        )


def resolve_qwen_model_config(
    spec: Any,
    *,
    default_model_id: str,
    node_name: str,
    supported_by: str,
) -> QwenModelConfig:
    """
    Resolve common Qwen model settings from a node spec.

    Reads ``model.id``, experimental ``model.checkpoint``, ``model.dtype``,
    and ``model.device_map``; applies the node-specific default model id;
    converts dtype through ``resolve_dtype``; and validates the shared
    device-map restriction.
    """
    model = _model_section(spec)
    device_map = model.get('device_map', 'balanced')
    validate_qwen_device_map(
        device_map,
        node_name=node_name,
        supported_by=supported_by,
    )
    return QwenModelConfig(
        model_id=model.get('id', default_model_id),
        checkpoint=model.get('checkpoint'),
        dtype=resolve_dtype(model.get('dtype', 'bf16')),
        device_map=device_map,
    )


def resolve_qwen_image21_device(spec: Any) -> str:
    """Read the execution device without resolving the rest of the model spec."""
    return (_model_section(spec) or {}).get('device', 'cuda')


def resolve_qwen_image21_model_config(spec: Any) -> QwenImage21ModelConfig:
    """Resolve model settings for Qwen-Image-2.1's device and CPU-offload path."""
    model = _model_section(spec) or {}
    if 'device_map' in model:
        raise ValueError('QwenImage21 uses model.device and model.cpu_offload, not model.device_map.')
    if model.get('checkpoint') is not None:
        raise ValueError('QwenImage21 uses model.id; model.checkpoint is unsupported.')

    return QwenImage21ModelConfig(
        model_id=model.get('id', DEFAULT_QWEN_IMAGE21_MODEL_ID),
        dtype=resolve_dtype(model.get('dtype', 'bf16')),
        device=resolve_qwen_image21_device(spec),
        cpu_offload=bool(model.get('cpu_offload', True)),
        vae_tiling=bool(model.get('vae_tiling', False)),
    )


def resolve_qwen_image_params(spec: Any) -> QwenImageParams:
    """
    Resolve parameters for ``QwenImage`` while preserving optional kwargs.

    ``guidance_scale``, ``true_cfg_scale``, ``height``, and ``width`` are
    returned as ``None`` when omitted so the node can avoid forwarding unsupported
    or inactive arguments to model variants that do not accept them.
    """
    params = _params_section(spec)
    return QwenImageParams(
        steps=int(params.get('steps', 25)),
        guidance_scale=_optional_float(params, 'guidance_scale'),
        true_cfg_scale=_optional_float(params, 'true_cfg_scale'),
        height=_optional_int(params, 'height'),
        width=_optional_int(params, 'width'),
    )


def resolve_qwen_image_edit_params(
    spec: Any,
    *,
    default_steps: int = 25,
) -> QwenImageEditParams:
    """
    Resolve common inference parameters for Qwen editing pipelines.

    ``true_cfg_scale`` and explicit output size remain optional. When omitted,
    the node lets the pipeline use its own defaults, including input-image-sized
    output where applicable.
    ``default_steps`` allows unified pipelines to set their own step default
    without changing the existing single-image edit node's behavior.
    """
    params = _params_section(spec)
    return QwenImageEditParams(
        steps=int(params.get('steps', default_steps)),
        true_cfg_scale=_optional_float(params, 'true_cfg_scale'),
        height=_optional_int(params, 'height'),
        width=_optional_int(params, 'width'),
    )


def resolve_qwen_image_edit_plus_params(spec: Any) -> QwenImageEditPlusParams:
    """
    Resolve parameters for ``QwenImageEditPlus``.

    Plus uses true CFG, matching ``QwenImageEdit``. ``guidance_scale`` is not
    exposed because non guidance-distilled Qwen edit models ignore it and
    Diffusers emits a warning when it is passed. ``max_images`` is validated here
    because it is a node-level guard over the resolved image sequence, not a
    pipeline argument.
    """
    params = _params_section(spec)
    max_images = _optional_int(params, 'max_images')
    if max_images is not None and max_images <= 0:
        raise ValueError(f'params.max_images must be > 0, got {max_images}')

    return QwenImageEditPlusParams(
        steps=int(params.get('steps', 40)),
        true_cfg_scale=float(params.get('true_cfg_scale', 4.0)),
        height=_optional_int(params, 'height'),
        width=_optional_int(params, 'width'),
        max_images=max_images,
    )


def resolve_qwen_image21_params(
    spec: Any,
    *,
    model_id: str,
    node_id: str,
) -> QwenImage21Params:
    """Resolve Qwen-Image-2.1 options and keep output settings out of inference kwargs."""
    edit_params = resolve_qwen_image_edit_params(
        spec,
        default_steps=8 if model_id == QWEN_IMAGE21_TURBO_MODEL_ID else 40,
    )
    params = _params_section(spec)
    if 'guidance_scale' in params:
        raise ValueError('QwenImage21 uses params.true_cfg_scale, not guidance_scale.')
    if 'use_kv_cache' in params and not isinstance(params['use_kv_cache'], bool):
        raise ValueError('QwenImage21 params.use_kv_cache must be a boolean.')

    output_resolution = _optional_int(params, 'output_resolution')
    for key, value in (
        ('steps', edit_params.steps),
        ('height', edit_params.height),
        ('width', edit_params.width),
        ('output_resolution', output_resolution),
    ):
        if value is not None and value <= 0:
            raise ValueError(f'QwenImage21 params.{key} must be > 0.')

    output = params.get('output', 'rgba')
    if output not in ('rgba', 'rgb'):
        raise ValueError("QwenImage21 params.output must be 'rgba' or 'rgb'.")
    background_color = None
    if output == 'rgb':
        from morphalo.nodes.preprocess.utils.color_ops import parse_color

        background_color = parse_color(params.get('background_color', 'black'), node_id=node_id)

    inference_kwargs = {
        key: value for key, value in (
            ('height', edit_params.height),
            ('width', edit_params.width),
            ('true_cfg_scale', edit_params.true_cfg_scale),
            ('output_resolution', output_resolution),
            ('use_kv_cache', params.get('use_kv_cache')),
        ) if value is not None
    }
    return QwenImage21Params(
        steps=edit_params.steps,
        inference_kwargs=inference_kwargs,
        output=output,
        background_color=background_color,
    )


def resolve_qwen_seed(spec: Any) -> int:
    """
    Resolve the common Qwen seed field, defaulting to ``'random'``.
    """
    seed_spec = spec.get('seed', 'random') if isinstance(spec, dict) else 'random'
    return resolve_seed(seed_spec)


def qwen_cpu_generator(seed: int) -> torch.Generator:
    """
    Create the CPU torch generator used by Qwen Diffusers pipelines.
    """
    return torch.Generator(device='cpu').manual_seed(seed)


def qwen_stats_device() -> str:
    """
    Return the CUDA stats device used around Qwen pipeline execution.
    """
    return 'cuda' if torch.cuda.is_available() else 'cpu'
