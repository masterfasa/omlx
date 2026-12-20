# SPDX-License-Identifier: Apache-2.0
"""Register oMLX Muse Glimmer ahead of upstream model discovery.

Retain its attention optimizations, image-first prompts, and processor."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_VENDOR_MLX_VLM = Path(__file__).resolve().parent / "vendor" / "mlx_vlm"

_MODEL_TYPE = "muse_glimmer"

_APPLIED = False


def apply_mlx_vlm_muse_glimmer_compat_patch() -> bool:
    """Install the vendored muse_glimmer module and mlx-vlm discovery hooks."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        _install_vendor_namespace()
        _import_vendor_modules()

        import mlx_vlm.prompt_utils as prompt_utils

        _register_prompt_format(prompt_utils)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Muse Glimmer mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Muse Glimmer mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _install_vendor_namespace() -> None:
    import mlx_vlm
    import mlx_vlm.models

    _append_package_path(mlx_vlm, _VENDOR_MLX_VLM)
    _append_package_path(mlx_vlm.models, _VENDOR_MLX_VLM / "models")


def _append_package_path(package: Any, path: Path) -> None:
    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return
    path_str = str(path)
    if path_str not in package_path:
        package_path.insert(0, path_str)


def _import_vendor_modules() -> None:
    # The shared activations shim must be importable before the model
    # package, whose language module does `from ..activations import swiglu`.
    # Importing the package also imports processing_muse_glimmer, which
    # registers MuseGlimmerProcessor with AutoProcessor as a side effect.
    importlib.import_module("mlx_vlm.models.activations")
    importlib.import_module(f"mlx_vlm.models.{_MODEL_TYPE}")


def _register_prompt_format(prompt_utils: Any) -> None:
    # apply_chat_template short-circuits to text-only formatting for any
    # model_type missing from MODEL_CONFIG, dropping image parts entirely.
    # The pinned get_message_json handles LIST_WITH_IMAGE_FIRST generically,
    # so the MODEL_CONFIG entry is the only registration needed (it is the
    # same one-line registration PR #1838 makes upstream).
    model_config = getattr(prompt_utils, "MODEL_CONFIG", None)
    message_format = getattr(prompt_utils, "MessageFormat", None)
    if isinstance(model_config, dict) and message_format is not None:
        placeholder = getattr(message_format, "LIST_WITH_IMAGE_FIRST", None)
        if placeholder is not None:
            model_config.setdefault(_MODEL_TYPE, placeholder)


def load_muse_glimmer_text_only(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load Muse Glimmer without instantiating or loading its vision tower."""
    import json

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.utils import load_processor

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer.config import ModelConfig
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model

    model_path = Path(path)
    raw_config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(raw_config)
    config.vision_config = None
    model = Model(config)

    vision_prefixes = (
        "vision_tower.",
        "model.vision_tower.",
        "vision_adapter.",
        "model.vision_adapter.",
        "vision_projection.",
        "model.vision_projection.",
        "perception_emb_norm.",
        "model.perception_emb_norm.",
    )
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")
    weights: dict[str, mx.array] = {}
    for shard in shards:
        for key, value in mx.load(str(shard)).items():
            if key.startswith(vision_prefixes):
                continue
            weights[key] = value
    weights = model.sanitize(weights)

    qcfg = raw_config.get("quantization")
    if isinstance(qcfg, dict):
        default_gs = int(qcfg.get("group_size", 64))
        default_bits = int(qcfg.get("bits", 4))
        default_mode = str(qcfg.get("mode", "affine"))

        def _predicate(mod_path: str, module: Any) -> bool | dict[str, Any]:
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                return False
            layer_cfg = qcfg.get(mod_path)
            if layer_cfg is False:
                return False
            if isinstance(layer_cfg, dict):
                return layer_cfg
            return f"{mod_path}.scales" in weights

        nn.quantize(
            model,
            group_size=default_gs,
            bits=default_bits,
            mode=default_mode,
            class_predicate=_predicate,
        )

    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    return model, processor


__all__ = [
    "apply_mlx_vlm_muse_glimmer_compat_patch",
    "is_applied",
    "load_muse_glimmer_text_only",
]
