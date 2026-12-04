# SPDX-License-Identifier: Apache-2.0
"""``mlx_lm.models.qwen4_moe``: Qwen4 in the shape an mlx-lm rank loads.

The layers and kernels are the vendored mlx-vlm tree's. This adds a text-only
root whose parameter paths match the checkpoint, and the Lightning MTP roles of
a cluster: rank zero holds the draft head, the other ranks replay its verify
forwards. Single-node serving does not use this module.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from omlx.model_discovery import _VISION_WEIGHT_PREFIXES
from omlx.patches.mlx_lm_mtp import is_mtp_active
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

# ``mlx_vlm.models.qwen4_exp`` resolves to oMLX's vendored tree only after this.
apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp import language as _language  # noqa: E402
from mlx_vlm.models.qwen4_exp import qwen4_exp as _vendored  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import ModelConfig  # noqa: E402

# Ranks shard the decoder layers; no pipeline() exists for this model.
SUPPORTS_PIPELINE = False
# The Lightning MTP head. Only rank zero, which drafts, loads it; the planner
# charges it there.
CLUSTER_UNLOADED_WEIGHT_PREFIXES = _vendored._MTP_PREFIXES
CLUSTER_MTP_WEIGHT_PREFIXES = _vendored._MTP_PREFIXES


class ModelArgs(ModelConfig):
    """``ModelConfig`` without its vision tower: ranks serve text."""

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> ModelArgs:
        args = super().from_dict(params)
        args.vision_config = None
        return args


class Model(nn.Module):
    """Qwen4 text model, presented the way mlx-lm loads and serves one."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = self.config = args
        self.model_type = args.model_type
        self.language_model = _language.LanguageModel(args.text_config, args)
        if not (is_mtp_active() and _language.get_mtp_runtime().enabled):
            return
        language_model = self.language_model
        if mx.distributed.init().rank() == 0:
            # Root-level, as in the checkpoint; the language model only refers to it.
            self.mtp = _language.Qwen4ExpMTPModule(args.text_config)
            language_model.bind_mtp_owner(self)
        else:
            language_model._enable_mtp_decode_markers()
            language_model._omlx_mtp_verify_only = True

    def __call__(self, inputs: mx.array, cache: Any = None, **kwargs: Any) -> Any:
        if kwargs:
            # A Lightning MTP forward (return_hidden, n_confirmed) returns the
            # vendored output with its hidden and rollback states.
            return self.language_model(inputs, cache=cache, **kwargs)
        return self.language_model(inputs, cache=cache).logits

    def mtp_forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.language_model.mtp_forward(*args, **kwargs)

    def make_mtp_cache(self) -> Any:
        return self.language_model.make_mtp_cache()

    def rollback_speculative_cache(self, *args: Any) -> Any:
        return self.language_model.rollback_speculative_cache(*args)

    @property
    def model(self) -> Any:
        """The decoder, where mlx-lm and the cluster worker read ``layers``."""
        return self.language_model.model

    @property
    def layers(self) -> list:
        return self.language_model.model.layers

    def make_cache(self) -> list:
        return self.language_model.make_cache()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        text = {
            k: v
            for k, v in weights.items()
            if not k.startswith(_VISION_WEIGHT_PREFIXES)
        }
        sanitized = _vendored.Model.sanitize(self, text)
        if "mtp" not in self:
            sanitized = {k: v for k, v in sanitized.items() if not k.startswith("mtp.")}
        return sanitized

    def load_weights(self, weights: Any, strict: bool = True) -> Any:
        # The vendored load also joins a resident PLE table, which would read
        # every row on every rank; the tensor strategy joins each rank's share.
        result = super().load_weights(weights, strict=strict)
        if "mtp" not in self:
            _language.fuse_hyper_connection_projections(self)
        _language.compile_hyper_connections(self)
        return result
