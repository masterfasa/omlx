# SPDX-License-Identifier: Apache-2.0
"""Let mlx-lm load Qwen4 (``qwen4_moe``, ``qwen4_exp``), so the cluster can serve it.

A cluster rank is an ``mlx_lm.server``. Pinned mlx-lm has no Qwen4, and oMLX
serves the model on one Mac through its vendored mlx-vlm tree. This registers
``mlx_lm.models.qwen4_moe`` and ``mlx_lm.models.qwen4_exp`` as a text-only
adapter over that tree. A rank holds the tensor-parallel slice that
``omlx.cluster.tensor_strategies`` cuts.
"""

from __future__ import annotations

import importlib
import logging
import sys

logger = logging.getLogger(__name__)

_MODEL_TYPES = ("qwen4_moe", "qwen4_exp")


def apply_qwen4_mlx_lm_patch() -> bool:
    """Make Qwen4 loadable by mlx-lm. Safe to call repeatedly."""

    try:
        from . import model
    except Exception as exc:  # noqa: BLE001 - a missing vendor tree must not abort
        logger.warning("Could not register mlx-lm Qwen4: %s", exc)
        return False
    package = importlib.import_module("mlx_lm.models")
    for model_type in _MODEL_TYPES:
        sys.modules[f"mlx_lm.models.{model_type}"] = model
        setattr(package, model_type, model)
    return True


__all__ = ["apply_qwen4_mlx_lm_patch"]
