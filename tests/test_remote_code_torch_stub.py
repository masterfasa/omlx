# SPDX-License-Identifier: Apache-2.0
"""A remote-code tokenizer that names xgrammar loads on a torch-free install.

Qwen4's ``tokenization_qwen4.py`` imports xgrammar inside a method. transformers
still imports it before loading the file, and xgrammar imports torch at import
time. This runs in a subprocess with real torch blocked, so the result does not
depend on what the test machine has installed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

_DRIVER = textwrap.dedent(
    """
    import sys
    from importlib.machinery import PathFinder

    # Behave as an install without torch, whatever this machine has.
    _find_spec = PathFinder.find_spec.__func__

    def _find_spec_without_torch(cls, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            return None
        return _find_spec(cls, name, path, target)

    PathFinder.find_spec = classmethod(_find_spec_without_torch)
    sys.path.insert(0, sys.argv[2])

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(sys.argv[1])
    cls = get_class_from_dynamic_module(
        "tokenization_remote.RemoteTokenizer", sys.argv[1]
    )
    print(cls.__name__)
    """
)


_DISTRIBUTED_DRIVER = textwrap.dedent(
    """
    import asyncio
    import sys
    from importlib.machinery import PathFinder
    from types import SimpleNamespace

    _find_spec = PathFinder.find_spec.__func__

    def _find_spec_without_torch(cls, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            return None
        return _find_spec(cls, name, path, target)

    PathFinder.find_spec = classmethod(_find_spec_without_torch)
    sys.path.insert(0, sys.argv[2])

    from pathlib import Path
    import mlx_lm.utils as lm_utils
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from omlx.engine.distributed import DistributedBatchedEngine

    def _fake_load_tokenizer(path, tokenizer_config=None, eos_token_ids=None):
        cls = get_class_from_dynamic_module(
            "tokenization_remote.RemoteTokenizer", str(path)
        )
        return cls()

    lm_utils._download = lambda model, allow_patterns=None: Path(sys.argv[1])
    lm_utils.load_tokenizer = _fake_load_tokenizer

    deployment = SimpleNamespace(
        deployment_id="dep-remote-tok",
        model=sys.argv[1],
        backend="jaccl",
        world_size=2,
        plan_hash="0" * 64,
        trust_remote_code=True,
        hosts=[],
        execution=SimpleNamespace(
            max_kv_size=None,
            mtp=False,
            ced_prefill=False,
            a8_prefill=False,
            a8_prefill_min_tokens=128,
        ),
    )
    supervisor = SimpleNamespace(
        endpoint="http://127.0.0.1:1",
        start=lambda: {"type": "ready"},
        stop=lambda **kw: None,
    )
    engine = DistributedBatchedEngine(deployment)
    engine._supervisor = supervisor
    asyncio.run(engine.start())
    print(type(engine._tokenizer).__name__)
    """
)


def _write_remote_code_fixture(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "remote_fixture"}))
    (model / "tokenizer_config.json").write_text(
        json.dumps(
            {"auto_map": {"AutoTokenizer": ["tokenization_remote.RemoteTokenizer", None]}}
        )
    )
    (model / "tokenization_remote.py").write_text(
        textwrap.dedent(
            """
            class RemoteTokenizer:
                def init_grammar(self):
                    from grammar_fixture import TokenizerInfo

                    return TokenizerInfo
            """
        )
    )
    # Stands in for xgrammar: torch is needed at import, as xgrammar's is.
    site = tmp_path / "site"
    (site / "grammar_fixture").mkdir(parents=True)
    (site / "grammar_fixture" / "__init__.py").write_text(
        "import torch\nTokenizerInfo = object\n"
    )
    return model, site


def test_remote_code_tokenizer_naming_xgrammar_loads_without_torch(tmp_path):
    model, site = _write_remote_code_fixture(tmp_path)

    result = subprocess.run(
        [sys.executable, "-c", _DRIVER, str(model), str(site)],
        capture_output=True,
        text=True,
        env={
            "HF_MODULES_CACHE": str(tmp_path / "hf_modules"),
            "HF_HUB_OFFLINE": "1",
            "PATH": "/usr/bin:/bin",
        },
        cwd=Path(__file__).resolve().parents[1],
        timeout=300,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("RemoteTokenizer")


def test_distributed_engine_start_installs_torch_stub_before_tokenizer(tmp_path):
    """A bare-restart lazy load via DistributedEngine.start must install the torch stub."""
    model, site = _write_remote_code_fixture(tmp_path)

    result = subprocess.run(
        [sys.executable, "-c", _DISTRIBUTED_DRIVER, str(model), str(site)],
        capture_output=True,
        text=True,
        env={
            "HF_MODULES_CACHE": str(tmp_path / "hf_modules"),
            "HF_HUB_OFFLINE": "1",
            "PATH": "/usr/bin:/bin",
        },
        cwd=Path(__file__).resolve().parents[1],
        timeout=300,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("RemoteTokenizer")
