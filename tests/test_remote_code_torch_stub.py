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


def test_remote_code_tokenizer_naming_xgrammar_loads_without_torch(tmp_path):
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
