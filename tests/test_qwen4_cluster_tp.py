# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (``qwen4_moe``) served by two tensor-parallel cluster ranks."""

from __future__ import annotations

import json

import pytest
from test_cluster_planner import _write_safetensors
from test_deepseek_v41 import run_two_ranks

from omlx.cluster.planner import (
    NodeBudget,
    PlanningError,
    complete_model_layout,
    plan_hybrid,
)

GIB = 1024**3

# Qwen4-35B-A3B-oQ4e-mtp's text geometry.
_QWEN4_35B = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "rms_norm_eps": 1e-6,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "ple_layer_ids": [2],
    "eos_token_id": 248044,
}


def _qwen4_checkpoint(path):
    """Its config and tensor names, with small tensors: the PLE table in layer
    1, a root-level MTP head and a vision tower."""
    config = {
        "model_type": "qwen4_moe",
        "text_config": _QWEN4_35B,
        "vision_config": {"depth": 1},
        "quantization": {"group_size": 64, "bits": 4},
    }
    (path / "config.json").write_text(json.dumps(config))
    tensors = [("language_model.model.embed_tokens.weight", 100)]
    for layer in range(4):
        prefix = f"language_model.model.layers.{layer}"
        tensors += [
            (f"{prefix}.mlp.switch_mlp.down_proj.weight", 1000),
            (f"{prefix}.linear_attn.out_proj.weight", 100),
        ]
    tensors += [
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
            4000,
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight",
            4000,
        ),
        ("mtp.layers.0.mlp.switch_mlp.down_proj.weight", 500),
        ("vision_tower.blocks.0.attn.qkv.weight", 700),
    ]
    _write_safetensors(path / "model.safetensors", tensors)


def test_planner_offers_qwen4_two_ranks_and_refuses_three(tmp_path):
    _qwen4_checkpoint(tmp_path)
    layout = complete_model_layout(tmp_path)

    assert layout.supports_tensor_parallel
    # Q and KV heads, GDN key and value heads, and the 512-wide expert
    # projections' eight quantization groups.
    assert set(layout.tensor_parallel_divisors) == {16, 2, 32, 8}
    # The PLE table is layer bytes, so tensor parallelism halves it; the
    # vision tower is never loaded and the MTP head is rank zero's alone.
    assert layout.layer_weight_bytes == (1100, 9100, 1100, 1100)
    assert layout.fixed_weight_bytes == 100
    assert layout.mtp_weight_bytes == 500

    nodes = [NodeBudget(name, 64 * GIB, rank=i) for i, name in enumerate("ab")]
    plan = plan_hybrid(layout, nodes, tensor_parallel_size=2)
    assert [a.tensor_parallel_size for a in plan.assignments] == [2, 2]
    three = [NodeBudget(name, 64 * GIB, rank=i) for i, name in enumerate("abc")]
    with pytest.raises(PlanningError, match="divisible"):
        plan_hybrid(layout, three, tensor_parallel_size=3)


# Small, but every split the strategy makes is real: two GDN key heads, two KV
# heads, quantization groups on each side of every row-parallel cut, and a
# quantizable PLE table in four row shards.
_TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 3,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "max_position_embeddings": 512,
    "hc_count": 2,
    "hc_lowrank": 8,
    "layer_types": [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ],
    "ple_layer_ids": [1],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 3,
    "ngram_size": 3,
    "heads_per_ngram": 1,
    "ngram_vocab_size_base": 97,
    "make_ngram_vocab_size_divisible_by": 4,
    "split_ngram_parts": 4,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "indexer_compress_ratio": 2,
    "eos_token_id": 1,
    "rope_parameters": {
        "rope_type": "default",
        "mrope_section": [4, 2, 2],
        "rope_theta": 10_000,
        "partial_rotary_factor": 1.0,
    },
}

# One rank: the tiny model against the same weights unsharded, through chunked
# prefill (QSA past its token budget), a verify block whose partial accept
# rolls back GDN, QSA and PLE state, and decode. Each rank also reports what
# it holds.
_RANK = """
import json
import os
import sys
# fp32 matmuls in TF32 round far above the tolerance; pin it whoever runs this.
os.environ["MLX_ENABLE_TF32"] = "0"
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
group = mx.distributed.init(backend="ring", strict=True)
from omlx.cluster.inference_worker import _validate_loaded_stage
from omlx.cluster.planner import PipelineAssignment
from omlx.cluster.tensor_strategies import apply_tensor_strategy
from omlx.patches.qwen4_mlx_lm import apply_qwen4_mlx_lm_patch
assert apply_qwen4_mlx_lm_patch()
from mlx_lm.models import qwen4_moe

text = json.loads(sys.argv[1])
args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": text})
mx.random.seed(7)
prompt = mx.random.randint(2, 128, (1, 40))
block = mx.random.randint(2, 128, (1, 4))

def build(bits=None):
    mx.random.seed(11)
    model = qwen4_moe.Model(args)
    if bits:
        nn.quantize(
            model,
            32,
            bits,
            class_predicate=lambda path, module: hasattr(module, "to_quantized")
            and module.weight.shape[-1] % 32 == 0,
        )
    mx.eval(model.parameters())
    return model

def run(model):
    # One evaluation per step, as in serving, keeps collectives in order.
    lm = model.language_model
    cache = model.make_cache()
    outs = []
    for chunk in (prompt[:, :24], prompt[:, 24:]):
        outs.append(model(chunk, cache=cache))
        mx.eval(outs[-1])
    verified = lm(block, cache=cache, return_hidden=True)
    mx.eval(verified.logits)
    outs.append(verified.logits)
    lm.rollback_speculative_cache(cache, verified.gdn_states, 1, block.shape[1])
    token = block[:, 1:2]
    for _ in range(3):
        outs.append(model(token, cache=cache))
        mx.eval(outs[-1])
        token = mx.argmax(outs[-1][:, -1:], -1)
    return outs

def held_bytes(model):
    kinds = {"ple": 0, "experts": 0, "attention": 0, "whole": 0}
    for path, value in tree_flatten(model.parameters()):
        if ".ngram_embedding." in path and not path.endswith("weight_scale"):
            kinds["ple"] += value.nbytes
        elif ".switch_mlp." in path or ".shared_expert." in path:
            kinds["experts"] += value.nbytes
        elif any(part in path for part in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.", ".in_proj_", ".out_proj.")):
            kinds["attention"] += value.nbytes
        else:
            kinds["whole"] += value.nbytes
    return kinds

report = {}
for bits in (None, 4):
    reference = run(build(bits))
    model = build(bits)
    before = held_bytes(model)
    assert apply_tensor_strategy(model, group, mx_module=mx) == "qwen4"
    # The check a cluster rank runs on its loaded model before serving.
    _validate_loaded_stage(model, PipelineAssignment(
        node_id="n", rank=group.rank(), start_layer=0, end_layer=len(model.layers),
        layer_weight_bytes=0, fixed_weight_bytes=0, reserve_bytes=0, capacity_bytes=1,
        tensor_parallel_rank=group.rank(), tensor_parallel_size=2,
    ))
    after = held_bytes(model)
    # Each rank holds half the PLE rows, experts and attention, never all of them.
    for kind in ("ple", "experts", "attention"):
        assert 2 * after[kind] == before[kind], (kind, before[kind], after[kind])
    got = run(model)
    worst = 0.0
    for r, g in zip(reference, got):
        assert mx.allclose(r, g, atol=1e-4, rtol=1e-4).item(), mx.abs(r - g).max().item()
        assert mx.array_equal(mx.argmax(r, -1), mx.argmax(g, -1)).item()
        worst = max(worst, mx.abs(r - g).max().item())
    report[str(bits)] = {"before": before, "after": after, "worst": worst}
print(json.dumps({"rank": group.rank(), "ok": True, "held": report}), flush=True)
"""


@pytest.mark.slow
def test_qwen4_tensor_parallel_matches_single_process(tmp_path):
    run_two_ranks(tmp_path, _RANK, json.dumps(_TEXT))


# One rank of a TP=2 deployment decoding with Lightning MTP: rank zero drafts
# and decides, rank one replays its verify forwards. A random head drafts
# nothing acceptable, so rank zero drafts the expected tokens with every third
# block corrupted, covering full and partial accepts. Greedy output must equal
# plain single-process decoding on both ranks.
_MTP_RANK = """
import json
import os
import sys
os.environ["MLX_ENABLE_TF32"] = "0"
import mlx.core as mx
group = mx.distributed.init(backend="ring", strict=True)
from mlx_lm.generate import BatchGenerator
from omlx.cluster.control_plane import RankControlPlane
from omlx.cluster.inference_worker import _arm_cluster_mtp
from omlx.cluster.performance import execution_profile
from omlx.cluster.runtime_optimizations import install_runtime_optimizations
from omlx.cluster.tensor_strategies import apply_tensor_strategy
from omlx.patches import mlx_lm_mtp
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import prompt_priming
from omlx.patches.qwen4_mlx_lm import apply_qwen4_mlx_lm_patch
assert apply_qwen4_mlx_lm_patch() and mlx_lm_mtp.apply_mlx_lm_mtp_patch()
from mlx_lm.models import qwen4_moe
from mlx_vlm.models.qwen4_exp import language

# What configure_qwen4_exp_runtime finds in a checkpoint with an mtp.* head.
language._MTP_RUNTIME = language.Qwen4ExpMTPRuntime(enabled=True, checkpoint_prefix="mtp.")
text, port, depth = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rank = group.rank()
mlx_lm_mtp.set_mtp_active(True)
mlx_lm_mtp.set_mtp_depth(depth, fixed=True)
args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": text})

def build():
    mx.random.seed(11)
    model = qwen4_moe.Model(args)
    mx.eval(model.parameters())
    lm = model.language_model
    assert (lm.get_mtp_module() is not None) == (rank == 0)
    assert lm._omlx_mtp_decode_enabled and lm._omlx_mtp_chain
    return model

mx.random.seed(7)
prompt = mx.random.randint(2, 128, (600,)).tolist()
limit = 24

# Plain greedy decoding through the unsharded forward.
lm = build().language_model
with prompt_priming.suppress_capture():
    cache = lm.make_cache()
    logits = lm(mx.array([prompt]), cache=cache).logits
    reference = []
    for _ in range(limit):
        token = mx.argmax(logits[:, -1], -1)
        reference.append(int(token.item()))
        logits = lm(token[None], cache=cache).logits

model = build()
assert apply_tensor_strategy(model, group, mx_module=mx) == "qwen4"

cycles = []
original = bg._run_verify_cycle_chain
def counted(*a, **k):
    cycles.append(1)
    return original(*a, **k)
bg._run_verify_cycle_chain = counted
accepted = []
from omlx.cluster.mtp_sync import ClusterMtpSync
share_result = ClusterMtpSync.share_cycle_result
def recorded(self, *a):
    result = share_result(self, *a)
    accepted.append(result[0])
    return result
ClusterMtpSync.share_cycle_result = recorded

def oracle_drafts(gen_batch, state, *_args, **_kwargs):
    # state.next_main is the last committed token, so drafts start after it.
    done = len(gen_batch.tokens[0]) - len(prompt) + len(state.queue)
    ids = (reference[done : done + depth] + [0] * depth)[:depth]
    if done % 3 == 0:
        ids[-1] = (ids[-1] + 1) % 128
    state.drafts = mx.array(ids, dtype=mx.uint32)
    state.draft_lps, state.draft_accept_lps = [], []
if rank == 0:
    bg._chain_next_drafts = oracle_drafts

with (
    RankControlPlane(
        rank=rank, world_size=2, host="127.0.0.1", port=port, token="qwen4-mtp-test"
    ) as plane,
    install_runtime_optimizations(
        model,
        group,
        execution_profile("balanced", sampling_rank_only=False),
        batchable=True,
        pipeline_parallel=False,
    ),
):
    # The worker's own vote: rank zero must find the root-level head.
    sync = _arm_cluster_mtp(model, group, rank, mx)
    assert sync is not None
    sync.control_plane = plane
    # Several prefill chunks: rank zero primes MTP from each chunk's hidden.
    gen = BatchGenerator(
        model, sampler=lambda lp: mx.argmax(lp, -1), max_tokens=limit, prefill_step_size=128
    )
    tokens = []
    try:
        gen.insert([prompt], max_tokens=[limit])
        for _ in range(4 * limit):
            _, responses = gen.next()
            tokens.extend(response.token for response in responses)
            if any(response.finish_reason for response in responses):
                break
    finally:
        gen.close()
assert cycles, "Lightning MTP never ran a verify cycle"
assert tokens == reference, (tokens, reference)
assert len(accepted) == len(cycles)
assert max(accepted) == depth and 0 < min(accepted) < depth, accepted
print(json.dumps({"rank": rank, "ok": True, "cycles": len(cycles), "accepted": accepted}), flush=True)
"""


@pytest.mark.slow
def test_qwen4_cluster_lightning_mtp_matches_greedy_decoding(tmp_path):
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    text = dict(_TEXT, mtp_num_hidden_layers=1)
    run_two_ranks(tmp_path, _MTP_RANK, json.dumps(text), port, 3)
