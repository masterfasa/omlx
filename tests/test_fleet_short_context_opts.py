"""Regression tests for fleet <16K prefill/decode optimizations on v0.8.5."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels import nax_skinny_qmm
from omlx.patches.inkling2 import kernels, model as inkling2_model
from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy
from omlx.patches.qwen35_verify_qmm import row_exact_armed


def test_int8_prefill_gated_below_min_seq(monkeypatch):
    """S < _INT8_PREFILL_MIN_SEQ skips int8 Q.K^T prefill; S >= threshold uses it."""
    seen = []

    def fake_banded(q, k, v, rel, sink, **kwargs):
        seen.append(kwargs.get("int8_keys") is not None)
        return mx.zeros_like(q)

    monkeypatch.setattr(kernels, "banded_sink_attention", fake_banded)
    monkeypatch.setattr(kernels, "q8_decode_ok", lambda q, kv: False)
    monkeypatch.setattr(inkling2_model, "_INT8_PREFILL_MIN_SEQ", 64)

    class _FakeCodec:
        def prepare_queries(self, q):
            return q.astype(mx.float32)

        def dequantize_rotated(self, x, dtype):
            return mx.zeros(x.indices.shape, dtype=dtype)

        def _rotate_inverse(self, x):
            return x

    class _FakeKV:
        bits = 8
        key_codec = _FakeCodec()
        value_codec = _FakeCodec()

        def __init__(self, seq):
            self._seq = seq

        def update_and_fetch(self, k, v):
            arr = SimpleNamespace(
                indices=mx.zeros((1, 1, self._seq, 128), dtype=mx.uint8),
                norms=mx.ones((1, 1, self._seq), dtype=mx.float32),
            )
            return arr, arr

    attn = SimpleNamespace(scale=128**-0.5, window=0, _long_attention=lambda *a: None)
    q = mx.zeros((1, 1, 16, 128), dtype=mx.bfloat16)
    rel = mx.zeros((1, 16, 16), dtype=mx.bfloat16)
    sink = mx.zeros((1,), dtype=mx.bfloat16)

    inkling2_model.Inkling2Attention.attend(attn, q, q, q, rel, sink, _FakeKV(32))
    inkling2_model.Inkling2Attention.attend(attn, q, q, q, rel, sink, _FakeKV(64))
    assert seen == [False, True]


def test_fast_m1_skips_skinny_qmm_only_at_m1(monkeypatch):
    """When _FAST_M1 is enabled, M=1 uses native proj(x) while M=2 uses skinny_qmm."""
    lin = nn.Linear(64, 1024, bias=False)
    lin.weight = lin.weight.astype(mx.bfloat16)
    proj = lin.to_quantized(group_size=64, bits=4, mode="affine")
    mx.eval(proj.parameters())

    calls = []

    def spy_skinny(*args, **kwargs):
        calls.append(args[0].shape[0])
        return mx.zeros((args[0].shape[0], 1024), dtype=mx.bfloat16)

    monkeypatch.setattr(inkling2_model, "_FAST_M1", True)
    monkeypatch.setattr(inkling2_model, "is_nax_available", lambda: True)
    monkeypatch.setattr(nax_skinny_qmm, "skinny_qmm", spy_skinny)

    with row_exact_armed(True):
        inkling2_model._rows_linear(proj, mx.zeros((1, 1, 64), dtype=mx.bfloat16))
        inkling2_model._rows_linear(proj, mx.zeros((2, 1, 64), dtype=mx.bfloat16))
    assert calls == [2]


def test_batch_policy_large_depth_early_parks_on_clear_loss():
    """For max_depth=7, clear loss across anchor depths (7 and 1) parks in <= 10 cycles."""
    policy = BatchPolicy(range(2), 7)
    for _ in range(5):
        policy.observe_standard(28.0)  # 2 / 28 = 0.0714 tok/ms
    assert not policy.needs_standard()

    cycles = 0
    seen_depths = set()
    while not policy.should_park() and cycles < 25:
        d = policy.cur
        seen_depths.add(d)
        # Clear loss: 1.5 tok/cycle in 65ms -> 2*1.5/65 = 0.046 < 0.9 * 0.0714
        policy.observe_mtp(d, [0, 1], 65.0, stable=True)
        cycles += 1
    assert policy.should_park()
    assert cycles <= 10, f"took {cycles} cycles to park"
    assert seen_depths == {7, 6, 1}, f"compiled unnecessary intermediate depths: {seen_depths}"


def test_batch_policy_large_depth_still_explores_when_winning():
    """When anchors beat ordinary decode, BatchPolicy explores all depths and never parks."""
    policy = BatchPolicy(range(2), 7)
    for _ in range(5):
        policy.observe_standard(30.0)  # 2 / 30 = 0.0667 tok/ms

    seen_depths = set()
    for _ in range(30):
        d = policy.cur
        seen_depths.add(d)
        policy.observe_mtp(d, [d, d], 35.0, stable=True)
        assert not policy.should_park()
    assert seen_depths == {1, 2, 3, 4, 5, 6, 7}
