# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 1 AlignedSlabStore & Phase 2 SparseKVSlabPager."""

from __future__ import annotations

import hashlib
import importlib
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.slab_store import AlignedSlabStore, SLAB_ALIGN
from omlx.cache.sparse_kv_pager import (
    SparseKVSlabPager,
    deepseek_v41_csa2_geometry,
    qwen4_qsa_geometry,
)
from omlx.patches import mlx_vlm_qwen4_exp_compat as _qwen4_compat

_qwen4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
_qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
contiguous_causal_gathered_qsa_decode = _qsa_fast.contiguous_causal_gathered_qsa_decode
contiguous_causal_gathered_qsa_decode_paged = _qsa_fast.contiguous_causal_gathered_qsa_decode_paged


def _finite_bf16(rng: np.random.Generator, shape: tuple[int, ...]) -> mx.array:
    u16 = rng.integers(0, 65535, size=shape, dtype=np.uint16) & np.uint16(0xFEFF)
    arr = mx.array(u16).view(mx.bfloat16)
    mx.eval(arr)
    return arr


class TestAlignedSlabStoreAndPagedManager(unittest.TestCase):
    def test_slab_alignment_batch_commit_reopen_prefetch_and_eviction(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory(prefix="omlx_slab_test_") as td:
            cache_dir = Path(td)
            num_layers = 4
            block_size = 32
            shape = (1, 2, block_size, 64)

            mgr = PagedSSDCacheManager(
                cache_dir=cache_dir,
                max_size_bytes=64 * 1024 * 1024,
                hot_cache_max_bytes=0,
                expected_model_name="test-slab-model",
                expected_num_layers=num_layers,
                expected_block_size=block_size,
                storage_backend="slab",
            )
            blocks = []
            hashes = []
            for i in range(6):
                layers = [(_finite_bf16(rng, shape), _finite_bf16(rng, shape)) for _ in range(num_layers)]
                bh = hashlib.sha256(f"blk-{i}".encode()).digest()
                ok = mgr.save_block(
                    bh,
                    layers,
                    token_count=block_size,
                    model_name="test-slab-model",
                    parent_hash=hashes[-1] if hashes else None,
                )
                self.assertTrue(ok)
                blocks.append(layers)
                hashes.append(bh)

            self.assertTrue(mgr.wait_for_pending_writes(timeout=30.0))
            assert mgr._slab_store is not None
            # Verify every allocated slab offset & length is strictly 16 KiB aligned.
            for bh in hashes:
                rec = mgr._slab_store.get_record(bh)
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec.slab_offset % SLAB_ALIGN, 0)
                self.assertEqual(rec.slab_length % SLAB_ALIGN, 0)
                self.assertEqual(len(rec.layer_extents), num_layers)
            mgr.close()

            # Reopen fresh manager and verify cold-start SQLite index scan & batch restore.
            mgr2 = PagedSSDCacheManager(
                cache_dir=cache_dir,
                max_size_bytes=64 * 1024 * 1024,
                hot_cache_max_bytes=0,
                expected_model_name="test-slab-model",
                expected_num_layers=num_layers,
                expected_block_size=block_size,
                storage_backend="slab",
            )
            for bh in hashes:
                self.assertTrue(mgr2.has_block(bh))

            restored_batch = mgr2.load_blocks_batch(hashes)
            self.assertEqual(len(restored_batch), len(hashes))
            for i, (ref_layers, got_layers) in enumerate(zip(blocks, restored_batch)):
                self.assertIsNotNone(got_layers, f"Block {i} missing")
                assert got_layers is not None
                for l in range(num_layers):
                    diff_k = float(mx.max(mx.abs(ref_layers[l][0].astype(mx.float32) - got_layers[l][0].astype(mx.float32))).item())
                    diff_v = float(mx.max(mx.abs(ref_layers[l][1].astype(mx.float32) - got_layers[l][1].astype(mx.float32))).item())
                    self.assertEqual(diff_k, 0.0)
                    self.assertEqual(diff_v, 0.0)

            # Verify LayerMajorPrefetcher restores layer-by-layer bit-identically.
            prefetcher = mgr2.create_layer_prefetcher(hashes, num_layers=num_layers, lookahead=2)
            self.assertIsNotNone(prefetcher)
            assert prefetcher is not None
            try:
                for l in range(num_layers):
                    layer_dicts = prefetcher.get_layer(l)
                    self.assertEqual(len(layer_dicts), len(hashes))
                    for i, d in enumerate(layer_dicts):
                        self.assertIsNotNone(d)
                        assert d is not None
                        k_got = d.get(f"layer_{l}_state_0", d.get(f"layer_{l}_keys"))
                        v_got = d.get(f"layer_{l}_state_1", d.get(f"layer_{l}_values"))
                        self.assertIsNotNone(k_got, f"missing key tensor in {list(d.keys())}")
                        self.assertIsNotNone(v_got, f"missing value tensor in {list(d.keys())}")
                        self.assertEqual(
                            float(mx.max(mx.abs(blocks[i][l][0].astype(mx.float32) - k_got.astype(mx.float32))).item()),
                            0.0,
                        )
                        self.assertEqual(
                            float(mx.max(mx.abs(blocks[i][l][1].astype(mx.float32) - v_got.astype(mx.float32))).item()),
                            0.0,
                        )
            finally:
                prefetcher.close()

            # Delete middle blocks & verify free-extent coalescing & reuse!
            self.assertTrue(mgr2.delete_block(hashes[1]))
            self.assertTrue(mgr2.delete_block(hashes[2]))
            assert mgr2._slab_store is not None
            self.assertEqual(len(mgr2._slab_store._free_extents), 1)
            new_bh = hashlib.sha256(b"reused-slot").digest()
            self.assertTrue(mgr2.save_block(new_bh, blocks[0], token_count=block_size, model_name="test-slab-model"))
            self.assertTrue(mgr2.wait_for_pending_writes(timeout=30.0))
            rec_new = mgr2._slab_store.get_record(new_bh)
            self.assertIsNotNone(rec_new)
            assert rec_new is not None
            # Must reuse the freed extent rather than growing the file tail!
            self.assertEqual(rec_new.slab_offset, SLAB_ALIGN * (rec_new.slab_length // SLAB_ALIGN))

            cleared = mgr2.clear()
            self.assertGreaterEqual(cleared, 5)
            mgr2.close()


class TestSparseKVSlabPager(unittest.TestCase):
    def test_qwen4_qsa_paged_decode_exact_parity(self) -> None:
        rng = np.random.default_rng(101)
        geom = qwen4_qsa_geometry(n_kv_heads=2, head_dim=256, coalesce_blocks=8)
        key_tokens = 4096 + 2  # > 2048 token budget + 2 tail tokens
        max_blocks = key_tokens // geom.block_tokens
        indexer_head_dim = 128
        num_q_heads = 16

        q = mx.array(rng.standard_normal((1, num_q_heads, 1, geom.head_dim)).astype(np.float16)).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((1, geom.n_kv_heads, key_tokens, geom.head_dim)).astype(np.float16)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((1, geom.n_kv_heads, key_tokens, geom.head_dim)).astype(np.float16)).astype(mx.bfloat16)
        idx_q = mx.array(rng.standard_normal((1, 1, 4, indexer_head_dim)).astype(np.float16)).astype(mx.bfloat16)
        pooled_idx_k = mx.array(rng.standard_normal((1, max_blocks, indexer_head_dim)).astype(np.float16)).astype(mx.bfloat16)
        mx.eval(q, k, v, idx_q, pooled_idx_k)

        ref = contiguous_causal_gathered_qsa_decode(
            q,
            k,
            v,
            idx_q,
            pooled_idx_k,
            num_query_heads=num_q_heads,
            num_key_value_heads=geom.n_kv_heads,
            head_dim=geom.head_dim,
            indexer_head_dim=indexer_head_dim,
            compress_ratio=geom.block_tokens,
            token_budget=geom.topk_blocks * geom.block_tokens,
        )
        mx.eval(ref)

        with tempfile.TemporaryDirectory(prefix="omlx_qsa_pager_") as td:
            pager = SparseKVSlabPager(Path(td), geom, max_uma_bytes=2 * 1024 * 1024)
            try:
                sb_tok = geom.superblock_tokens
                complete = (key_tokens // sb_tok) * sb_tok
                pager.offload_prefill_layer(
                    1, 0, k[:, :, :complete, :], v[:, :, :complete, :], sink_superblocks=1, recency_superblocks=1
                )
                got = contiguous_causal_gathered_qsa_decode_paged(
                    q,
                    k[:, :, complete:, :],
                    v[:, :, complete:, :],
                    idx_q,
                    pooled_idx_k,
                    pager=pager,
                    session_id=1,
                    layer_idx=0,
                    key_tokens=key_tokens,
                    num_query_heads=num_q_heads,
                    num_key_value_heads=geom.n_kv_heads,
                    head_dim=geom.head_dim,
                    indexer_head_dim=indexer_head_dim,
                    compress_ratio=geom.block_tokens,
                    token_budget=geom.topk_blocks * geom.block_tokens,
                )
                mx.eval(got)
                max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
                self.assertEqual(max_diff, 0.0)
                self.assertGreater(pager.stats.ssd_misses, 0)
            finally:
                pager.close()

    def test_csa2_zero_error_shared_indexer_lookahead(self) -> None:
        rng = np.random.default_rng(202)
        geom = deepseek_v41_csa2_geometry(num_layers=4, shared_group=4)
        ctx = 4096
        k = _finite_bf16(rng, (1, geom.n_kv_heads, ctx, geom.head_dim))
        v = _finite_bf16(rng, (1, geom.n_kv_heads, ctx, geom.head_dim))
        with tempfile.TemporaryDirectory(prefix="omlx_csa2_pager_") as td:
            pager = SparseKVSlabPager(Path(td), geom, max_uma_bytes=4 * 1024 * 1024)
            try:
                for l in range(4):
                    pager.offload_prefill_layer(1, l, k, v, sink_superblocks=1, recency_superblocks=1)
                selected = [5, 12, 20, 33, 44]
                submitted = pager.prefetch_logical_blocks_async(1, (1, 2, 3), selected)
                self.assertGreater(submitted, 0)
                for l in (1, 2, 3):
                    kg, vg = pager.gather_logical_blocks(1, l, selected)
                    mx.eval(kg, vg)
                    self.assertEqual(kg.shape[2], len(selected) * geom.block_tokens)
                self.assertGreater(pager.stats.prefetch_hits, 0)
                self.assertEqual(pager.stats.ssd_misses, 0)
            finally:
                pager.close()


if __name__ == "__main__":
    unittest.main()
