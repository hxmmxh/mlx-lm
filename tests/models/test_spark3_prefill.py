# Copyright © 2026 MLX Contributors

import unittest
from unittest.mock import patch

import mlx.core as mx

from mlx_lm.kernels import sparse_attention
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm.models.spark3 import Model, ModelArgs, layers
from mlx_lm.models.spark3.layers import Attention


def model_args(**kwargs):
    return ModelArgs(
        model_type="spark3",
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        q_lora_rank=16,
        vocab_size=64,
        sliding_window=8,
        kv_source_layer_ids=[3],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        **kwargs,
    )


class TestSpark3Prefill(unittest.TestCase):
    def test_window_prefill(self):
        attn = Attention(model_args(), 0)
        attn.eval()
        cache = RotatingKVCache(8)
        reference = RotatingKVCache(8)
        sdpa = mx.fast.scaled_dot_product_attention
        for length in (16, 16, 15, 8, 1):
            x = mx.random.normal((1, length, 32))
            with patch.object(layers, "_HAS_WINDOW_SDPA", False):
                expected, _ = attn(x, cache=reference)
            with patch.object(
                mx.fast, "scaled_dot_product_attention", wraps=sdpa
            ) as op:
                actual, _ = attn(x, cache=cache)
                op.assert_called_once()
                if layers._HAS_WINDOW_SDPA and length > 8:
                    self.assertEqual(op.call_args.kwargs["window_size"], 8)
                    self.assertEqual(op.call_args.kwargs["mask"], "causal")
                else:
                    self.assertNotIn("window_size", op.call_args.kwargs)
            self.assertTrue(mx.allclose(actual, expected, atol=1e-5))
            self.assertEqual(cache.offset, reference.offset)

    def test_window_fallback(self):
        attn = Attention(model_args(), 0)
        x = mx.random.normal((1, 16, 32))
        with patch.object(
            layers,
            "scaled_dot_product_attention",
            wraps=layers.scaled_dot_product_attention,
        ) as op:
            attn(x)
            attn.eval()
            attn(mx.concatenate([x, x]))
            attn(x, cache=RotatingKVCache(8, keep=1))
            attn(x, cache=RotatingKVCache(16))
            self.assertEqual(op.call_count, 4)

    def test_selected_tokens(self):
        attn = Attention(model_args(), 3)
        indexer = attn.indexer
        for offset, length in [(0, 19), (11, 6), (16374, 15)]:
            # Ties must favor the first two complete blocks, even across groups.
            q = mx.zeros((1, length, 32))
            keys = mx.zeros((1, (offset + length) // 4, 16))
            with patch.object(indexer, "_max_scores", 2 * keys.shape[1] * 3):
                ids = indexer.token_ids(q, keys, attn.rope, offset)
                mask = indexer.mask(q, keys, attn.rope, offset)
            for row, end in enumerate(range(offset + 1, offset + length + 1)):
                last = end // 4 * 4
                expected = list(range(min(8, last))) + list(range(last, end))
                self.assertEqual([t for t in ids[row].tolist() if t >= 0], expected)
                visible = [i for i, keep in enumerate(mask[0, 0, row].tolist()) if keep]
                self.assertEqual(visible, expected)

    def test_source_cache_only(self):
        model = Model(model_args())
        model.eval()
        source = model.layers[3].self_attn
        ids = mx.arange(22)[None]
        cache = model.make_cache()
        cache.prompt_length = 22
        ref = model.make_cache(compress=True)
        with mx.stream(mx.cpu):
            model.model(ids[:, :13], cache=ref)
            with patch.object(source.indexer, "mask", side_effect=AssertionError):
                self.assertIsNone(model.model(ids[:, :13], cache=cache))
            self.assertEqual(cache.remaining, 8)
            for a, b in zip(cache[3][0].state, ref[3][0].state):
                self.assertTrue(mx.array_equal(a, b))
            for slot in (0, 1):
                self.assertTrue(mx.array_equal(cache[3][1][slot], ref[3][1][slot]))

            # The 8-row tail can span more than one call.
            self.assertIsNone(model.model(ids[:, 13:18], cache=cache))
            tail = model.model(ids[:, 18:21], cache=cache)
            self.assertEqual(tail.shape, (1, 8, 32))
            self.assertEqual(cache.remaining, 0)
            self.assertFalse(cache.pending)
            full = model.make_cache()
            full.prompt_length = 22
            model.model(ids[:, :13], cache=full)
            model.model(ids[:, 13:21], cache=full)
            a = model(ids[:, 21:], cache=cache)
            b = model(ids[:, 21:], cache=full)
            self.assertTrue(mx.allclose(a, b, atol=1e-4))

    def test_dispatch_and_fallback(self):
        # Use the shared layer to supply a long prefix without a large model.
        attn = Attention(model_args(), 7)
        attn.eval()
        x = mx.random.normal((1, 512, 32))
        k = mx.random.normal((1, 1, 4097, 64))
        v = mx.random.normal(k.shape)
        pooled = mx.random.normal((1, 1024, 16))
        state = (k, v, pooled, 3585, "causal")
        with (
            patch.object(sparse_attention, "supports", return_value=True),
            patch.object(
                sparse_attention, "indexed_attention", return_value=None
            ) as op,
        ):
            expected, _ = attn(x, shared_kv=state)
            op.assert_not_called()
            attn.sparse_prefill_fused = True
            actual, _ = attn(x, shared_kv=state)
            op.assert_called_once()
            q, keys, values, ids, scale = op.call_args.args
            self.assertEqual(q.shape, (2, 512, 64))
            self.assertEqual(keys.shape, (1, 4097, 64))
            self.assertEqual(ids.shape, (512, 12))
            self.assertTrue(mx.array_equal(expected, actual))
            attn.train()
            attn(x, shared_kv=state)
            op.assert_called_once()

    def test_fused_shared_prefill(self):
        if not sparse_attention.supports(2, 64, mx.float16, kv_heads=1):
            self.skipTest("Requires a supported Metal GPU")
        attn = Attention(model_args(sparse_prefill_fused=True), 7)
        attn.set_dtype(mx.float16)
        attn.eval()
        x = mx.random.normal((1, 512, 32), dtype=mx.float16)
        k = mx.random.normal((1, 1, 4097, 64), dtype=mx.float16)
        v = mx.random.normal(k.shape, dtype=mx.float16)
        pooled = mx.random.normal((1, 1024, 16))
        state = (k, v, pooled, 3585, "causal")
        with patch.object(attn.indexer, "mask", side_effect=AssertionError):
            fused, _ = attn(x, shared_kv=state)
        attn.sparse_prefill_fused = False
        dense, _ = attn(x, shared_kv=state)
        self.assertTrue(mx.allclose(fused, dense, atol=0.005, rtol=0.005))
