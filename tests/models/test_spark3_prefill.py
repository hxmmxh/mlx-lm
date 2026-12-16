# Copyright © 2026 MLX Contributors

import unittest
from unittest.mock import patch

import mlx.core as mx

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
