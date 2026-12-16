# Copyright © 2026 MLX Contributors

import unittest
from unittest.mock import patch

import mlx.core as mx

from mlx_lm.models.spark3 import Model, ModelArgs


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
