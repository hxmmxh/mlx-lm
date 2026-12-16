# Copyright © 2026 MLX Contributors

import unittest
from unittest.mock import patch

import mlx.core as mx

from mlx_lm.kernels import sparse_attention
from mlx_lm.models.cache import ArraysCache, RotatingKVCache
from mlx_lm.models.spark3 import Model, ModelArgs, layers
from mlx_lm.models.spark3.layers import Attention
from mlx_lm.models.spark3.score import prefill_scores
from mlx_lm.models.spark3.topk import select_blocks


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
    def test_index_cache_growth(self):
        attn = Attention(model_args(), 3)
        attn.eval()
        cache = ArraysCache(2)
        reference = [None, None]
        pool = attn.indexer.pool
        total = 0
        # Complete a partial block, fill a page, then cross multiple pages.
        for length in (3, 1, 5, 1011, 4, 1, 3, 2048):
            raw = mx.random.normal((1, length, 16), dtype=mx.bfloat16)
            expected = pool(raw, attn.rope, reference)
            actual = pool(raw, attn.rope, cache)
            total += length
            self.assertEqual(actual is None, expected is None)
            for a, b in zip(cache, reference):
                if b is None:
                    self.assertIsNone(a)
                else:
                    self.assertTrue(mx.array_equal(a, b))
            if cache[0] is not None:
                self.assertEqual(cache[0].shape, (1, total // 4, 16))
                self.assertEqual(cache[0].dtype, mx.float32)
                buf, _ = cache._spark3_index_storage
                if (total // 4) % 256:
                    self.assertEqual(buf.shape[1], (total // 4 + 255) // 256 * 256)
                else:
                    self.assertIsNone(buf)

    def test_index_cache_reuse_and_restore(self):
        attn = Attention(model_args(), 3)
        attn.eval()
        pool = attn.indexer.pool
        cache = ArraysCache(2)
        raw = mx.random.normal((2, 12, 16))
        initial = pool(raw, attn.rope, cache)
        more = mx.random.normal((2, 4, 16))
        with patch.object(mx, "concatenate", side_effect=AssertionError):
            pool(more, attn.rope, cache)
        self.assertTrue(mx.array_equal(initial, cache[0][:, :3]))

        # Reordering rows preserves the shape but invalidates the old buffer.
        cache.filter(mx.array([1, 0]))
        restored = ArraysCache.from_state((list(cache.cache), None, None))
        ref = pool(more, attn.rope, restored)
        self.assertTrue(mx.array_equal(pool(more, attn.rope, cache), ref))
        cache.state = ArraysCache(2).state
        self.assertTrue(mx.array_equal(pool(raw, attn.rope, cache), initial))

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

    def test_score_fallback(self):
        q = mx.zeros((1, 4, 16, 128))
        k = mx.zeros((1, 128, 4096))
        self.assertIsNone(prefill_scores(q[:, :, :1], k))
        self.assertIsNone(prefill_scores(q[:, :2], k))
        self.assertIsNone(prefill_scores(q, k[:, :, :-1]))
        self.assertIsNone(prefill_scores(q, k.astype(mx.float16)))
        with mx.stream(mx.cpu):
            self.assertIsNone(prefill_scores(q, k))

    @unittest.skipUnless(
        sparse_attention.is_available(sparse_attention.TENSOR_OPS.name),
        "Requires Metal TensorOps",
    )
    def test_fused_scores_and_selection(self):
        indexer = Attention(model_args(), 3).indexer
        indexer.budget = 512
        indexer.eval()
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            # A strided slice with incomplete tiles on both axes.
            q = mx.random.normal((1, 4, 19, 128), dtype=dtype, key=mx.random.key(1))
            q = q[:, :, 1:-1]
            keys = mx.random.normal((1, 4097, 128), key=mx.random.key(2)).swapaxes(1, 2)
            ref = indexer._scores(q, keys)
            self.assertTrue(mx.array_equal(prefill_scores(q, keys), ref))
            with patch.object(indexer, "_scores", side_effect=AssertionError):
                ids, complete, _ = indexer._select_blocks(q, keys, 4097 * 4 - 17)
            expected = select_blocks(ref, complete[:, 0], 512)
            self.assertTrue(mx.array_equal(ids, expected))

    def test_topk_fallback(self):
        scores = mx.zeros((1, 1, 4096))
        counts = mx.array([4096])
        self.assertIsNone(select_blocks(scores, counts, 128))
        self.assertIsNone(select_blocks(scores[..., :-1], counts - 1, 512))
        self.assertIsNone(select_blocks(scores.astype(mx.float16), counts, 512))
        with mx.stream(mx.cpu):
            self.assertIsNone(select_blocks(scores, counts, 512))
            self.assertIsNone(select_blocks(scores, None, 512))

    @unittest.skipUnless(mx.metal.is_available(), "Requires Metal")
    def test_decode_topk(self):
        attn = Attention(model_args(), 3)
        indexer = attn.indexer
        indexer.budget = 512
        q = mx.zeros((2, 1, 32))
        for tail, n in enumerate((4096, 40959, 40960, 65537)):
            # One row has ties across tiles. The other has a unique last winner.
            scores = mx.zeros((2, 1, n))
            scores[1, 0, ::17] = 1
            scores[1, 0, -1] = 2
            keys = mx.zeros((2, n, 16))
            length = 4 * n + tail
            k = mx.broadcast_to(
                mx.arange(length)[None, None, :, None], (2, 1, length, 1)
            )
            args = (q, keys, attn.rope, length - 1, k, -k)
            with patch.object(indexer, "_scores", return_value=scores):
                attn.train()
                expected = indexer.gather(*args)
                attn.eval()
                with (
                    patch.object(mx, "argsort", side_effect=AssertionError),
                    patch.object(mx, "sort", side_effect=AssertionError),
                ):
                    actual = indexer.gather(*args)
            for a, b in zip(actual, expected):
                self.assertEqual(a.shape, (2, 1, 2048 + tail, 1))
                self.assertTrue(mx.array_equal(a, b), (n, tail))

    @unittest.skipUnless(mx.metal.is_available(), "Requires Metal")
    def test_topk_block_order(self):
        for n in (4096, 40959, 40960, 65535, 65537):
            counts = mx.array([0, 1, 511, 512, 513, n - 1, n, n, n])
            scores = mx.random.uniform(shape=(2, counts.size, n), key=mx.random.key(9))
            # Exercise tiles with no winners, ties across tiles and a short last tile.
            scores[:, -3] = 0.0
            scores[:, -2] = mx.floor(scores[:, -2] * 4)
            scores[:, -1, -511:] = 2.0
            expected = mx.where(mx.arange(n) < counts[:, None], -scores, mx.inf)
            expected = mx.sort(mx.argsort(expected, axis=-1)[..., :512], axis=-1)
            actual = select_blocks(scores, counts, 512)
            self.assertTrue(mx.array_equal(actual, expected), n)

    @unittest.skipUnless(mx.metal.is_available(), "Requires Metal")
    def test_topk_prefill_paths(self):
        attn = Attention(model_args(), 3)
        indexer = attn.indexer
        indexer.budget = 512
        length, offset = 13, 16374
        q = mx.random.normal((1, length, 32))
        keys = mx.random.normal((1, (offset + length) // 4, 16))
        ref_ids = indexer.token_ids(q, keys, attn.rope, offset)
        ref_mask = indexer.mask(q, keys, attn.rope, offset)
        attn.eval()
        # The Metal selector already emits IDs in KV order.
        with (
            patch.object(indexer, "_prefill_topk", side_effect=AssertionError),
            patch.object(mx, "sort", side_effect=AssertionError),
        ):
            ids = indexer.token_ids(q, keys, attn.rope, offset)
            mask = indexer.mask(q, keys, attn.rope, offset)
        self.assertTrue(mx.array_equal(ids, ref_ids))
        self.assertTrue(mx.array_equal(mask, ref_mask))

    def test_prefill_scores(self):
        indexer = Attention(model_args(), 3).indexer
        for heads in (2, 4):
            q = mx.random.normal((2, heads, 17, 16), dtype=mx.float16)
            keys = mx.random.normal((2, 129, 16)).swapaxes(1, 2)
            scores = q.astype(mx.float32) @ keys[:, None]
            expected = mx.maximum(scores, 0).sum(axis=1)
            self.assertTrue(mx.array_equal(indexer._scores(q, keys), expected))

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
