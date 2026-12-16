# Copyright © 2026 MLX Contributors

import mlx.core as mx
import mlx.nn as nn
from packaging.version import Version

from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import CacheList, RotatingKVCache
from mlx_lm.models.spark3.config import ModelArgs

__all__ = ["Attention", "Indexer", "MLP", "TransformerBlock"]

_HAS_WINDOW_SDPA = Version(mx.__version__) >= Version("0.32.5")


class Indexer(nn.Module):
    _max_scores = 1 << 25

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.indexer_head_dim
        self.ratio = args.indexer_compress_ratio
        self.budget = args.indexer_budget // self.ratio
        self.index_qk_proj = nn.Linear(
            args.hidden_size, (args.indexer_n_heads + 1) * self.dim, bias=False
        )
        self.q_layernorm = nn.RMSNorm(self.dim, eps=args.rms_norm_eps)
        self.k_layernorm = nn.RMSNorm(self.dim, eps=args.rms_norm_eps)

    def pool(self, raw, rope, state=None):
        # Keep one rotated key per complete block and the unfinished raw suffix.
        keys, suffix = state if state is not None else (None, None)
        if suffix is not None:
            raw = mx.concatenate([suffix, raw], axis=1)
        B, N, D = raw.shape
        blocks, rem = divmod(N, self.ratio)
        if state is None and blocks <= self.budget:
            return None
        if blocks:
            start = 0 if keys is None else keys.shape[1]
            new = raw[:, : N - rem].reshape(B, blocks, self.ratio, D)
            new = self.k_layernorm(new.astype(mx.float32).mean(2).astype(raw.dtype))
            starts = mx.tile((mx.arange(blocks) + start) * self.ratio, B)
            new = rope(new.reshape(-1, 1, 1, D), offset=starts).reshape(B, blocks, D)
            # Convert once after RoPE, preserving its original rounding.
            new = new.astype(mx.float32)
            keys = new if keys is None else mx.concatenate([keys, new], axis=1)
        if state is not None:
            state[0] = keys
            state[1] = mx.contiguous(raw[:, -rem:]) if rem else None
        return keys if keys is not None and keys.shape[1] > self.budget else None

    def _prepare(self, q, keys, rope, offset):
        B, L, _ = q.shape
        q = self.q_layernorm(q.reshape(B, L, -1, self.dim))
        q = rope(q.transpose(0, 2, 1, 3), offset=offset)
        return q, keys.swapaxes(-1, -2)

    def _scores(self, q, keys):
        return nn.relu(q.astype(mx.float32) @ keys[:, None]).sum(axis=1)

    def gather(self, q, keys, rope, offset, k, v):
        # At decode all complete blocks are visible. Keep them in token order.
        q, keys = self._prepare(q, keys, rope, offset)
        order = mx.argsort(-self._scores(q, keys)[:, 0], axis=-1)
        blocks = mx.sort(order[:, : self.budget], axis=-1)
        ids = blocks[..., None] * self.ratio + mx.arange(self.ratio, dtype=blocks.dtype)
        ids = ids.reshape(q.shape[0], -1)
        # The unfinished block is always visible and is not in the ranking.
        start = keys.shape[-1] * self.ratio
        if start < offset + 1:
            tail = mx.arange(start, offset + 1, dtype=ids.dtype)
            ids = mx.concatenate(
                [ids, mx.broadcast_to(tail, (q.shape[0], tail.size))], axis=1
            )
        ids = ids[:, None, :, None]
        return mx.take_along_axis(k, ids, axis=2), mx.take_along_axis(v, ids, axis=2)

    def mask(self, q, keys, rope, offset):
        B, L, _ = q.shape
        q, keys = self._prepare(q, keys, rope, offset)
        # Bound FP32 scores while keeping the full key axis for causal masking.
        step = max(1, self._max_scores // (B * q.shape[1] * keys.shape[-1]))
        tokens = mx.arange(offset + L)
        if L <= step:
            return self._mask(q, keys, offset, tokens)

        parts = []
        for start in range(0, L, step):
            part = self._mask(
                q[:, :, start : start + step], keys, offset + start, tokens
            )
            mx.async_eval(part)
            parts.append(part)
        return mx.concatenate(parts, axis=2)

    def _prefill_topk(self, ranks):
        size, k = 2048, self.budget
        *shape, n = ranks.shape
        if n < 2 * size or k >= size:
            return mx.argsort(ranks, axis=-1)[..., :k]

        # A global winner must also be in its group's top k.
        if n % size:
            pads = [(0, 0)] * len(shape) + [(0, size - n % size)]
            ranks = mx.pad(ranks, pads, constant_values=mx.inf)
        groups = ranks.reshape(*shape, -1, size)
        local = mx.argsort(groups, axis=-1)[..., :k]
        values = mx.take_along_axis(groups, local, axis=-1).reshape(*shape, -1)
        # Merge in group order so ties still favor earlier blocks.
        starts = mx.arange(groups.shape[-2], dtype=local.dtype) * size
        ids = (local + starts[:, None]).reshape(*shape, -1)
        order = mx.argsort(values, axis=-1)[..., :k]
        return mx.take_along_axis(ids, order, axis=-1)

    def _mask(self, q, keys, offset, tokens):
        L = q.shape[2]
        scores = self._scores(q, keys)
        # Rank only complete blocks. Stable sorting favors earlier blocks on ties.
        positions = mx.arange(offset, offset + L)[:, None]
        complete = (positions + 1) // self.ratio
        visible = mx.arange(scores.shape[-1]) < complete
        order = self._prefill_topk(mx.where(visible, -scores, mx.inf))
        selected = mx.put_along_axis(
            mx.zeros_like(scores, dtype=mx.bool_),
            order,
            mx.array(True),
            axis=-1,
        )
        # The causal prefix of the unfinished block is always visible.
        blocks = tokens // self.ratio
        selected = mx.pad(selected, [(0, 0), (0, 0), (0, 1)])
        mask = mx.take(selected, blocks, axis=-1) | (blocks == complete)
        return (mask & (tokens <= positions))[:, None]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        kind = args.layer_types[layer_idx]
        sliding = kind == "sliding_attention"
        self.window = args.sliding_window if sliding else None
        source = args.kv_source_layer_ids
        self.shared = not sliding and source is not None and layer_idx > source

        self.q_down_proj = nn.Linear(dim, args.q_lora_rank, bias=False)
        self.q_down_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_up_proj = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        if not self.shared:
            self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(dim, self.n_heads, bias=False)
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.indexer = Indexer(args) if args.indexer_n_heads and not sliding else None

        # All three mRoPE axes use the same position for text.
        params = args.rope_parameters
        rope = params.get(kind, params)
        rotary_dim = int(self.head_dim * rope.get("partial_rotary_factor", 1.0))
        if self.indexer is not None and rotary_dim > self.indexer.dim:
            raise ValueError("Spark3 rotary dimensions exceed the index head size")
        self.rope = nn.RoPE(
            rotary_dim, base=rope.get("rope_theta", 10000), traditional=False
        )

    def __call__(self, x, cache=None, shared_kv=None, *, kv_only=False):
        B, L, _ = x.shape
        # Native causal SDPA aligns the last query with the last key.
        native_window = (
            self.window is not None
            and L > self.window
            and _HAS_WINDOW_SDPA
            and not self.training
            and B == 1
            and (
                cache is None
                or (
                    type(cache) is RotatingKVCache
                    and cache.keep == 0
                    and cache.max_size == self.window
                )
            )
        )
        if self.indexer is not None:
            iq, ik = mx.split(
                self.indexer.index_qk_proj(x), [-self.indexer.dim], axis=-1
            )

        if not self.shared:
            index = None
            if isinstance(cache, CacheList):
                cache, index = cache[0], cache[1]
            offset = cache.offset if cache is not None else 0
            if isinstance(offset, mx.array):
                offset = mx.array(offset)
            # The first late window has an absolute offset but no stored prefix.
            empty = isinstance(cache, RotatingKVCache) and cache.empty()
            mask = None
            if not native_window:
                mask = create_attention_mask(
                    x, None if empty else cache, window_size=self.window
                )
            k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            k = self.rope(k, offset=offset)
            # Plain KV caches retain raw index keys for arbitrary prompt trimming.
            store_raw = self.indexer is not None and index is None and cache is not None
            if store_raw:
                ik = mx.broadcast_to(ik[:, None], (*k.shape[:-1], self.indexer.dim))
                k = mx.concatenate([k, ik], axis=-1)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)
            pooled = None
            if self.indexer is not None:
                if store_raw:
                    ik = k[:, 0, :, self.head_dim :]
                    k = k[..., : self.head_dim]
                pooled = self.indexer.pool(ik, self.rope, index)
            shared_kv = k, v, pooled, offset, mask
        else:
            k, v, pooled, offset, mask = shared_kv

        if kv_only:
            return
        q = self.q_up_proj(self.q_down_layernorm(self.q_down_proj(x)))
        q = q.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)
        if pooled is not None:
            if isinstance(offset, mx.array):
                raise ValueError("Spark3 sparse attention requires unpadded sequences")
            if L == 1:
                k, v = self.indexer.gather(iq, pooled, self.rope, offset, k, v)
                mask = None
            else:
                mask = self.indexer.mask(iq, pooled, self.rope, offset)
            # Pair heads with the same KV to avoid dense SDPA scratch at 512 rows.
            if self.shared and L == 512 and self.n_heads % (2 * self.n_kv_heads) == 0:
                q = q.reshape(B, -1, 2 * L, self.head_dim)
                mask = mx.concatenate([mask, mask], axis=2)
        if native_window:
            output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask="causal", window_size=self.window
            )
        else:
            output = scaled_dot_product_attention(
                q, k, v, cache=cache, scale=self.scale, mask=mask
            )
        output = output.reshape(B, self.n_heads, L, self.head_dim)
        gates = mx.sigmoid(self.g_proj(x).astype(mx.float32)).astype(output.dtype)
        output = output.transpose(0, 2, 1, 3) * gates[..., None]
        return self.out_proj(output.reshape(B, L, -1)), shared_kv


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        dim, hidden = args.hidden_size, args.intermediate_size
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.gelu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )

    def __call__(self, x, cache=None, shared_kv=None):
        h, kv = self.self_attn(self.input_layernorm(x), cache, shared_kv)
        h = x + h
        return h + self.mlp(self.post_attention_layernorm(h)), kv
