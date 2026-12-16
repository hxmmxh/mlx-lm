# Copyright © 2026 MLX Contributors

from functools import partial

import mlx.core as mx
import mlx.nn as nn
from packaging.version import Version

from mlx_lm.kernels import sparse_attention
from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import ArraysCache, CacheList, RotatingKVCache
from mlx_lm.models.spark3.config import ModelArgs
from mlx_lm.models.spark3.score import prefill_scores, supports_fused_scores
from mlx_lm.models.spark3.topk import select_blocks

__all__ = ["Attention", "Indexer", "MLP", "TransformerBlock"]

_HAS_WINDOW_SDPA = Version(mx.__version__) >= Version("0.32.5")
_INDEX_KEY_STEP = 256


def _append_index_keys(state, new, start):
    """Keep spare capacity private so cache state contains only complete blocks."""
    batch, blocks, dim = new.shape
    end = start + blocks
    buf, view = getattr(state, "_spark3_index_storage", (None, None))
    # Filtering or restoring a cache can replace the visible keys.
    if (
        buf is not None
        and view is state[0]
        and end <= buf.shape[1]
        and buf.shape[0] == batch
        and buf.shape[2] == dim
        and buf.dtype == new.dtype
    ):
        # Drop the old view so MLX can reuse the buffer for this update.
        state[0] = None
        state._spark3_index_storage = (None, None)
        del view
        buf[:, start:end, :] = new
    else:
        parts = [state[0], new] if start else [new]
        padding = -end % _INDEX_KEY_STEP
        if padding:
            parts.append(mx.zeros((batch, padding, dim), dtype=new.dtype))
        buf = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    if end == buf.shape[1]:
        state._spark3_index_storage = (None, None)
        return buf
    keys = buf[:, :end, :]
    state._spark3_index_storage = (buf, keys)
    return keys


@partial(mx.compile, shapeless=True)
def _sum_scores(a, b, c, d):
    # Keep the four heads in reduction order without a full ReLU buffer.
    return nn.relu(a) + nn.relu(b) + nn.relu(c) + nn.relu(d)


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
            if isinstance(state, ArraysCache) and not self.training:
                del keys
                keys = _append_index_keys(state, new, start)
            else:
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
        scores = q.astype(mx.float32) @ keys[:, None]
        if q.shape[1] == 4 and q.shape[2] > 1 and mx.default_device() == mx.gpu:
            return _sum_scores(*mx.split(scores, 4, axis=1))[:, 0]
        return nn.relu(scores).sum(axis=1)

    def gather(self, q, keys, rope, offset, k, v):
        # At decode all complete blocks are visible. Keep them in token order.
        q, keys = self._prepare(q, keys, rope, offset)
        scores = self._scores(q, keys)
        blocks = None if self.training else select_blocks(scores, None, self.budget)
        if blocks is None:
            order = mx.argsort(-scores[:, 0], axis=-1)
            blocks = mx.sort(order[:, : self.budget], axis=-1)
        else:
            blocks = blocks[:, 0]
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
            mx.eval(part)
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

    def _select_blocks(self, q, keys, offset, *, token_order=False):
        positions = mx.arange(offset, offset + q.shape[2])[:, None]
        complete = (positions + 1) // self.ratio
        scores = None if self.training else prefill_scores(q, keys)
        if scores is None:
            scores = self._scores(q, keys)
        if not self.training:
            blocks = select_blocks(scores, complete[:, 0], self.budget)
            if blocks is not None:
                return blocks, complete, positions

        visible = mx.arange(keys.shape[-1]) < complete
        order = self._prefill_topk(mx.where(visible, -scores, mx.inf))
        if token_order:
            order = mx.sort(order, axis=-1)
        return order, complete, positions

    def _mask(self, q, keys, offset, tokens):
        order, complete, positions = self._select_blocks(q, keys, offset)
        # Include the open block before expanding the mask to token positions.
        tail = mx.broadcast_to(complete, (*order.shape[:-1], 1))
        ids = mx.concatenate([order, tail.astype(order.dtype)], axis=-1)
        selected = mx.put_along_axis(
            mx.zeros((*order.shape[:-1], keys.shape[-1] + 1), dtype=mx.bool_),
            ids,
            mx.array(True),
            axis=-1,
        )
        mask = mx.repeat(selected, self.ratio, axis=-1)[..., : tokens.size]
        return (mask & (tokens <= positions))[:, None]

    def token_ids(self, q, keys, rope, offset):
        # The fused kernel takes a single sequence and skips negative indices.
        q, keys = self._prepare(q, keys, rope, offset)
        # Fused scoring stores one FP32 value per block across all four heads.
        fused = not self.training and supports_fused_scores(q, keys)
        width = keys.shape[-1] * (1 if fused else q.shape[1])
        step = max(1, self._max_scores // width)
        parts = []
        for start in range(0, q.shape[2], step):
            order, complete, positions = self._select_blocks(
                q[:, :, start : start + step], keys, offset + start, token_order=True
            )
            blocks = order[0].astype(mx.int32)
            # Do not count a partial block twice when fewer than k blocks exist.
            blocks = mx.where(blocks < complete, blocks, -1)
            blocks = mx.concatenate([blocks, complete], axis=-1)
            ids = blocks[..., None] * self.ratio + mx.arange(self.ratio)
            ids = ids.reshape(blocks.shape[0], -1)
            ids = mx.where((ids >= 0) & (ids <= positions), ids, -1)
            # Release this score buffer before scheduling the next chunk.
            if q.shape[2] > step:
                mx.eval(ids)
            parts.append(ids)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.sparse_prefill_fused = args.sparse_prefill_fused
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
        output = None
        if pooled is not None:
            if isinstance(offset, mx.array):
                raise ValueError("Spark3 sparse attention requires unpadded sequences")
            if L == 1:
                k, v = self.indexer.gather(iq, pooled, self.rope, offset, k, v)
                mask = None
            elif (
                self.sparse_prefill_fused
                and not self.training
                and B == 1
                and L >= 512
                and not hasattr(cache, "bits")
                and k.shape[2] > 4096
                and sparse_attention.supports(
                    self.n_heads,
                    self.head_dim,
                    q.dtype,
                    k.dtype,
                    v.dtype,
                    kv_heads=self.n_kv_heads,
                )
            ):
                ids = self.indexer.token_ids(iq, pooled, self.rope, offset)
                output = sparse_attention.indexed_attention(
                    q[0], k[0], v[0], ids, self.scale
                )
            if L > 1 and output is None:
                mask = self.indexer.mask(iq, pooled, self.rope, offset)
                # Pair heads with the same KV to avoid dense SDPA scratch.
                if (
                    self.shared
                    and L == 512
                    and self.n_heads % (2 * self.n_kv_heads) == 0
                ):
                    q = q.reshape(B, -1, 2 * L, self.head_dim)
                    mask = mx.concatenate([mask, mask], axis=2)
        if native_window:
            output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask="causal", window_size=self.window
            )
        elif output is None:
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
