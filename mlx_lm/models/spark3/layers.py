# Copyright © 2026 MLX Contributors

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.spark3.config import ModelArgs

__all__ = ["Attention", "Indexer", "MLP", "TransformerBlock"]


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

    def pool(self, raw, rope):
        B, N, D = raw.shape
        blocks = N // self.ratio
        if blocks <= self.budget:
            return None
        # Rotate each complete block at the position of its first token.
        keys = raw[:, : blocks * self.ratio].reshape(B, blocks, self.ratio, D)
        keys = self.k_layernorm(keys.astype(mx.float32).mean(2).astype(raw.dtype))
        starts = mx.tile(mx.arange(blocks) * self.ratio, B)
        return rope(keys.reshape(-1, 1, 1, D), offset=starts).reshape(B, blocks, D)

    def mask(self, q, keys, rope, offset):
        B, L, _ = q.shape
        q = self.q_layernorm(q.reshape(B, L, -1, self.dim))
        q = rope(q.transpose(0, 2, 1, 3), offset=offset)
        keys = keys.astype(mx.float32).swapaxes(-1, -2)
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

    def _mask(self, q, keys, offset, tokens):
        L = q.shape[2]
        scores = q.astype(mx.float32) @ keys[:, None]
        scores = nn.relu(scores).sum(axis=1)
        # Rank only complete blocks. Stable sorting favors earlier blocks on ties.
        positions = mx.arange(offset, offset + L)[:, None]
        complete = (positions + 1) // self.ratio
        visible = mx.arange(scores.shape[-1]) < complete
        order = mx.argsort(mx.where(visible, -scores, mx.inf), axis=-1)
        selected = mx.put_along_axis(
            mx.zeros_like(scores, dtype=mx.bool_),
            order[..., : self.budget],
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

    def __call__(self, x, cache=None, shared_kv=None):
        B, L, _ = x.shape
        q = self.q_up_proj(self.q_down_layernorm(self.q_down_proj(x)))
        q = q.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        if self.indexer is not None:
            iq, ik = mx.split(
                self.indexer.index_qk_proj(x), [-self.indexer.dim], axis=-1
            )

        if not self.shared:
            offset = cache.offset if cache is not None else 0
            if isinstance(offset, mx.array):
                offset = mx.array(offset)
            mask = create_attention_mask(x, cache, window_size=self.window)
            k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            k = self.rope(k, offset=offset)
            # Store raw index keys with K so cache trimming also preserves partial blocks.
            if self.indexer is not None:
                ik = mx.broadcast_to(ik[:, None], (*k.shape[:-1], self.indexer.dim))
                k = mx.concatenate([k, ik], axis=-1)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)
            pooled = None
            if self.indexer is not None:
                k, ik = mx.split(k, [self.head_dim], axis=-1)
                pooled = self.indexer.pool(ik[:, 0], self.rope)
            shared_kv = k, v, pooled, offset, mask
        else:
            k, v, pooled, offset, mask = shared_kv

        q = self.rope(q, offset=offset)
        if pooled is not None:
            if isinstance(offset, mx.array):
                raise ValueError("Spark3 sparse attention requires unpadded sequences")
            mask = self.indexer.mask(iq, pooled, self.rope, offset)
        output = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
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
