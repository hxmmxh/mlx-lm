# Copyright © 2026 MLX Contributors

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
from mlx_lm.models.spark3.config import ModelArgs
from mlx_lm.models.spark3.layers import TransformerBlock

__all__ = ["Model", "Spark3Cache", "Spark3Model"]


class Spark3Cache(list):
    """Track the final CED window across generate_step's prefill chunks."""

    def __init__(self, args):
        super().__init__()
        self.window = args.sliding_window if args.kv_source_layer_ids is not None else 0
        self.indexed = bool(args.indexer_n_heads)
        self._prompt_length = None
        self.remaining = 0
        self.pending = []

    @property
    def prompt_length(self):
        return self._prompt_length

    @prompt_length.setter
    def prompt_length(self, length):
        self._prompt_length = length
        # The last prompt token runs with decode. Count only the new prefix.
        prefix = length - 1
        self.remaining = prefix if 1 < self.window < prefix else 0
        self.pending.clear()
        if self.indexed and self[0].empty():
            for i, c in enumerate(self):
                if isinstance(c, KVCache):
                    self[i] = CacheList(c, ArraysCache(2))

    def collect_tail(self, h):
        self.remaining -= h.shape[1]
        keep = self.window - self.remaining
        if keep <= 0:
            return None
        h = h[:, -keep:]
        if self.remaining:
            # Materialize only the overlap so earlier chunks can be released.
            h = mx.contiguous(h)
            mx.eval(h)
            self.pending.append(h)
            return None
        if self.pending:
            h = mx.concatenate([*self.pending, h], axis=1)
            self.pending.clear()
        return h


class Spark3Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embedding = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [TransformerBlock(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.source = args.kv_source_layer_ids

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.embedding(inputs) if input_embeddings is None else input_embeddings
        caches = iter(cache) if cache is not None else iter([None] * len(self.layers))
        shared_kv = None
        for i, layer in enumerate(self.layers):
            c = None if layer.self_attn.shared else next(caches)
            # Earlier chunks only update the source KV, including its index keys.
            if (
                i == self.source
                and isinstance(cache, Spark3Cache)
                and cache.remaining >= h.shape[1] + cache.window
            ):
                layer.self_attn(layer.input_layernorm(h), c, kv_only=True)
                cache.remaining -= h.shape[1]
                return None
            h, kv = layer(h, c, shared_kv)
            if i == self.source:
                shared_kv = kv
                if isinstance(cache, Spark3Cache) and cache.remaining:
                    k, v, pooled, offset, _ = kv
                    end = offset + h.shape[1]
                    h = cache.collect_tail(h)
                    if h is None:
                        return None
                    offset = end - h.shape[1]
                    # The final chunk can be one token, but the tail needs a causal mask.
                    shared_kv = k, v, pooled, offset, "causal"
                    # Restart late sliding caches at the absolute RoPE position.
                    for j in range(i + 1, len(cache)):
                        cache[j] = RotatingKVCache(cache.window)
                        cache[j].offset = offset
        return self.norm(h)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Spark3Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        if h is None:
            return None
        if self.args.tie_word_embeddings:
            return self.model.embedding.as_linear(h)
        return self.lm_head(h)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self, *, compress=False):
        caches = Spark3Cache(self.args)
        for layer in self.layers:
            attn = layer.self_attn
            if not attn.shared:
                c = RotatingKVCache(attn.window) if attn.window else KVCache()
                if compress and attn.indexer is not None:
                    c = CacheList(c, ArraysCache(2))
                caches.append(c)
        return caches

    def prefill_cache(self, tokens, cache=None, chunk_size=2048):
        """Prefill prompt[:-1] with approximate CED tail into an empty cache."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if cache is None:
            cache = self.make_cache()
        elif any(not c.empty() for c in cache):
            raise ValueError("CED tail requires an empty cache")
        cache.prompt_length = len(tokens) + 1
        for start in range(0, len(tokens), chunk_size):
            self.model(mx.array(tokens[start : start + chunk_size])[None], cache)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
        return cache

    def sanitize(self, weights):
        ignored = ("visual.", "model.visual.", "draft_model.")
        if self.args.tie_word_embeddings:
            ignored += ("lm_head.",)
        ignored += tuple(
            f"model.layers.{i}.self_attn.{proj}."
            for i, layer in enumerate(self.layers)
            if layer.self_attn.shared
            for proj in ("k_proj", "v_proj")
        )
        return {
            k.replace("model.embed_tokens.", "model.embedding."): v
            for k, v in weights.items()
            if not k.startswith(ignored) and not k.endswith("rotary_emb.inv_freq")
        }
