# Copyright © 2026 MLX Contributors

import mlx.nn as nn

from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.spark3.config import ModelArgs
from mlx_lm.models.spark3.layers import TransformerBlock

__all__ = ["Model", "Spark3Model"]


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
            h, kv = layer(h, c, shared_kv)
            if i == self.source:
                shared_kv = kv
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
        if self.args.tie_word_embeddings:
            return self.model.embedding.as_linear(h)
        return self.lm_head(h)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        caches = []
        for layer in self.layers:
            attn = layer.self_attn
            if not attn.shared:
                caches.append(
                    RotatingKVCache(attn.window) if attn.window else KVCache()
                )
        return caches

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
