# Copyright © 2026 MLX Contributors

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
from mlx_lm.models.spark3.config import ModelArgs
from mlx_lm.models.spark3.layers import MLP, Hulk2MLP, Indexer, TransformerBlock
from mlx_lm.models.spark3.mrope import build_mrope_positions

__all__ = ["Model", "Spark3Cache", "Spark3Model"]


class Spark3Cache(list):
    """Track the final CED window across generate_step's prefill chunks."""

    def __init__(self, args):
        super().__init__()
        self.window = args.sliding_window if args.kv_consumer_layers else 0
        self.indexed = bool(args.indexer_n_heads)
        self._prompt_length = None
        self.remaining = 0
        self.pending = []
        self.image_positions = None

    @property
    def prompt_state(self):
        # These values belong to the whole request, not an individual KV layer.
        return (
            self.window,
            self.indexed,
            self._prompt_length,
            self.remaining,
            self.pending or None,
            self.image_positions,
        )

    @classmethod
    def from_prompt_state(cls, layers, state):
        cache = cls.__new__(cls)
        cache.extend(layers)
        (
            cache.window,
            cache.indexed,
            cache._prompt_length,
            cache.remaining,
            pending,
            cache.image_positions,
        ) = state
        cache.pending = pending or []
        return cache

    @property
    def prompt_length(self):
        return self._prompt_length

    @prompt_length.setter
    def prompt_length(self, length):
        self.prepare_prefill(length, self.window, "tail")

    def prepare_prefill(self, length, chunk_size, mode):
        if mode not in ("tail", "layerwise"):
            raise ValueError("ced_prefill_mode must be 'tail' or 'layerwise'")
        if mode == "layerwise" and not self.window:
            raise ValueError("Layerwise prefill requires a Spark3 CED model")
        # prefill_cache can leave just the final prompt token for generate_step.
        if self.remaining:
            if self.remaining == 1 and length == 1:
                return
            raise ValueError(
                "Finish the pending CED window before starting a new prompt"
            )
        self._prompt_length = length
        # Include the last token, which generate_step sends in a separate call.
        # Short chunks and layerwise mode keep the full sliding history.
        replay = (
            mode == "tail" and 1 < self.window < length and chunk_size >= self.window
        )
        self.remaining = length if replay else 0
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
        if args.vision_config is not None:
            from .vision import VisionTransformer

            self.visual = VisionTransformer(args.vision_config)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.embedding(inputs) if input_embeddings is None else input_embeddings
        caches = iter(cache) if cache is not None else iter([None] * len(self.layers))
        shared_kv = None
        positions = getattr(cache, "image_positions", None)
        replay = isinstance(cache, Spark3Cache) and cache.remaining > 0
        for i, layer in enumerate(self.layers):
            c = None if layer.self_attn.shared else next(caches)
            # Earlier chunks only update the source KV, including its index keys.
            if (
                i == self.source
                and replay
                and cache.remaining >= h.shape[1] + cache.window
            ):
                layer.self_attn(
                    layer.normalize(h), c, kv_only=True, positions=positions
                )
                cache.remaining -= h.shape[1]
                return None
            h, kv = layer(h, c, shared_kv, positions=positions)
            if i == self.source:
                shared_kv = kv
                if replay:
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
        # Only the final prompt row is needed for sampling.
        if replay:
            h = h[:, -1:]
        return self.norm(h.astype(self.norm.weight.dtype))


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

    def restore_prompt_cache(self, layers):
        """Restore the container for text caches saved without prompt state."""
        if isinstance(layers, Spark3Cache):
            return layers
        cache = Spark3Cache(self.args)
        cache.extend(layers)
        return cache

    def prepare_image_prompt(self, input_ids, *, pixel_values, image_grid_thw):
        """Bind image coordinates to the same request as the fused embeddings."""
        if not hasattr(self.model, "visual") or input_ids.ndim != 1:
            raise ValueError("Spark3 images require a vision tower and one prompt")
        slots = [
            i
            for i, token in enumerate(input_ids.tolist())
            if token == self.args.image_token_id
        ]
        offsets, cursor = [], 0
        for _, height, width in image_grid_thw:
            count = height * width // 4
            part = slots[cursor : cursor + count]
            if not part or len(part) != count or part[-1] - part[0] + 1 != count:
                raise ValueError("Image grid does not match the image tokens")
            offsets.append((part[0], part[-1]))
            cursor += count
        if len(slots) != cursor:
            raise ValueError("Unused image tokens in prompt")

        cache = self.make_cache()
        cache.image_positions = build_mrope_positions(
            len(input_ids), image_grid_thw, offsets
        )
        features = self.model.visual(pixel_values, image_grid_thw)
        embeddings = self.model.embedding(input_ids)
        embeddings[mx.array(slots)] = features.astype(embeddings.dtype)
        mx.eval(embeddings, cache.image_positions)
        return {"input_embeddings": embeddings, "prompt_cache": cache}

    def prefill_cache(self, tokens, cache=None, chunk_size=2048, mode="tail"):
        """Prefill prompt[:-1]. Pass the last token to finish the CED window."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if cache is None:
            cache = self.make_cache()
        elif any(not c.empty() for c in cache):
            raise ValueError("Prefill requires an empty cache")
        cache.prepare_prefill(len(tokens) + 1, chunk_size, mode)
        for start in range(0, len(tokens), chunk_size):
            self.model(mx.array(tokens[start : start + chunk_size])[None], cache)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
        return cache

    @staticmethod
    def cast_predicate(path):
        # Keep QSA norm offsets in FP32.
        return not path.endswith((".indexer.q_norm", ".indexer.k_norm"))

    @staticmethod
    def quant_predicate(path, module):
        return not (
            path.startswith("model.visual.")
            or ".indexer." in path
            or path.endswith("self_attn.g_proj")
        )

    def _match_projections(self, weights):
        """Select each projection from its keys before MLX quantizes or loads it."""
        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}."
            combined = prefix + "mlp.linear_fc1.weight" in weights
            separate = prefix + "mlp.gate_proj.weight" in weights
            if combined and separate:
                raise ValueError(f"Conflicting MLP weights in layer {i}")
            if combined or separate:
                mlp_type = Hulk2MLP if combined else MLP
                if not isinstance(layer.mlp, mlp_type):
                    layer.mlp = mlp_type(self.args)
                    layer.mlp.train(self.training)

            attn = layer.self_attn
            if attn.indexer is None:
                continue
            idx = prefix + "self_attn.indexer."
            fused = idx + "index_qk_proj.weight" in weights
            split = idx + "linear_q.weight" in weights
            if fused and split:
                raise ValueError(f"Conflicting QSA projections in layer {i}")
            if (fused or split) and fused != hasattr(attn.indexer, "index_qk_proj"):
                attn.indexer = Indexer(self.args, consumer=attn.shared, fused_qk=fused)
                attn.indexer.train(self.training)

            # Legacy RMSNorm stores the absolute scale. Internally all QSA
            # norms store an FP32 offset and apply (1 + gamma) exactly once.
            for axis in ("q", "k"):
                scale = idx + axis + "_layernorm.weight"
                offset = idx + axis + "_norm"
                if axis == "k" and attn.shared:
                    weights.pop(scale, None)
                    continue
                if scale in weights:
                    if offset in weights:
                        raise ValueError(f"Conflicting QSA norm weights: {offset}")
                    weights[offset] = weights.pop(scale).astype(mx.float32) - 1.0
                elif offset in weights and weights[offset].dtype != mx.float32:
                    weights[offset] = weights[offset].astype(mx.float32)

    def sanitize(self, weights):
        weights = {hulk2_parameter_name(k): v for k, v in weights.items()}
        patch = weights.get("model.visual.patch_embed.proj.weight")
        vision = self.args.vision_config
        if vision is not None and patch is not None and patch.dtype != mx.uint32:
            width = 3 * vision.temporal_patch_size * vision.patch_size**2
            if patch.ndim != 2 or patch.shape[1] != width:
                raise ValueError(
                    f"Spark3 dual-frame patch projection requires input width {width}, got {patch.shape}"
                )
        self._match_projections(weights)
        ignored = ("draft_model.",)
        if vision is None:
            ignored += ("model.visual.",)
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


def hulk2_parameter_name(name: str) -> str:
    if name == "language_model.embedding.word_embeddings.weight":
        return "model.embedding.weight"
    if name == "language_model.output_layer.weight":
        return "lm_head.weight"
    if name == "language_model.decoder.final_layernorm.weight":
        return "model.norm.weight"
    if name.startswith("language_model.decoder.layers."):
        return (
            name.replace("language_model.decoder.", "model.", 1)
            .replace(".pre_mlp_layernorm.", ".post_attention_layernorm.")
            .replace(".self_attention.", ".self_attn.")
            .replace(".self_attn.gate_proj.", ".self_attn.g_proj.")
            .replace(".qsa_indexer.", ".indexer.")
        )
    if name == "visual.pos_embed":
        return "model.visual.pos_embed.weight"
    if name in ("visual.patch_embed.weight", "visual.patch_embed.bias"):
        return name.replace("visual.patch_embed.", "model.visual.patch_embed.proj.")
    if name.startswith("projector."):
        name = name.replace("projector.", "visual.merger.", 1)
    if name.startswith("visual."):
        if name.startswith("visual.blocks.") and ".attn." not in name:
            name = name.replace(".proj.", ".attn.proj.").replace(".qkv.", ".attn.qkv.")
        return "model." + (
            name.replace(".merger.mlp.", ".merger.")
            .replace(".merger.0.", ".merger.linear_fc1.")
            .replace(".merger.2.", ".merger.linear_fc2.")
            .replace(".mlp.0.", ".mlp.linear_fc1.")
            .replace(".mlp.2.", ".mlp.linear_fc2.")
        )
    return name
