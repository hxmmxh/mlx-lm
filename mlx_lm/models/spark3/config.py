# Copyright © 2026 MLX Contributors

from dataclasses import dataclass

from mlx_lm.models.base import BaseModelArgs

from .vision import VisionArgs

__all__ = ["ModelArgs"]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    q_lora_rank: int
    rms_norm_eps: float = 1e-6
    sliding_window: int = 512
    tie_word_embeddings: bool = False
    layer_types: list[str] | None = None
    rope_parameters: dict | None = None
    kv_source_layer_ids: int | list[int] | None = None
    indexer_n_heads: int | None = None
    indexer_kv_heads: int | None = None
    indexer_head_dim: int | None = None
    indexer_budget: int | None = None
    indexer_compress_ratio: int | None = None
    sparse_prefill_fused: bool = False
    kv_consumer_layers: list[int] | None = None
    vision_config: dict | VisionArgs | None = None
    image_token_id: int | None = None
    ced_prefill_mode: str = "tail"

    @classmethod
    def from_dict(cls, params):
        params = {**(params.get("text_config") or {}), **params}
        if not params.get("rope_parameters"):
            params["rope_parameters"] = params.get("rope_scaling")
        return super().from_dict(params)

    def __post_init__(self):
        if self.sliding_window <= 0 or self.q_lora_rank <= 0:
            raise ValueError("Spark3 requires a positive window and query rank")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        indexer = (
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_budget,
            self.indexer_compress_ratio,
        )
        if any(v is not None for v in indexer):
            if (
                not all(isinstance(v, int) and v > 0 for v in indexer)
                or self.indexer_kv_heads != 1
                or self.indexer_compress_ratio < 2
                or self.indexer_budget % self.indexer_compress_ratio
            ):
                raise ValueError("Invalid Spark3 indexer dimensions or block budget")
            self.layer_types = [
                "full_attention" if t == "qwen_sparse_attention" else t
                for t in self.layer_types
            ]
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "sliding_attention",
            "full_attention",
        }:
            raise ValueError("Invalid Spark3 layer types")
        if isinstance(self.kv_source_layer_ids, list):
            if len(self.kv_source_layer_ids) != 1:
                raise ValueError("Spark3 expects one KV source")
            self.kv_source_layer_ids = self.kv_source_layer_ids[0]
        source = self.kv_source_layer_ids
        if source is not None and (
            type(source) is not int
            or not 0 <= source < self.num_hidden_layers
            or self.layer_types[source] != "full_attention"
        ):
            raise ValueError("Spark3 KV source must be a full attention layer")
        consumers = [
            i
            for i, kind in enumerate(self.layer_types)
            if source is not None and i > source and kind == "full_attention"
        ]
        if self.kv_consumer_layers is not None and (
            self.kv_consumer_layers != consumers
            or any(type(i) is not int for i in self.kv_consumer_layers)
        ):
            raise ValueError(
                "kv_consumer_layers must list all full attention layers after the KV source"
            )
        self.kv_consumer_layers = consumers
        if self.ced_prefill_mode not in ("tail", "layerwise"):
            raise ValueError("ced_prefill_mode must be 'tail' or 'layerwise'")
        if self.ced_prefill_mode == "layerwise" and not consumers:
            raise ValueError("Layerwise prefill requires a Spark3 CED model")
        if self.vision_config is not None:
            if isinstance(self.vision_config, dict):
                config = dict(self.vision_config)
                config.setdefault("out_hidden_size", self.hidden_size)
                self.vision_config = VisionArgs.from_dict(config)
            if self.vision_config.out_hidden_size != self.hidden_size:
                raise ValueError("vision out_hidden_size must equal text hidden_size")
            if type(self.image_token_id) is not int:
                raise ValueError("vision requires an integer image_token_id")
            if self.image_token_id >= self.vocab_size:
                raise ValueError(
                    "image_token_id must be inside the vocabulary or negative"
                )
        if self.rope_parameters is None:
            self.rope_parameters = {
                "full_attention": {
                    "rope_theta": 10_000 if self.indexer_n_heads else 5_000_000,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {"rope_theta": 10000},
            }
        elif "qwen_sparse_attention" in self.rope_parameters:
            self.rope_parameters = dict(self.rope_parameters)
            self.rope_parameters["full_attention"] = self.rope_parameters.pop(
                "qwen_sparse_attention"
            )
