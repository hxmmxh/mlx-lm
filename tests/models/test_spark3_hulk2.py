# Copyright © 2026 MLX Contributors

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm.convert import convert
from mlx_lm.generate import generate_step, main
from mlx_lm.models.cache import ArraysCache, load_prompt_cache, save_prompt_cache
from mlx_lm.models.spark3 import Model, ModelArgs
from mlx_lm.models.spark3.convert_cache import convert_prompt_cache
from mlx_lm.models.spark3.model import Spark3Cache
from mlx_lm.models.spark3.mrope import build_mrope_positions
from mlx_lm.processors import load_processor
from mlx_lm.utils import load_model


def config():
    return {
        "model_type": "spark3",
        "image_token_id": 63,
        "tie_word_embeddings": True,
        "text_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "q_lora_rank": 16,
            "sliding_window": 4,
            "vocab_size": 64,
            "layer_types": ["sliding_attention", "full_attention"] * 3,
            "kv_source_layer_ids": [1],
            "kv_consumer_layers": [3, 5],
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.5,
                    "mrope_interleaved": True,
                    "mrope_section": [2, 1, 1],
                },
                "sliding_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [3, 3, 2],
                },
            },
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 16,
            "base_grid": [4, 4],
            "num_position_embeddings": 16,
        },
    }


class TestHulk2(unittest.TestCase):
    def setUp(self):
        mx.random.seed(37)
        self.model = Model(ModelArgs.from_dict(config()))
        self.model.eval()

    def test_convert_and_reload(self):
        params = config()
        params["text_config"]["dtype"] = "bfloat16"
        # Use a full group in the vision tower so the exclusion is tested.
        params["vision_config"]["hidden_size"] = 32
        model = Model(ModelArgs.from_dict(params))
        owner = model.layers[1].self_attn.indexer
        owner.q_norm = mx.linspace(-0.1, 0.1, 8)
        owner.k_norm = -owner.q_norm
        q_norm, k_norm = owner.q_norm, owner.k_norm
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "q4"
            with patch("mlx_lm.convert.load", return_value=(model, Mock(), params)):
                convert(root, out, quantize=True, q_group_size=32, q_bits=4)
            loaded, saved = load_model(out)
            self.assertEqual(loaded.args.ced_prefill_mode, "tail")
            override, _ = load_model(
                out, model_config={"ced_prefill_mode": "layerwise"}
            )
            self.assertEqual(override.args.ced_prefill_mode, "layerwise")
        self.assertIn("vision_config", saved)
        self.assertIsNotNone(load_processor(saved))
        self.assertIsInstance(loaded.layers[0].mlp.linear_fc1, nn.QuantizedLinear)
        self.assertEqual(loaded.layers[0].mlp.linear_fc1.bits, 4)
        visual = loaded.model.vision_tower
        self.assertIs(loaded.model.visual, visual)
        self.assertNotIn("visual", loaded.model)
        attn = loaded.layers[1].self_attn
        idx = attn.indexer
        for proj in (
            visual.patch_embed.proj,
            visual.blocks[0].attn.qkv,
            visual.merger.linear_fc2,
            attn.g_proj,
            idx.linear_q,
            idx.linear_k,
        ):
            self.assertIsInstance(proj, nn.Linear)
            self.assertEqual(proj.weight.dtype, mx.bfloat16)
        for actual, expected in ((idx.q_norm, q_norm), (idx.k_norm, k_norm)):
            self.assertEqual(actual.dtype, mx.float32)
            self.assertTrue(mx.array_equal(actual, expected))

    def _roundtrip(self, cache):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "cache.safetensors")
            save_prompt_cache(path, cache, {"model": "spark3"})
            restored, metadata = load_prompt_cache(path, return_metadata=True)
        self.assertEqual(metadata, {"model": "spark3"})
        return restored

    def _continue(self, cache, tokens):
        steps = generate_step(
            mx.array(tokens),
            self.model,
            stream=mx.default_stream(mx.cpu),
            prompt_cache=cache,
            max_tokens=2,
            prefill_step_size=6,
        )
        return mx.stack([lp for _, lp in steps])

    def test_text_cache_roundtrip(self):
        with mx.stream(mx.cpu):
            for mode in ("tail", "layerwise"):
                self.model.args.ced_prefill_mode = mode
                cache = self.model.make_cache(compress=True)
                self.model(mx.arange(13)[None], cache=cache)
                saved = self._roundtrip(cache)
                self.assertIs(type(saved), list)
                self.assertNotIsInstance(saved[-1], ArraysCache)
                tokens = list(range(13, 30))
                expected = self._continue(cache, tokens)
                actual = self._continue(saved, tokens)
                self.assertTrue(mx.array_equal(actual, expected))
                self.assertEqual(saved[2].offset, cache[2].offset)

    def test_pending_tail_roundtrip(self):
        with mx.stream(mx.cpu):
            cache = self.model.prefill_cache(list(range(17)), chunk_size=5)
            saved = self._roundtrip(cache)
            restored = Spark3Cache(self.model.args, saved)
            self.assertEqual(restored.remaining, 1)
            self.assertEqual(restored.prompt_length, 18)
            self.assertEqual(len(restored.pending), 2)
            actual = self._continue(saved, [17])
            self.assertNotIsInstance(saved[-1], ArraysCache)
            expected = self._continue(cache, [17])
            self.assertTrue(mx.array_equal(actual, expected))

    def test_image_cache_roundtrip(self):
        with mx.stream(mx.cpu):
            ids = mx.array([0, 1] + [63] * 6 + [2, 3, 4])
            for mode in ("tail", "layerwise"):
                self.model.args.ced_prefill_mode = mode
                inputs = self.model.prepare_image_prompt(
                    ids,
                    pixel_values=mx.random.normal((24, 768)),
                    image_grid_thw=[[1, 4, 6]],
                )
                cache = inputs["prompt_cache"]
                list(
                    generate_step(
                        ids,
                        self.model,
                        stream=mx.default_stream(mx.cpu),
                        max_tokens=0,
                        prefill_step_size=5,
                        **inputs,
                    )
                )
                saved = self._roundtrip(cache)
                self.assertTrue(mx.array_equal(saved[-1][1], cache.image_positions))
                actual = self._continue(saved, [6, 7])
                expected = self._continue(cache, [6, 7])
                self.assertTrue(mx.array_equal(actual, expected))

    def test_resume_image_window(self):
        with mx.stream(mx.cpu):
            ids = mx.array([0, 1] + [63] * 6 + [2, 3, 4])
            inputs = self.model.prepare_image_prompt(
                ids,
                pixel_values=mx.random.normal((24, 768)),
                image_grid_thw=[[1, 4, 6]],
            )
            cache = inputs["prompt_cache"]
            self.model.prepare_prefill(cache, len(ids), 10)
            self.model(
                ids[None, :-1],
                cache=cache,
                input_embeddings=inputs["input_embeddings"][None, :-1],
            )
            saved = self._roundtrip(cache)
            expected = self.model(ids[None, -1:], cache=cache)
            actual = self.model(ids[None, -1:], cache=saved)
            self.assertTrue(mx.array_equal(actual, expected))
            resumed = self._roundtrip(saved)
            self.assertTrue(mx.array_equal(resumed[-1][1], cache.image_positions))
            self.assertTrue(
                mx.array_equal(self._continue(resumed, [6]), self._continue(cache, [6]))
            )

    def test_legacy_cache_conversion(self):
        # One standard layer followed by the former Spark3 container state.
        positions = mx.arange(12).reshape(3, 1, 4)
        pending = mx.ones((1, 3, 32))
        states = [
            ([mx.ones(1)], None, None),
            (4, True, 8, 1, [pending], positions),
        ]
        arrays, tags = {}, [""]
        for key, value in tree_flatten(states):
            if value is None:
                tags.append((key, "none"))
                value = mx.array([])
            elif not isinstance(value, mx.array):
                tags.append((key, "scalar"))
                value = mx.array(value)
            arrays[key] = value
        fields = [{"model": "spark3"}, ["ArraysCache"], tags, "Spark3Cache"]
        with tempfile.TemporaryDirectory() as root:
            old = str(Path(root) / "old.safetensors")
            new = str(Path(root) / "new.safetensors")
            mx.save_safetensors(old, arrays, dict(tree_flatten(fields)))
            convert_prompt_cache(old, new)
            layers, info = load_prompt_cache(new, return_metadata=True)
            with self.assertRaises(FileExistsError):
                convert_prompt_cache(old, new)
        self.assertEqual(info, {"model": "spark3"})
        self.assertTrue(mx.array_equal(layers[0][0], mx.ones(1)))
        restored = Spark3Cache(self.model.args, layers)
        self.assertEqual(restored.remaining, 1)
        self.assertTrue(mx.array_equal(restored.pending[0], pending))
        self.assertTrue(mx.array_equal(restored.image_positions, positions))

    def test_cli_image_orientation(self):
        self._check_cli_image(
            "rotated.jpg",
            np.arange(64 * 96 * 3, dtype=np.uint8).reshape(64, 96, 3),
            rotate=True,
        )

    def test_cli_float_grayscale(self):
        self._check_cli_image(
            "gray.tiff", np.linspace(0, 1, 64 * 96, dtype=np.float32).reshape(96, 64)
        )

    def _check_cli_image(self, filename, pixels, rotate=False):
        from PIL import Image

        params = config()
        processor = load_processor(params)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / filename
            image = Image.fromarray(pixels)
            if rotate:
                exif = Image.Exif()
                exif[274] = 6
                image.save(path, exif=exif)
            else:
                image.save(path)
            _, media = processor("Q", images=[path])
            self.assertEqual(media["image_grid_thw"], [[1, 6, 4]])
            tokenizer = Mock(has_chat_template=False, eos_token_ids={1})
            tokenizer.encode.return_value = [0] + [63] * 6 + [1]
            model = Mock()
            model.prepare_image_prompt.return_value = {
                "input_embeddings": mx.zeros((8, 32)),
                "prompt_cache": [],
            }
            with (
                patch("sys.argv", ["generate", "--image", str(path), "--prompt", "Q"]),
                patch("mlx_lm.generate.load", return_value=(model, tokenizer, params)),
                patch("mlx_lm.generate.generate"),
            ):
                main()
            cli = model.prepare_image_prompt.call_args.kwargs
            self.assertEqual(cli["image_grid_thw"], media["image_grid_thw"])
            self.assertTrue(mx.array_equal(cli["pixel_values"], media["pixel_values"]))

    def test_grayscale_mixed_batch(self):
        from PIL import Image

        processor = load_processor(config())
        gray = np.arange(32 * 64, dtype=np.uint8).reshape(32, 64)
        original = gray.copy()
        pil = Image.fromarray(gray)
        color = Image.new("RGB", (64, 64), "red")
        rgb = np.repeat(gray[..., None], 3, axis=2)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "gray.png"
            pil.save(path)
            for resize in (False, True):
                options = dict(
                    do_resize=resize,
                    min_pixels=8192,
                    image_mean=[0.2, 0.3, 0.4],
                    image_std=[0.6, 0.5, 0.4],
                )
                expected, reference = processor(
                    "Q", images=[rgb, color], images_kwargs=options
                )
                for image in (
                    path,
                    pil,
                    gray,
                    gray[..., None],
                    gray[None],
                    mx.array(gray[None]),
                ):
                    prompt, media = processor(
                        "Q", images=[image, color], images_kwargs=options
                    )
                    self.assertEqual(prompt, expected)
                    self.assertEqual(
                        media["image_grid_thw"], reference["image_grid_thw"]
                    )
                    self.assertTrue(
                        mx.array_equal(media["pixel_values"], reference["pixel_values"])
                    )
        np.testing.assert_array_equal(gray, original)
        self.assertEqual(pil.mode, "L")

    def test_float_grayscale(self):
        from PIL import Image

        processor = load_processor(config())
        gray = np.arange(32 * 32, dtype=np.float32).reshape(32, 32) % 128 / 128
        options = dict(do_rescale=False, do_resize=False)
        for image in (
            gray,
            gray[None],
            gray[..., None],
            Image.fromarray(gray),
            gray.astype(np.float16),
            mx.array(gray, dtype=mx.bfloat16),
        ):
            _, media = processor("Q", images=image, images_kwargs=options)
            patch = np.asarray(media["pixel_values"][0]).reshape(3, 16, 16)
            expected = np.broadcast_to(gray[:16, :16] * 2 - 1, patch.shape)
            np.testing.assert_array_equal(patch, expected)

    def test_grayscale_layout(self):
        params = config()
        params["vision_config"]["patch_size"] = 2
        processor = load_processor(params)
        gray = np.arange(32, dtype=np.uint8).reshape(8, 4)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        expected, _ = processor.process_images([rgb], do_resize=False)
        # Without an explicit layout, [1, 8, 4] is a one-row RGBA image.
        for layout, image in (
            ("channels_first", gray[None]),
            ("channels_last", gray[..., None]),
        ):
            actual, grids = processor.process_images(
                [image], do_resize=False, input_data_format=layout
            )
            self.assertEqual(grids, [[1, 4, 2]])
            self.assertTrue(mx.array_equal(actual, expected))
        with self.assertRaisesRegex(ValueError, "input_data_format"):
            processor.process_images([gray], input_data_format="invalid")

    def test_position_cache_reuse(self):
        tower = self.model.model.vision_tower
        grids = [[1, 2, 4], [1, 4, 2], [1, 2, 4]]
        pixels = mx.random.normal((24, 768))
        tower.train()
        expected = tower(pixels, grids)
        mx.eval(expected)
        params = set(dict(tree_flatten(tower.parameters())))
        tower.eval()
        with patch.object(
            tower, "_grid_positions", wraps=tower._grid_positions
        ) as build:
            mx.eval(tower(-pixels, grids))
            self.assertTrue(mx.array_equal(tower(pixels, grids), expected))
            self.assertEqual(build.call_count, 2)
            self.assertEqual(set(dict(tree_flatten(tower.parameters()))), params)
            tower.train()
            mx.eval(tower(pixels, grids))
            self.assertEqual(build.call_count, 5)
            self.assertFalse(tower._position_cache.tables)

    def test_position_cache_invalidation(self):
        tower = self.model.model.vision_tower
        grids = [[1, 4, 4]]
        original = tower._positions(grids, mx.float32)
        tower.update({"pos_embed": {"weight": tower.pos_embed.weight + 1}})
        changed = tower._positions(grids, mx.float32)
        self.assertTrue(mx.array_equal(changed[0], original[0] + 1))
        tower.args.rope_alpha *= 2
        rotated = tower._positions(grids, mx.float32)
        self.assertFalse(mx.array_equal(rotated[1], changed[1]))
        half = tower._positions(grids, mx.float16)
        self.assertTrue(all(x.dtype == mx.float16 for x in half))
        with mx.stream(mx.new_stream(mx.default_device())):
            self.assertIsNot(tower._positions(grids, mx.float16), half)
        tower.clear_position_cache()
        self.assertFalse(tower._position_cache.tables)
        self.assertEqual(tower._position_cache.nbytes, 0)

    def test_position_cache_limits(self):
        tower = self.model.model.vision_tower
        cache = tower._position_cache

        def fill(h, w):
            return tower._positions([[1, h, w]], mx.float32)

        size = sum(x.nbytes for x in fill(2, 4))
        for limit, value in (("max_bytes", 2 * size), ("max_entries", 2)):
            with patch.object(cache, limit, value):
                tower.clear_position_cache()
                a = fill(2, 4)
                fill(2, 2)
                self.assertIs(fill(2, 4), a)
                fill(4, 2)
                self.assertEqual(list(cache.tables), [(2, 4), (4, 2)])
                self.assertEqual(cache.nbytes, 2 * size)
                if limit == "max_bytes":
                    self.assertEqual(fill(4, 6)[0].shape, (24, 16))
                    self.assertEqual(list(cache.tables), [(2, 4), (4, 2)])
                    self.assertEqual(cache.nbytes, 2 * size)

    def test_layout(self):
        native = {
            "language_model.embedding.word_embeddings.weight": "model.embedding.weight",
            "language_model.decoder.layers.1.self_attention.qsa_indexer.k_norm": "model.layers.1.self_attn.indexer.k_norm",
            "language_model.decoder.layers.1.mlp.linear_fc1.weight": "model.layers.1.mlp.linear_fc1.weight",
            "visual.blocks.0.qkv.weight": "model.vision_tower.blocks.0.attn.qkv.weight",
            "visual.pos_embed": "model.vision_tower.pos_embed.weight",
            "visual.patch_embed.bias": "model.vision_tower.patch_embed.proj.bias",
            "model.visual.blocks.0.attn.proj.bias": "model.vision_tower.blocks.0.attn.proj.bias",
            "projector.mlp.2.bias": "model.vision_tower.merger.linear_fc2.bias",
        }
        raw = {key: mx.ones(1) for key in native}
        result = self.model.sanitize(raw)
        for key, target in native.items():
            self.assertIs(result[target], raw[key])
        owner = self.model.layers[1].self_attn.indexer
        consumer = self.model.layers[3].self_attn.indexer
        self.assertFalse(hasattr(owner, "index_qk_proj"))
        self.assertFalse(hasattr(consumer, "linear_k"))
        self.assertFalse(hasattr(consumer, "k_norm"))
        self.assertEqual(consumer.linear_q.weight.shape, (16, 32))
        owner.k_norm = mx.linspace(-0.5, 0.5, 8)
        x = mx.arange(8, dtype=mx.bfloat16)[None]
        ref = mx.fast.rms_norm(x, 1 + owner.k_norm, 1e-6).astype(x.dtype)
        self.assertTrue(mx.array_equal(owner._norm(x, query=False), ref))
        y = mx.random.normal((1, 7, 32))
        mlp = self.model.layers[0].mlp
        gate, value = mx.split(mlp.linear_fc1(y), 2, axis=-1)
        self.assertTrue(
            mx.array_equal(mlp(y), mlp.linear_fc2(nn.gelu_approx(gate) * value))
        )

    def test_mixed_layouts(self):
        # Exercise all four MLP and QSA combinations across two checkpoints.
        ref = self.model
        owner = ref.layers[1].self_attn.indexer
        owner.q_norm = mx.full((8,), 0.25)
        owner.k_norm = mx.full((8,), -0.125)
        params = config()
        params["hulk2_config"] = {
            "format": "hulk2-ced-safetensors",
            "mlp_layout": "ignored",
        }
        params["text_config"].update(
            fp32_residual_connection=False, gelu_approximate="none"
        )
        with mx.stream(mx.cpu):
            tokens = mx.arange(12)[None]
            expected = ref(tokens)
            for split_mlp in (False, True):
                weights = dict(tree_flatten(ref.parameters()))
                for i in (1, 3, 5):
                    prefix = f"model.layers.{i}."
                    if (i == 1) == split_mlp:
                        mlp = prefix + "mlp."
                        gate, up = mx.split(weights.pop(mlp + "linear_fc1.weight"), 2)
                        weights[mlp + "gate_proj.weight"] = gate
                        weights[mlp + "up_proj.weight"] = up
                        weights[mlp + "down_proj.weight"] = weights.pop(
                            mlp + "linear_fc2.weight"
                        )
                    if i == 5:
                        continue
                    idx = prefix + "self_attn.indexer."
                    q = weights.pop(idx + "linear_q.weight")
                    k = weights.pop(idx + "linear_k.weight", mx.zeros((8, 32)))
                    weights[idx + "index_qk_proj.weight"] = mx.concatenate([q, k])
                    for axis in ("q", "k"):
                        gamma = weights.pop(idx + axis + "_norm", mx.zeros(8))
                        weights[idx + axis + "_layernorm.weight"] = (gamma + 1).astype(
                            mx.bfloat16
                        )
                model = Model(ModelArgs.from_dict(params))
                model.eval()
                model.load_weights(list(model.sanitize(weights).items()), strict=True)
                index = model.layers[1].self_attn.indexer
                self.assertFalse(index.training)
                self.assertEqual(index.q_norm.dtype, mx.float32)
                self.assertTrue(mx.array_equal(index.q_norm, owner.q_norm))
                self.assertTrue(mx.array_equal(index.k_norm, owner.k_norm))
                self.assertFalse(hasattr(model.layers[3].self_attn.indexer, "k_norm"))
                self.assertTrue(mx.allclose(model(tokens), expected, atol=2e-5))
                model.set_dtype(mx.bfloat16)
                hidden, _ = model.layers[0](model.model.embedding(tokens))
                self.assertEqual(hidden.dtype, mx.float32)

    def test_invalid_layout(self):
        prefix = "model.layers.1."
        idx = "self_attn.indexer."
        for a, b, error in [
            ("mlp.linear_fc1.weight", "mlp.gate_proj.weight", "MLP"),
            (idx + "index_qk_proj.weight", idx + "linear_q.weight", "QSA projections"),
            (idx + "q_norm", idx + "q_layernorm.weight", "QSA norm"),
        ]:
            with self.assertRaisesRegex(ValueError, error):
                self.model.sanitize({prefix + a: mx.ones(1), prefix + b: mx.ones(1)})

    def test_vision_config(self):
        params = config()
        vision = params["vision_config"]
        vision.pop("out_hidden_size")
        vision.update(frame_fusion=False, hidden_act="gelu_pytorch_tanh")
        model = Model(ModelArgs.from_dict(params))
        tower = model.model.vision_tower
        self.assertEqual(tower.patch_embed.proj.weight.shape, (16, 1536))
        mlp = tower.blocks[0].mlp
        x = mx.random.normal((4, 16))
        self.assertTrue(
            mx.array_equal(mlp(x), mlp.linear_fc2(nn.gelu(mlp.linear_fc1(x))))
        )
        with self.assertRaisesRegex(ValueError, "1536"):
            model.sanitize({"visual.patch_embed.proj.weight": mx.zeros((16, 768))})
        vision["temporal_patch_size"] = 1
        with self.assertRaisesRegex(ValueError, "temporal_patch_size"):
            ModelArgs.from_dict(params)
        params.pop("vision_config")
        self.assertIsNone(load_processor(params))
        text_model = Model(ModelArgs.from_dict(params))
        self.assertFalse(hasattr(text_model.model, "vision_tower"))
        self.assertEqual(
            text_model.sanitize({"visual.patch_embed.weight": mx.zeros((16, 768))}),
            {},
        )

    def test_multimodal_prefill(self):
        proc = load_processor(config())
        images = [
            np.zeros((64, 96, 3), dtype=np.uint8),
            np.full((64, 64, 3), 255, dtype=np.uint8),
        ]
        text, media = proc("Question", images=images)
        self.assertEqual(text.count(proc.image_token), 10)
        expanded, _ = proc(text, images=images)
        self.assertEqual(expanded, text)
        with self.assertRaises(ValueError):
            proc(proc.image_token * 3, images=images)
        self.assertEqual(media["pixel_values"].shape, (40, 768))
        ids = mx.array([0, 5, 6] + [63] * 6 + [3, 4] + [63] * 4 + [2, 7, 8, 9, 10])
        with self.assertRaises(ValueError):
            self.model.prepare_image_prompt(ids[:10], **media)
        with mx.stream(mx.cpu):
            for mode in ("layerwise", "tail"):
                self.model.args.ced_prefill_mode = mode
                outputs = []
                for size in (5, 64):
                    inputs = self.model.prepare_image_prompt(ids, **media)
                    cache = inputs["prompt_cache"]
                    self.assertEqual(cache.image_positions.shape, (3, 1, 20))
                    steps = list(
                        generate_step(
                            ids,
                            self.model,
                            stream=mx.default_stream(mx.cpu),
                            max_tokens=3,
                            prefill_step_size=size,
                            **inputs,
                        )
                    )
                    self.assertEqual(cache[1][0].offset, 23)
                    self.assertEqual(cache[1][1][0].shape, (1, 11, 8))
                    self.assertEqual(cache[2].offset, 23)
                    outputs.append(mx.stack([lp for _, lp in steps]))
                self.assertTrue(mx.allclose(*outputs, atol=1e-4))
        self.assertIsNone(self.model.make_cache().image_positions)

    def test_block_positions(self):
        rope = self.model.layers[1].self_attn.mrope
        coords = build_mrope_positions(10, [[1, 4, 6]], [(2, 7)])
        self.assertEqual(coords[:, 0, 6].tolist(), [2, 3, 3])
        self.assertEqual(coords[:, 0, 9].tolist(), [6, 6, 6])
        x = mx.random.normal((7, 1, 1, 8))
        actual = rope(x, offset=mx.arange(0, 14, 2), positions=coords)
        table = mx.concatenate(
            [coords, mx.broadcast_to(mx.arange(7, 11), (3, 1, 4))], axis=2
        )
        expected = rope.rotate(
            x, rope.coefficients(table[:, :, ::2].transpose(0, 2, 1))
        )
        self.assertTrue(mx.array_equal(actual, expected))

    def test_bf16_precision(self):
        model = self.model
        model.set_dtype(mx.bfloat16)
        for i in (1, 3, 5):
            index = model.layers[i].self_attn.indexer
            index.q_norm = mx.zeros(8)
            if i == 1:
                index.k_norm = mx.zeros(8)
        ids = mx.arange(22)[None]
        hidden, _ = model.layers[0](model.model.embedding(ids))
        self.assertEqual(hidden.dtype, mx.float32)
        cache = model.make_cache(compress=True)
        outputs = model(ids, cache=cache)
        self.assertEqual(outputs.dtype, mx.bfloat16)
        self.assertEqual(cache[1][0].keys.dtype, mx.bfloat16)
        self.assertTrue(mx.isfinite(outputs).all())
