# Copyright © 2026 Spark-MLX-LLM Contributors
# Adapted for the MLX LM Spark3 implementation.

"""Preprocess Spark3 still images in 2x2 spatial groups."""

import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from .vision import VisionArgs


def smart_resize(height, width, factor, min_pixels, max_pixels):
    if min(height, width) <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError("image aspect ratio must be at most 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def _image_array(source, layout):
    """Return HW grayscale or channels-last pixels for Pillow."""
    if isinstance(source, mx.array) and source.dtype == mx.bfloat16:
        source = source.astype(mx.float32)
    pixels = np.asarray(source)
    if pixels.ndim == 3:
        # Keep one-row RGB(A) images in HWC unless the caller specifies CHW.
        if layout == "channels_first" or (
            layout is None
            and pixels.shape[0] == 1
            and pixels.shape[-1] not in (1, 2, 3, 4)
        ):
            pixels = np.moveaxis(pixels, 0, -1)
        if pixels.shape[-1] == 1:
            pixels = pixels[..., 0]
    if pixels.ndim == 2 and np.issubdtype(pixels.dtype, np.floating):
        pixels = pixels.astype(np.float32, copy=False)
    return pixels


class Processor:
    accepts_image_paths = True

    def __init__(self, config):
        self.vision = VisionArgs.from_dict(config["vision_config"])
        self.image_token = config.get("image_token") or "<｜image▁pad｜>"
        self.image_config = config.get("image_processor", {})

    @classmethod
    def from_config(cls, config):
        if config.get("vision_config") is None:
            return None
        return cls(config)

    def __call__(self, text, *, images, images_kwargs=None):
        if images is None:
            raise ValueError("Spark3 requires at least one image")
        if not isinstance(images, (list, tuple)):
            images = [images]
        if self.image_token not in text:
            marker = "<｜vision▁start｜>" + self.image_token + "<｜vision▁end｜>"
            bos = "<｜start▁of▁sentence｜>"
            start = len(bos) if text.startswith(bos) else 0
            text = text[:start] + marker * len(images) + text[start:]
        options = {"compact_patches": True, **(images_kwargs or {})}
        pixels, grids = self.process_images(images, **options)
        counts = [h * w // 4 for _, h, w in grids]
        parts = text.split(self.image_token)
        if len(parts) == len(images) + 1:
            text = parts[0] + "".join(
                self.image_token * count + suffix
                for count, suffix in zip(counts, parts[1:])
            )
        elif len(parts) != sum(counts) + 1:
            raise ValueError("Expected one marker or a full token span per image")
        # The model checks contiguous spans after tokenization.
        return text, {"pixel_values": pixels, "image_grid_thw": grids}

    def process_images(self, images, *, compact_patches=False, **overrides):
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise ImportError("Install Pillow to process images") from exc

        config = self.image_config | overrides
        layout = config.get("input_data_format")
        if layout not in (None, "channels_first", "channels_last"):
            raise ValueError(
                "input_data_format must be channels_first or channels_last"
            )
        vision = self.vision
        patch, merge = vision.patch_size, vision.spatial_merge_size
        compact = compact_patches and vision.temporal_patch_size == 2
        size = config.get("size", {})
        min_pixels = config.get("min_pixels", size.get("shortest_edge", 56 * 56))
        max_pixels = config.get("max_pixels", size.get("longest_edge", 28 * 28 * 1280))
        if not 0 < min_pixels <= max_pixels:
            raise ValueError(
                "image pixel bounds must satisfy 0 < min_pixels <= max_pixels"
            )
        mean = np.asarray(config.get("image_mean", [0.5] * 3), dtype=np.float32)
        std = np.asarray(config.get("image_std", [0.5] * 3), dtype=np.float32)
        if mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0):
            raise ValueError(
                "image normalization requires three RGB means and positive stds"
            )
        patches, grids = [], []
        for source in images:
            if isinstance(source, (str, Path)):
                with Image.open(source) as opened:
                    # Transposing or converting can discard animation metadata.
                    compact = compact and not getattr(opened, "is_animated", False)
                    image = ImageOps.exif_transpose(opened)
            elif isinstance(source, Image.Image):
                compact = compact and not getattr(source, "is_animated", False)
                image = ImageOps.exif_transpose(source)
            else:
                image = Image.fromarray(_image_array(source, layout))
            # Pillow's RGB conversion quantizes floating-point grayscale to
            # uint8. Resize in mode F and broadcast before RGB normalization.
            if image.mode != "F":
                image = image.convert("RGB")
            if config.get("do_resize", True):
                h, w = smart_resize(
                    image.height, image.width, patch * merge, min_pixels, max_pixels
                )
                image = image.resize(
                    (w, h), resample=config.get("resample", Image.Resampling.BICUBIC)
                )
            values = np.asarray(image, dtype=np.float32)
            if image.mode == "F":
                values = np.broadcast_to(values[..., None], (*values.shape, 3))
            h, w = values.shape[:2]
            if h % (patch * merge) or w % (patch * merge):
                raise ValueError(
                    "image dimensions must be divisible by patch_size * merge_size"
                )
            if config.get("do_rescale", True):
                values = values * np.float32(config.get("rescale_factor", 1 / 255))
            if config.get("do_normalize", True):
                values = (values - mean) / std
            gh, gw = h // patch, w // patch
            # Keep views until the layout of the whole batch is known. Each
            # 2x2 merge group stays contiguous in the final patch sequence.
            grouped = values.reshape(
                gh // merge, merge, patch, gw // merge, merge, patch, 3
            ).transpose(0, 3, 1, 4, 6, 2, 5)
            patches.append(grouped)
            grids.append([1, gh, gw])

        if not patches:
            raise ValueError("at least one image is required")
        temporal = 1 if compact else vision.temporal_patch_size
        rows = sum(h * w for _, h, w in grids)
        # Pack directly into the final buffer. Broadcast the selected frame
        # only when the caller needs the full [C, T, P, P] representation.
        pixels = np.empty((rows, 3 * temporal * patch**2), dtype=np.float32)
        start = 0
        for grouped, (_, gh, gw) in zip(patches, grids, strict=True):
            end = start + gh * gw
            shape = (*grouped.shape[:5], temporal, patch, patch)
            pixels[start:end].reshape(shape)[...] = grouped[..., None, :, :]
            start = end
        return mx.array(pixels), grids
