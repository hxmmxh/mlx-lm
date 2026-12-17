# Copyright © 2026 MLX Contributors

"""Convert the early four-field Spark3 cache format to standard MLX LM caches."""

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def convert_prompt_cache(source, destination):
    """Write a separate cache file without recomputing the prompt."""
    if Path(destination).exists():
        raise FileExistsError(destination)
    arrays, metadata = mx.load(str(source), return_metadata=True)
    fields = tree_unflatten(list(metadata.items()))
    if len(fields) != 4 or fields[-1] != "Spark3Cache":
        raise ValueError("Expected a legacy Spark3Cache file")
    metadata, classes, scalars, _ = fields
    prefix = f"{len(classes)}."
    # Preserve the serialized KV layers and their scalar tags verbatim.
    state = {
        key[len(prefix) :]: arrays.pop(key)
        for key in list(arrays)
        if key.startswith(prefix)
    }
    tags = [""]
    for key, kind in scalars[1:]:
        if key.startswith(prefix):
            if kind == "none":
                state[key[len(prefix) :]] = None
        else:
            tags.append((key, kind))
    _, _, length, remaining, pending, positions = tree_unflatten(list(state.items()))
    has_tail = remaining.item() > 0
    if has_tail or positions is not None:
        classes.append("ArraysCache")
        counts = mx.stack([length, remaining]) if has_tail else None
        values = [counts, positions, *(pending or [])]
        for key, value in tree_flatten((values, None, None)):
            if value is None:
                tags.append((prefix + key, "none"))
                value = mx.array([])
            arrays[prefix + key] = value
    metadata = dict(tree_flatten([metadata, classes, tags]))
    mx.save_safetensors(str(destination), arrays, metadata)
