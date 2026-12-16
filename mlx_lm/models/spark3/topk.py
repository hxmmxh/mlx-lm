# Copyright © 2026 MLX Contributors

"""Stable radix selection for Spark3 prefill and decode, with IDs in KV order."""

from functools import cache

import mlx.core as mx

_TILE = 8192
_K = 512

_SETUP = r"""
const uint row = threadgroup_position_in_grid.y;
const uint n = scores_shape[2];
const uint count = counts[row % scores_shape[1]];
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const size_t input_base = size_t(row) * n;
"""

_STAGES = {
    "row": r"""
    const uint length = min(n, count);
    auto data = scores + input_base;
    auto emit = [&](uint pos, uint i) { ids[row * K + pos] = i; };
    """,
    "tile": r"""
    const uint tile = threadgroup_position_in_grid.x;
    const uint start = tile * TILE;
    const uint length = count > start ? min(uint(TILE), count - start) : 0;
    const size_t output_base = (size_t(row) * threadgroups_per_grid.x + tile) * K;
    auto data = scores + input_base + start;
    auto emit = [&](uint pos, uint i) {
        ids[output_base + pos] = start + i;
        values[output_base + pos] = i < length ? data[i] : 0.f;
    };
    """,
    "merge": r"""
    // Only the last visible tile can contribute fewer than K candidates.
    const uint length = (count / TILE) * K + min(count % TILE, uint(K));
    auto data = scores + input_base;
    auto emit = [&](uint pos, uint i) { ids[row * K + pos] = candidates[input_base + i]; };
    """,
}

_RADIX = r"""
if (length <= K) {
    // Callers ignore IDs beyond the visible prefix.
    for (uint i = tid; i < K; i += THREADS) emit(i, i);
    return;
}

// ReLU scores are nonnegative. Treat both signs of zero as the same key.
auto key = [&](uint i) { return as_type<uint>(data[i]) & 0x7fffffffu; };
threadgroup atomic_uint bins[256];
threadgroup uint2 cutoff;
uint threshold = 0, mask = 0, quota = K;
for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) atomic_store_explicit(bins + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < length; i += THREADS) {
        uint bits = key(i);
        if ((bits & mask) == threshold) {
            uint bucket = (bits >> shift) & 255u;
            atomic_fetch_add_explicit(bins + bucket, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group finds the byte containing the remaining quota.
    if (group == 0) {
        uint freq[8], total = 0;
        uint high = 255 - 8 * lane;
        for (uint j = 0; j < 8; ++j) {
            freq[j] = atomic_load_explicit(bins + high - j, memory_order_relaxed);
            total += freq[j];
        }
        uint skipped = simd_prefix_exclusive_sum(total);
        if (skipped < quota && quota <= skipped + total) {
            uint left = quota - skipped;
            for (uint j = 0; j < 8; ++j) {
                if (left <= freq[j]) {
                    cutoff = uint2(high - j, left);
                    break;
                }
                left -= freq[j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold |= cutoff.x << shift;
    mask |= 255u << shift;
    quota = cutoff.y;
    bool done = quota == atomic_load_explicit(bins + cutoff.x, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (done) break;
}

// Scan contiguous spans so ties favor earlier blocks and IDs stay in KV order.
uint span = (length + THREADS - 1) / THREADS;
uint begin = tid * span, stop = min(length, begin + span);
uint above = 0, tied = 0;
for (uint i = begin; i < stop; ++i) {
    uint x = key(i) & mask;
    above += x > threshold;
    tied += x == threshold;
}
threadgroup uint2 offsets[THREADS / 32];
uint a = simd_prefix_exclusive_sum(above);
uint t = simd_prefix_exclusive_sum(tied);
if (lane == 31) offsets[group] = uint2(a + above, t + tied);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group == 0) {
    uint2 sums = lane < THREADS / 32 ? offsets[lane] : uint2(0);
    uint base_a = simd_prefix_exclusive_sum(sums.x);
    uint base_t = simd_prefix_exclusive_sum(sums.y);
    if (lane < THREADS / 32) offsets[lane] = uint2(base_a, base_t);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
a += offsets[group].x;
t += offsets[group].y;
uint pos = a + min(t, quota);
for (uint i = begin; i < stop; ++i) {
    uint x = key(i) & mask;
    if (x > threshold || (x == threshold && t++ < quota)) emit(pos++, i);
}
"""


@cache
def _kernel(stage):
    inputs = ["scores", "counts"]
    outputs = ["ids"]
    if stage == "tile":
        outputs.append("values")
    elif stage == "merge":
        inputs.append("candidates")
    return mx.fast.metal_kernel(
        name=f"spark3_prefill_topk_{stage}",
        input_names=inputs,
        output_names=outputs,
        source=_SETUP + _STAGES[stage] + _RADIX,
    )


def select_blocks(scores, counts, k):
    """Select blocks in KV order. All blocks are visible if counts is None."""
    batch, rows, n = scores.shape
    if (
        k != _K
        or n < 4096
        or not batch * rows
        or scores.dtype != mx.float32
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None

    if counts is None:
        counts = mx.full((rows,), n, dtype=mx.uint32)
    threads = 256 if n <= _TILE else 512
    params = dict(
        template=[("K", k), ("TILE", _TILE), ("THREADS", threads)],
        threadgroup=(threads, 1, 1),
    )
    inputs = [scores, counts]
    stage = "row"
    if n >= 40960:
        # Each tile keeps its first K winners in block order for a stable merge.
        tiles = (n + _TILE - 1) // _TILE
        shape = (batch, rows, tiles * k)
        ids, values = _kernel("tile")(
            inputs=inputs,
            grid=(threads * tiles, batch * rows, 1),
            output_shapes=[shape, shape],
            output_dtypes=[mx.uint32, mx.float32],
            **params,
        )
        inputs = [values, counts, ids]
        stage = "merge"
    return _kernel(stage)(
        inputs=inputs,
        grid=(threads, batch * rows, 1),
        output_shapes=[(batch, rows, k)],
        output_dtypes=[mx.uint32],
        **params,
    )[0]
