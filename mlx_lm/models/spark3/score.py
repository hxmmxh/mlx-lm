# Copyright © 2026 MLX Contributors

"""Fused four-head Spark3 index scores for Metal TensorOps."""

from functools import cache

import mlx.core as mx

from mlx_lm.kernels import sparse_attention

_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""

_SOURCE = r"""
// K @ Q.T places the four heads of each query next to one another.
const int blocks = keys_shape[1], tokens = queries_shape[1];
const int block_start = threadgroup_position_in_grid.x * BLOCKS;
const int head_start = threadgroup_position_in_grid.y * HEADS;
using Shape = metal::dextents<int, 2>;
using Matrix = metal::tensor<device float, Shape, metal::tensor_inline>;
Matrix key_matrix(const_cast<device float*>(keys), Shape(128, blocks));
Matrix query_matrix(const_cast<device float*>(queries), Shape(128, tokens * 4));

using namespace mpp::tensor_ops;
constexpr auto desc = matmul2d_descriptor(
    BLOCKS, HEADS, 128, false, true, true,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroups<GROUPS>> op;
auto dots = op.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
#pragma unroll
for (int i = 0; i < dots.get_capacity(); ++i) dots[i] = 0.f;
auto key_tile = key_matrix.slice(0, block_start);
auto query_tile = query_matrix.slice(0, head_start);
op.run(key_tile, query_tile, dots);

// Keep the original left-to-right sum and store only one score per block.
#pragma unroll
for (int i = 0; i < dots.get_capacity(); i += 4) {
    auto pos = dots.get_multidimensional_index(i);
    int token = (head_start + pos[0]) / 4;
    int block = block_start + pos[1];
    if (token < tokens && block < blocks) {
        float sum = max(dots[i], 0.f) + max(dots[i + 1], 0.f);
        sum += max(dots[i + 2], 0.f);
        scores[token * blocks + block] = sum + max(dots[i + 3], 0.f);
    }
}
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="spark3_prefill_scores",
        input_names=["queries", "keys"],
        output_names=["scores"],
        header=_HEADER,
        source=_SOURCE,
    )


def supports_fused_scores(q, keys):
    batch, heads, rows, dim = q.shape
    n = keys.shape[-1]
    return (
        (batch, heads, dim) == (1, 4, 128)
        and rows >= 16
        and n >= 4096
        and keys.shape == (1, 128, n)
        and keys.dtype == mx.float32
        and mx.default_device() == mx.gpu
        and sparse_attention.is_available(sparse_attention.TENSOR_OPS.name)
    )


def prefill_scores(q, keys):
    """Return FP32 scores for a single sequence or None for the MLX path."""
    if not supports_fused_scores(q, keys):
        return None

    rows, n = q.shape[2], keys.shape[-1]
    blocks, heads_per_tile, groups = 64, 64, 4
    threads = groups * 32
    return _kernel()(
        inputs=[q.transpose(0, 2, 1, 3).astype(mx.float32), keys.swapaxes(1, 2)],
        template=[("BLOCKS", blocks), ("HEADS", heads_per_tile), ("GROUPS", groups)],
        grid=(
            (n + blocks - 1) // blocks * threads,
            (rows * 4 + heads_per_tile - 1) // heads_per_tile,
            1,
        ),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, rows, n)],
        output_dtypes=[mx.float32],
    )[0]
