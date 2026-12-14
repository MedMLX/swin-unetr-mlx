"""FP32 score normalization for full 7x7x7 Swin windows."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel, MlxRuntime

    from swin_unetr_mlx._types import Array


# Match the MLX single-row softmax reduction. Four consecutive columns per
# lane put 343 tokens in three SIMD groups. Keep the two additions separate
# and the shift penalty finite, as in the source attention expression.
_SOFTMAX = r"""
constexpr uint N = 343;
const uint row = threadgroup_position_in_grid.x;
const uint col = 4 * thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint base = row * N;
const uint bias_row = (row % (H * N)) * N;
const uint window_start = (row / (H * N)) * N;
float values[4];
float peak = -INFINITY;
for (uint j = 0; j < 4; ++j) {
    float value = -INFINITY;
    if (col + j < N) {
        value = scores[base + col + j] + bias[bias_row + col + j];
        if (SHIFTED)
            value += regions[window_start + row % N] == regions[window_start + col + j]
                ? 0.0f : -100.0f;
    }
    values[j] = value;
    peak = max(peak, value);
}
threadgroup float maxima[3], totals[3];
peak = simd_max(peak);
if (!lane) maxima[group] = peak;
threadgroup_barrier(mem_flags::mem_threadgroup);
peak = max(max(maxima[0], maxima[1]), maxima[2]);
float partial = 0;
for (uint j = 0; j < 4; ++j) {
    values[j] = metal::fast::exp(values[j] - peak);
    partial += values[j];
}
partial = simd_sum(partial);
if (!lane) totals[group] = partial;
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = 1.0f / simd_sum(lane < 3 ? totals[lane] : 0.0f);
for (uint j = 0; j < 4; ++j)
    if (col + j < N) out[base + col + j] = values[j] * inv;
"""


@lru_cache(maxsize=2)
def _kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="swin_window_softmax",
        input_names=["scores", "bias", "regions"],
        output_names=["out"],
        source=_SOFTMAX,
    )


def window_softmax(
    scores: Array, bias: Array, regions: Array | None, *, mx: MlxRuntime
) -> Array:
    """Add relative bias and optional per-token shift penalties, then normalize each row."""
    count, heads, tokens, keys = scores.shape
    if (tokens, keys) != (343, 343) or bias.shape != (1, heads, tokens, keys):
        raise ValueError("Expected 7x7x7 attention windows with per-head position bias")
    if regions is not None and regions.shape != (count, tokens):
        raise ValueError("Expected one shift region per window and token")
    return _kernel(mx)(
        inputs=[scores, bias, bias if regions is None else regions],
        template=[("H", heads), ("SHIFTED", regions is not None)],
        grid=(count * heads * tokens * 96, 1, 1),
        threadgroup=(96, 1, 1),
        output_shapes=[scores.shape],
        output_dtypes=[mx.float32],
    )[0]


# A threadgroup owns eight queries for one head. The only score storage is
# an 8 x 344 tile, including the zero key that completes the last fragment.
_WINDOW = r"""
constexpr uint N = 343, PITCH = 344, PLANE = N * 16;
const uint row0 = threadgroup_position_in_grid.x * 8;
const uint window = threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.z;
const uint base = (window * H + head) * 3 * PLANE;
const uint group = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint pair = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
threadgroup float weights[8][PITCH];
threadgroup float maxima[8][3], totals[8][3];
using tile = metal::simdgroup_float8x8;

// Each head has three contiguous 343 x 16 planes in Q, K, V order.
tile q[2];
for (uint k = 0; k < 2; ++k) {
    uint at = base + min(row0 + row, N - 1) * 16 + k * 8 + pair;
    q[k].thread_elements()[0] = qkv[at] * 0.25f;
    q[k].thread_elements()[1] = qkv[at + 1] * 0.25f;
}
for (uint block = group; block < 43; block += 3) {
    uint key = 8 * block + pair;
    tile score;
    score.thread_elements()[0] = score.thread_elements()[1] = 0.0f;
    for (uint k = 0; k < 2; ++k) {
        tile kt;
        uint at = base + PLANE + k * 8 + row;
        kt.thread_elements()[0] = qkv[at + key * 16];
        kt.thread_elements()[1] = qkv[at + min(key + 1, N - 1) * 16];
        simdgroup_multiply_accumulate(score, q[k], kt, score);
    }
    weights[row][key] = score.thread_elements()[0];
    weights[row][key + 1] = score.thread_elements()[1];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Keep the original four-key lane reduction, including the finite shift
// penalty. All three SIMD groups participate even in the final seven rows.
const uint col = thread_position_in_threadgroup.x * 4;
const uint start = (window % NW) * N;
float values[8][4];
for (uint i = 0; i < 8; ++i) {
    uint query = min(row0 + i, N - 1);
    float peak = -INFINITY;
    for (uint j = 0; j < 4; ++j) {
        float value = -INFINITY;
        if (col + j < N) {
            value = weights[i][col + j] + bias[(head * N + query) * N + col + j];
            if (SHIFTED)
                value += regions[start + query] == regions[start + col + j] ? 0.0f : -100.0f;
        }
        values[i][j] = value;
        peak = max(peak, value);
    }
    peak = simd_max(peak);
    if (!lane) maxima[i][group] = peak;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = 0; i < 8; ++i) {
    float peak = max(max(maxima[i][0], maxima[i][1]), maxima[i][2]);
    float sum = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        values[i][j] = metal::fast::exp(values[i][j] - peak);
        sum += values[i][j];
    }
    sum = simd_sum(sum);
    if (!lane) totals[i][group] = sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = 0; i < 8; ++i) {
    float inv = 1.0f / simd_sum(lane < 3 ? totals[i][lane] : 0.0f);
    for (uint j = 0; j < 4; ++j)
        if (col + j < PITCH) weights[i][col + j] = values[i][j] * inv;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// MLX consumes the unaligned reduction tail first. Start with keys 336 through 342,
// then visit the first 336 keys in order, eight at a time.
if (group < 2) {
    tile acc;
    acc.thread_elements()[0] = acc.thread_elements()[1] = 0.0f;
    uint channel = group * 8 + pair;
    for (uint k = 0; k < PITCH; k += 8) {
        uint key = k == 0 ? 336 : k - 8;
        tile a, v;
        a.thread_elements()[0] = weights[row][key + pair];
        a.thread_elements()[1] = weights[row][key + pair + 1];
        uint at = base + 2 * PLANE + (key + row) * 16 + channel;
        v.thread_elements()[0] = key + row < N ? qkv[at] : 0.0f;
        v.thread_elements()[1] = key + row < N ? qkv[at + 1] : 0.0f;
        simdgroup_multiply_accumulate(acc, a, v, acc);
    }
    if (row0 + row < N) {
        uint at = ((window * N + row0 + row) * H + head) * 16 + channel;
        out[at] = acc.thread_elements()[0];
        out[at + 1] = acc.thread_elements()[1];
    }
}
"""


@lru_cache(maxsize=2)
def _window_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="swin_window_attention",
        input_names=["qkv", "bias", "regions"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=_WINDOW,
    )


def window_attention(
    qkv: Array, bias: Array, regions: Array | None, *, mx: MlxRuntime
) -> Array:
    """Apply 16-channel FP32 attention to a batch of full 7x7x7 windows."""
    count, tokens, projections, heads, width = qkv.shape
    if (tokens, projections, width) != (343, 3, 16) or bias.shape != (1, heads, tokens, tokens):
        raise ValueError("Expected 343 tokens, 16 channels per head and per-head position bias")
    nw = 1 if regions is None else regions.shape[0]
    if regions is not None and (not nw or regions.shape != (nw, tokens) or count % nw):
        raise ValueError("Expected one shift region per token and complete window groups")
    # Pack once so all 43 query tiles read adjacent keys and values for their head.
    per_head = mx.contiguous(mx.transpose(qkv, (0, 3, 2, 1, 4)))
    return _window_kernel(mx)(
        inputs=[per_head, bias, bias if regions is None else regions],
        template=[("H", heads), ("NW", nw), ("SHIFTED", regions is not None)],
        grid=(43 * 96, count, heads),
        threadgroup=(96, 1, 1),
        output_shapes=[(count, tokens, heads * width)],
        output_dtypes=[mx.float32],
    )[0]
