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
