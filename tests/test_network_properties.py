"""Property tests for chunked window attention and depth-slab 3D convolutions."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from swin_unetr_mlx._types import Array

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from medmlx_core import nax_conv

from swin_unetr_mlx._arrays import Float32Array, Int32Array
from swin_unetr_mlx._attention import window_attention, window_softmax
from swin_unetr_mlx.network import Precision, SwinUNETR


def test_compiled_gelu_releases_network_weights(mx: MlxRuntime) -> None:
    """Discarding the network should release its checkpoint before the next call."""
    model = SwinUNETR({"weight": mx.ones((1,))}, mx=mx, precision="fast-fp16")
    weight = weakref.ref(model.w["weight"])
    del model
    assert weight() is None


@pytest.mark.parametrize("heads", [3, 6, 12])
@pytest.mark.parametrize("shifted", [False, True])
def test_full_window_probabilities_match_dense_fp32(
    mx: MlxRuntime, heads: int, shifted: bool
) -> None:
    """Match every probability, including the last partial SIMD group and finite penalties."""
    rng = np.random.default_rng(233)
    ids = rng.integers(0, 27, (2, 343), dtype=np.uint8)
    ids[:, 0], ids[:, -1] = 0, 1
    regions = mx.array(ids) if shifted else None
    values = rng.standard_normal((2, heads, 343, 343), dtype=np.float32)
    # A large score can overcome a finite penalty, including in the last lane.
    values[:, :, 0, -1] += 103
    scores = mx.array(values)
    bias = mx.array(rng.standard_normal((1, heads, 343, 343), dtype=np.float32))
    dense = scores + bias
    if shifted:
        penalty = np.where(ids[:, :, None] == ids[:, None, :], np.float32(0), np.float32(-100))
        dense = dense + mx.array(penalty)[:, None]
    expected = mx.softmax(dense, axis=-1)
    actual = window_softmax(scores, bias, regions, mx=mx)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32)
    )


@pytest.mark.parametrize("heads", [3, 6, 12, 24])
@pytest.mark.parametrize("shifted", [False, True])
def test_full_window_attention_matches_dense_fp32(
    mx: MlxRuntime, heads: int, shifted: bool
) -> None:
    """Match all bits across two images, including the partial last row and key tiles."""
    rng = np.random.default_rng(129)
    data = mx.array(rng.standard_normal((4, 343, 3, heads, 16), dtype=np.float32))
    bias = mx.array(rng.standard_normal((1, heads, 343, 343), dtype=np.float32))
    groups = rng.integers(0, 27, size=(2, 343), dtype=np.uint8)
    regions = mx.array(groups) if shifted else None
    qkv = mx.transpose(data, (2, 0, 3, 1, 4))
    scores = (qkv[0] * 0.25) @ mx.swapaxes(qkv[1], -2, -1) + bias
    if shifted:
        ids = np.tile(groups, (2, 1))
        penalty = np.where(ids[:, :, None] == ids[:, None, :], np.float32(0), np.float32(-100))
        scores = scores + mx.array(penalty)[:, None]
    attended = mx.softmax(scores, axis=-1) @ qkv[2]
    expected = mx.reshape(mx.transpose(attended, (0, 2, 1, 3)), (4, 343, heads * 16))
    actual = window_attention(data, bias, regions, mx=mx)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32)
    )


def _reference_attention(
    weights: dict[str, Float32Array],
    index_table: Int32Array,
    x: Float32Array,
    heads: int,
    mask: Float32Array | None,
) -> Float32Array:
    """Unchunked FP32 reference for window multi-head attention."""
    b, n, c = x.shape
    head_dim = c // heads
    qkv = x @ weights["attn.qkv.weight"].T + weights["attn.qkv.bias"]
    qkv = qkv.reshape(b, n, 3, heads, head_dim).transpose(2, 0, 3, 1, 4)
    q, k, v = qkv[0] * (head_dim**-0.5), qkv[1], qkv[2]
    scores = q @ np.swapaxes(k, -2, -1)
    idx = index_table[:n, :n].reshape(-1)
    bias = weights["attn.relative_position_bias_table"][idx].reshape(n, n, heads).transpose(2, 0, 1)
    scores = scores + bias[None]
    if mask is not None:
        nw = mask.shape[0]
        scores = scores.reshape(b // nw, nw, heads, n, n) + mask[None, :, None]
        scores = scores.reshape(b, heads, n, n)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    attended = (probs @ v).transpose(0, 2, 1, 3).reshape(b, n, c)
    return cast(
        Float32Array,
        (attended @ weights["attn.proj.weight"].T + weights["attn.proj.bias"]).astype(np.float32),
    )


@pytest.mark.parametrize("shifted", [False, True])
def test_chunked_attention_matches_unchunked_reference(
    mx: MlxRuntime,
    shifted: bool,
) -> None:
    """Multi-chunk FP32 window attention matches an unchunked reference across chunk boundaries."""
    rng = np.random.default_rng(101 if shifted else 97)
    # 4 * 24 * 343^2 = 11.3 MiB/window -> windows_per_group = 5 < nw = 7 (2 chunks).
    # head_dim=4 (c != 16 * heads) stays on the chunked FP32 path, not fused window_attention.
    tokens, heads, head_dim, nw = 343, 24, 4, 7
    assert (64 * 1024**2) // (4 * heads * tokens * tokens) < nw
    c = heads * head_dim
    table_rows = 13**3
    np_weights: dict[str, Float32Array] = {
        "attn.qkv.weight": rng.normal(0.0, 0.2, size=(3 * c, c)).astype(np.float32),
        "attn.qkv.bias": rng.normal(0.0, 0.1, size=(3 * c,)).astype(np.float32),
        "attn.proj.weight": rng.normal(0.0, 0.2, size=(c, c)).astype(np.float32),
        "attn.proj.bias": rng.normal(0.0, 0.1, size=(c,)).astype(np.float32),
        "attn.relative_position_bias_table": rng.normal(
            0.0, 0.1, size=(table_rows, heads)
        ).astype(np.float32),
    }
    index_table = rng.integers(0, table_rows, size=(tokens, tokens), dtype=np.int32)
    x_np = rng.normal(0.0, 0.5, size=(nw, tokens, c)).astype(np.float32)
    mask_np: Float32Array | None = None
    if shifted:
        mask_np = np.where(
            rng.random((nw, tokens, tokens)) > 0.3, np.float32(0.0), np.float32(-100.0)
        ).astype(np.float32)

    mx_weights: dict[str, Array] = {key: mx.array(value) for key, value in np_weights.items()}
    mx_weights["attn.relative_position_index"] = mx.array(index_table)
    net = SwinUNETR(mx_weights, mx=mx, precision="source-fp32")
    mask_mx = mx.array(mask_np) if mask_np is not None else None

    actual = net.attention(mx.array(x_np), "attn", heads, mask_mx)
    mx.eval(actual)
    expected = _reference_attention(np_weights, index_table, x_np, heads, mask_np)
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float32), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("precision", ["source-fp32", "fast-fp16"])
def test_shifted_multi_batch_attention_broadcasts_mask_across_images(
    mx: MlxRuntime,
    precision: Precision,
) -> None:
    """Shifted attention broadcasts per-window masks across multi-image batches."""
    rng = np.random.default_rng(211)
    tokens, heads, head_dim, nw, batch_mult = 8, 3, 4, 3, 2
    c = heads * head_dim
    b = nw * batch_mult
    table_rows = 13**3
    np_weights: dict[str, Float32Array] = {
        "attn.qkv.weight": rng.normal(0.0, 0.2, size=(3 * c, c)).astype(np.float32),
        "attn.qkv.bias": rng.normal(0.0, 0.1, size=(3 * c,)).astype(np.float32),
        "attn.proj.weight": rng.normal(0.0, 0.2, size=(c, c)).astype(np.float32),
        "attn.proj.bias": rng.normal(0.0, 0.1, size=(c,)).astype(np.float32),
        "attn.relative_position_bias_table": rng.normal(
            0.0, 0.1, size=(table_rows, heads)
        ).astype(np.float32),
    }
    index_table = rng.integers(0, table_rows, size=(tokens, tokens), dtype=np.int32)
    x_np = rng.normal(0.0, 0.5, size=(b, tokens, c)).astype(np.float32)
    mask_np = np.where(
        rng.random((nw, tokens, tokens)) > 0.3, np.float32(0.0), np.float32(-100.0)
    ).astype(np.float32)

    mx_weights: dict[str, Array] = {key: mx.array(value) for key, value in np_weights.items()}
    mx_weights["attn.relative_position_index"] = mx.array(index_table)
    net = SwinUNETR(mx_weights, mx=mx, precision=precision)
    x_mx = mx.array(x_np)
    if precision == "fast-fp16":
        x_mx = x_mx.astype(mx.float16)

    actual = net.attention(x_mx, "attn", heads, mx.array(mask_np))
    mx.eval(actual)
    expected = _reference_attention(np_weights, index_table, x_np, heads, mask_np)
    tol = 5e-3 if precision == "fast-fp16" else 1e-5
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float32), expected, atol=tol, rtol=tol)


def test_attention_rejects_incomplete_shift_mask_groups(mx: MlxRuntime) -> None:
    """A window batch that does not divide into complete shift-mask groups raises ValueError."""
    c = 6
    tokens = 4
    mx_weights = {
        "attn.qkv.weight": mx.zeros((3 * c, c), dtype=mx.float32),
        "attn.qkv.bias": mx.zeros((3 * c,), dtype=mx.float32),
        "attn.proj.weight": mx.zeros((c, c), dtype=mx.float32),
        "attn.proj.bias": mx.zeros((c,), dtype=mx.float32),
        "attn.relative_position_index": mx.zeros((tokens, tokens), dtype=mx.int32),
        "attn.relative_position_bias_table": mx.zeros((13**3, 2), dtype=mx.float32),
    }
    net = SwinUNETR(mx_weights, mx=mx)
    with pytest.raises(ValueError, match="complete spatial shift-mask groups"):
        net.attention(mx.zeros((3, tokens, c), dtype=mx.float32), "attn", 2, mx.zeros((2, 4, 4)))


@pytest.mark.parametrize("has_bias", [False, True])
@settings(
    deadline=None,
    max_examples=20,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    batch=st.integers(1, 2),
    depth=st.integers(13, 30),
    height=st.integers(2, 4),
    width=st.integers(2, 4),
    in_channels=st.integers(2, 4),
    out_channels=st.integers(2, 4),
    data=st.data(),
)
def test_depth_slab_conv_matches_full_conv3d(
    mx: MlxRuntime,
    monkeypatch: pytest.MonkeyPatch,
    has_bias: bool,
    batch: int,
    depth: int,
    height: int,
    width: int,
    in_channels: int,
    out_channels: int,
    data: st.DataObject,
) -> None:
    """12-plane depth-slab 3x3x3 convolutions match full-volume same-padded conv3d."""
    elem = st.floats(-1.5, 1.5, width=32, allow_nan=False, allow_infinity=False)
    x_np = data.draw(
        hnp.arrays(np.float32, shape=(batch, depth, height, width, in_channels), elements=elem)
    )
    w_np = data.draw(
        hnp.arrays(np.float32, shape=(out_channels, in_channels, 3, 3, 3), elements=elem)
    )
    mx_weights = {"c.weight": mx.array(w_np)}
    if has_bias:
        b_np = data.draw(hnp.arrays(np.float32, shape=(out_channels,), elements=elem))
        mx_weights["c.bias"] = mx.array(b_np)

    # Disable NAX so SwinUNETR.conv takes the 12-plane depth-slab fallback path for depth > 12.
    monkeypatch.setenv(nax_conv.DISABLE_ENV, "0")

    net = SwinUNETR(mx_weights, mx=mx, precision="source-fp32")
    x_mx = mx.array(x_np)
    actual = net.conv(x_mx, "c", padding=1, stride=1, groups=1)
    w_ndhwc = mx.transpose(mx_weights["c.weight"], (0, 2, 3, 4, 1))
    expected = mx.conv3d(x_mx, w_ndhwc, stride=1, padding=1)
    if has_bias:
        expected = expected + mx_weights["c.bias"]
    mx.eval(actual, expected)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        atol=1e-5,
        rtol=1e-5,
    )
