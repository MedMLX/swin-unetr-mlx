"""Native FP32 SwinUNETR with explicit MONAI patch-merging profiles."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from math import prod
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from swin_unetr_mlx._types import Array

import numpy as np
from medmlx_core import request_tf32, require_tf32
from medmlx_core.channel_last import ChannelLastGraph
from medmlx_core.errors import InvalidInputError
from medmlx_core.nax_conv import (
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
)
from medmlx_core.small_channel_conv import small_channel_conv3d

from swin_unetr_mlx.runtime import require_metal

type MergingProfile = Literal["monai-1.4", "monai-1.6"]
type Precision = Literal["source-fp32", "tf32", "fast-fp16"]

PRECISIONS: tuple[Precision, ...] = ("source-fp32", "tf32", "fast-fp16")

# Output depth planes per same-padded 3D convolution slab (see ``SwinUNETR.conv``).
_DEPTH_SLAB = 12


class SwinUNETR(ChannelLastGraph):
    """SwinUNETR forward pass for one 96^3 CT window.

    ``__call__`` takes a float32 ``(B, 1, 96, 96, 96)`` array (channels-first, CT already
    clipped to -175..250 HU and scaled to [0, 1]) and returns float32 raw logits
    ``(B, 14, 96, 96, 96)`` without softmax. Internally tensors are channels-last
    ``(B, D, H, W, C)``, MLX's native convolution layout. ``weights`` maps converted
    checkpoint tensor names to MLX arrays. ``merging_profile`` selects the
    patch-merging phase order of the MONAI release being matched (see ``merge``).
    ``precision`` selects ``"source-fp32"`` (default, full FP32 + exact split-FP16 NAX
    convolutions), ``"tf32"`` (M5 TF32 matmuls + NAX convolutions), or ``"fast-fp16"``
    (FP16 NAX 3x3x3 convolutions, linear projections, and attention QKV/scores with FP32
    normalization, softmax, patch embedding, deconv3d, and output logits).
    Raises ``MissingDependencyError`` if the MLX Metal GPU is unavailable,
    ``InvalidInputError`` for an unsupported profile or precision (or when ``tf32`` is
    requested after full-FP32 matmul was already fixed), and ``ValueError`` for a
    wrongly shaped or non-float32 input.
    """

    mx: MlxRuntime
    w: Mapping[str, Array]

    def __init__(
        self,
        weights: Mapping[str, Array],
        *,
        mx: MlxRuntime,
        merging_profile: MergingProfile = "monai-1.4",
        precision: Precision = "source-fp32",
    ) -> None:
        """Initialize the native network with weights, merging profile, and precision."""
        if merging_profile not in {"monai-1.4", "monai-1.6"}:
            raise InvalidInputError(f"Unsupported Swin patch-merging profile: {merging_profile}")
        if precision not in PRECISIONS:
            raise InvalidInputError(f"Unsupported SwinUNETR precision: {precision}")
        require_metal(mx)
        if precision == "tf32":
            request_tf32(True)
            require_tf32()
        super().__init__(weights, mx=mx)
        self.merging_profile = merging_profile
        self.precision = precision
        self._attention_masks: dict[
            tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], Array
        ] = {}
        self._nax_cache = PackedWeightCache()
        self._small_channel_weights: dict[str, Array] = {}
        self._fp16_weights: dict[str, Array] = {}
        self._zero_biases: dict[tuple[int, object], Array] = {}
        self._compiled_instance_norm = (
            mx.compile(self._instance_norm_impl) if precision != "source-fp32" else None
        )

    def _instance_norm_impl(self, x: Array) -> Array:
        mean = self.mx.mean(x, axis=(1, 2, 3), keepdims=True)
        return (x - mean) * self.mx.rsqrt(self.mx.var(x, axis=(1, 2, 3), keepdims=True) + 1e-5)

    def instance_norm(self, x: Array) -> Array:
        """Normalize each sample and channel over the spatial axes (eps 1e-5, no affine)."""
        if self._compiled_instance_norm is not None:
            return self._compiled_instance_norm(x)
        return super().instance_norm(x)

    def _weight_for(self, key: str, dtype: object) -> Array:
        weight = self.w[key]
        if dtype == self.mx.float16:
            cached = self._fp16_weights.get(key)
            if cached is None:
                cached = weight.astype(self.mx.float16)
                self._fp16_weights[key] = cached
            return cached
        return weight

    def _bias_for(self, name: str, out_channels: int, dtype: object) -> Array:
        bias_key = f"{name}.bias"
        if bias_key in self.w:
            return self._weight_for(bias_key, dtype)
        cache_key = (out_channels, dtype)
        cached = self._zero_biases.get(cache_key)
        if cached is None:
            mx_dtype = self.mx.float16 if dtype == self.mx.float16 else self.mx.float32
            cached = self.mx.zeros((out_channels,), dtype=mx_dtype)
            self._zero_biases[cache_key] = cached
        return cached

    def conv(
        self, x: Array, name: str, *, padding: int = 0, stride: int = 1, groups: int = 1
    ) -> Array:
        """Apply a named convolution using specialized Metal kernels when beneficial.

        Same-padded stride-1 ``3x3x3`` convolutions dispatch to ``small_channel_conv3d``
        for 1-channel float32 inputs and to M5 NAX ``nax_conv3d`` when available and
        beneficial, falling back to 12-plane depth-slab ``mx.conv3d`` otherwise.
        """
        mx = self.mx
        weight = self.w[f"{name}.weight"]
        is_3x3x3 = (
            weight.ndim == 5
            and padding == 1
            and stride == 1
            and groups == 1
            and tuple(int(s) for s in weight.shape[2:]) == (3, 3, 3)
        )
        if is_3x3x3:
            in_channels = int(weight.shape[1])
            out_channels = int(weight.shape[0])
            if x.dtype == mx.float32 and in_channels == 1:
                w_ndhwc = self._small_channel_weights.get(name)
                if w_ndhwc is None:
                    w_ndhwc = mx.contiguous(mx.transpose(weight, (0, 2, 3, 4, 1)))
                    self._small_channel_weights[name] = w_ndhwc
                return small_channel_conv3d(
                    x, w_ndhwc, self.w.get(f"{name}.bias"), layout="ndhwc", mx=mx
                )
            spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
            dtype_bits = 16 if x.dtype == mx.float16 else 32
            if nax_available(mx) and nax_conv3d_beneficial(
                spatial, in_channels, out_channels, dtype_bits=dtype_bits
            ):
                w_in = self._weight_for(f"{name}.weight", x.dtype)
                packed = self._nax_cache.get(w_in, layout="ncdhw", mx=mx)
                bias = self._bias_for(name, out_channels, x.dtype)
                return nax_conv3d(x, packed, bias, layout="ndhwc", mx=mx)

        depth = int(x.shape[1])
        if weight.ndim != 5 or padding != 1 or stride != 1 or groups != 1 or depth <= _DEPTH_SLAB:
            w_in = self._weight_for(f"{name}.weight", x.dtype)
            axes = (0, *range(2, w_in.ndim), 1)
            operation = mx.conv3d if w_in.ndim == 5 else mx.conv2d
            y = operation(
                x, mx.transpose(w_in, axes), stride=stride, padding=padding, groups=groups
            )
            bias_key = f"{name}.bias"
            if bias_key in self.w:
                y = y + self._weight_for(bias_key, x.dtype)
            return y

        w_in = self._weight_for(f"{name}.weight", x.dtype)
        w_ndhwc = mx.transpose(w_in, (0, 2, 3, 4, 1))
        y = mx.zeros((*x.shape[:4], int(w_in.shape[0])), dtype=x.dtype)
        for start in range(0, depth, _DEPTH_SLAB):
            stop = min(start + _DEPTH_SLAB, depth)
            part = x[:, max(start - 1, 0) : min(stop + 1, depth)]
            halo = (int(start == 0), int(stop == depth))
            if any(halo):
                part = mx.pad(part, [(0, 0), halo, (0, 0), (0, 0), (0, 0)])
            y[:, start:stop] = mx.conv3d(part, w_ndhwc, padding=(0, 1, 1))
        bias_key = f"{name}.bias"
        return y if bias_key not in self.w else y + self._weight_for(bias_key, x.dtype)

    def linear(self, x: Array, name: str) -> Array:
        """Apply a Torch ``Linear`` over the last axis, matching ``x``'s dtype."""
        if x.dtype == self.mx.float16:
            y = x @ self._weight_for(f"{name}.weight", self.mx.float16).T
            bias_key = f"{name}.bias"
            return y if bias_key not in self.w else y + self._weight_for(bias_key, self.mx.float16)
        return super().linear(x, name)

    def layer_norm(self, x: Array, name: str | None = None) -> Array:
        """Apply layer normalization in float32."""
        x_fp32 = x if x.dtype == self.mx.float32 else x.astype(self.mx.float32)
        return super().layer_norm(x_fp32, name)

    def residual3d(self, x: Array, name: str) -> Array:
        """Apply a MONAI ``UnetResBlock`` with FP32 instance normalization."""
        if self.precision != "fast-fp16":
            return super().residual3d(x, name)
        mx = self.mx

        def activate(v: Array) -> Array:
            return mx.where(v >= 0, v, v * 0.01)

        c1_in = x if int(x.shape[-1]) == 1 else x.astype(mx.float16)
        c1_out = self.conv(c1_in, f"{name}.conv1.conv", padding=1).astype(mx.float32)
        y = activate(self.instance_norm(c1_out))
        y = self.instance_norm(
            self.conv(y.astype(mx.float16), f"{name}.conv2.conv", padding=1).astype(mx.float32)
        )
        if f"{name}.conv3.conv.weight" in self.w:
            c3_in = x if int(x.shape[-1]) == 1 else x.astype(mx.float16)
            x = self.instance_norm(self.conv(c3_in, f"{name}.conv3.conv").astype(mx.float32))
        return activate(y + x)

    @staticmethod
    def partition(x: Array, window: tuple[int, ...]) -> Array:
        """Split ``(B, D, H, W, C)`` into ``(B * n_windows, prod(window), C)``.

        Each spatial extent must be divisible by its corresponding window size;
        the caller pads beforehand when necessary.
        """
        import mlx.core as mx

        b, d, h, w, c = x.shape
        wd, wh, ww = window
        return mx.reshape(
            mx.transpose(
                mx.reshape(x, (b, d // wd, wd, h // wh, wh, w // ww, ww, c)),
                (0, 1, 3, 5, 2, 4, 6, 7),
            ),
            (-1, prod(window), c),
        )

    def reverse(self, x: Array, window: tuple[int, ...], shape: tuple[int, ...]) -> Array:
        """Inverse of ``partition`` back to ``shape`` = ``(B, D, H, W, C)``."""
        b, d, h, w, c = shape
        wd, wh, ww = window
        mx = self.mx
        return mx.reshape(
            mx.transpose(
                mx.reshape(x, (b, d // wd, h // wh, w // ww, wd, wh, ww, c)),
                (0, 1, 4, 2, 5, 3, 6, 7),
            ),
            shape,
        )

    def mask(
        self, shape: tuple[int, ...], window: tuple[int, ...], shift: tuple[int, ...]
    ) -> Array:
        """Additive attention mask ``(n_windows, N, N)`` for shifted windows.

        Token pairs from different shift regions get -100 (as in MONAI), others 0.
        Masks depend only on window geometry and are retained for this network's
        lifetime; the fixed 96^3 graph uses three geometries across all batches.
        Callers must not modify the shared result.
        """
        key = (shape, window, shift)
        cached = self._attention_masks.get(key)
        if cached is not None:
            return cached
        values = np.zeros((1, *shape, 1), dtype=np.float32)
        slices = [
            (slice(-w), slice(-w, -s), slice(-s, None)) for w, s in zip(window, shift, strict=True)
        ]
        for i, region in enumerate(product(*slices)):
            values[(slice(None), *region, slice(None))] = i
        values = self.partition(self.mx.array(values), window)[..., 0]
        mask = self.mx.where(values[:, None, :] == values[:, :, None], 0.0, -100.0)
        self._attention_masks[key] = mask
        return mask

    def attention(self, x: Array, name: str, heads: int, mask: Array | None) -> Array:
        """Apply window self-attention with relative-position bias and an optional shift mask.

        ``x`` is ``(window_batches, tokens, channels)``; ``heads`` must divide
        channels. The result retains that shape. A mask has one ``(tokens,
        tokens)`` matrix per spatial window and broadcasts across image batches.
        """
        mx = self.mx
        b, n, c = x.shape
        is_fp16 = x.dtype == mx.float16
        qkv = mx.reshape(self.linear(x, f"{name}.qkv"), (b, n, 3, heads, c // heads))
        qkv = mx.transpose(qkv, (2, 0, 3, 1, 4))
        scale = (c // heads) ** -0.5
        index = mx.reshape(self.w[f"{name}.relative_position_index"][:n, :n], (-1,))
        bias = self.w[f"{name}.relative_position_bias_table"][index]
        bias = mx.transpose(mx.reshape(bias, (n, n, heads)), (2, 0, 1))[None]
        if mask is not None and b % mask.shape[0]:
            raise ValueError("Window batch must contain complete spatial shift-mask groups")
        if is_fp16:
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias16 = bias.astype(mx.float16)
            mask16 = mask.astype(mx.float16) if mask is not None else None
            windows_per_group = max(1, (128 * 1024**2) // (2 * heads * n * n))
            parts: list[Array] = []
            for start in range(0, b, windows_per_group):
                stop = min(start + windows_per_group, b)
                if mask16 is not None:
                    indices = mx.arange(start, stop) % mask16.shape[0]
                    attn_mask = bias16 + mx.take(mask16, indices, axis=0)[:, None]
                else:
                    attn_mask = bias16
                part = mx.fast.scaled_dot_product_attention(
                    q[start:stop],
                    k[start:stop],
                    v[start:stop],
                    scale=scale,
                    mask=attn_mask,
                )
                mx.eval(part)
                parts.append(part)
        else:
            q, k, v = qkv[0] * scale, qkv[1], qkv[2]
            # Windows are independent. Keep source scaling, bias, finite -100 mask
            # and softmax arithmetic while capping each FP32 score matrix at 64 MiB.
            windows_per_group = max(1, (64 * 1024**2) // (4 * heads * n * n))
            parts = []
            for start in range(0, b, windows_per_group):
                stop = min(start + windows_per_group, b)
                score = q[start:stop] @ mx.swapaxes(k[start:stop], -2, -1)
                score = score + bias
                if mask is not None:
                    indices = mx.arange(start, stop) % mask.shape[0]
                    score = score + mx.take(mask, indices, axis=0)[:, None]
                part = mx.softmax(score, axis=-1) @ v[start:stop]
                mx.eval(part)
                parts.append(part)
        attended = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        y = mx.reshape(mx.transpose(attended, (0, 2, 1, 3)), (b, n, c))
        return self.linear(y, f"{name}.proj")

    def block(self, x: Array, name: str, heads: int, shifted: bool) -> Array:
        """Apply one window-attention and MLP residual block to an NDHWC feature map.

        Each spatial window is at most seven voxels wide; shifted blocks roll by
        three where that axis exceeds seven. Padding is removed before the first
        residual addition, so the result has the input shape.
        """
        mx = self.mx
        is_fp16 = self.precision == "fast-fp16"
        spatial = tuple(x.shape[1:4])
        # Window size 7 and shift 3; a dimension no larger than the window gets a window
        # of its own size and no shift (MONAI's get_window_size).
        window = tuple(min(7, v) for v in spatial)
        shift = tuple(3 if shifted and v > 7 else 0 for v in spatial)
        padding = tuple((w - v % w) % w for v, w in zip(spatial, window, strict=True))
        norm1 = self.layer_norm(x, f"{name}.norm1")
        if is_fp16:
            norm1 = norm1.astype(mx.float16)
        y = mx.pad(norm1, [(0, 0), *((0, p) for p in padding), (0, 0)])
        shape = tuple(y.shape)
        mask = None
        if any(shift):
            y = mx.roll(y, tuple(-s for s in shift), (1, 2, 3))
            mask = self.mask(shape[1:4], window, shift)
        y = self.attention(self.partition(y, window), f"{name}.attn", heads, mask)
        y = self.reverse(y, window, shape)
        if any(shift):
            y = mx.roll(y, shift, (1, 2, 3))
        x = x + y[:, : spatial[0], : spatial[1], : spatial[2], :]
        norm2 = self.layer_norm(x, f"{name}.norm2")
        if is_fp16:
            norm2 = norm2.astype(mx.float16)
        y = self.linear(norm2, f"{name}.mlp.linear1")
        if is_fp16:
            y_fp32 = y.astype(mx.float32)
            y = (0.5 * y_fp32 * (1 + mx.erf(y_fp32 * (2**-0.5)))).astype(mx.float16)
        else:
            y = 0.5 * y * (1 + mx.erf(y * (2**-0.5)))  # exact (erf) GELU, as torch.nn.GELU
        return x + self.linear(y, f"{name}.mlp.linear2")

    def merge(self, x: Array, name: str) -> Array:
        """Concatenate eight sampled 2x2x2 phases, then normalize and reduce.

        The legacy 1.4 profile repeats some phases; 1.6 uses all eight distinct
        phases. Odd spatial dimensions are padded on their high sides first.
        """
        x = self.mx.pad(x, [(0, 0), *((0, v % 2) for v in x.shape[1:4]), (0, 0)])
        # MONAI 1.6 corrected the legacy 'merging' phases. The released 1.4
        # bundle retains its repeated phases unless the caller selects 1.6.
        phases = (
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
        )
        phases += (
            ((1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))
            if self.merging_profile == "monai-1.6"
            else ((1, 0, 1), (0, 1, 0), (0, 0, 1), (1, 1, 1))
        )
        x = self.mx.concatenate([x[:, i::2, j::2, k::2, :] for i, j, k in phases], axis=-1)
        normed = self.layer_norm(x, f"{name}.norm")
        if self.precision == "fast-fp16":
            normed = normed.astype(self.mx.float16)
        return self.linear(normed, f"{name}.reduction")

    def __call__(self, x: Array) -> Array:
        """Run the network on an admitted float32 window using Metal."""
        require_metal(self.mx)
        self.require_input(x, (1, 96, 96, 96))
        # MLX convolutions are channels-last: NCDHW in, NDHWC inside, NCDHW out.
        x = self.mx.transpose(x, (0, 2, 3, 4, 1))
        hidden = self.conv(x, "swinViT.patch_embed.proj", stride=2)
        states = [self.layer_norm(hidden)]
        if self.precision == "fast-fp16":
            hidden = hidden.astype(self.mx.float16)
        for level in range(1, 5):
            name = f"swinViT.layers{level}.0"
            for block in range(2):
                hidden = self.block(
                    hidden, f"{name}.blocks.{block}", 3 * 2 ** (level - 1), bool(block)
                )
            hidden = self.merge(hidden, f"{name}.downsample")
            states.append(self.layer_norm(hidden))
        skips = [self.residual3d(x, "encoder1.layer")]
        skips.extend(self.residual3d(states[i], f"encoder{i + 2}.layer") for i in range(3))
        skips.append(states[3])
        hidden = self.residual3d(states[4], "encoder10.layer")
        for level, skip in zip(range(5, 0, -1), reversed(skips), strict=True):
            hidden = self.deconv3d(hidden, f"decoder{level}.transp_conv.conv")
            hidden = self.residual3d(
                self.mx.concatenate([hidden, skip], axis=-1), f"decoder{level}.conv_block"
            )
        return self.mx.transpose(self.conv(hidden, "out.conv.conv"), (0, 4, 1, 2, 3))
