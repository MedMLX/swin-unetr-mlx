"""Strict standalone safetensors loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, runtime_checkable

from medmlx_core import request_tf32
from medmlx_core import runtime as core_runtime
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MlxRuntime
from medmlx_core.weights import load_tensors

from swin_unetr_mlx.network import PRECISIONS, MergingProfile, Precision, SwinUNETR
from swin_unetr_mlx.specification import specification

MODEL_ID = "swin-unetr"
_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20
_applied_cache_key: tuple[int, str | None] | None = None


@runtime_checkable
class _CacheLimitRuntime(Protocol):
    def apply_default_cache_limit(self, mx: MlxRuntime | None = None) -> int | None: ...


def apply_cache_limit(mx: MlxRuntime) -> int | None:
    """Apply medmlx-core's default MLX cache limit, with a bounded fallback on core <0.3.8."""
    global _applied_cache_key
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    key = (id(mx), raw)
    if key == _applied_cache_key:
        return None
    if isinstance(core_runtime, _CacheLimitRuntime):
        limit = core_runtime.apply_default_cache_limit(mx)
        _applied_cache_key = key
        return limit
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            _applied_cache_key = key
            return None
        if not (text.isascii() and text.isdigit()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        target = int(text) * _MIB
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            total = 0
        if total <= 0:
            target = _GIB
        elif total <= 24 * _GIB:
            target = 512 * _MIB
        elif total <= 48 * _GIB:
            target = _GIB
        else:
            target = 2 * _GIB
    mx.set_cache_limit(target)
    _applied_cache_key = key
    return target

# Indices address the (2 * 7 - 1) ** 3 = 13 ** 3 rows of the 7x7x7-window
# relative-position bias table.
_RELATIVE_POSITION_ROWS = 13**3


def load_network(
    weights_path: Path,
    *,
    merging_profile: MergingProfile = "monai-1.4",
    precision: Precision = "source-fp32",
) -> SwinUNETR:
    """Load converted safetensors into a ``SwinUNETR`` after checking every tensor.

    The names, shapes, dtypes and finiteness must match ``specification.json``;
    relative-position indices are stored as int32 (the source graph's int64) and
    range-checked. ``merging_profile`` selects the patch-merging phase order
    (``"monai-1.4"``, the default and the released bundle's behavior, or ``"monai-1.6"``);
    ``precision`` selects ``"source-fp32"``, ``"tf32"``, or ``"fast-fp16"``.

    Raises:
        InvalidInputError: If ``precision`` is unsupported or ``"tf32"`` cannot be
            activated.
        AssetNotReadyError: If the file is unreadable or its tensors differ from the
            pinned converted layout.
        MissingDependencyError: If the required MLX/Metal runtime cannot be admitted.
    """
    if precision not in PRECISIONS:
        raise InvalidInputError(f"Unsupported SwinUNETR precision: {precision}")
    if precision == "tf32":
        request_tf32(True)
    mx = import_mlx()
    apply_cache_limit(mx)
    parameters = specification()["parameters"]
    index_names = [name for name in parameters if name.endswith("relative_position_index")]
    weights = load_tensors(
        Path(weights_path),
        model_id=MODEL_ID,
        label="SwinUNETR",
        shapes={name: tuple(spec["shape"]) for name, spec in parameters.items()},
        dtypes={name: mx.int32 for name in index_names},
    )
    for name in index_names:
        if bool(mx.any((weights[name] < 0) | (weights[name] >= _RELATIVE_POSITION_ROWS)).item()):
            raise AssetNotReadyError(
                f"SwinUNETR weights {weights_path}: relative-position indices out of range: {name}",
                reason=f"mismatched {Path(weights_path).name}",
                hint="Download swinunetr.safetensors from MedMLX/swin-unetr-mlx on Hugging Face.",
            )
    return SwinUNETR(weights, mx=mx, merging_profile=merging_profile, precision=precision)
