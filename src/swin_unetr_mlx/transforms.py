"""Ports of the MONAI 1.4 reader and resampling in the pinned SwinUNETR BTCV bundle.

The bundle's ``configs/inference.json`` (revision e3e994c, pinned in
``specification.json``) reads CT with ``ITKReader``, reorients to RAS, resamples to
1.5 x 1.5 x 2.0 mm, scales -175..250 HU to [0, 1], and after the network applies
softmax, inverts the resampling and reorientation, and takes the argmax. The spacing
grid, orientation, intensity scaling and argmax come from ``medmlx_core.transforms``.
Shared Metal kernels sample the recorded bundle grid. SimpleITK supplies ITK's NIfTI reader.
Spatial resampling follows MONAI's
``AffineTransform`` path,
``torch.nn.functional.affine_grid`` and trilinear ``grid_sample`` with border
padding and ``align_corners=False``, computed in float64 as ``Spacing`` does and
returned as float32.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from medmlx_core import transforms as core_transforms
from medmlx_core.geometry import to_affine_nd
from medmlx_core.metal_resample import bundle_resample

from swin_unetr_mlx._arrays import Float32Array, Float64Array

if TYPE_CHECKING:
    from swin_unetr_mlx._sitk import Image

@dataclass(frozen=True, slots=True)
class Resampling:
    """What ``SpatialResample`` records for its inverse."""

    src_affine: Float64Array
    orig_size: tuple[int, ...]


def read_itk(path: Path) -> tuple[Float32Array, Float64Array]:
    """``LoadImage(reader="ITKReader")``: float32 voxels in (x, y, z) order and the RAS affine.

    As MONAI's ``ITKReader``: the ITK array is transposed from (z, y, x), and the
    LPS affine ``direction @ diag(spacing)`` with the origin is flipped to RAS.
    """
    from swin_unetr_mlx._sitk import sitk

    image = sitk.ReadImage(str(path))
    data = sitk.GetArrayFromImage(image).T.astype(np.float32, copy=False)
    return data, _itk_affine(image)


def read_itk_geometry(path: Path) -> tuple[tuple[int, ...], Float64Array]:
    """Read the same ITK-selected size and RAS affine without decoding voxels."""
    from swin_unetr_mlx._sitk import sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader.GetSize(), _itk_affine(reader)


def _itk_affine(image: Image) -> Float64Array:
    """Convert ITK geometry from LPS to the bundle's RAS affine."""
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    affine = np.eye(4)
    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, -1] = origin
    return np.diag([-1, -1, 1, 1]).astype(affine.dtype) @ affine


def spacing(
    data: Float32Array,
    affine: Float64Array,
    pixdim: Sequence[float],
) -> tuple[Float32Array, Float64Array, Resampling]:
    """Resample the channel-first CT onto the bundle's MONAI spacing grid."""
    target, shape = core_transforms.spacing_grid(affine, data.shape[1:], pixdim)
    return spatial_resample(data, affine, target, shape)


def invert_spacing(
    data: Float32Array,
    affine: Float64Array,
    record: Resampling,
    *,
    channel_argmax: bool = False,
) -> tuple[Float32Array, Float64Array]:
    """``SpatialResample.inverse``: resample back to the recorded affine and size.

    With ``channel_argmax`` the result is ``argmax`` of the resampled float32 values
    (see ``spatial_resample``).
    """
    result, new_affine, _ = spatial_resample(
        data, affine, record.src_affine, record.orig_size, channel_argmax=channel_argmax
    )
    return result, new_affine


def spatial_resample(
    data: Float32Array,
    src_affine: Float64Array,
    dst_affine: Float64Array,
    spatial_size: Sequence[int],
    *,
    channel_argmax: bool = False,
) -> tuple[Float32Array, Float64Array, Resampling]:
    """``monai.transforms.spatial.functional.spatial_resample`` (bilinear, border, float64).

    ``channel_argmax`` returns ``argmax`` of the resampled float32 values instead, as a
    ``(1, *spatial_size)`` label map. Each output chunk is rounded to float32 and reduced
    before the next, so the labels equal resampling then ``argmax`` without storing all
    resampled channels.

    Paired affine-grid terms and unfused binary64 corner sums preserve the bundle's
    float32 winner at a rounding boundary.
    """
    values, affine = bundle_resample(
        data, src_affine, dst_affine, spatial_size, arithmetic="paired", argmax=channel_argmax
    )
    return values, affine, Resampling(to_affine_nd(3, src_affine), data.shape[1:])


def softmax(data: Float32Array, *, out: Float32Array | None = None) -> Float32Array:
    """``Activations(softmax=True)`` over channels: ``exp(x - max) / sum`` in float32.

    Torch's vectorized exponential can differ from NumPy's by a float32 rounding unit.
    The steps run in one float32 buffer, ``out`` when given (it may be ``data``), so
    the only full-size allocation is that buffer.
    """
    peak = data.max(axis=0, keepdims=True)
    shifted = np.subtract(data, peak, out=out, dtype=np.float32)
    np.exp(shifted, out=shifted)
    total = shifted[0].copy()
    for channel in shifted[1:]:
        total += channel
    return np.divide(shifted, total, out=shifted)
