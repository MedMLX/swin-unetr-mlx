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
    values, output_affine = bundle_resample(data, affine, target, shape, arithmetic="paired")
    return values, output_affine, Resampling(to_affine_nd(3, affine), data.shape[1:])


def softmax(data: Float32Array) -> Float32Array:
    """``Activations(softmax=True)`` over channels: ``exp(x - max) / sum`` in float32.

    Torch's vectorized exponential can differ from NumPy's by a float32 rounding unit.
    """
    peak = data.max(axis=0, keepdims=True)
    shifted = np.subtract(data, peak, dtype=np.float32)
    np.exp(shifted, out=shifted)
    total = shifted[0].copy()
    for channel in shifted[1:]:
        total += channel
    return np.divide(shifted, total, out=shifted)
