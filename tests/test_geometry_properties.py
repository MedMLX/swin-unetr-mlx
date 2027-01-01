"""Generated coordinate and label contracts for preprocessing and restoration."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations, product

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from medmlx_core.transforms import orient

from swin_unetr_mlx import medmlx, transforms

_SIZE = st.integers(1, 9)
_SHAPE = st.tuples(_SIZE, _SIZE, _SIZE)


@pytest.mark.parametrize("signs", [(-1, 1, -1), (1, 1, 1), (-1, -1, 1)])
@settings(deadline=None)
@given(
    shape=_SHAPE,
    permutation=st.permutations((0, 1, 2)),
    angle=st.integers(3, 25),
)
@example(shape=(2, 1, 4), permutation=[1, 2, 0], angle=17)
def test_oblique_axis_reorientation_preserves_voxel_locations(
    shape: tuple[int, int, int],
    permutation: Sequence[int],
    signs: tuple[int, int, int],
    angle: int,
) -> None:
    """Reorder a signed voxel basis and restore its labels on the original grid."""
    radians = np.deg2rad(float(angle))
    cosine, sine = np.cos(radians), np.sin(radians)
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    ras = np.eye(4)
    ras[:3, :3] = rotation @ np.diag(medmlx.CONFIG.pixdim)
    ras[:3, 3] = (2, -4, 8)

    # Build the source grid in the known signed basis. The same map gives an
    # independent index oracle for both the input image and the restored mask.
    source_to_ras = np.zeros((4, 4))
    source_to_ras[3, 3] = 1
    ras_shape = [0, 0, 0]
    ras_indices = np.empty((3, *shape), dtype=np.int64)
    source_indices = np.indices(shape, dtype=np.int64)
    for axis, ras_axis in enumerate(permutation):
        sign = signs[axis]
        offset = shape[axis] - 1 if sign == -1 else 0
        source_to_ras[ras_axis, axis] = sign
        source_to_ras[ras_axis, 3] = offset
        ras_shape[ras_axis] = shape[axis]
        ras_indices[ras_axis] = sign * source_indices[axis] + offset
    affine = ras @ source_to_ras
    channels = len(medmlx.LABELS)
    ras_labels = np.arange(np.prod(ras_shape)).reshape(ras_shape) % channels
    source_labels = ras_labels[tuple(ras_indices)]
    ct = np.where(source_labels % 2, np.float32(250), np.float32(-175))

    image, inverse = medmlx.preprocess(ct, affine)
    np.testing.assert_array_equal(
        image[0, 0], (ras_labels % 2).astype(np.float32), strict=True
    )
    np.testing.assert_array_equal(inverse[0], affine, strict=True)
    assert inverse[1].orig_size == tuple(ras_shape)
    np.testing.assert_allclose(inverse[2], ras, rtol=0, atol=1e-12)

    logits = np.where(
        np.arange(channels)[:, None, None, None] == ras_labels,
        np.float32(2),
        np.float32(-2),
    )
    np.testing.assert_array_equal(
        medmlx.postprocess(logits, inverse), source_labels.astype(np.float32), strict=True
    )


def test_labels_return_to_their_voxels_at_45_degrees_of_obliquity() -> None:
    """Two voxel axes are equally close to R, so rounding picks the scan's axis codes."""
    turn, tilt = np.deg2rad(45), np.deg2rad(20)
    directions = np.array(
        [[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]
    ) @ np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    channels = len(medmlx.LABELS)
    source = np.random.default_rng(3).integers(0, channels, (3, 4, 5)).astype(np.float32)
    for order in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            affine = np.eye(4)
            affine[:3, :3] = directions[:, order] * signs
            affine[:3, 3] = (-50.0, 30.0, -700.0)
            oriented, ras = orient(source[None], affine, medmlx.CONFIG.axcodes)
            classes = np.arange(channels)[:, None, None, None]
            logits = np.where(classes == oriented, np.float32(4), np.float32(-4))
            inverse: medmlx.Inverse = (affine, transforms.Resampling(ras, oriented.shape[1:]), ras)
            labels = medmlx.postprocess(logits, inverse)
            np.testing.assert_array_equal(labels, source, err_msg=f"{order} {signs}")
