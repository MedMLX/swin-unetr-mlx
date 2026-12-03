"""Generated coordinate and label contracts for preprocessing and restoration."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st

from swin_unetr_mlx import medmlx, transforms

_SIZE = st.integers(1, 9)
_SHAPE = st.tuples(_SIZE, _SIZE, _SIZE)
_SIGN = st.sampled_from((-1, 1))
_UPSAMPLE = st.integers(1, 3)


@given(
    shape=_SHAPE,
    permutation=st.permutations((0, 1, 2)),
    signs=st.tuples(_SIGN, _SIGN, _SIGN),
    angle=st.integers(3, 25),
)
@example(shape=(2, 1, 4), permutation=[1, 2, 0], signs=(-1, 1, -1), angle=17)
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


@given(shape=_SHAPE, factors=st.tuples(_UPSAMPLE, _UPSAMPLE, _UPSAMPLE))
def test_spacing_preserves_centers_on_an_oblique_grid(
    shape: tuple[int, int, int], factors: tuple[int, int, int]
) -> None:
    """The spacing grid spans the same voxel centers under an integer refinement."""
    target = np.array([
        [1.2, -0.9, 0.0, 20.0],
        [0.9, 1.2, 0.0, -15.0],
        [0.0, 0.0, 2.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    source = target @ np.diag((*factors, 1))
    values = np.arange(1, np.prod(shape) + 1, dtype=np.float32).reshape(1, *shape)

    sampled, affine, record = transforms.spacing(values, source, medmlx.CONFIG.pixdim)

    expected_shape = tuple((n - 1) * factor + 1 for n, factor in zip(shape, factors, strict=True))
    assert sampled.shape == (1, *expected_shape)
    assert record.orig_size == shape
    np.testing.assert_array_equal(record.src_affine, source, strict=True)
    np.testing.assert_allclose(affine, target, rtol=0, atol=1e-12)
    indices = (slice(None), *(slice(None, None, factor) for factor in factors))
    np.testing.assert_array_equal(sampled[indices], values, strict=True)


@given(
    shape=_SHAPE,
    restored_shape=_SHAPE,
    cross_axis=st.sampled_from((-0.25, 0.25)),
    offset=st.integers(-2, 2),
    threshold=st.integers(-3, 9),
)
@example(
    shape=(2, 4, 3), restored_shape=(5, 6, 4), cross_axis=0.25, offset=0, threshold=2,
)
def test_restore_cropped_probabilities_on_an_oblique_grid(
    shape: tuple[int, int, int],
    restored_shape: tuple[int, int, int],
    cross_axis: float,
    offset: int,
    threshold: int,
) -> None:
    """Border-clipped linear fields give closed-form trilinear labels on an oblique grid."""
    source = np.diag([2.0, 1.0, 4.0, 1.0])
    source[:3, 3] = (19, -7, 3)
    to_source = np.array([
        [0.5, -cross_axis, 0.0, offset],
        [cross_axis, 0.5, 0.0, -0.25],
        [0.0, 0.0, 0.5, 0.25],
        [0.0, 0.0, 0.0, 1.0],
    ])
    target = source @ to_source
    record = transforms.Resampling(target, restored_shape)
    d, h, w = np.indices(shape, dtype=np.float32)
    delta = (d + 2 * h - w - threshold) / 256
    padded = np.full((4, *(width + 4 for width in shape)), 0.0, dtype=np.float32)
    cropped = padded[:, 1:-3, 2:-2, 3:-1]
    # Duplicate each class field so the earliest index always wins ties.
    cropped[0] = cropped[2] = 0.25 + delta
    cropped[1] = cropped[3] = 0.25 - delta

    d, h, w = np.indices(restored_shape, dtype=np.float64)
    source_d = np.clip(0.5 * d - cross_axis * h + offset, 0, shape[0] - 1)
    source_h = np.clip(cross_axis * d + 0.5 * h - 0.25, 0, shape[1] - 1)
    source_w = np.clip(0.5 * w + 0.25, 0, shape[2] - 1)
    expected = (source_d + 2 * source_h - source_w < threshold).astype(np.float32)

    mask, affine = transforms.invert_spacing(cropped, source, record, channel_argmax=True)
    np.testing.assert_array_equal(mask, expected[None], strict=True)
    np.testing.assert_array_equal(affine, target, strict=True)


def test_restore_preserves_the_bundle_winner_at_a_rounding_boundary() -> None:
    """A binary64 rounding difference can change the winner after float32 rounding."""
    padded = np.full((14, 2, 9, 1), 0.125, dtype=np.float32)
    probabilities = padded[:, :, 1:-1, :]
    low = np.nextafter(np.float32(0.0625), np.float32(1.0))
    probabilities[0, :, 3, 0] = (low, 0.15625)
    probabilities[1, :, 3, 0] = (0.15625, low)
    probabilities[0, :, 2, 0] = 0.03125
    probabilities[1, :, 2, 0] = 0.09375
    probabilities[2:] = (1 - probabilities[0] - probabilities[1]) / 12
    record = transforms.Resampling(np.diag([0.5, 1.0, 1.0, 1.0]), (3, 7, 1))

    mask, _ = transforms.invert_spacing(
        probabilities, np.eye(4), record, channel_argmax=True
    )

    assert mask[0, 1, 3, 0] == 1
