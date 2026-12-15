"""Generated coordinate and label contracts for preprocessing and restoration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import medmlx_core.weights as core_weights
import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from medmlx_core.errors import InvalidInputError
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.transforms import axis_codes, orient
from medmlx_core.volumes import read_volume, write_like, write_volume

from swin_unetr_mlx import medmlx, transforms

_SIZE = st.integers(1, 9)
_SHAPE = st.tuples(_SIZE, _SIZE, _SIZE)
_UPSAMPLE = st.integers(1, 3)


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


@settings(deadline=None)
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


@pytest.mark.parametrize("cross_axis", (-0.25, 0.25))
@settings(deadline=None)
@given(
    shape=_SHAPE,
    restored_shape=_SHAPE,
    offset=st.integers(-2, 2),
    threshold=st.integers(-3, 9),
)
@example(
    shape=(2, 4, 3), restored_shape=(5, 6, 4), offset=0, threshold=2,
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

    mask, affine, _ = transforms.spatial_resample(
        cropped, source, record.src_affine, record.orig_size, channel_argmax=True
    )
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

    mask, _, _ = transforms.spatial_resample(
        probabilities, np.eye(4), record.src_affine, record.orig_size, channel_argmax=True
    )

    assert mask[0, 1, 3, 0] == 1


@pytest.mark.parametrize("unit", ["mm", "meter", "micron"])
@pytest.mark.parametrize("agree", [True, False])
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    shift_mm=st.floats(min_value=0.002, max_value=10.0, allow_nan=False, allow_infinity=False),
    origin_mm=st.floats(min_value=10.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    angle_deg=st.integers(1, 30),
)
@example(shift_mm=0.0625, origin_mm=10.0, angle_deg=1)
@example(shift_mm=0.003, origin_mm=5000.0, angle_deg=1)
def test_nifti_geometry_agreement_property(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unit: str,
    agree: bool,
    shift_mm: float,
    origin_mm: float,
    angle_deg: int,
) -> None:
    """Accept matching ITK/NiBabel forms across units and reject any >1e-3 mm disagreement."""
    scale = {"mm": 1.0, "meter": 1e-3, "micron": 1e3}[unit]
    rad = np.deg2rad(float(angle_deg))
    c, s = np.cos(rad), np.sin(rad)
    qform_mm = np.eye(4, dtype=np.float64)
    qform_mm[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag(
        (1.0, 1.2, 2.0)
    )
    qform_mm[:3, 3] = (origin_mm, -20.0, 30.0)
    sform_mm = qform_mm.copy()
    if not agree:
        sform_mm[0, 3] += shift_mm

    data = np.zeros((3, 3, 3), dtype=np.float32)
    seed_path = tmp_path / "seed.nii.gz"
    write_volume(seed_path, data, np.eye(4, dtype=np.float64), dtype=np.float32)
    source = read_volume(seed_path, dtype=None)
    header = source.header.copy()
    header.set_xyzt_units(unit)
    header.set_qform(qform_mm * np.r_[[scale] * 3, 1.0][:, None], 1)
    # ITK can use either coded form depending on their difference in the file's units.
    header.set_sform(sform_mm * np.r_[[scale] * 3, 1.0][:, None], 2)
    path = tmp_path / "geom.nii.gz"
    write_like(path, data, replace(source, header=header), dtype=np.float32)

    nib_vol = read_volume(path)
    _, itk_affine = transforms.read_itk_geometry(path)
    called = False

    def fail_if_loaded(_weights: Path, *, precision: str = "source-fp32") -> None:
        del precision
        nonlocal called
        called = True
        raise RuntimeError("reached weights")

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir(exist_ok=True)
    (weights_dir / "swinunetr.safetensors").write_bytes(b"placeholder")
    monkeypatch.setattr(medmlx, "load_network", fail_if_loaded)

    difference_mm = np.abs(itk_affine - nib_vol.affine).max()
    if agree:
        assert difference_mm <= 1e-3
    if difference_mm <= 1e-3:
        with pytest.raises(RuntimeError, match="reached weights"):
            medmlx.run(
                image_path=path,
                weights_path=weights_dir,
                output_dir=tmp_path / "out",
                overwrite=True,
            )
        assert called
    else:
        with pytest.raises(InvalidInputError, match="conflicting NIfTI geometry"):
            medmlx.run(
                image_path=path,
                weights_path=weights_dir,
                output_dir=tmp_path / "out",
                overwrite=True,
            )
        assert not called


@pytest.mark.parametrize(
    "bad_kind",
    [
        "sw_batch_nonpos",
        "sw_batch_bool",
        "streaming_nonbool",
        "overwrite_nonbool",
        "missing_image",
        "existing_output",
        "missing_scratch",
    ],
)
@pytest.mark.parametrize("use_path", [False, True])
def test_run_validates_inputs_before_weights_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_kind: str,
    use_path: bool,
) -> None:
    """Invalid runner arguments and missing inputs fail before weights resolution."""

    def no_download(model_id: str) -> Path:
        raise AssertionError(f"weights lookup reached for {model_id}")

    monkeypatch.setattr(core_weights, "weights_dir", no_download)
    image = tmp_path / ("absent.nii.gz" if bad_kind == "missing_image" else "ct.nii.gz")
    if bad_kind != "missing_image" and not image.exists():
        write_volume(image, np.zeros((3, 3, 3), dtype=np.float32), np.eye(4), dtype=np.float32)
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    existing = out_dir / "mask.nii.gz"
    if bad_kind == "existing_output":
        existing.write_bytes(b"old")
    elif existing.exists():
        existing.unlink()

    image_arg: str | Path = image if use_path else str(image)
    out_arg: str | Path = out_dir if use_path else str(out_dir)

    if bad_kind == "sw_batch_nonpos":
        for bad_batch in (-5, -1, 0):
            with pytest.raises(InvalidInputError):
                medmlx.run(image_path=image_arg, output_dir=out_arg, sw_batch_size=bad_batch)
        return

    with pytest.raises(InvalidInputError):
        if bad_kind == "sw_batch_bool":
            medmlx.run(
                image_path=image_arg, output_dir=out_arg, sw_batch_size=cast(int, True)
            )
        elif bad_kind == "streaming_nonbool":
            medmlx.run(image_path=image_arg, output_dir=out_arg, streaming=cast(bool, 1))
        elif bad_kind == "overwrite_nonbool":
            medmlx.run(image_path=image_arg, output_dir=out_arg, overwrite=cast(bool, "yes"))
        elif bad_kind == "missing_scratch":
            medmlx.run(
                image_path=image_arg,
                output_dir=out_arg,
                streaming=True,
                scratch_dir=tmp_path / "absent_scratch",
            )
        else:
            medmlx.run(image_path=image_arg, output_dir=out_arg)


@settings(deadline=None)
@given(
    channels=st.integers(2, 14),
    shape=st.tuples(st.integers(1, 4), st.integers(1, 4), st.integers(1, 4)),
    factors=st.tuples(st.integers(1, 2), st.integers(1, 2), st.integers(1, 2)),
    data=st.data(),
)
def test_chunked_softmax_argmax_matches_full_channel_restoration(
    channels: int,
    shape: tuple[int, int, int],
    factors: tuple[int, int, int],
    data: st.DataObject,
) -> None:
    """In-place softmax and chunked softmax+argmax postprocessing match full-channel resample."""
    # Well-separated winning logits avoid Metal/CPU tie-break differences in the test oracle.
    logits = data.draw(
        hnp.arrays(
            np.float32,
            shape=(channels, *shape),
            elements=st.floats(-3.0, 3.0, width=32, allow_nan=False, allow_infinity=False),
        )
    )
    winners = data.draw(
        hnp.arrays(np.int64, shape=shape, elements=st.integers(0, channels - 1))
    )
    for c in range(channels):
        logits[c] = np.where(winners == c, logits[c] + 8.0, logits[c])

    out_of_place = transforms.softmax(logits)
    in_place = logits.copy()
    returned = transforms.softmax(in_place, out=in_place)
    assert returned is in_place
    np.testing.assert_array_equal(in_place, out_of_place, strict=True)
    np.testing.assert_allclose(out_of_place.sum(axis=0), 1.0, rtol=1e-5, atol=1e-6)

    target = np.diag([1.0, 1.0, 1.0, 1.0])
    source = target @ np.diag((*factors, 1.0))
    restored_shape = tuple((n - 1) * f + 1 for n, f in zip(shape, factors, strict=True))
    inverse: medmlx.Inverse = (
        source.copy(),
        transforms.Resampling(source, restored_shape),
        target.copy(),
    )
    chunked_labels = medmlx.postprocess(logits, inverse)
    full_probs, restored_affine = bundle_resample(
        out_of_place, target, source, restored_shape, arithmetic="paired", argmax=False
    )
    ref_labels, _ = orient(
        full_probs.argmax(axis=0, keepdims=True).astype(np.float32),
        restored_affine,
        axis_codes(source),
    )
    np.testing.assert_array_equal(chunked_labels, ref_labels[0], strict=True)
