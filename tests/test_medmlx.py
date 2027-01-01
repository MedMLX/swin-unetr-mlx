"""Bundle transform parity with MONAI, an end-to-end run and argument rejection.

The parity fixture records pinned upstream MONAI 1.4 transforms on HCC-TACE CT.
"""

from __future__ import annotations

import weakref
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import medmlx_core.weights as core_weights
import nibabel as nib
import numpy as np
import pytest
from fixture_contracts import RunnerMetadata
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.volumes import Volume, read_volume, save_nifti, write_like
from reference_data import recording, seeded_native_weights

from swin_unetr_mlx import medmlx, transforms
from swin_unetr_mlx.medmlx import run

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from swin_unetr_mlx.network import Precision

CASES = ("axis", "flipped", "oblique")


def _image(tmp_path: Path, case: str) -> Path:
    """Write a recorded NIfTI input for the requested geometry."""
    path = tmp_path / f"{case}.nii.gz"
    path.write_bytes(recording("medmlx_btcv").arrays[f"{case}::image_nifti"].tobytes())
    return path


@pytest.mark.parametrize("case", CASES)
def test_transforms_match_the_bundle(tmp_path: Path, case: str) -> None:
    """Compare preprocessing and inverse transforms with recorded MONAI cases."""
    arrays = recording("medmlx_btcv").arrays
    path = _image(tmp_path, case)
    data = read_volume(path).data
    _, affine = transforms.read_itk_geometry(path)
    image, inverse = medmlx.preprocess(data, affine)
    assert image.dtype == np.float32
    if case == "axis":
        # CPU affine-grid rounding differs at 1/800 voxels, by 3.7253e-8
        # after HU scaling; 4e-8 bounds that observed upstream ARM difference.
        np.testing.assert_allclose(image[0], arrays[f"{case}::image"], rtol=0, atol=4e-8)
    else:
        np.testing.assert_array_equal(image[0], arrays[f"{case}::image"])
    logits = arrays[f"{case}::logits"].astype(np.float32)
    # Torch and NumPy exp/reductions differ by at most 4 FP32 ULPs here.
    np.testing.assert_array_max_ulp(
        transforms.softmax(logits), arrays[f"{case}::softmax"], maxulp=4
    )
    mask = medmlx.postprocess(logits, inverse)
    assert mask.dtype == np.float32
    assert np.array_equal(mask, arrays[f"{case}::mask"])


@pytest.fixture(scope="module")
def seeded_weights_blob(tmp_path_factory: pytest.TempPathFactory, mx: MlxRuntime) -> Path:
    """Serialize seeded native weights once as an extensionless cache blob."""
    root = tmp_path_factory.mktemp("weights")
    staged = root / "weights.safetensors"
    native = {k: mx.array(v) for k, v in seeded_native_weights(3).items()}
    mx.save_safetensors(str(staged), native)
    blob = root / "cached-blob"
    staged.rename(blob)
    return blob


@pytest.mark.parametrize("batch_size,streaming", [(4, False), (1, True)])
def test_run_matches_upstream(
    tmp_path: Path, seeded_weights_blob: Path, batch_size: int, streaming: bool
) -> None:
    """One 96^3 window of the released graph with seeded weights matches the upstream mask."""
    source = tmp_path / "ct.nii.gz"
    reference = recording("runner")
    source.write_bytes(reference.arrays["image_nifti"].tobytes())
    saved = cast(RunnerMetadata, reference.metadata)["saved"]
    folder = tmp_path / "model"
    # Match a Hugging Face snapshot link to an extensionless cache blob.
    folder.mkdir()
    (folder / "swinunetr.safetensors").symlink_to(seeded_weights_blob)
    output_dir = tmp_path / "out"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    result = run(
        image_path=str(source), weights_path=str(folder), output_dir=str(output_dir),
        sw_batch_size=batch_size, streaming=streaming, scratch_dir=str(scratch),
    )
    assert result["details"]["sliding_window"]["sw_batch_size"] == batch_size
    assert result["details"]["streaming"] is streaming
    assert not list(scratch.iterdir())
    assert result["outputs"] == {"mask": (output_dir.absolute() / "mask.nii.gz").as_posix()}
    mask_artifact = validate_outputs(result).artifacts["mask"]
    assert (mask_artifact["kind"], mask_artifact.get("grid_of")) == ("label_map", "image_path")
    assert mask_artifact.get("labels") == [
        {"value": value, "name": name} for value, name in medmlx.LABELS.items()
    ]
    written = read_volume(result["outputs"]["mask"], dtype=None)
    data = written.data
    assert np.array_equal(written.affine, np.array(saved["affine"]))
    assert data.dtype == np.float32
    assert np.array_equal(data, reference.arrays["mask"]), "Saved mask differs from upstream"


def test_loaded_model_matches_one_shot_runs(tmp_path: Path, seeded_weights_blob: Path) -> None:
    """A loaded network reproduces one-shot masks for two different CTs, then rejects reuse."""
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "swinunetr.safetensors").symlink_to(seeded_weights_blob)
    runner_ct = tmp_path / "ct.nii.gz"
    runner_ct.write_bytes(recording("runner").arrays["image_nifti"].tobytes())
    images = (runner_ct, _image(tmp_path, "oblique"))
    with medmlx.load_model(weights_path=str(folder)) as model:
        loaded = [
            model.run(image_path=str(image), output_dir=str(tmp_path / f"loaded{index}"))
            for index, image in enumerate(images)
        ]
    with pytest.raises(RuntimeError):
        model.run(image_path=str(runner_ct), output_dir=str(tmp_path / "closed"))
    for index, (image, result) in enumerate(zip(images, loaded, strict=True)):
        single = run(
            image_path=str(image), weights_path=str(folder),
            output_dir=str(tmp_path / f"single{index}"),
        )
        assert Path(result["outputs"]["mask"]).read_bytes() == Path(
            single["outputs"]["mask"]
        ).read_bytes()


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("torch_weights", AssetNotReadyError),
        ("overwrite_not_bool", InvalidInputError),
        ("existing_output", InvalidInputError),
        ("missing_image", InvalidInputError),
        ("sw_batch_nonpos", InvalidInputError),
        ("sw_batch_bool", InvalidInputError),
        ("streaming_nonbool", InvalidInputError),
        ("missing_scratch", InvalidInputError),
    ],
)
def test_run_rejects_invalid_arguments_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str, error: type[Exception],
) -> None:
    """Reject each invalid argument category before any weights are downloaded."""

    def no_download(model_id: str) -> Path:
        """Fail the test if the runner reaches the weights download."""
        raise AssertionError(f"downloaded {model_id}")

    monkeypatch.setattr(core_weights, "weights_dir", no_download)
    image, output = _image(tmp_path, "axis"), tmp_path / "out"
    weights: str | None = None
    overwrite = False
    sw_batch_size = 4
    streaming = False
    scratch_dir: Path | None = None
    if problem == "torch_weights":
        (tmp_path / "model.pt").write_bytes(b"unconverted")
        weights = str(tmp_path / "model.pt")
    elif problem == "overwrite_not_bool":
        overwrite = cast(bool, "true")
    elif problem == "missing_image":
        image = tmp_path / "absent.nii.gz"
    elif problem == "sw_batch_nonpos":
        sw_batch_size = 0
    elif problem == "sw_batch_bool":
        sw_batch_size = cast(int, True)
    elif problem == "streaming_nonbool":
        streaming = cast(bool, 1)
    elif problem == "missing_scratch":
        streaming = True
        scratch_dir = tmp_path / "absent_scratch"
    else:
        output.mkdir()
        (output / "mask.nii.gz").write_bytes(b"existing output")
    with pytest.raises(error):
        run(
            image_path=str(image),
            weights_path=weights,
            output_dir=str(output),
            sw_batch_size=sw_batch_size,
            streaming=streaming,
            scratch_dir=scratch_dir,
            overwrite=overwrite,
        )


def _affine(spacing: tuple[float, float, float], origin: tuple[float, float, float]) -> np.ndarray:
    """A non-identity direction (rotations about z then x) with the given spacing and origin."""
    c, s, cx, sx = np.cos(0.3), np.sin(0.3), np.cos(0.2), np.sin(0.2)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag(spacing)
    affine[:3, 3] = origin
    return affine


ORIENTED = _affine((0.8, 0.9, 2.5), (-120.5, 80.25, 300.0))
AXIAL = np.diag([-0.8, 0.9, 2.5, 1.0])
METERS = ORIENTED * np.r_[1e-3, 1e-3, 1e-3, 1.0][:, None]
MICRONS = ORIENTED * np.r_[1e3, 1e3, 1e3, 1.0][:, None]

# (sform, sform_code, qform, qform_code, units, millimeters per unit, accepted)
GEOMETRIES = {
    "matching_forms": (ORIENTED, 1, ORIENTED, 1, "mm", 1.0, True),
    "qform_only": (ORIENTED, 0, ORIENTED, 1, "mm", 1.0, True),
    "meters": (METERS, 1, METERS, 1, "meter", 1000.0, True),
    "microns": (MICRONS, 1, MICRONS, 1, "micron", 1e-3, True),
    # ITK takes the qform over an aligned (code 2) sform; NiBabel takes the sform.
    "conflicting_aligned_sform": (ORIENTED, 2, AXIAL, 1, "mm", 1.0, False),
    # ITK replaces a sheared sform with the qform.
    "sheared_sform": (ORIENTED + np.eye(4, k=1) * [0.3], 1, ORIENTED, 1, "mm", 1.0, False),
    # Without form codes the readers place the origin differently.
    "no_form_codes": (ORIENTED, 0, ORIENTED, 0, "mm", 1.0, False),
}


@pytest.mark.parametrize("case", GEOMETRIES)
def test_run_requires_reader_geometry_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Reject NIfTI forms that ITK and NiBabel map to different physical coordinates.

    Accepted files then fail only on the placeholder weights, and the ITK affine the
    runner writes equals NiBabel's affine in millimeters.
    """
    sform, sform_code, qform, qform_code, units, millimeters, accepted = GEOMETRIES[case]
    source = read_volume(_image(tmp_path, "axis"), dtype=None)
    data = source.data
    header = source.header.copy()
    header.set_xyzt_units(units)
    header.set_sform(sform, sform_code)
    header.set_qform(qform, qform_code)
    path = tmp_path / f"{case}.nii.gz"
    write_like(path, data, replace(source, header=header), dtype=data.dtype.type)
    weights = tmp_path / "model" / "swinunetr.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"placeholder")
    monkeypatch.setattr(medmlx, "load_network", _reject_weights)
    error = AssetNotReadyError if accepted else InvalidInputError
    with pytest.raises(error) as raised:
        run(image_path=str(path), weights_path=str(weights.parent), output_dir=str(tmp_path))
    if not accepted:
        assert "conflicting NIfTI geometry" in str(raised.value)
        return
    reference = sform * np.r_[[millimeters] * 3, 1.0][:, None]
    header_shape, header_affine = transforms.read_itk_geometry(path)
    assert header_shape == data.shape
    np.testing.assert_allclose(header_affine, reference, rtol=1e-6, atol=1e-3)


def _reject_weights(weights: Path, *, precision: Precision = "source-fp32") -> None:
    """Stand in for the weights load reached only after the geometry check passes."""
    del weights, precision
    raise AssetNotReadyError("placeholder weights", reason="placeholder", hint="")


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, np.finfo(np.float64).max])
def test_runner_rejects_invalid_source_values_before_any_reader_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_value: float,
) -> None:
    source = tmp_path / "source.nii.gz"
    data = np.zeros((4, 5, 6), dtype=np.float64)
    data[1, 2, 3] = bad_value
    # write_volume refuses the values this input has to contain.
    save_nifti(nib.Nifti1Image(data, np.eye(4)), source)

    def no_download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id}")

    monkeypatch.setattr(core_weights, "weights_dir", no_download)
    with pytest.raises(InvalidInputError, match=r"non-finite|float32 range"):
        run(image_path=source, output_dir=tmp_path / "out")


def test_source_ct_released_before_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the preprocessed input and geometry should survive into inference."""
    refs: list[weakref.ReferenceType[object]] = []

    def tracked_read(path: Path) -> Volume[np.float32]:
        volume = read_volume(path)
        refs.append(weakref.ref(volume.data))
        return volume

    class PredictionStarted(Exception):
        pass

    def check_release(*args: object, **kwargs: object) -> None:
        assert refs and all(ref() is None for ref in refs)
        raise PredictionStarted

    def load_stub(*args: object, **kwargs: object) -> object:
        return object()

    monkeypatch.setattr(medmlx, "read_volume", tracked_read)
    monkeypatch.setattr(medmlx, "load_network", load_stub)
    monkeypatch.setattr(medmlx, "_predict", check_release)
    (tmp_path / "swinunetr.safetensors").touch()
    with pytest.raises(PredictionStarted):
        run(image_path=_image(tmp_path, "axis"), weights_path=tmp_path, output_dir=tmp_path)


def test_run_rejects_invalid_precision_and_cli_exposes_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unknown precision before download and expose --precision via medmlx CLI."""
    import argparse

    from medmlx_core.cli import add_options

    def no_download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id}")

    monkeypatch.setattr(core_weights, "weights_dir", no_download)
    image = _image(tmp_path, "axis")
    with pytest.raises(InvalidInputError, match="precision"):
        run(
            image_path=str(image),
            output_dir=str(tmp_path / "out"),
            precision=cast(Literal["source-fp32"], "bad"),
        )
    parser = argparse.ArgumentParser()
    add_options(parser, run)
    base = ["--image-path", str(image), "--output-dir", str(tmp_path / "out")]
    for choice in ("source-fp32", "tf32", "fast-fp16"):
        assert parser.parse_args([*base, "--precision", choice]).precision == choice
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--precision", "bad"])


@pytest.mark.parametrize("precision", ["source-fp32", "fast-fp16"])
def test_non_tf32_precision_is_refused_in_a_process_running_tf32(
    monkeypatch: pytest.MonkeyPatch, precision: Literal["source-fp32", "fast-fp16"]
) -> None:
    """A network with full float32 products is not built once the process runs TF32."""
    from medmlx_core.runtime import import_mlx

    from swin_unetr_mlx import network

    monkeypatch.setattr(network, "tf32_active", lambda: True)
    with pytest.raises(InvalidInputError, match="start a new process"):
        network.SwinUNETR({}, mx=import_mlx(), precision=precision)
