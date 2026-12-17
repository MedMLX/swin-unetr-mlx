"""medmlx declaration and end-to-end runner for the SwinUNETR BTCV bundle.

The pinned upstream ``configs/inference.json`` defines preprocessing, sliding
windows, inversion and output layout. MLX supplies the network arithmetic;
``medmlx_core`` reads, admits and writes the NIfTI volumes.
SimpleITK reads the source grid and shared Metal kernels resample it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from swin_unetr_mlx._arrays import Float32Array, Float64Array
from swin_unetr_mlx._records import RunResult, Runtime

if TYPE_CHECKING:
    from medmlx_core.volume_workspace import VolumeWorkspace

    from swin_unetr_mlx._types import Array
    from swin_unetr_mlx.network import SwinUNETR

import numpy as np
from medmlx_core import request_tf32
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.outputs import artifact
from medmlx_core.runtime import import_mlx
from medmlx_core.transforms import axis_codes, orient, scale_intensity_range
from medmlx_core.volumes import read_volume, write_volume
from medmlx_core.weights import weights_file, weights_revision

from swin_unetr_mlx import transforms
from swin_unetr_mlx.specification import bundle_config
from swin_unetr_mlx.weights import load_network

CONFIG = bundle_config()
# Source affine for ``Orientation.inverse``, resampling record, resampled affine.
type Inverse = tuple[Float64Array, transforms.Resampling, Float64Array]
_PRECISIONS = ("source-fp32", "tf32", "fast-fp16")
BUNDLE = CONFIG.name
LABELS = dict(enumerate(CONFIG.labels))

MODEL: ModelDeclaration = {
    "id": "swin-unetr",
    "label": "SwinUNETR BTCV",
    "task": "segmentation",
    "input_requirements": [{
        "images": {"image_path": {"modality": "CT", "contrast": "enhanced", "units": "HU"}},
    }],
    "run": "swin_unetr_mlx.medmlx:run",
    "validate_arguments": "swin_unetr_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "swin_unetr_mlx.medmlx:estimate_peak_bytes",
    "cohort": "swin_unetr_mlx.medmlx:load_model",
    # Measured MLX peak for a 768x768x101 abdominal CT; larger inputs need more.
    "peak_memory_gb": 6.35,
    "summary": ("MONAI swin_unetr_btcv_segmentation: 13 abdominal organs in contrast-enhanced CT."),
    "labels": {str(value): name for value, name in LABELS.items()},
    "example_arguments": {
        "image_path": "abdomen_ct.nii.gz",
        "output_dir": "swin_unetr_out",
    },
}


#: The mask's file name inside ``output_dir``.
OUTPUT_NAME = "mask.nii.gz"


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Project Swin's pre-crop grid and concurrent windows from the bundled settings."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    batch = arguments.get("sw_batch_size", CONFIG.sw_batch_size)
    if type(batch) is not int or batch < 1:
        return None
    sizes = [
        max(tile, math.ceil(n / mm))
        for n, mm, tile in zip(extent, CONFIG.pixdim, CONFIG.roi_size, strict=True)
    ]
    # Keep the measured default peak as a floor. Dense reduction retains one
    # denominator and all logit channels. Streaming retains the input and labels.
    channels = 2 if arguments.get("streaming") else 2 + len(CONFIG.labels)
    extra = max(0, math.prod(sizes) - 768 * 768 * 101)
    peak = math.ceil(6_350_000_000 * max(1, batch / CONFIG.sw_batch_size))
    return peak + 4 * channels * extra


def validate_arguments(*, precision: str, sw_batch_size: object, **_: object) -> None:
    """Check window batching and allowed arithmetic without changing the MLX process."""
    if precision not in _PRECISIONS:
        raise InvalidInputError(f"precision must be one of {', '.join(_PRECISIONS)}")
    if type(sw_batch_size) is not int or sw_batch_size < 1:
        raise InvalidInputError("sw_batch_size must be a positive integer")


def run(
    *,
    image_path: str | Path,
    weights_path: str | Path | None = None,
    output_dir: str | Path,
    overwrite: bool = False,
    sw_batch_size: int = CONFIG.sw_batch_size,
    streaming: bool = False,
    scratch_dir: str | Path | None = None,
    precision: Literal["source-fp32", "tf32", "fast-fp16"] = "source-fp32",
) -> RunResult:
    """Segment abdominal organs in one CT volume and write the label map.

    ``image_path`` is expected to be a 3D CT NIfTI-1 or NIfTI-2 in Hounsfield units,
    admitted by ``medmlx_core.volumes.read_volume`` and readable by ITK. Omit
    ``weights_path`` to download and reuse ``MedMLX/swin-unetr-mlx``.
    An explicit model folder contains ``swinunetr.safetensors``.
    Writes ``mask.nii.gz`` in ``output_dir``, with the input shape and ITK reader's
    affine, and float32 labels 0-13 as ``SaveImaged`` does. An existing mask is
    replaced only when ``overwrite`` is true (default false).
    The image is rejected unless NiBabel's affine, converted to millimeters, matches
    the ITK affine, so conflicting qform/sform geometry never selects a reader's choice.
    To segment several CTs with one loaded network, use :func:`load_model`.

    Args:
        image_path: Finite 3D CT NIfTI in Hounsfield units, readable by NiBabel and ITK.
        weights_path: Optional folder containing ``swinunetr.safetensors``; omit to
            download and reuse the published model.
        output_dir: Directory for ``mask.nii.gz``, the restored organ label map.
        overwrite: Replace an existing mask when true; defaults to False.
        sw_batch_size: Positive number of windows evaluated together; source default four.
        streaming: Blend into temporary mapped logits instead of a resident volume.
        scratch_dir: Existing parent directory for streaming maps; system temporary
            storage is used when omitted. Maps are removed after restoration.
        precision: Numerical precision mode: ``"source-fp32"`` (default, full FP32 +
            exact split-FP16 NAX), ``"tf32"`` (M5 TF32 matmuls + NAX), or
            ``"fast-fp16"`` (FP16 NAX convolutions and transformer matmuls with FP32
            normalization, softmax, and output logits). MLX fixes TF32 for the process
            lifetime, so once a ``"tf32"`` run has happened, ``"source-fp32"`` and
            ``"fast-fp16"`` are refused in that process.

    Returns:
        ``{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}``. The
        mask artifact is a ``label_map`` in ``image_physical`` space on ``image_path``'s grid,
        labeled with the bundle's 14 classes (0 background and 13 organs). ``details`` is
        described by ``swin_unetr_mlx._records.Details`` and always has
        ``requires_human_review`` true.

    Raises:
        InvalidInputError: ``overwrite`` is not a bool, the output exists without
            ``overwrite``, ``precision`` is invalid (``tf32`` cannot be activated, or
            another precision is requested in a process already running TF32),
            the image is rejected by ``read_volume``, or it reads with different shapes
            or affines through ITK and nibabel.
        AssetNotReadyError: ``weights_path`` is not a folder, or its
            ``swinunetr.safetensors`` is missing or does not match the pinned graph.
        ModelExecutionError: Inference failed or the mask is off the source grid or has
            labels outside 0-13.
        MissingDependencyError: The host is unsupported or the MLX Metal GPU is unavailable.
    """
    if precision not in _PRECISIONS:
        raise InvalidInputError(f"precision must be one of {', '.join(_PRECISIONS)}")
    image_file, mask_path, scratch = _targets(
        image_path, output_dir, overwrite, sw_batch_size, streaming, scratch_dir
    )
    if precision == "tf32":
        request_tf32(True)
    weights = weights_file("swin-unetr", weights_path, "swinunetr.safetensors")
    started = time.perf_counter()
    data, reader_affine = _read(image_file)
    network = load_network(weights, precision=precision)
    return _segment(
        network, data, reader_affine, mask_path, sw_batch_size=sw_batch_size,
        streaming=streaming, scratch=scratch, precision=precision,
        revision=weights_revision(weights.parent), started=started,
    )


class SwinUNETRModel:
    """One loaded SwinUNETR reused for serial CT volumes until :meth:`close`.

    Weight admission and network construction happen once, for one ``precision``;
    each :meth:`run` call then has the one-shot :func:`run` contract for one CT. The
    model owns only the network: volumes, logits and masks belong to each call, and
    MLX's buffer cache is cleared after each call. ``weights_revision`` is read at
    loading, and each call's ``load_inputs_and_weights`` covers reading the CT only.
    """

    def __init__(
        self,
        *,
        weights_path: str | Path | None = None,
        precision: Literal["source-fp32", "tf32", "fast-fp16"] = "source-fp32",
    ) -> None:
        """Admit and load the checkpoint, raising like :func:`run`."""
        if precision not in _PRECISIONS:
            raise InvalidInputError(f"precision must be one of {', '.join(_PRECISIONS)}")
        if precision == "tf32":
            request_tf32(True)
        self._mx = import_mlx()
        weights = weights_file("swin-unetr", weights_path, "swinunetr.safetensors")
        self._precision: Literal["source-fp32", "tf32", "fast-fp16"] = precision
        self._revision = weights_revision(weights.parent)
        self._network: SwinUNETR | None = load_network(weights, precision=precision)

    def run(
        self,
        *,
        image_path: str | Path,
        output_dir: str | Path,
        overwrite: bool = False,
        sw_batch_size: int = CONFIG.sw_batch_size,
        streaming: bool = False,
        scratch_dir: str | Path | None = None,
    ) -> RunResult:
        """Segment one CT with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        network = self._network
        if network is None:
            raise RuntimeError("SwinUNETR model is closed")
        image_file, mask_path, scratch = _targets(
            image_path, output_dir, overwrite, sw_batch_size, streaming, scratch_dir
        )
        started = time.perf_counter()
        try:
            data, reader_affine = _read(image_file)
            return _segment(
                network, data, reader_affine, mask_path, sw_batch_size=sw_batch_size,
                streaming=streaming, scratch=scratch, precision=self._precision,
                revision=self._revision, started=started,
            )
        finally:
            # Return this case's freed buffers so the next case starts from the
            # resident weights alone, as a one-shot run in a new process would.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> SwinUNETRModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *,
    weights_path: str | Path | None = None,
    precision: Literal["source-fp32", "tf32", "fast-fp16"] = "source-fp32",
) -> SwinUNETRModel:
    """Load SwinUNETR once to segment several CT volumes, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have their meaning in :func:`run`. Close the
    returned model, or use it as a context manager, to release it.
    """
    return SwinUNETRModel(weights_path=weights_path, precision=precision)


def _targets(
    image_path: str | Path,
    output_dir: str | Path,
    overwrite: bool,
    sw_batch_size: int,
    streaming: bool,
    scratch_dir: str | Path | None,
) -> tuple[Path, Path, Path | None]:
    """Check per-case options and return the image, mask and scratch paths."""
    if type(sw_batch_size) is not int or sw_batch_size < 1:
        raise InvalidInputError("sw_batch_size must be a positive integer")
    if type(streaming) is not bool:
        raise InvalidInputError("streaming must be boolean")
    scratch = Path(scratch_dir).expanduser() if scratch_dir is not None else None
    if streaming and scratch is not None and not scratch.is_dir():
        raise InvalidInputError("scratch_dir must name an existing directory")
    image_file = input_file("image_path", image_path)
    mask_path = output_targets(
        output_dir, {"mask": OUTPUT_NAME}, overwrite=overwrite, inputs=[image_file]
    )["mask"]
    return image_file, mask_path, scratch


def _read(image_file: Path) -> tuple[Float32Array, Float64Array]:
    """Read the CT and return its data and ITK affine after the reader agreement checks."""
    volume = read_volume(image_file)
    data = volume.data
    shape = (int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
    try:
        reader_shape, reader_affine = transforms.read_itk_geometry(image_file)
    except RuntimeError as error:
        raise InvalidInputError(f"ITK cannot read image_path: {image_file}: {error}") from error
    if reader_shape != shape:
        raise InvalidInputError(
            f"image_path reads as {reader_shape} through ITK but {shape} through nibabel"
        )
    _validate_geometry(reader_affine, volume.affine, "image_path")
    return data, reader_affine


def _segment(
    network: SwinUNETR,
    data: Float32Array,
    reader_affine: Float64Array,
    mask_path: Path,
    *,
    sw_batch_size: int,
    streaming: bool,
    scratch: Path | None,
    precision: str,
    revision: str | None,
    started: float,
) -> RunResult:
    """Run the sliding window over one read CT, then write and describe its mask."""
    shape = (int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
    loaded = time.perf_counter()
    image, inverse = preprocess(data, reader_affine)
    prepared = time.perf_counter()
    if streaming:
        from medmlx_core.volume_workspace import VolumeWorkspace

        context = VolumeWorkspace(scratch)
    else:
        context = nullcontext(None)
    with context as workspace:
        logits, runtime = _predict(
            network, image, sw_batch_size=sw_batch_size, workspace=workspace,
        )
        predicted = time.perf_counter()
        mask = postprocess(logits[0], inverse)
        del logits
    labels_present = [
        int(label)
        for label in np.flatnonzero(
            np.bincount(mask.astype(np.uint8).ravel(), minlength=len(LABELS))
        )
    ]
    publish({
        mask_path: lambda partial: write_volume(
            partial, mask, reader_affine, dtype=np.dtype(CONFIG.output_dtype).type
        )
    })
    finished = time.perf_counter()
    return {
        "outputs": {"mask": mask_path.as_posix()},
        "artifacts": {
            "mask": artifact(
                kind="label_map",
                coordinate_space="image_physical",
                grid_of="image_path",
                labels=[{"value": value, "name": name} for value, name in LABELS.items()],
            )
        },
        "details": {
            "weights_revision": revision,
            "bundle": BUNDLE,
            "labels": {str(value): name for value, name in LABELS.items()},
            "labels_present": labels_present,
            "input_shape": list(shape),
            "network_input_shape": list(image.shape[2:]),
            "network_spacing_mm": list(CONFIG.pixdim),
            "output_dtype": CONFIG.output_dtype,
            "sliding_window": {
                "roi_size": list(CONFIG.roi_size),
                "sw_batch_size": sw_batch_size,
                "overlap": CONFIG.overlap,
            },
            "streaming": streaming,
            "precision": precision,
            "mlx_device": runtime["device"],
            "peak_mlx_bytes": runtime["peak_bytes"],
            "seconds": {
                "load_inputs_and_weights": round(loaded - started, 4),
                "preprocess": round(prepared - loaded, 4),
                "inference": round(predicted - prepared, 4),
                "postprocess_and_write": round(finished - predicted, 4),
            },
            "requires_human_review": True,
        },
    }


def preprocess(
    data: Float32Array,
    affine: Float64Array,
) -> tuple[Float32Array, Inverse]:
    """``EnsureChannelFirstd`` through ``EnsureTyped``: RAS, 1.5 x 1.5 x 2 mm, [0, 1].

    ``data`` is the float32 CT in HU, ``(X, Y, Z)`` as read by ``medmlx_core.volumes.read_volume``,
    with its RAS ``affine``. It is reoriented to RAS, resampled to the bundle's spacing
    (mm), then clipped to -175..250 HU and scaled to [0, 1]. Returns the
    ``(1, 1, *spatial)`` float32 network input and the record ``Invertd`` reverses:
    the source affine ``Orientation`` restores, the resampling record and the resampled
    affine.
    """
    oriented, oriented_affine = orient(data[None], affine, CONFIG.axcodes)
    resampled, resampled_affine, resampling = transforms.spacing(
        oriented, oriented_affine, CONFIG.pixdim
    )
    image = scale_intensity_range(resampled, *CONFIG.intensity)
    return image[None], (np.array(affine, dtype=np.float64), resampling, resampled_affine)


def postprocess(
    logits: Float32Array,
    inverse: Inverse,
) -> Float32Array:
    """Softmax, ``Invertd`` (resampling then reorientation), argmax; float32 labels.

    ``logits`` is ``(14, *spatial)`` on the resampled RAS grid. As in the bundle, the
    softmax probabilities are resampled back to the source grid (bilinear) before the
    argmax. Returns the label map on the source grid.
    """
    source_affine, resampling, affine = inverse
    labels, restored = bundle_resample(
        logits, affine, resampling.src_affine, resampling.orig_size, arithmetic="paired",
        argmax=True, softmax=lambda values, _: transforms.softmax(values),
    )
    # ``Orientation.inverse`` reorients to the axis codes of the recorded source affine.
    labels, _ = orient(labels, restored, axis_codes(source_affine))
    return labels[0]


def _validate_geometry(itk_affine: Float64Array, nibabel_affine: Float64Array, role: str) -> None:
    """Reject a NIfTI whose physical geometry differs between ITK and NiBabel.

    The readers resolve qform and sform differently: NiBabel prefers any sform,
    ITK prefers a qform over a non-scanner sform or a sheared one, and with neither
    form code they assume different origins. Agreement within 1e-3 mm (the stored
    forms are float32) means the voxel-to-RAS mapping used for preprocessing and the
    written mask is the one both readers report.
    """
    if not np.allclose(itk_affine, nibabel_affine, rtol=0, atol=1e-3):
        raise InvalidInputError(
            f"{role} has conflicting NIfTI geometry: ITK affine "
            f"{np.round(itk_affine, 4).tolist()} differs from NiBabel affine "
            f"{np.round(nibabel_affine, 4).tolist()}; "
            "set a qform or sform code with matching matrices"
        )


class _NonFiniteLogitsError(ModelExecutionError):
    """Raised when a sliding-window network call produces non-finite logits."""


def _predict(
    network: SwinUNETR, image: Float32Array, *, sw_batch_size: int = CONFIG.sw_batch_size,
    workspace: VolumeWorkspace | None = None,
) -> tuple[Float32Array, Runtime]:
    """Run the bundle's windows with MLX accumulation and optional mapped logits.

    ``image`` is the preprocessed ``(1, 1, *spatial)`` array. Returns float32 logits
    ``(1, 14, *spatial)`` and the MLX device and peak memory in bytes.
    """
    from medmlx_core.sliding_window import sliding_window_inference

    mx = network.mx
    mx.reset_peak_memory()
    finite_flags: list[Array] = []

    def checked_network(batch: Array) -> Array:
        output = network(batch)
        flag = mx.all(mx.isfinite(output))
        mx.async_eval(flag)
        finite_flags.append(flag)
        if len(finite_flags) >= 2 and not bool(finite_flags.pop(0).item()):
            raise _NonFiniteLogitsError("SwinUNETR produced non-finite logits")
        return output

    try:
        logits = sliding_window_inference(
            np.ascontiguousarray(image, dtype=np.float32),
            CONFIG.roi_size,
            sw_batch_size,
            checked_network,
            overlap=CONFIG.overlap,
            workspace=workspace,
            accumulation="mlx",
            overlap_prediction=True,
            check_finite=False,
        )
        if finite_flags and not all(bool(flag.item()) for flag in finite_flags):
            raise _NonFiniteLogitsError("SwinUNETR produced non-finite logits")
    except _NonFiniteLogitsError:
        raise
    except (RuntimeError, ValueError) as error:
        raise ModelExecutionError(f"SwinUNETR MLX inference failed: {error}") from error
    return logits, {"device": str(mx.default_device()), "peak_bytes": mx.get_peak_memory()}


__all__ = ["MODEL", "OUTPUT_NAME", "SwinUNETRModel", "load_model", "run"]
