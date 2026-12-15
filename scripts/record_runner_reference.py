"""Record MONAI BTCV transform and runner outputs on HCC-TACE CT."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Protocol, cast

import nibabel as nib_runtime
import numpy as np
import SimpleITK as sitk
import torch

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from swin_unetr_mlx._arrays import Float32Array, Float64Array, NumericArray

ROOT = Path(__file__).resolve().parents[1]
REVISION = "e3e994c2b1438f84f431162a6b319f2819500c65"


class _TensorWrapper(Protocol):
    def numpy(self) -> Float32Array: ...


class _MetaTensor(Protocol):
    def as_tensor(self) -> _TensorWrapper: ...
    def __getitem__(self, index: int) -> _MetaTensor: ...


class _Transform(Protocol):
    def __call__(self, payload: dict[str, object]) -> dict[str, _MetaTensor]: ...


class _BundleParser(Protocol):
    def read_config(self, path: str) -> None: ...
    def get_parsed_content(self, key: str) -> object: ...


class _SitkImage(Protocol):
    def GetDirection(self) -> Sequence[float]: ...
    def GetSpacing(self) -> Sequence[float]: ...
    def GetOrigin(self) -> Sequence[float]: ...


class _SitkModule(Protocol):
    def ReadImage(self, path: str) -> _SitkImage: ...
    def GetArrayFromImage(self, image: _SitkImage) -> Float32Array: ...


class _NiftiImage(Protocol):
    dataobj: object


class _NibabelIo(Protocol):
    def load(self, path: Path) -> _NiftiImage: ...
    def Nifti1Image(self, data: Float32Array, affine: Float64Array) -> _NiftiImage: ...
    def save(self, image: _NiftiImage, path: Path) -> None: ...


class _TorchApi(Protocol):
    def from_numpy(self, ndarray: NumericArray, /) -> torch.Tensor: ...


class _SavezFn(Protocol):
    def __call__(self, file: BinaryIO, /, **kwds: ArrayLike) -> None: ...


def _ensure_repo_paths() -> None:
    for folder in (ROOT / "tests", ROOT / "src"):
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(0, text)


def load_sitk(path: Path) -> object:
    """Read source voxels and convert SimpleITK's LPS geometry to RAS."""
    data_module = import_module("monai.data")
    meta_tensor = cast(Callable[..., object], data_module.MetaTensor)
    sitk_api = cast(_SitkModule, sitk)
    torch_api = cast(_TorchApi, torch)
    image = sitk_api.ReadImage(str(path))
    voxels = sitk_api.GetArrayFromImage(image).T.astype(np.float32)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3) @ np.diag(
        np.asarray(image.GetSpacing(), dtype=np.float64)
    )
    affine[:3, 3] = np.asarray(image.GetOrigin(), dtype=np.float64)
    affine[:2] *= -1
    return meta_tensor(torch_api.from_numpy(voxels[None].copy()), affine=affine)


def pipeline() -> _Transform:
    """Build the pinned bundle transforms after its SimpleITK image read."""
    transforms_mod = import_module("monai.transforms")
    compose = cast(Callable[[list[object]], _Transform], transforms_mod.Compose)
    return compose(
        [
            transforms_mod.Orientationd(keys="image", axcodes="RAS"),
            transforms_mod.Spacingd(keys="image", pixdim=(1.5, 1.5, 2.0), mode="bilinear"),
            transforms_mod.ScaleIntensityRanged(
                keys="image", a_min=-175, a_max=250, b_min=0, b_max=1, clip=True
            ),
            transforms_mod.EnsureTyped(keys="image"),
        ]
    )


def main() -> None:
    """Prepare real crops with controlled geometry and execute the source graph."""
    _ensure_repo_paths()
    from reference_data import seeded_native_weights

    monai = import_module("monai")
    bundle_module = import_module("monai.bundle")
    data_module = import_module("monai.data")
    transforms_mod = import_module("monai.transforms")
    meta_tensor = cast(Callable[..., object], data_module.MetaTensor)
    nib = cast(_NibabelIo, nib_runtime)
    torch_api = cast(_TorchApi, torch)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    if getattr(monai, "__version__", None) != "1.4.0" or not torch.__version__.startswith("2.13."):
        raise ValueError("MONAI 1.4.0 and Torch 2.13 are required")
    if args.bundle.name != REVISION:
        raise ValueError("Supply the pinned BTCV bundle snapshot")
    default_ct = Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    ct_path = Path(os.environ.get("MEDMLX_TEST_CT", str(default_ct))).expanduser()
    if not ct_path.is_file():
        raise FileNotFoundError(f"Missing external test CT (set MEDMLX_TEST_CT): {ct_path}")
    ct = cast("Float32Array", np.asarray(nib.load(ct_path).dataobj, dtype=np.float32))
    out = ROOT / "work/real-reference"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "tests/fixtures/medmlx_btcv.npz", allow_pickle=False) as fixture:
        arrays: dict[str, NumericArray] = {
            key: cast("NumericArray", fixture[key]) for key in fixture.files
        }
    metadata = cast(dict[str, object], json.loads(str(arrays["metadata"].item())))
    metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
    arrays["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
    pre = pipeline()
    with tempfile.TemporaryDirectory(prefix="swin-btcv-") as temp:
        temp_path = Path(temp)
        for case in cast(list[dict[str, object]], metadata["cases"]):
            name = cast(str, case["case"])
            geometry = cast(dict[str, object], case["saved"])
            shape = tuple(cast(list[int], geometry["shape"]))
            slices = tuple(
                slice(start, start + size)
                for start, size in zip((100, 210, 55), shape, strict=True)
            )
            path = temp_path / f"{name}.nii.gz"
            nib.save(
                nib.Nifti1Image(ct[slices], np.asarray(geometry["affine"], dtype=np.float64)), path
            )
            arrays[f"{name}::image_nifti"] = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            transformed = pre({"image": load_sitk(path)})
            arrays[f"{name}::image"] = transformed["image"].as_tensor().numpy()
        savez = cast(_SavezFn, np.savez_compressed)
        with (out / "medmlx_btcv.npz").open("wb") as handle:
            savez(handle, **arrays)
        with np.load(ROOT / "tests/fixtures/runner.npz", allow_pickle=False) as original:
            runner_metadata = cast(
                dict[str, object], json.loads(str(original["metadata"].item()))
            )
        runner_metadata.pop("input_seed", None)
        runner_metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
        saved = cast(dict[str, object], runner_metadata["saved"])
        shape = tuple(cast(list[int], saved["shape"]))
        slices = tuple(
            slice(start, start + size) for start, size in zip((100, 210, 55), shape, strict=True)
        )
        path = temp_path / "ct.nii.gz"
        nib.save(nib.Nifti1Image(ct[slices], np.asarray(saved["affine"], dtype=np.float64)), path)
        image_bytes = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        pre_payload: dict[str, object] = {"image": load_sitk(path)}
        data = pre(pre_payload)
        config = cast(_BundleParser, bundle_module.ConfigParser())
        config.read_config(str(args.bundle / "configs/inference.json"))
        model = cast(torch.nn.Module, config.get_parsed_content("network_def")).cpu().eval()
        model.load_state_dict(
            {key: torch_api.from_numpy(value) for key, value in seeded_native_weights(3).items()},
            strict=True,
        )
        inferer = cast(
            Callable[[object, torch.nn.Module], _MetaTensor],
            config.get_parsed_content("inferer"),
        )
        torch.set_num_threads(4)
        image_tensor = cast(torch.Tensor, data["image"])
        with torch.inference_mode():
            prediction = inferer(image_tensor[None], model)[0]
        post_payload: dict[str, object] = {"image": data["image"], "pred": meta_tensor(prediction)}
        compose = cast(Callable[[list[object]], _Transform], transforms_mod.Compose)
        post = compose(
            [
                transforms_mod.Activationsd(keys="pred", softmax=True),
                transforms_mod.Invertd(
                    keys="pred",
                    transform=pre,
                    orig_keys="image",
                    nearest_interp=False,
                    to_tensor=True,
                ),
                transforms_mod.AsDiscreted(keys="pred", argmax=True),
            ]
        )
        mask = post(post_payload)["pred"].as_tensor().numpy()[0].astype(np.float32)
        np.savez_compressed(
            out / "runner.npz",
            metadata=json.dumps(runner_metadata, allow_nan=False),
            image_nifti=image_bytes,
            image=image_tensor.numpy(),
            mask=mask,
        )


if __name__ == "__main__":
    main()
