<div align="center">

# SwinUNETR

Segment 13 organs in abdominal CT scans with MONAI SwinUNETR.

[![PyPI](https://img.shields.io/pypi/v/swin-unetr-mlx)](https://pypi.org/project/swin-unetr-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/swin-unetr-mlx)](https://pypi.org/project/swin-unetr-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/swin-unetr-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/swin-unetr-mlx/blob/v0.5.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/swin-unetr-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/swin-unetr-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/swin-unetr-mlx/main/docs/showcase.gif" alt="Axial CT slices scrolling with their organ segmentation beside a rotating 3D rendering of the segmented anatomy" width="100%"></a>

<sub>Abdominal CT and 3D organ masks from [AMOS22](https://doi.org/10.5281/zenodo.7262581). Animation shared under CC BY-SA 4.0.</sub>

[Model guide](https://medmlx.org/models/swin-unetr-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/swin-unetr-mlx) · [Original model](https://github.com/Project-MONAI/model-zoo)

</div>

| Input | Output |
| :--- | :--- |
| 3D abdominal CT · NIfTI | Organ mask on the input grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `swin-unetr` | 253 MB | 6.3 GB | 768×768×101 abdominal CT |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "swin-unetr-mlx>=0.5.1"
```

## Run

```python
from swin_unetr_mlx import run

result = run(image_path="ct.nii.gz", output_dir="out")
print(result["outputs"]["mask"])
```

Weights download from `MedMLX/swin-unetr-mlx` on first use; `medmlx setup swin-unetr`
downloads them ahead of time. For local weights, pass the folder containing
`swinunetr.safetensors` as `weights_path`.

To segment several CTs with one loaded network, use `load_model`. It takes
`weights_path` and `precision`; each `model.run` call takes the other arguments of `run`:

```python
from swin_unetr_mlx import load_model

with load_model() as model:
    for case in ["case1", "case2"]:
        model.run(image_path=f"{case}.nii.gz", output_dir=f"out/{case}")
```

### Inputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One 3D abdominal CT in NIfTI-1 or NIfTI-2, in Hounsfield units, with an invertible affine |
| `output_dir` | Directory for `mask.nii.gz`, created if needed |
| `weights_path` | Optional folder containing `swinunetr.safetensors` |
| `overwrite` | `False` by default; an existing mask is replaced only when `True` |
| `sw_batch_size` | Windows per network call, 4 by default |
| `streaming` | `False` by default; `True` blends into temporary memory-mapped files instead of holding the logits in memory |
| `scratch_dir` | Parent folder for the streaming maps; the system temporary folder by default |
| `precision` | `source-fp32` by default. Eligible M5 convolutions split FP32 inputs into two FP16 parts and accumulate in FP32. `tf32` uses M5 TF32 matmuls; `fast-fp16` uses FP16 convolutions and transformer matmuls with FP32 normalization, softmax and output logits |

### Outputs

The mask is `out/mask.nii.gz`, with the input shape and the ITK reader's affine. It holds
float32 label indices from the bundled
[BTCV label map](https://github.com/MedMLX/swin-unetr-mlx/blob/v0.5.1/src/swin_unetr_mlx/specification.json):

| Index | Name | Index | Name |
| ---: | :--- | ---: | :--- |
| 0 | background | 7 | stomach |
| 1 | spleen | 8 | aorta |
| 2 | right kidney | 9 | inferior vena cava |
| 3 | left kidney | 10 | portal and splenic veins |
| 4 | gallbladder | 11 | pancreas |
| 5 | esophagus | 12 | right adrenal gland |
| 6 | liver | 13 | left adrenal gland |

`run` returns `{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}`. The
mask artifact is a label map on the input grid with the 14 classes above; `details` holds the
labels present, shapes, sliding-window settings, MLX device, peak memory and timings.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | The input is invalid |
| `AssetNotReadyError` | Weights are missing or mismatched |
| `ModelExecutionError` | Inference fails |
| `MissingDependencyError` | The host is unsupported or Metal is unavailable |

### Limits

- Voxels must be finite and representable in float32.
- Meter and micron headers are converted to millimeters, and unspecified units are read as millimeters.
- The image is rejected when its qform and sform headers make ITK and NiBabel disagree on the affine.
- MLX fixes TF32 for the process lifetime, so after a `tf32` run, `source-fp32` and `fast-fp16` are refused in that process.

### Python API

```python
from pathlib import Path

import numpy as np
from swin_unetr_mlx import forward_patch, load_network

network = load_network(Path("swinunetr.safetensors"))
logits = forward_patch(network, np.zeros((1, 1, 96, 96, 96), dtype=np.float32))
```

- `forward_patch(network, values)` takes finite float32 `(B, 1, 96, 96, 96)`
  windows and returns raw `(B, 14, 96, 96, 96)` logits. To prepare windows as
  `run` does, reorient the CT to RAS, resample to 1.5 × 1.5 × 2 mm, clip to
  −175 through 250 HU and scale to `[0, 1]`. The caller handles stitching,
  softmax and restoration to the source grid.
- `SwinUNETR(weights, mx=mx)` runs on MLX arrays directly.
- Both default to `merging_profile="monai-1.4"`, the released bundle's repeated
  patch-merging phases; pass `merging_profile="monai-1.6"` to compare with MONAI 1.6.
- `load_network` checks names, shapes, dtypes, finite values and position-index ranges,
  and raises `AssetNotReadyError` when the weights do not match.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `swin-unetr` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor swin-unetr
medmlx describe swin-unetr
```

Check `outputs/cli-abdomen/mask.nii.gz` against the input CT using the BTCV labels above.

```sh
medmlx run swin-unetr image_path=ct.nii.gz output_dir=outputs/cli-abdomen
```

## License

[Apache-2.0](https://github.com/MedMLX/swin-unetr-mlx/blob/v0.5.1/LICENSE). See [third-party notices](https://github.com/MedMLX/swin-unetr-mlx/blob/v0.5.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
