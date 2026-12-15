"""HCC-TACE source inputs used by the SwinUNETR parity tests."""

import os
from pathlib import Path

import numpy as np
import pytest
from medmlx_core.volumes import read_volume

from swin_unetr_mlx._arrays import Float32Array


def network_input() -> Float32Array:
    """Crop HCC_063 contrast CT and scale the bundle's HU interval to [0, 1]."""
    default = Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    path = Path(os.environ.get("MEDMLX_TEST_CT", str(default))).expanduser()
    if not path.is_file():
        pytest.skip(f"Missing external test CT (set MEDMLX_TEST_CT): {path}")
    ct = read_volume(path).data[100:196, 180:276, 2:98]
    if ct.shape != (96, 96, 96):
        raise ValueError("HCC-TACE CT does not cover the reference crop")
    return np.clip((ct + np.float32(175)) / np.float32(425), 0, 1)[None, None]
