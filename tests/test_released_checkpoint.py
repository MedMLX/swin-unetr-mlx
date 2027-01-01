"""Released-source parity and relative-position-index checkpoint admission."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError
from reference_data import seeded_native_weights

from swin_unetr_mlx import forward_patch, load_network

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime


def test_converted_model_matches_independent_source(
    request: pytest.FixtureRequest
) -> None:
    """Compare an explicitly supplied checkpoint with independent source logits."""
    checkpoint = os.environ.get("MODEL_WEIGHTS")
    reference = os.environ.get("MODEL_SOURCE_OUTPUT")
    input_path = os.environ.get("MODEL_NETWORK_INPUT")
    if checkpoint is None or reference is None or input_path is None:
        pytest.skip("Set MODEL_WEIGHTS, MODEL_NETWORK_INPUT and MODEL_SOURCE_OUTPUT")
    request.getfixturevalue("mx")
    network = load_network(Path(checkpoint))
    values = np.load(input_path, allow_pickle=False)
    assert values.shape == (1, 1, 96, 96, 96)
    actual = forward_patch(network, values)
    expected = np.load(Path(reference) / "logits.npy", allow_pickle=False)
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))


def test_converted_checkpoint_rejects_out_of_range_position_index(
    tmp_path: Path, mx: MlxRuntime
) -> None:
    """Reject checkpoints whose relative_position_index exceeds the 13^3 bias table."""
    weights = {name: mx.array(value) for name, value in seeded_native_weights(3).items()}
    name = next(key for key in weights if key.endswith("relative_position_index"))
    weights[name] = mx.full(weights[name].shape, 13**3, dtype=mx.int32)
    destination = tmp_path / "invalid.safetensors"
    mx.save_safetensors(str(destination), weights)
    with pytest.raises(AssetNotReadyError):
        load_network(destination)
