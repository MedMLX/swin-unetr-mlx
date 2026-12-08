"""Run Z3 formal invariant proofs for geometry and Swin network indexing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        ("geometry.smt2", ["unsat"] * 7),
        ("swin_network.smt2", ["unsat"] * 10),
    ],
)
def test_z3_proofs(file: str, expected: list[str]) -> None:
    """Refute every geometry and Swin network invariant violation with Z3."""
    executable = shutil.which("z3")
    if executable is None:
        pytest.skip("install Z3 to run the formal proofs")
    output = subprocess.run(
        [executable, str(Path(__file__).with_name(file))],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout
    results = [line for line in output.splitlines() if line in {"unsat", "sat", "unknown"}]
    assert results == expected, output
