#!/usr/bin/env python3
"""Tests for mapping `torch.__config__.show()` text to a perf-log `blas` value.

Fixtures under scripts/tests/fixtures/torch-config/ are named `<build>--<expected blas>.txt`.

Run via:
    python3 scripts/tests/test_perf_log_torch_blas.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from mltools.perf_log import torch_blas  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "torch-config"


def test_every_fixture_maps_to_its_expected_value() -> None:
    fixtures = sorted(FIXTURES.glob("*.txt"))
    assert fixtures, "no fixtures"
    for path in fixtures:
        expected = path.stem.split("--", 1)[1]
        got = torch_blas(path.read_text())
        assert got == (None if expected == "none" else expected), (path.name, got)


def test_text_without_blas_line_gives_none() -> None:
    assert torch_blas("PyTorch built with:\n  - GCC 11.2\n") is None
    assert torch_blas("") is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
