#!/usr/bin/env python3
"""Tests for the backend symbol gate, against small libraries built
from the sources in `fixtures/backend-symbols/`.

Run via:
    python3 scripts/tests/test_check_backend_symbols.py
    make test-integration-lint-backend-symbols   # runs this before the real check
    make test-integration-py-scripts             # pytest collects this
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-backend-symbols.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "backend-symbols"
BINDINGS = FIXTURES / "bindings"


def compile_object(directory: Path, source: str) -> Path:
    output = directory / f"{source}.o"
    subprocess.run(
        ["cc", "-fPIC", "-c", "-o", str(output), str(FIXTURES / f"{source}.c")],
        check=True,
    )
    return output


def link_library(directory: Path, name: str, sources: list[str]) -> Path:
    objects = [str(compile_object(directory, source)) for source in sources]
    output = directory / f"lib{name}.so"
    subprocess.run(["cc", "-shared", "-o", str(output), *objects], check=True)
    return output


def run_gate(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def test_passes_a_core_library_beside_a_suffixed_backend_library() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = link_library(directory, "core", ["core"])
        alpha = link_library(directory, "alpha", ["alpha"])
        result = run_gate(
            [
                "--core-object",
                str(directory / "core.o"),
                f"{core}=core",
                f"{alpha}=alpha",
            ]
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith("backend symbols OK (2 libraries"), result


def test_passes_one_library_holding_the_core_and_a_backend() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        combined = link_library(directory, "combined", ["core", "alpha"])
        result = run_gate(["--core-object", str(directory / "core.o"), f"{combined}=core,alpha"])
        assert result.returncode == 0, result.stderr


def test_rejects_a_library_exporting_a_name_without_its_backend_suffix() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        alpha = link_library(directory, "alpha", ["alpha", "internal"])
        result = run_gate([f"{alpha}=alpha"])
        assert result.returncode == 1, result
        assert f"{alpha} exports symbols outside *_alpha, *_alpha_streamed: 1" in result.stderr
        assert "  make_tensor" in result.stderr.splitlines(), result.stderr


def test_rejects_a_core_name_in_a_library_not_holding_the_core() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        alpha = link_library(directory, "alpha", ["alpha", "core"])
        result = run_gate(["--core-object", str(directory / "core.o"), f"{alpha}=alpha"])
        assert result.returncode == 1, result
        assert "  core_helper" in result.stderr.splitlines(), result.stderr


def test_rejects_a_pair_of_libraries_exporting_one_name() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        first = link_library(directory, "alpha", ["alpha"])
        second = link_library(directory, "alpha_again", ["alpha"])
        result = run_gate([f"{first}=alpha", f"{second}=alpha"])
        assert result.returncode == 1, result
        assert f"{first} and {second} both export: 1" in result.stderr
        assert "  op_alpha" in result.stderr.splitlines(), result.stderr


def test_passes_a_library_exporting_every_name_its_bindings_call() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        alpha = link_library(directory, "alpha", ["alpha", "alpha_streamed"])
        result = run_gate(["--bindings", str(BINDINGS), f"{alpha}=alpha"])
        assert result.returncode == 0, result.stderr


def test_rejects_a_library_missing_a_streamed_name_its_bindings_call() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        alpha = link_library(directory, "alpha", ["alpha"])
        result = run_gate(["--bindings", str(BINDINGS), f"{alpha}=alpha"])
        assert result.returncode == 1, result
        assert f"{alpha} lacks symbols its bindings call: 1" in result.stderr, result.stderr
        assert "  op_alpha_streamed" in result.stderr.splitlines(), result.stderr


def test_ignores_bindings_of_a_backend_the_library_does_not_hold() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        alpha = link_library(directory, "alpha", ["alpha", "alpha_streamed"])
        result = run_gate(["--bindings", str(BINDINGS), f"{alpha}=alpha"])
        assert "op_beta" not in result.stderr, result.stderr


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("check-backend-symbols tests OK")
