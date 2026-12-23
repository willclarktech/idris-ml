#!/usr/bin/env python3
"""Tests for the module-prefix gate, against small ipkgs written per test.

Run via:
    python3 scripts/tests/test_check_module_prefix.py
    make test-integration-lint-module-prefix   # runs this before the real check
    make test-integration-py-scripts           # pytest collects this
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-module-prefix.py"

CORE_MODULES = ["Ml", "Ml.Executor", "Ml.Executor.Core", "Ml.Executor.Core.Load", "Ml.Tensor"]
TAPE_MODULES = ["Ml.Executor.Tape", "Ml.Executor.Tape.Core", "Ml.Executor.Tape.Simple"]


def write_ipkg(directory: Path, package: str, modules: list[str]) -> Path:
    path = directory / f"{package}.ipkg"
    listed = "\n        , ".join(modules)
    path.write_text(
        f"package {package}\nversion = 0.2.1\n\n-- a comment, Ml.Executor.Torch\n"
        f'sourcedir = "src"\n\ndepends = idris-ml\n\nmodules = {listed}\n',
        encoding="utf-8",
    )
    return path


def run_gate(core: Path, backends: list[Path]) -> subprocess.CompletedProcess[str]:
    arguments = [sys.executable, str(SCRIPT), "--core", str(core)]
    for backend in backends:
        arguments += ["--backend", str(backend)]
    return subprocess.run(arguments, capture_output=True, text=True, check=False)


def test_passes_packages_that_each_keep_to_their_prefix() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = write_ipkg(directory, "idris-ml", CORE_MODULES)
        tape = write_ipkg(directory, "idris-ml-tape", TAPE_MODULES)
        result = run_gate(core, [tape])
        assert result.returncode == 0, result.stderr
        assert "8 modules in 2 packages" in result.stdout, result.stdout


def test_rejects_a_backend_module_outside_the_backend_prefix() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = write_ipkg(directory, "idris-ml", CORE_MODULES)
        tape = write_ipkg(directory, "idris-ml-tape", [*TAPE_MODULES, "Ml.Simple.Tape"])
        result = run_gate(core, [tape])
        assert result.returncode == 1, result
        expected = "Ml.Simple.Tape is outside idris-ml-tape's prefix Ml.Executor.Tape"
        assert expected in result.stderr, result.stderr


def test_rejects_a_backend_module_that_only_shares_the_prefix_text() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = write_ipkg(directory, "idris-ml", CORE_MODULES)
        tape = write_ipkg(directory, "idris-ml-tape", [*TAPE_MODULES, "Ml.Executor.Taped"])
        result = run_gate(core, [tape])
        assert result.returncode == 1, result
        assert "Ml.Executor.Taped is outside" in result.stderr, result.stderr


def test_rejects_a_core_module_in_a_backend_prefix() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = write_ipkg(directory, "idris-ml", [*CORE_MODULES, "Ml.Executor.Torch.Core"])
        tape = write_ipkg(directory, "idris-ml-tape", TAPE_MODULES)
        result = run_gate(core, [tape])
        assert result.returncode == 1, result
        assert "Ml.Executor.Torch.Core is in a backend's prefix" in result.stderr, result.stderr


def test_rejects_a_core_module_in_the_prefix_of_a_backend_not_listed() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = write_ipkg(directory, "idris-ml", [*CORE_MODULES, "Ml.Executor.Rocm"])
        result = run_gate(core, [])
        assert result.returncode == 1, result
        assert "Ml.Executor.Rocm is in a backend's prefix" in result.stderr, result.stderr


def test_rejects_a_backend_package_not_named_for_a_backend() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        core = write_ipkg(directory, "idris-ml", CORE_MODULES)
        other = write_ipkg(directory, "tape-backend", TAPE_MODULES)
        result = run_gate(core, [other])
        assert result.returncode == 1, result
        expected = "package tape-backend is not named idris-ml-<backend>"
        assert expected in result.stderr, result.stderr


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("check-module-prefix tests OK")
