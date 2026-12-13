#!/usr/bin/env python3
"""Tests for the library totality gate, against the trees in
`fixtures/library-totality/`, each a minimal repository root.

Run via:
    python3 scripts/tests/test_check_library_totality.py
    make lint-idris-total               # runs this before the real check
    make test-integration-py-scripts   # pytest collects this
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-library-totality.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "library-totality"


def run(case: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(FIXTURES / case)],
        capture_output=True,
        text=True,
        check=False,
    )


def assert_fails_with(case: str, expected: str) -> None:
    result = run(case)
    assert result.returncode == 1, result
    assert expected in result.stderr.splitlines(), result.stderr


def test_passes_skipping_tests_executable_mains_and_excluded_packages() -> None:
    result = run("passing")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "library totality OK (1 modules)", result.stdout


def test_fails_on_module_without_default_total_in_unlisted_package() -> None:
    assert_fails_with(
        "missing-default",
        "packages/new-package/src/New/Module.idr: missing `%default total`",
    )


def test_fails_on_export_partial() -> None:
    assert_fails_with(
        "partial-function",
        "packages/lib-a/src/Lib/Loop.idr:5: library function marked `partial`",
    )


def test_fails_on_private_partial() -> None:
    assert_fails_with(
        "private-partial",
        "packages/lib-a/src/Lib/Loop.idr:5: library function marked `partial`",
    )


def test_fails_on_later_default_covering() -> None:
    assert_fails_with(
        "default-switched",
        "packages/lib-a/src/Lib/Loop.idr:9: `%default covering` switches off `%default total`",
    )


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("check-library-totality tests OK")
