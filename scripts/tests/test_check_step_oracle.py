#!/usr/bin/env python3
"""Contract tests for how `scripts/check-step-oracle.py` judges an Idris run.

The Idris side of the oracle exits 0 once it has dumped its parameters after
one step. Any other exit is a failed run, whatever it printed: a replay
fixture too short for the step stops the example at the draw past its end,
and the example exits non-zero with the `ReplayError` on stderr.

Run via:
    python3 scripts/tests/test_check_step_oracle.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def load_oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_step_oracle", ROOT / "scripts" / "check-step-oracle.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHORT_REPLAY_STDERR = (
    "Fitting... [backend=tape]\n"
    "replay fixture /tmp/a2c-oracle.safetensors.replay: ran out of recorded choice draws\n"
)


def test_a_clean_exit_with_a_dump_stands() -> None:
    oracle = load_oracle()
    assert oracle.idris_run_failure(0, "IDRISML_ONE_STEP: wrote x\n", dumped=True) is None


def test_a_non_zero_exit_fails_the_run_even_with_a_dump() -> None:
    oracle = load_oracle()
    problem = oracle.idris_run_failure(2, SHORT_REPLAY_STDERR, dumped=True)
    assert problem is not None
    assert "status 2" in problem
    assert "ran out of recorded choice draws" in problem


def test_a_non_zero_exit_without_a_dump_fails_the_run() -> None:
    oracle = load_oracle()
    problem = oracle.idris_run_failure(2, SHORT_REPLAY_STDERR, dumped=False)
    assert problem is not None
    assert "status 2" in problem


def test_a_clean_exit_without_a_dump_fails_the_run() -> None:
    oracle = load_oracle()
    problem = oracle.idris_run_failure(0, "", dumped=False)
    assert problem is not None
    assert "did not dump" in problem


def main() -> int:
    tests = [
        test_a_clean_exit_with_a_dump_stands,
        test_a_non_zero_exit_fails_the_run_even_with_a_dump,
        test_a_non_zero_exit_without_a_dump_fails_the_run,
        test_a_clean_exit_without_a_dump_fails_the_run,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as error:
            failures += 1
            print(f"FAIL {test.__name__}: {error!r}")
        else:
            print(f"PASS {test.__name__}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
