#!/usr/bin/env python3
"""Fixture tests for the elaboration budget gate (`scripts/check-elab-budget.py`).

Run via:
    python3 scripts/tests/test_check_elab_budget.py
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "check-elab-budget.py"

LOG = """\
 1/3: Building Gym.Rng (src/Gym/Rng.idr)
TIMING + Elaborating src/Gym/Rng.idr: 0.174s
 2/3: Building Example.Gpt (src/Example/Gpt.idr)
TIMING + Elaborating src/Example/Gpt.idr: 254.9s
 3/3: Building Gym.Space (src/Gym/Space.idr)
TIMING + Elaborating src/Gym/Space.idr: 250ms
"""


def run(budget: str, text: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "build.log"
        log.write_text(text)
        return subprocess.run(
            [sys.executable, str(SCRIPT), budget, str(log)],
            capture_output=True,
            text=True,
            check=False,
        )


class ElabBudget(unittest.TestCase):
    def test_module_over_budget_fails_naming_module_and_time(self) -> None:
        result = run("30", LOG)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Example.Gpt took 254.9 s", result.stderr)
        self.assertNotIn("Gym.Rng", result.stderr)

    def test_all_modules_within_budget_passes(self) -> None:
        result = run("300", LOG)
        self.assertEqual(result.returncode, 0)
        self.assertIn("slowest Example.Gpt", result.stdout)

    def test_log_without_timings_fails(self) -> None:
        self.assertEqual(run("30", "nothing here\n").returncode, 1)


if __name__ == "__main__":
    unittest.main()
