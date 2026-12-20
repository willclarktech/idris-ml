#!/usr/bin/env python3
"""Elaboration budget gate.

Reads the logs of `idris2 --timing 1 --build` and fails when a module took
longer than the budget to elaborate, naming each such module and its time.

Usage: check-elab-budget.py <budget-seconds> <log>...
"""

import re
import sys
from pathlib import Path

BUILDING_LINE = re.compile(r"^\s*\d+/\d+:\s+Building\s+(\S+)\s")
TIMING_LINE = re.compile(r"^TIMING\s+\+\s+Elaborating\s+\S+:\s+([0-9.]+)(ms|s)\s*$")


def module_times(log_text: str) -> dict[str, float]:
    """Seconds per module: each `Elaborating` line belongs to the `Building <module>` before it."""
    times: dict[str, float] = {}
    module = ""
    for line in log_text.splitlines():
        building = BUILDING_LINE.match(line)
        if building:
            module = building.group(1)
            continue
        timing = TIMING_LINE.match(line)
        if timing and module:
            seconds = float(timing.group(1))
            times[module] = seconds / 1000 if timing.group(2) == "ms" else seconds
    return times


def over_budget(times: dict[str, float], budget: float) -> list[tuple[str, float]]:
    """Modules over the budget, slowest first."""
    return sorted(
        ((module, seconds) for module, seconds in times.items() if seconds > budget),
        key=lambda item: item[1],
        reverse=True,
    )


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    budget = float(argv[1])
    times: dict[str, float] = {}
    for log in argv[2:]:
        times.update(module_times(Path(log).read_text()))
    if not times:
        print("check-elab-budget: no `Elaborating` timing lines in the logs", file=sys.stderr)
        return 1
    offenders = over_budget(times, budget)
    for module, seconds in offenders:
        print(
            f"check-elab-budget: {module} took {seconds:.1f} s, over the {budget:g} s budget",
            file=sys.stderr,
        )
    slowest = max(times.items(), key=lambda item: item[1])
    if offenders:
        return 1
    print(
        f"check-elab-budget: {len(times)} modules, "
        f"slowest {slowest[0]} at {slowest[1]:.1f} s, budget {budget:g} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
