#!/usr/bin/env python3
"""Library totality gate.

Every library module (each Idris package's `src/` except `Test.*` modules
and the modules an ipkg names as an executable's `main`) must declare
`%default total`, must declare no other `%default`, and must not mark any
function `partial`. A module without the line defaults to `covering`, and a
later `%default covering` or `%default partial` switches totality off for
the rest of the file, so partiality creeps in without anyone choosing it.

Packages are found as `packages/*/src`, so a new package is checked from
the moment it exists; only those in EXCLUDED_PACKAGES are skipped.

Usage: check-library-totality.py [repo-root]
Exits 1 and names each offending module (and each offending line).
"""

import re
import sys
from pathlib import Path

EXCLUDED_PACKAGES = {
    "idris-ml-examples": (
        "example programs, not a library; each declares `%default partial` for its `main`"
    ),
}

DEFAULT_TOTAL = re.compile(r"^%default\s+total\s*$")
ANY_DEFAULT = re.compile(r"^\s*%default\b")
MODIFIERS = r"(?:public|export|private|total|covering|partial)"
PARTIAL = re.compile(rf"^\s*(?:{MODIFIERS}\s+)*partial\b")
EXECUTABLE_MAIN = re.compile(r"^\s*main\s*=\s*([\w.]+)\s*$", re.MULTILINE)


def executable_mains(package_dir: Path) -> set[Path]:
    mains: set[Path] = set()
    for ipkg in package_dir.glob("*.ipkg"):
        for module in EXECUTABLE_MAIN.findall(ipkg.read_text(encoding="utf-8")):
            mains.add(Path(*module.split(".")).with_suffix(".idr"))
    return mains


def is_library_module(relative: Path, mains: set[Path]) -> bool:
    return relative.parts[0] != "Test" and relative not in mains


def strip_line_comment(line: str) -> str:
    return line.split("--", 1)[0]


def problems(path: Path, shown: Path) -> list[str]:
    found: list[str] = []
    declares_total = False
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = strip_line_comment(raw)
        if DEFAULT_TOTAL.match(line.strip()):
            declares_total = True
        elif ANY_DEFAULT.match(line):
            found.append(f"{shown}:{number}: `{line.strip()}` switches off `%default total`")
        if PARTIAL.match(line):
            found.append(f"{shown}:{number}: library function marked `partial`")
    if not declares_total:
        found.insert(0, f"{shown}: missing `%default total`")
    return found


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    found: list[str] = []
    checked = 0
    for source_dir in sorted((root / "packages").glob("*/src")):
        package_dir = source_dir.parent
        if package_dir.name in EXCLUDED_PACKAGES:
            continue
        mains = executable_mains(package_dir)
        for path in sorted(source_dir.rglob("*.idr")):
            if is_library_module(path.relative_to(source_dir), mains):
                checked += 1
                found.extend(problems(path, path.relative_to(root)))
    if found:
        print("\n".join(found), file=sys.stderr)
        print(f"FAIL: {len(found)} totality problem(s) in library modules", file=sys.stderr)
        return 1
    print(f"library totality OK ({checked} modules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
