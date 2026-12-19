#!/usr/bin/env python3
"""Check what each built backend library exports.

Rule 1: every symbol a library defines is either suffixed with one of
the backends it is allowed to hold (`tensor_add_tape`) or, for a
library allowed to hold the core, defined by one of the core object
files given with `--core-object`.

Rule 2: no symbol is defined by two of the libraries given, since a
program that loads both gets whichever was loaded last.

Each library is given as `PATH=ALLOWED`, where ALLOWED is a
comma-separated list of backend names and `core`:

    scripts/check-backend-symbols.py \\
        --core-object build/x/log.o --core-object build/x/idx.o \\
        build/x/libidrisml.so=core,tape

Wrapped by `make test-integration-lint-backend-symbols`, which runs
`scripts/tests/test_check_backend_symbols.py` first.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CORE = "core"
REPORT_LIMIT = 20


@dataclass(frozen=True)
class Library:
    path: Path
    backends: tuple[str, ...]
    holds_core: bool


def parse_library(argument: str) -> Library:
    path, separator, allowed = argument.rpartition("=")
    if not separator or not path or not allowed:
        raise argparse.ArgumentTypeError(f"expected PATH=ALLOWED, got {argument!r}")
    names = tuple(name for name in allowed.split(",") if name)
    return Library(
        path=Path(path),
        backends=tuple(name for name in names if name != CORE),
        holds_core=CORE in names,
    )


def strip_mach_o_underscore(names: list[str]) -> list[str]:
    return [name.removeprefix("_") for name in names]


def nm_names(arguments: list[str]) -> set[str]:
    result = subprocess.run(["nm", *arguments], capture_output=True, text=True, check=True)
    names = [line.split()[-1] for line in result.stdout.splitlines() if line.strip()]
    if platform.system() == "Darwin":
        names = strip_mach_o_underscore(names)
    return set(names)


def exported_symbols(library: Path) -> set[str]:
    if platform.system() == "Darwin":
        return nm_names(["--extern-only", "--defined-only", str(library)])
    return nm_names(["--dynamic", "--defined-only", str(library)])


def object_symbols(objects: list[Path]) -> set[str]:
    if not objects:
        return set()
    return nm_names(["--extern-only", "--defined-only", *map(str, objects)])


def rule_one_violations(library: Library, exported: set[str], core_symbols: set[str]) -> list[str]:
    suffixes = tuple(f"_{backend}" for backend in library.backends)
    allowed_core = core_symbols if library.holds_core else set()
    return sorted(
        name for name in exported if not name.endswith(suffixes) and name not in allowed_core
    )


def report(heading: str, names: list[str]) -> None:
    print(f"{heading}: {len(names)}", file=sys.stderr)
    for name in names[:REPORT_LIMIT]:
        print(f"  {name}", file=sys.stderr)
    if len(names) > REPORT_LIMIT:
        print(f"  ... and {len(names) - REPORT_LIMIT} more", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check what each built backend library exports.")
    parser.add_argument(
        "--core-object",
        action="append",
        default=[],
        type=Path,
        help="an object file whose defined symbols a `core` library may export",
    )
    parser.add_argument("libraries", nargs="+", type=parse_library)
    arguments = parser.parse_args()
    core_objects: list[Path] = arguments.core_object
    libraries: list[Library] = arguments.libraries

    core_symbols = object_symbols(core_objects)
    exports = {library.path: exported_symbols(library.path) for library in libraries}
    failed = False

    for library in libraries:
        violations = rule_one_violations(library, exports[library.path], core_symbols)
        if violations:
            patterns = [f"*_{backend}" for backend in library.backends]
            if library.holds_core:
                patterns.append("the core files' symbols")
            report(f"{library.path} exports symbols outside {', '.join(patterns)}", violations)
            failed = True

    for index, first in enumerate(libraries):
        for second in libraries[index + 1 :]:
            shared = sorted(exports[first.path] & exports[second.path])
            if shared:
                report(f"{first.path} and {second.path} both export", shared)
                failed = True

    if failed:
        return 1
    total = sum(len(names) for names in exports.values())
    print(f"backend symbols OK ({len(libraries)} libraries, {total} symbols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
