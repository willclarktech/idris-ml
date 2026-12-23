#!/usr/bin/env python3
"""Gate: each Idris package of idris-ml owns one module prefix.

Idris 2 has one flat module namespace across packages, so a module's name
is the only thing that says which package provides it, and two packages
defining one name cannot be imported together. Two rules, read from the
ipkgs' `modules` lists:

1. Every module a backend package (`idris-ml-<b>`) lists is
   `Ml.Executor.<B>` or starts with `Ml.Executor.<B>.`.
2. Every module the core package lists that sits under `Ml.Executor.` is
   under `Ml.Executor.Core`, so the core defines no module in any
   backend's prefix, including a backend not written yet.

Usage:
    scripts/check-module-prefix.py --core packages/idris-ml/idris-ml.ipkg \\
        --backend packages/idris-ml-tape/idris-ml-tape.ipkg ...
Wrapped by `make test-integration-lint-module-prefix`. Exit 1 on a
violation, naming each module and its package.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

BACKEND_PACKAGE = re.compile(r"^idris-ml-(?P<backend>[a-z]+)$")
CORE_EXECUTOR_PREFIX = "Ml.Executor.Core"
EXECUTOR_NAMESPACE = "Ml.Executor."


@dataclass(frozen=True)
class Ipkg:
    path: Path
    package: str
    modules: tuple[str, ...]


def strip_comment(line: str) -> str:
    return line.split("--", 1)[0]


FIELD = re.compile(r"^(?P<name>[a-z]+)\s*=\s*(?P<value>.*)$")
PACKAGE = re.compile(r"^package\s+(?P<name>\S+)\s*$")


def parse_ipkg(path: Path) -> Ipkg:
    """Reads the `package` name and the `modules` list. A field runs from its
    `name =` line, at column 0, to the next line at column 0."""
    package = ""
    modules: list[str] = []
    in_modules = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = strip_comment(raw)
        if line[:1].isalpha():
            field = FIELD.match(line)
            header = PACKAGE.match(line)
            in_modules = field is not None and field.group("name") == "modules"
            if header:
                package = header.group("name")
            line = field.group("value") if field and in_modules else ""
        if in_modules:
            modules.extend(name.strip() for name in line.split(",") if name.strip())
    if not package:
        raise ValueError(f"{path}: no `package` line")
    return Ipkg(path, package, tuple(modules))


def in_namespace(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def backend_prefix(ipkg: Ipkg) -> str:
    match = BACKEND_PACKAGE.match(ipkg.package)
    if not match:
        raise ValueError(f"{ipkg.path}: package {ipkg.package} is not named idris-ml-<backend>")
    return EXECUTOR_NAMESPACE + match.group("backend").capitalize()


def backend_violations(ipkg: Ipkg) -> list[str]:
    prefix = backend_prefix(ipkg)
    return [
        f"{ipkg.path}: {module} is outside {ipkg.package}'s prefix {prefix}"
        for module in ipkg.modules
        if not in_namespace(module, prefix)
    ]


def core_violations(ipkg: Ipkg) -> list[str]:
    return [
        f"{ipkg.path}: {module} is in a backend's prefix; {ipkg.package} owns only "
        f"{CORE_EXECUTOR_PREFIX} under {EXECUTOR_NAMESPACE.rstrip('.')}"
        for module in ipkg.modules
        if module.startswith(EXECUTOR_NAMESPACE) and not in_namespace(module, CORE_EXECUTOR_PREFIX)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Check each package's module prefix.")
    parser.add_argument("--core", required=True, type=Path, help="the core package's ipkg")
    parser.add_argument(
        "--backend",
        action="append",
        default=[],
        type=Path,
        help="a backend package's ipkg (idris-ml-<backend>)",
    )
    arguments = parser.parse_args()
    core_path: Path = arguments.core
    backend_paths: list[Path] = arguments.backend

    try:
        core = parse_ipkg(core_path)
        backends = [parse_ipkg(path) for path in backend_paths]
        violations = core_violations(core) + [
            violation for backend in backends for violation in backend_violations(backend)
        ]
    except ValueError as error:
        print(f"module-prefix: {error}", file=sys.stderr)
        return 1

    if violations:
        print(
            f"module-prefix: {len(violations)} module(s) outside their package's prefix",
            file=sys.stderr,
        )
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 1
    checked = len(core.modules) + sum(len(backend.modules) for backend in backends)
    print(
        f"module-prefix: {checked} modules in {1 + len(backends)} packages, "
        "each in its package's prefix"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
