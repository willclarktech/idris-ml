#!/usr/bin/env bash
# Build test for the backend packages: a program's backends are the
# packages its ipkg depends on.
#
# Two fixture programs under scripts/tests/fixtures/backend-packages/, each
# with `depends = idris-ml, idris-ml-tape` and nothing else:
#   1. tape-only builds, and runs on tape once the core and tape libraries
#      are copied beside it: it prints the value of a tape tensor and finds
#      tape among the devices its discovery candidates probe;
#   2. names-mlx names `MlxExecutor`, and must fail to elaborate because the
#      type is not in scope without idris-ml-mlx.
#
# Usage: IDRIS2=idris2 IDRIS2_LOCAL=<prefix> \
#   scripts/test-backend-package-fixtures.sh <libidrisml> <libidrisml_tape>
# Run through `make test-integration-build-backend-packages`, which installs
# the packages into IDRIS2_LOCAL first.
set -euo pipefail
IFS=$'\n\t'

CORE_LIBRARY="$1"
TAPE_LIBRARY="$2"
FIXTURES="$(cd "$(dirname "$0")" && pwd)/tests/fixtures/backend-packages"
PACK_PACKAGE_PATH="$(pack package-path 2>/dev/null || true)"
export IDRIS2_PACKAGE_PATH="$IDRIS2_LOCAL/idris2-0.8.0${PACK_PACKAGE_PATH:+:$PACK_PACKAGE_PATH}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/backend-packages.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

build() { # <fixture> -> the compiler's output; the exit status is the build's
	cp -R "$FIXTURES/$1" "$WORK/$1"
	(cd "$WORK/$1" && "$IDRIS2" --build "$1.ipkg" 2>&1)
}

fail() { # <message> <output>
	echo "FAIL: $1; the output was:" >&2
	printf '%s\n' "$2" >&2
	exit 1
}

if ! output="$(build tape-only)"; then
	fail "tape-only, which depends on idris-ml and idris-ml-tape alone, did not build" "$output"
fi
app="$WORK/tape-only/build/exec/tape-only_app"
cp "$CORE_LIBRARY" "$TAPE_LIBRARY" "$app/"
if ! output="$("$WORK/tape-only/build/exec/tape-only" 2>&1)"; then
	fail "tape-only exited non-zero" "$output"
fi
for line in 'tape 1.5' 'devices ["tape"]'; do
	if ! printf '%s\n' "$output" | grep --quiet --line-regexp --fixed-strings "$line"; then
		fail "tape-only did not print '$line'" "$output"
	fi
done
echo "PASS: tape-only builds against idris-ml and idris-ml-tape and runs on tape"

if output="$(build names-mlx)"; then
	fail "names-mlx built, so MlxExecutor is in scope without idris-ml-mlx" "$output"
fi
if ! printf '%s\n' "$output" | grep --quiet --fixed-strings "Undefined name MlxExecutor"; then
	fail "names-mlx failed to build, but not because MlxExecutor is undefined" "$output"
fi
echo "PASS: names-mlx fails to elaborate: MlxExecutor is not in scope without idris-ml-mlx"
