#!/usr/bin/env bash
# End-to-end check of the guarded backend loader.
#
# Runs the load-fallback program (packages/idris-ml/src/Test/e2e/
# LoadFallback.idr, which uses tape and torch) from a copy of its `_app`
# directory with `libidrisml_torch` deleted, and asserts that:
#   1. `main` starts: no library is loaded before it that could abort it,
#   2. the tape part runs and prints its value,
#   3. `loadTorch` returns `Nothing`, so the program says torch is
#      unavailable and exits 0.
# Where the build has a torch library, the uncut copy is run first and
# must print the torch value too.
#
# Usage: scripts/test-backend-load-fallback.sh <load-fallback-binary>
set -euo pipefail
IFS=$'\n\t'

BINARY="$1"
APP_DIRECTORY="${BINARY}_app"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/load-fallback.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

expect_line() { # <output> <line> <what it shows>
	if ! printf '%s\n' "$1" | grep --quiet --line-regexp --fixed-strings "$2"; then
		echo "FAIL: expected the line '$2' ($3); the program printed:" >&2
		printf '%s\n' "$1" >&2
		exit 1
	fi
}

run_copy() { # -> the program's stdout and stderr; fails the check on a non-zero exit
	local output
	if ! output="$("$COPY" 2>&1)"; then
		echo "FAIL: the program exited non-zero; it printed:" >&2
		printf '%s\n' "$output" >&2
		exit 1
	fi
	printf '%s\n' "$output"
}

cp "$BINARY" "$WORK/"
cp -R "$APP_DIRECTORY" "$WORK/"
COPY="$WORK/$(basename "$BINARY")"
APP_COPY="$WORK/$(basename "$APP_DIRECTORY")"
TORCH_LIBRARIES=("$APP_COPY"/libidrisml_torch.*)

if [ -e "${TORCH_LIBRARIES[0]}" ]; then
	echo "=== torch library present ==="
	OUTPUT="$(run_copy)"
	echo "$OUTPUT"
	expect_line "$OUTPUT" "tape 1.5" "the tape part ran"
	expect_line "$OUTPUT" "torch 2.0" "loadTorch opened the torch library"
	rm -f "${TORCH_LIBRARIES[@]}"
fi

echo "=== torch library deleted from the copied _app directory ==="
OUTPUT="$(run_copy)"
echo "$OUTPUT"
expect_line "$OUTPUT" "main started" "main ran: nothing aborted the program before it"
expect_line "$OUTPUT" "tape 1.5" "the tape part ran"
expect_line "$OUTPUT" "torch unavailable" "loadTorch returned Nothing"

echo "PASS: without libidrisml_torch the tape part runs and loadTorch returns Nothing"
