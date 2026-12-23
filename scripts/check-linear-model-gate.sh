#!/usr/bin/env bash
# Verifies the linear-model gate: reusing a model handle after it has been
# consumed (by `evalL` / `freezeL`) must be a COMPILE-TIME linearity error —
# the typed defence against the "freeze/eval a model, then reuse the stale
# handle to train (silent no-op)" bug class.
#
# Two halves:
#   * NEG (Test/neg/ReuseAfterFreeze.idr) MUST NOT compile, and must fail
#     with a *linearity* error (so an unrelated regression doesn't pass the
#     gate). v0.8's message is "There are N uses of linear name …" or
#     "… is not accessible in this context".
#   * POS (Test/pos/SingleUseCompiles.idr) MUST compile — proving the neg
#     test fails for the right reason, not because the whole `ModuleL`/`evalL`
#     surface is broken.
#
# Run from the repo root via `make test-integration-typegate-linear-model`,
# after `make install` (so idris-ml + linear are in IDRIS2_PACKAGE_PATH).

set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NEG_FILE="$REPO_ROOT/packages/idris-ml/src/Test/neg/ReuseAfterFreeze.idr"
POS_FILE="$REPO_ROOT/packages/idris-ml/src/Test/pos/SingleUseCompiles.idr"
IDRIS_LOCAL="${IDRIS2_LOCAL:-$REPO_ROOT/.idris2}"

# Single compiler: pack's idris2 (matches the .ttc the build installed).
# IDRIS2 is exported by the Makefile; fall back to pack/PATH when run
# standalone. PACK_PKG_PATH adds the collection libs (elab-util, contrib,
# linear, ...) the local prefix alone doesn't carry.
IDRIS2="${IDRIS2:-$(pack app-path idris2 2>/dev/null || command -v idris2)}"
PACK_PKG_PATH="$(pack package-path 2>/dev/null || true)"

for f in "$NEG_FILE" "$POS_FILE"; do
	if [ ! -f "$f" ]; then
		echo "FAIL: gate test file missing at $f" >&2
		exit 1
	fi
done

if [ ! -d "$IDRIS_LOCAL" ]; then
	echo "FAIL: $IDRIS_LOCAL not found — run 'make install' first (sets IDRIS2_LOCAL)" >&2
	exit 1
fi

PKG_PATH="$IDRIS_LOCAL/idris2-0.8.0${PACK_PKG_PATH:+:$PACK_PKG_PATH}"

check() { # <file>  -> echoes idris2 output, returns idris2 exit code
	local f="$1"
	( cd "$(dirname "$f")" && \
		IDRIS2_PACKAGE_PATH="$PKG_PATH" \
			"$IDRIS2" --check "$(basename "$f")" -p idris-ml -p idris-ml-tape -p idris-random -p linear -p contrib 2>&1 )
}

# ---- NEG: must fail, with a linearity error ----
NEG_OUT="$(check "$NEG_FILE")"
NEG_RC=$?

if [ "$NEG_RC" -eq 0 ]; then
	echo "FAIL: negative test compiled cleanly — the linear-model gate is" >&2
	echo "      broken. A consumed model handle can be reused; the 'stale" >&2
	echo "      model alias silently no-ops training' bug class is no longer" >&2
	echo "      caught." >&2
	echo "" >&2
	echo "--- idris2 output (neg) ---" >&2
	echo "$NEG_OUT" >&2
	exit 1
fi

# Strip echoed source-context lines (` NN | ...`) before grepping — the
# fixture's comments quote the expected error text, so grepping the raw
# output would let a wrong-reason failure pass the gate.
NEG_ERRS="$(echo "$NEG_OUT" | grep -Ev '^[[:space:]]*[0-9]+ \|')"
if ! echo "$NEG_ERRS" | grep -Eq "uses of linear name|not accessible in this context|linearly bounded"; then
	echo "FAIL: negative test errored, but not with a linearity error —" >&2
	echo "      the gate may have regressed to a different failure mode." >&2
	echo "" >&2
	echo "--- idris2 output (neg) ---" >&2
	echo "$NEG_OUT" >&2
	exit 1
fi

# ---- POS: must compile ----
POS_OUT="$(check "$POS_FILE")"
POS_RC=$?

if [ "$POS_RC" -ne 0 ]; then
	echo "FAIL: positive test did NOT compile — the neg test can't be" >&2
	echo "      trusted to fail for the right reason (the ModuleL/evalL" >&2
	echo "      surface itself may be broken)." >&2
	echo "" >&2
	echo "--- idris2 output (pos) ---" >&2
	echo "$POS_OUT" >&2
	exit 1
fi

echo "PASS: linear-model gate rejects reuse-after-consume (neg), accepts single-use (pos)"
exit 0
