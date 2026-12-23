#!/usr/bin/env bash
# End-to-end test of the library packages under pack: `pack install
# idris-ml idris-ml-tape` runs each package's preinstall hook, which builds
# its C library into the package's lib/, and pack installs that lib/ beside
# the package. Then a fixture program with `depends = idris-ml,
# idris-ml-tape` and the postbuild line from idris-ml-tape's README, built
# by pack alone, trains on tape.
#
# Usage: scripts/test-pack-install.sh, with pack on PATH. Run through
# `make test-integration-build-pack-install`.
set -euo pipefail
IFS=$'\n\t'

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIXTURE="$ROOT/scripts/tests/fixtures/backend-packages/pack-trains"
# Under the repository, so pack finds its pack.toml; build/ is ignored by git.
WORK="$ROOT/build/pack-install"
# make sets it to skip the hooks this test is about.
unset IDRIS_ML_PREINSTALL

fail() { # <message> <output>
	echo "FAIL: $1; the output was:" >&2
	printf '%s\n' "$2" >&2
	exit 1
}

rm -rf "$WORK"
mkdir -p "$WORK"
touch "$WORK/started"
cd "$ROOT"

# Removed first, so the install below runs the hooks even where an earlier
# pack build installed the packages; removing a package that is not
# installed is not an error worth stopping for.
pack --no-prompt remove idris-ml-tape idris-ml >/dev/null 2>&1 || true
if ! output="$(pack --no-prompt install idris-ml idris-ml-tape 2>&1)"; then
	fail "pack install idris-ml idris-ml-tape failed" "$output"
fi
IFS=: read -r -a library_dirs <<<"$(pack libs-path)"
for library in libidrisml libidrisml_tape; do
	if [ -z "$(find "${library_dirs[@]}" -maxdepth 1 -name "$library.*" -newer "$WORK/started" 2>/dev/null)" ]; then
		fail "pack install left no fresh $library in any installed lib/ directory" "$(pack libs-path)"
	fi
done
echo "PASS: pack install idris-ml idris-ml-tape installs libidrisml and libidrisml_tape"

cp -R "$FIXTURE" "$WORK/pack-trains"
cd "$WORK/pack-trains"
if ! output="$(pack --no-prompt build pack-trains.ipkg 2>&1)"; then
	fail "pack-trains, which depends on idris-ml and idris-ml-tape alone, did not build" "$output"
fi
if ! output="$(./build/exec/pack-trains 2>&1)"; then
	fail "pack-trains exited non-zero" "$output"
fi
if ! printf '%s\n' "$output" | grep --quiet --line-regexp --fixed-strings trained; then
	fail "pack-trains did not report a lower loss after training" "$output"
fi
echo "PASS: pack-trains, built by pack with the postbuild copy line, trains on tape"
