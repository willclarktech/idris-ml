#!/usr/bin/env bash
# End-to-end test of the library packages under pack: `pack install
# idris-ml idris-ml-tape` runs each package's preinstall hook, which builds
# its C library into the package's lib/, and pack installs that lib/ beside
# the package. Then a fixture program with `depends = idris-ml,
# idris-ml-tape` and the postbuild line from idris-ml-tape's README, built
# by pack alone, trains on tape. Last, with libtorch and MLX hidden, the
# torch and mlx packages install with no library, and a program depending on
# idris-ml-torch builds and gets Nothing from loadTorch; with LIBTORCH_PATH
# set and broken, the torch hook fails.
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

# Where libtorch and MLX are missing, as on the pack collection's CI machine,
# idris-ml-torch and idris-ml-mlx install with no library, and a program that
# depends on idris-ml-torch builds and gets Nothing from loadTorch. Each place
# make looks is hidden: the variables are unset, python3 and pkg-config are
# stand-ins that find nothing, and the venv and uv cache are empty paths.
mkdir -p "$WORK/hidden/bin" "$WORK/hidden/uv-cache"
for tool in python3 pkg-config; do
	printf '#!/bin/sh\nexit 1\n' >"$WORK/hidden/bin/$tool"
	chmod +x "$WORK/hidden/bin/$tool"
done
hidden() { # <command>...
	env -u LIBTORCH_PATH -u MLX_SITE PATH="$WORK/hidden/bin:$PATH" \
		PYTORCH_VENV="$WORK/hidden/venv" UV_CACHE_DIR="$WORK/hidden/uv-cache" "$@"
}

cd "$ROOT"
pack --no-prompt remove idris-ml-torch idris-ml-mlx >/dev/null 2>&1 || true
if ! output="$(hidden pack --no-prompt install idris-ml-torch idris-ml-mlx 2>&1)"; then
	fail "pack install idris-ml-torch idris-ml-mlx failed without libtorch and MLX" "$output"
fi
for package in idris-ml-torch idris-ml-mlx; do
	if ! printf '%s\n' "$output" | grep --quiet --fixed-strings "pack remove $package && pack install $package"; then
		fail "the $package hook did not say how to install it again" "$output"
	fi
done
IFS=: read -r -a library_dirs <<<"$(pack libs-path)"
for library in libidrisml_torch libidrisml_mlx; do
	if [ -n "$(find "${library_dirs[@]}" -maxdepth 1 -name "$library.*" 2>/dev/null)" ]; then
		fail "pack install left a $library with no libtorch or MLX to build it" "$(pack libs-path)"
	fi
done
echo "PASS: without libtorch and MLX, pack install idris-ml-torch idris-ml-mlx installs both, with no library"

cp -R "$ROOT/scripts/tests/fixtures/backend-packages/pack-no-torch" "$WORK/pack-no-torch"
cd "$WORK/pack-no-torch"
if output="$(hidden pack --no-prompt build pack-no-torch.ipkg 2>&1)"; then
	fail "pack-no-torch built although the README's postbuild line found no libidrisml_torch" "$output"
fi
if ! printf '%s\n' "$output" | grep --quiet --fixed-strings "pack remove idris-ml-torch && pack install idris-ml-torch"; then
	fail "pack-no-torch's postbuild line did not name idris-ml-torch and its install command" "$output"
fi
if ! output="$(./build/exec/pack-no-torch 2>&1)"; then
	fail "pack-no-torch, which type-checked and compiled, exited non-zero" "$output"
fi
if [ "$output" != "not loaded" ]; then
	fail "loadTorch did not give pack-no-torch Nothing" "$output"
fi
echo "PASS: pack-no-torch type-checks against idris-ml-torch, its postbuild line names the install command, and loadTorch gives it Nothing"

cd "$ROOT/packages/idris-ml-torch"
if output="$(LIBTORCH_PATH="$WORK/hidden/broken-libtorch" bash ../../scripts/pack-preinstall.sh torch 2>&1)"; then
	fail "the torch hook passed with LIBTORCH_PATH set to a directory that holds no libtorch" "$output"
fi
echo "PASS: the torch hook fails where LIBTORCH_PATH is set and the build fails"
