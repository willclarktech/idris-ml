#!/usr/bin/env bash
# The `preinstall` hook of each library package. Builds the package's
# shared library with the repository's make and copies it into the
# package's ./lib, which pack copies into the installed package.
#
# Usage, from the package's directory, where idris2 runs the hook:
#   bash ../../scripts/pack-preinstall.sh core|tape|torch|mlx
# `core` is libidrisml (package idris-ml); a backend name is
# libidrisml_<backend> (package idris-ml-<backend>).
#
# The torch and mlx hooks ask make first whether it finds libtorch or MLX
# (mk/backends.mk, LIBTORCH_DETECTED and MLX_DETECTED). Where it finds none,
# the hook says what it looked for and how to install it, and exits 0, so the
# package installs with no library in lib/ and `loadTorch` / `loadMlx` give
# a program `Nothing`. Where it finds one, a failed build fails the hook.
#
# Under make, IDRIS_ML_PREINSTALL=skip (mk/config.mk) makes it do nothing:
# make builds and copies the libraries itself. A package pack installed
# then has no lib/, so `pack remove` it before installing it outside make.
set -euo pipefail
IFS=$'\n\t'

library="${1:-}"
if [ "${IDRIS_ML_PREINSTALL:-}" = skip ]; then
	echo "pack-preinstall: IDRIS_ML_PREINSTALL=skip, so $library is not built here (make builds and copies it)"
	exit 0
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
case "$library" in
core) settings=(BACKEND= BUILD=build/core) variable=LIB ;;
tape | torch | mlx) settings=("BACKEND=$library") variable=BACKEND_LIBS ;;
*)
	echo "pack-preinstall: unknown library '$library'; expected core, tape, torch or mlx" >&2
	exit 2
	;;
esac

missing() { # <package> <what was looked for> <how to install it>
	printf '%s\n' \
		"pack-preinstall: $1 is installed without its C library, because $2." \
		"  To use it, $3," \
		"  then install $1 again: pack remove $1 && pack install $1" >&2
	# A library an earlier install left would be installed in its place.
	rm -f lib/libidrisml_"$library".*
	exit 0
}

detected() { # <make variable>
	make --no-print-directory --silent --directory="$root" BACKEND= "print-$1"
}

case "$library" in
torch)
	if [ -z "$(detected LIBTORCH_DETECTED)" ]; then
		missing idris-ml-torch \
			"no libtorch was found in LIBTORCH_PATH, in \`pkg-config --variable=prefix torch\`, or in a Python torch install (python3, or packages/pytorch/.venv)" \
			"install libtorch: \`pip install torch\` on Linux or macOS, or unpack libtorch from pytorch.org and set LIBTORCH_PATH to its directory"
	fi
	;;
mlx)
	if [ "$(uname)" != Darwin ]; then
		missing idris-ml-mlx "MLX runs only on macOS" "build on macOS with MLX installed (\`pip install mlx\`)"
	fi
	if [ -z "$(detected MLX_DETECTED)" ]; then
		missing idris-ml-mlx \
			"no MLX with its Metal kernels (include/mlx/mlx.h and lib/mlx.metallib) was found in MLX_SITE, packages/pytorch/.venv, the uv cache or a python3 mlx install" \
			"install MLX: \`pip install mlx\`, or set MLX_SITE to an mlx directory that holds both"
	fi
	;;
esac

built="$(make --no-print-directory --silent --directory="$root" "${settings[@]}" "print-$variable")"
make --no-print-directory --directory="$root" "${settings[@]}" "$built"
mkdir -p lib
cp "$root/$built" lib/
echo "pack-preinstall: $(basename "$built") copied into $(pwd)/lib"
