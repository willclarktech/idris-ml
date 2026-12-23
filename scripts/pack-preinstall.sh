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

built="$(make --no-print-directory --silent --directory="$root" "${settings[@]}" "print-$variable")"
make --no-print-directory --directory="$root" "${settings[@]}" "$built"
mkdir -p lib
cp "$root/$built" lib/
echo "pack-preinstall: $(basename "$built") copied into $(pwd)/lib"
