#!/usr/bin/env bash
# Build test for `$(BUILD)/.library-cache-stamp` in mk/config.mk: a fixture
# library installed the way `make install` installs idris-ml, and a fixture
# program built the way `make example-<name>` builds an example. An edit to a
# `where` body that leaves the library's interface unchanged must reach the
# program, and must not cost the program's own `.ttc`; a source edit hidden
# from mtimes, as in a tree restored from CI's cache, must reach it too.
#
# Usage: MAKE=make IDRIS2=idris2 scripts/test-ttc-invalidation.sh
# Run through `make test-integration-build-ttc-invalidation`.
set -euo pipefail
IFS=$'\n\t'

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

build="$work/build"
prefix="$work/prefix"
library="$work/fixture-lib"
program="$work/program"
mkdir -p "$library/src/Fixture" "$program/src/Program"

cat >"$library/fixture-lib.ipkg" <<'EOF'
package fixture-lib
sourcedir = "src"
modules = Fixture.Greeting, Fixture.Banner
EOF

cat >"$library/src/Fixture/Greeting.idr" <<'EOF'
module Fixture.Greeting

export
greeting : String -> String
greeting name = salute name
  where
    salute : String -> String
    salute who = "first " ++ who
EOF

cat >"$library/src/Fixture/Banner.idr" <<'EOF'
module Fixture.Banner

import Fixture.Greeting

export
banner : String
banner = greeting "banner"
EOF

cat >"$program/src/Program/Main.idr" <<'EOF'
module Program.Main

import Fixture.Banner
import Fixture.Greeting

main : IO ()
main = putStrLn (greeting "program" ++ " / " ++ banner)
EOF

library_sources="$library/src/Fixture/Greeting.idr $library/src/Fixture/Banner.idr"

rebuild() {
	"$MAKE" --no-print-directory --silent BUILD="$build" LIBRARY_SRCS="$library_sources" "$build/.library-cache-stamp" >/dev/null
	(cd "$library" && IDRIS2_PREFIX="$prefix" "$IDRIS2" --build-dir "$build/ttc-fixture-lib" --install fixture-lib.ipkg >/dev/null)
	IDRIS2_PACKAGE_PATH="$prefix/idris2-0.8.0${IDRIS2_PACKAGE_PATH:+:$IDRIS2_PACKAGE_PATH}" \
		"$IDRIS2" --build-dir "$build" --source-dir "$program/src" -p fixture-lib \
		-o program "$program/src/Program/Main.idr" >/dev/null
	"$build/exec/program"
}

expect_output() {
	local expected="$1" actual
	actual="$(rebuild)"
	if [ "$actual" != "$expected" ]; then
		echo "FAIL ($2): the program printed '$actual', expected '$expected'" >&2
		exit 1
	fi
}

program_ttc() {
	find "$build/ttc" -path '*/Program/Main.ttc'
}

expect_output "first program / first banner" "cold build"

marker="$work/after-cold-build"
sleep 1
touch "$marker"
sleep 1

sed -i.orig 's/"first "/"second "/' "$library/src/Fixture/Greeting.idr"
expect_output "second program / second banner" "where-body edit"
if [ "$(program_ttc)" -nt "$marker" ] || [ -z "$(program_ttc)" ]; then
	echo "FAIL (where-body edit): Program/Main.ttc was deleted or rebuilt, though no interface it imports changed" >&2
	exit 1
fi

sed -i.orig 's/"second "/"third "/' "$library/src/Fixture/Greeting.idr"
touch -t 200001010000 "$library/src/Fixture/Greeting.idr" "$library/src/Fixture/Banner.idr"
expect_output "third program / third banner" "edit hidden from mtimes"

echo "  test-integration-build-ttc-invalidation OK"
