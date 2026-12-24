#!/usr/bin/env bash
# Fixture run of scripts/check-changelog.sh: a release-shaped diff passes,
# a code change with no change file fails.

set -euo pipefail
IFS=$'\n\t'

script="$(cd "$(dirname "$0")" && pwd)/check-changelog.sh"
work="$(mktemp --directory)"
trap 'rm --recursive --force "$work"' EXIT

cd "$work"
git init --quiet --initial-branch=main
git config user.email test@example.com
git config user.name test
git config commit.gpgsign false
mkdir --parents packages/lib/src .changeset
printf 'version = "0.1.0"\nmodules = A\n' >packages/lib/lib.ipkg
printf '# Changelog\n' >packages/lib/CHANGELOG.md
printf 'module A\n' >packages/lib/src/A.idr
printf -- '---\ndefault: patch\n---\n\n# x\n' >.changeset/x.md
git add --all
git commit --quiet --message base
git branch base

expect() {
	local want="$1" name="$2"
	local got=0
	bash "$script" base >/dev/null 2>&1 || got=$?
	if [ "$got" -ne "$want" ]; then
		echo "FAIL: $name: exit $got, wanted $want" >&2
		exit 1
	fi
	echo "ok: $name"
}

git checkout --quiet -b release
git rm --quiet .changeset/x.md
sed -i 's/^version = .*/version = "0.2.0"/' packages/lib/lib.ipkg
printf '## 0.2.0\n' >>packages/lib/CHANGELOG.md
git commit --quiet --all --message release
expect 0 "release-shaped diff passes"

printf 'module A\nf : Nat\n' >packages/lib/src/A.idr
git commit --quiet --all --message "code change"
expect 1 "release plus code change fails"

git checkout --quiet -b code base
printf 'module A\nf : Nat\n' >packages/lib/src/A.idr
git commit --quiet --all --message "code change"
expect 1 "code change without change file fails"

git checkout --quiet -b ipkg base
sed -i 's/^modules = .*/modules = B/' packages/lib/lib.ipkg
git rm --quiet .changeset/x.md
git commit --quiet --all --message "ipkg edit"
expect 1 "non-version ipkg edit fails"
