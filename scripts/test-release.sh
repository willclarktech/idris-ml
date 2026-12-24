#!/usr/bin/env bash
# Fixture run of scripts/release.sh against a throwaway bare repository as
# `public`, a stand-in for `gh` and an unsigned tag.

set -euo pipefail
IFS=$'\n\t'

script="$(cd "$(dirname "$0")" && pwd)/release.sh"
work="$(mktemp --directory)"
trap 'rm --recursive --force "$work"' EXIT

fail() {
	echo "FAIL: $1" >&2
	exit 1
}

git init --quiet --bare --initial-branch=main "$work/public.git"
git init --quiet --initial-branch=main "$work/clone"
cd "$work/clone"
git config user.email test@example.com
git config user.name test
git config commit.gpgsign false
git config tag.gpgsign false
git remote add public "$work/public.git"
mkdir --parents packages/idris-ml
printf 'package idris-ml\nversion = 1.2.3\n' >packages/idris-ml/idris-ml.ipkg
cat >CHANGELOG.md <<'CHANGES'
# Changelog

## 1.2.3 (2026-01-02)

### Fixes

#### the one thing

It was fixed.

## 1.2.2 (2026-01-01)

### Fixes

#### the older thing
CHANGES
git add --all
git commit --quiet --message release
git push --quiet public main
expected_commit="$(git rev-parse HEAD)"
printf 'local only\n' >local.txt
git add --all
git commit --quiet --message "not on public"

cat >"$work/gh" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$GH_ARGS"
STUB
chmod +x "$work/gh"
export GH_ARGS="$work/gh-args"
export RELEASE_GH="$work/gh"
export RELEASE_SIGN=no

bash "$script" publish >/dev/null 2>&1 && fail "publish succeeded with no tag"
[ ! -e "$GH_ARGS" ] || fail "gh ran with no tag"

cat >"$work/gpg" <<'STUB'
#!/usr/bin/env bash
case " $* " in
*" --verify "*) exit 1 ;;
esac
cat >/dev/null
printf '\n[GNUPG:] SIG_CREATED D 1 8 00 0 0\n' >&2
printf -- '-----BEGIN PGP SIGNATURE-----\n\nnot a signature\n-----END PGP SIGNATURE-----\n'
STUB
chmod +x "$work/gpg"
git config gpg.format openpgp
git config gpg.program "$work/gpg"
RELEASE_SIGN=yes bash "$script" tag >/dev/null 2>&1 && fail "tag succeeded when its check failed"
[ -z "$(git tag --list v1.2.3)" ] || fail "a failed check left the local tag"
[ -z "$(git -C "$work/public.git" tag --list v1.2.3)" ] || fail "a failed check pushed the tag"
git config --unset gpg.program

out="$(bash "$script" tag)"
grep --quiet --fixed-strings -- "1.2.3" <<<"$out" || fail "version not printed"
grep --quiet --fixed-strings -- "$expected_commit" <<<"$out" || fail "commit not printed"
[ "$(git -C "$work/public.git" rev-parse 'v1.2.3^{commit}')" = "$expected_commit" ] ||
	fail "tag on public is not at public/main"
[ "$(git tag --list --format='%(contents:subject)' v1.2.3)" = "Release idris-ml 1.2.3" ] ||
	fail "tag message"

bash "$script" tag >/dev/null 2>&1 && fail "second tag succeeded"

bash "$script" publish >/dev/null
notes="$(awk '$0 == "--notes" { getline; print; exit }' "$GH_ARGS")"
grep --quiet --fixed-strings -- "--verify-tag" "$GH_ARGS" || fail "no --verify-tag"
grep --quiet --fixed-strings -- "idris-ml 1.2.3" "$GH_ARGS" || fail "no title"
grep --quiet --fixed-strings -- "v1.2.3" "$GH_ARGS" || fail "no tag"
[ "$notes" = "### Fixes" ] || fail "notes do not start at the section body: $notes"
grep --quiet --fixed-strings -- "It was fixed." "$GH_ARGS" || fail "section body missing"
grep --quiet "1.2.2\|older thing\|^## " "$GH_ARGS" && fail "notes hold another section or a heading"

git switch --quiet --create empty "$expected_commit"
printf 'package idris-ml\n' >packages/idris-ml/idris-ml.ipkg
git commit --quiet --all --message "no version"
git push --quiet public empty:main --force
before="$(git tag --list | wc --lines)"
bash "$script" tag >/dev/null 2>&1 && fail "tag succeeded with an empty version"
bash "$script" publish >/dev/null 2>&1 && fail "publish succeeded with an empty version"
[ "$(git tag --list | wc --lines)" = "$before" ] || fail "an empty version changed the tags"

echo "ok: release"
