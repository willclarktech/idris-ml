#!/usr/bin/env bash
# Publish a release: `release.sh tag` signs and pushes v<version> at
# public/main; `release.sh publish` creates the GitHub release from that
# version's section of CHANGELOG.md. The version is the one in
# packages/idris-ml/idris-ml.ipkg at public/main.
#
# Environment: RELEASE_REMOTE (default public), RELEASE_GH (default gh),
# RELEASE_SIGN=no (unsigned tag, for the fixture test).

set -euo pipefail
IFS=$'\n\t'

remote="${RELEASE_REMOTE:-public}"
gh_command="${RELEASE_GH:-gh}"
sign="${RELEASE_SIGN:-yes}"
ipkg=packages/idris-ml/idris-ml.ipkg

die() {
	echo "release: $1" >&2
	exit 1
}

git fetch --quiet --tags "$remote" || die "cannot fetch $remote"
commit="$(git rev-parse --verify --quiet "$remote/main^{commit}")" || die "no $remote/main"
version="$(git show "$commit:$ipkg" | sed --quiet 's/^version = \(.*\)$/\1/p' | head --lines=1)"
[ -n "$version" ] || die "no version in $ipkg at $remote/main"
tag="v$version"

case "${1:-}" in
tag)
	git rev-parse --verify --quiet "refs/tags/$tag" >/dev/null && die "tag $tag already exists"
	echo "version $version at commit $commit"
	if [ "$sign" = yes ]; then
		git tag --sign --message "Release idris-ml $version" "$tag" "$commit"
		if ! git tag --verify "$tag"; then
			git tag --delete "$tag" >/dev/null
			die "tag $tag failed its check and was deleted"
		fi
	else
		git tag --annotate --message "Release idris-ml $version" "$tag" "$commit"
	fi
	git push "$remote" "refs/tags/$tag"
	;;
publish)
	git rev-parse --verify --quiet "refs/tags/$tag" >/dev/null || die "tag $tag does not exist; run make release-tag"
	notes="$(git show "$tag:CHANGELOG.md" | awk -v heading="## $version " '
		index($0, heading) == 1 { inside = 1; next }
		inside && /^## / { exit }
		inside { print }
	')"
	notes="$(printf '%s' "$notes" | sed --expression '/./,$!d' | sed --expression ':a;/^\n*$/{$d;N;ba;}')"
	[ -n "$notes" ] || die "section $version of CHANGELOG.md at $tag is empty"
	"$gh_command" release create "$tag" --verify-tag --repo "$(git remote get-url "$remote")" \
		--title "idris-ml $version" --notes "$notes"
	;;
*)
	die "usage: release.sh tag|publish"
	;;
esac
