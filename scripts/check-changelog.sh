#!/usr/bin/env bash
# A change under packages/ adds a knope change file under .changeset/.
# A release branch is the exception: `knope release` deletes the change files
# and edits only the `version = ...` lines of .ipkg files and CHANGELOG.md files.
#
# Usage: check-changelog.sh [base-ref]   (default origin/main)

set -euo pipefail
IFS=$'\n\t'

base="${1:-origin/main}"

changed="$(git diff --name-only "$base"... -- packages/)"
if [ -z "$changed" ]; then
	echo "check-changelog: no change under packages/, no change file needed"
	exit 0
fi

if git diff --name-only --diff-filter=A "$base"... -- .changeset/ | grep --quiet '\.md$'; then
	echo "check-changelog: change file present"
	exit 0
fi

is_release_edit() {
	local path="$1"
	case "$path" in
	*/CHANGELOG.md) return 0 ;;
	*.ipkg)
		local edits
		edits="$(git diff --unified=0 "$base"... -- "$path" | grep --extended-regexp '^[+-]' | grep --invert-match --extended-regexp '^(\+\+\+|---)' || true)"
		[ -n "$edits" ] && ! printf '%s\n' "$edits" | grep --invert-match --quiet --extended-regexp '^[+-]version[[:space:]]*='
		;;
	*) return 1 ;;
	esac
}

removed_change_file=false
if git diff --name-only --diff-filter=D "$base"... -- .changeset/ | grep --quiet '\.md$'; then
	removed_change_file=true
fi

if [ "$removed_change_file" = true ]; then
	release=true
	while IFS= read -r path; do
		if ! is_release_edit "$path"; then
			release=false
			break
		fi
	done <<<"$changed"
	if [ "$release" = true ]; then
		echo "check-changelog: release branch (version lines and changelogs only), no change file needed"
		exit 0
	fi
fi

echo "check-changelog: packages/ changed but no change file was added under .changeset/; run 'knope document-change'" >&2
exit 1
