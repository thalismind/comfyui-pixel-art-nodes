#!/bin/sh
# Create (or update) the GitHub release for one tag. Notes come from RELEASE_NOTES_<version>.md when that file exists,
# otherwise from the version's CHANGELOG.md section. Needs GH_TOKEN with contents: write.
#   .github/scripts/github_release.sh v0.3.0
# LATEST=false keeps the "Latest" badge where it is (used by the manual backfill workflow).
set -eu
tag="$1"
version="${tag#v}"
notes="${RUNNER_TEMP:-/tmp}/release-notes-$version.md"
latest="--latest=${LATEST:-true}"
if [ -f "RELEASE_NOTES_$version.md" ]; then
  cp "RELEASE_NOTES_$version.md" "$notes"
else
  python3 - "$version" > "$notes" <<'PY'
import re, sys
version = sys.argv[1]
text = open("CHANGELOG.md", encoding="utf-8").read()
match = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.S | re.M)
if not match:
    sys.exit(f"no CHANGELOG.md section for {version}")
print(match.group(1).strip())
PY
fi
if gh release view "$tag" >/dev/null 2>&1; then
  gh release edit "$tag" --title "$version" --notes-file "$notes" "$latest"
else
  gh release create "$tag" --verify-tag --title "$version" --notes-file "$notes" "$latest"
fi
