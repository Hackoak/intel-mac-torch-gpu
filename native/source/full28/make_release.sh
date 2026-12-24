#!/bin/bash
# Create the GitHub release for one build as a draft:
#   native/source/full28/make_release.sh <build> [wheel]
# The release text is docs/releases/pytorch-cuda-<build>.md. With a wheel, the script checks the wheel's SHA-256
# against RELEASES.md, refuses a wheel in which any member names /Users/ or /Volumes/, and attaches the wheel and its
# checksum. Without one, it creates a notes-only release (builds 8-27, whose wheels are not distributed).
# The tag goes on RELEASE_TARGET (default HEAD), the commit that finished this build, which must already be on
# origin/main; HEAD must be clean. Only the newest build is marked Latest.
# Publishing a draft is a separate step: `gh release edit <tag> --draft=false`, or the GitHub web page.
set -euo pipefail
cd "$(dirname "$0")"
build="${1:?usage: make_release.sh BUILD [WHEEL]}"
wheel="${2:-}"
repo="Hackoak/intel-mac-torch-gpu"
tag="pytorch-cuda-$build"
top=$(git rev-parse --show-toplevel)
notes="$top/docs/releases/$tag.md"
[[ -f "$notes" ]] || { echo "missing release notes $notes" >&2; exit 1; }
title=$(head -1 "$notes" | sed 's/^# *//')
commit=$(git rev-parse "${RELEASE_TARGET:-HEAD}^{commit}")
[[ -z "$(git status --porcelain)" ]] || { echo "commit or discard local changes first" >&2; exit 1; }
git fetch -q origin main
git merge-base --is-ancestor "$commit" origin/main || { echo "push $commit to origin/main first" >&2; exit 1; }
newest=$(ls "$top/docs/releases" | sed -nE 's/^pytorch-cuda-([0-9]+)\.md$/\1/p' | sort -n | tail -1)
latest=--latest=false
[[ "$build" == "$newest" ]] && latest=--latest
scan=$(mktemp -d)
trap 'rm -rf "$scan"' EXIT
assets=()
if [[ -n "$wheel" ]]; then
  [[ -f "$wheel" && "$(basename "$wheel")" == "torch-2.8.0a0+gitba56102-${build}tinydnn-"*.whl ]]
  sha=$(shasum -a 256 "$wheel" | cut -c1-64)
  grep -q "| $build | \`$sha\` |" RELEASES.md || { echo "RELEASES.md does not record $sha for build $build" >&2; exit 1; }
  grep -q "$sha" "$notes" || { echo "$notes does not state the wheel's SHA-256" >&2; exit 1; }
  # Every member, not only the libraries: bdist_wheel adds the extensions, headers, CMake configs and .pyc files.
  python3 -I - "$wheel" <<'SCAN' || exit 1
import re, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
bad = [i.filename for i in z.infolist() if re.search(rb"/Users/|/Volumes/", z.read(i))]
if bad:
    sys.exit("the wheel contains build-machine paths:\n  " + "\n  ".join(bad))
SCAN
  echo "$sha  $(basename "$wheel")" > "$scan/$(basename "$wheel").sha256"
  assets=("$wheel" "$scan/$(basename "$wheel").sha256")
fi
# Drop the title line: GitHub shows the release name above the body.
tail -n +2 "$notes" > "$scan/notes.md"
gh release create "$tag" --repo "$repo" --target "$commit" --draft "$latest" --title "$title" \
  --notes-file "$scan/notes.md" ${assets[@]+"${assets[@]}"}
echo "Draft release $tag created on $repo"
