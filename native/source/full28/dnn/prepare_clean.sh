#!/bin/bash
# Snapshot the pinned, macOS-patched sources without the old build or installation.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
w="$(cd ../../.. && pwd)/build/cache/torch28-full"
b="$w/dnn"
base="${1:?usage: prepare_clean.sh DIRECTORY (a volume with about 10 GB free)}"
[[ -d "$base" && -w "$base" && ! -e "$b/clean" && ! -L "$b/clean" ]] || {
  echo 'Need a writable destination and an unused dnn/clean link. Use clean.sh for an existing build.' >&2
  exit 1
}
[[ $(git -C "$w/src" rev-parse HEAD) == ba56102387ef21a3b04b357e5b183d48f0afefc7 ]]
dest=$(mktemp -d "$base/LocalLLM-P26.XXXXXXXX")
ln -s "$(cd "$dest" && pwd -P)" "$b/clean"
mkdir "$dest/tmp" "$dest/src"
rsync -a --exclude='/build/' --exclude='/torch/lib/' --exclude='/torch/include/' \
  --exclude='/torch/bin/' --exclude='*.so' --exclude='__pycache__' --exclude='*.dylib' \
  --exclude='*.o' --exclude='*.a' --exclude='.git' "$w/src/" "$dest/src/"
mkdir -p "$dest/src/torch/lib"
cp -R "$w/src/torch/lib/libshm" "$w/src/torch/lib/libshm_windows" "$dest/src/torch/lib/"
echo "$dest"
