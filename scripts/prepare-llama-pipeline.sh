#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
src=${LLAMA_CPP_SOURCE:?set LLAMA_CPP_SOURCE to the pinned llama.cpp source}
dst=${1:-$root/.cache/llama.cpp}

rm -rf "$dst"
cp -a "$src" "$dst"
chmod -R u+w "$dst"
patch -p1 -d "$dst" < "$root/patches/llama-pipeline.patch"
echo "$dst"
