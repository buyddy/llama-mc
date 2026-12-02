#!/bin/sh
set -eu
[ "$#" -eq 2 ] || { echo "Usage: sh $0 ENGINE_DIR VERSION" >&2; exit 1; }
engine=$1
version=$2
case "$version" in ''|*[!a-zA-Z0-9_.-]*|*..*) echo "Invalid version" >&2; exit 1;; esac
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../.." && pwd)
out=${RELEASE_OUT:-$root/release}
case "$out" in /*) ;; *) echo "RELEASE_OUT must be an absolute path" >&2; exit 1 ;; esac
mkdir -p "$out"
name="llama-X86-mac-metal-cuda-$version.zip"
[ ! -e "$out/$name" ] && [ ! -e "$out/$name.sha256" ] || { echo "Release file already exists" >&2; exit 1; }
stage=$(mktemp -d "$out/.package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM
tmp="$stage/$name"
for file in llama-server llama-server-mc libggml-metal.so; do
  [ -f "$engine/$file" ] || { echo "Missing $engine/$file" >&2; exit 1; }
done
[ -x "$engine/llama-server" ] && [ -x "$engine/llama-server-mc" ] || exit 1
[ ! -e "$engine/libggml-cuda.so" ] || { echo "The launcher requires CUDA plugins under cuda-backends." >&2; exit 1; }
for target in sm_86 sm_89 sm_120a; do
  codesign --verify "$engine/cuda-backends/$target/libggml-cuda.so"
done
mkdir "$stage/engine"
cp -pPR "$engine/." "$stage/engine/"
install -m 755 "$here/install.sh" "$here/uninstall.sh" "$stage/engine/"
install -m 644 "$root/LICENSE" "$root/NOTICE.md" "$stage/engine/"
cp -pPR "$root/licenses" "$stage/engine/"
install -m 644 "$root/intel-mac-cuda/macuda/LICENSE" "$stage/engine/licenses/LICENSE-macuda"
install -m 644 "$root/intel-mac-cuda/macuda/LICENSE.tinygrad" "$stage/engine/licenses/LICENSE-tinygrad"
printf '%s\n' "$version" > "$stage/engine/RELEASE-VERSION"
ditto -c -k --norsrc "$stage/engine" "$tmp"
mv "$tmp" "$out/$name"
(cd "$out" && shasum -a 256 "$name" > "$name.sha256")
echo "Created $out/$name and $name.sha256"
