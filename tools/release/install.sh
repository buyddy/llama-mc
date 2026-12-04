#!/bin/sh
set -eu

fail() { echo "$*" >&2; exit 1; }

[ "$#" -eq 0 ] || fail "Usage: sh install.sh"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || fail "Intel macOS required."
source_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
if [ "$(id -u)" -eq 0 ]; then
    default_destination=/usr/local/llama-mc
else
    default_destination="$HOME/.local/llama-mc"
fi
destination=${IMC_INSTALL_DIR:-$default_destination}
case "$destination" in /*) ;; *) fail "IMC_INSTALL_DIR must be an absolute path." ;; esac
leaf=$(basename "$destination")
case "$leaf" in /|.|..) fail "Invalid install directory." ;; esac
parent=$(dirname "$destination")
mkdir -p "$parent"
parent=$(CDPATH= cd -- "$parent" && pwd -P)
destination="$parent/$leaf"
link="$parent/bin/llama-server-mc"
[ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "Already installed at $destination. Run its uninstall.sh first."

scratch=$(mktemp -d "${TMPDIR:-/tmp}/llama-mc-install.XXXXXX")
publish=
lock="$destination.install-lock"
locked=0
installed=0
cleanup() {
    rm -rf "$scratch"
    if [ -n "$publish" ]; then rm -rf "$publish"; fi
    if [ "$installed" -eq 1 ]; then rm -rf "$destination"; fi
    if [ "$locked" -eq 1 ]; then rmdir "$lock"; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

if [ -f "$source_dir/RELEASE-VERSION" ]; then
    engine="$source_dir"
    VERSION=$(cat "$engine/RELEASE-VERSION")
else
    : "${REPOSITORY:?Set REPOSITORY to the GitHub owner/repository}"
    : "${VERSION:?Set VERSION to the release version, such as v1.1.1}"
    case "$REPOSITORY" in *[!a-zA-Z0-9_./-]*|/*|*/|*..*) fail "Invalid repository." ;; esac
    case "$VERSION" in *[!a-zA-Z0-9_.-]*|*..*) fail "Invalid version." ;; esac
    tag=${RELEASE_TAG:-llama-mc-$VERSION}
    case "$tag" in *[!a-zA-Z0-9_.-]*|*..*) fail "Invalid release tag." ;; esac
    name="llama-X86-mac-metal-cuda-$VERSION.zip"
    url="https://github.com/$REPOSITORY/releases/download/$tag"
    curl -fL --retry 2 "$url/$name" -o "$scratch/$name"
    curl -fL --retry 2 "$url/$name.sha256" -o "$scratch/checksum"
    expected=$(awk 'NR == 1 {print $1}' "$scratch/checksum")
    actual=$(shasum -a 256 "$scratch/$name" | awk '{print $1}')
    [ ${#expected} -eq 64 ] && [ "$expected" = "$actual" ] || fail "Checksum mismatch."
    engine="$scratch/engine"
    mkdir "$engine"
    ditto -x -k "$scratch/$name" "$engine"
fi

[ "$(cat "$engine/RELEASE-VERSION")" = "$VERSION" ] || fail "Unexpected release version."
for file in llama-server-mc llama-server uninstall.sh libggml-metal.so \
    cuda-backends/sm_86/libggml-cuda.so cuda-backends/sm_89/libggml-cuda.so \
    cuda-backends/sm_120a/libggml-cuda.so; do
    [ -f "$engine/$file" ] || fail "Missing $file."
done
[ -x "$engine/llama-server-mc" ] && [ -x "$engine/llama-server" ] || fail "Missing executable permissions."

mkdir "$lock" || fail "Installation is locked: $lock"
locked=1
[ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "Already installed at $destination."
mkdir -p "$(dirname "$link")"
[ ! -e "$link" ] && [ ! -L "$link" ] || fail "Launcher path already exists: $link"
publish=$(mktemp -d "$parent/.llama-mc.XXXXXX")
cp -RP "$engine/." "$publish/"
chmod 755 "$publish"
mv "$publish" "$destination"
publish=
installed=1
ln -sh "$destination/llama-server-mc" "$link"
installed=0
echo "Installed llama-server-mc at $destination/llama-server-mc"
echo "Launcher linked at $link"
