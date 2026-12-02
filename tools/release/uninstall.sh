#!/bin/sh
set -eu

[ "$#" -eq 0 ] || { echo "Usage: sh uninstall.sh" >&2; exit 1; }
uid=$(id -u)
if [ "$uid" -eq 0 ]; then
    default_destination=/usr/local/llama-mc
else
    default_destination="$HOME/.local/llama-mc"
fi
script_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
if [ "$uid" -ne 0 ] && [ "$script_dir" = /usr/local/llama-mc ]; then
    echo "Run sudo sh /usr/local/llama-mc/uninstall.sh for the system-wide install." >&2
    exit 1
fi
destination=${IMC_INSTALL_DIR:-$default_destination}
case "$destination" in /|''|[!/]*) echo "Invalid install directory." >&2; exit 1;; esac
leaf=$(basename "$destination")
case "$leaf" in /|.|..) echo "Invalid install directory." >&2; exit 1;; esac
parent=$(CDPATH= cd -- "$(dirname "$destination")" && pwd -P)
destination="$parent/$leaf"
link="$parent/bin/llama-server-mc"
[ -d "$destination" ] && [ ! -L "$destination" ] &&
    [ -f "$destination/RELEASE-VERSION" ] && [ -x "$destination/llama-server-mc" ] ||
    { echo "No llama-mc installation at $destination" >&2; exit 1; }
lock="$destination.install-lock"
mkdir "$lock" || { echo "Installation is locked: $lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
trap 'exit 1' HUP INT TERM
if ps -axo comm= | grep -Fxq "$destination/llama-server"; then
    echo "Stop the running llama-mc server before uninstalling." >&2
    exit 1
fi
rm -rf "$destination"
if [ -L "$link" ] && [ "$(readlink "$link")" = "$destination/llama-server-mc" ]; then
    rm "$link"
fi
echo "Removed $destination"
