#!/usr/bin/env bash
# Link the vendored balatrobot mod into Balatro's Mods directory.
#
# Override the destination with BALATRO_MODS_DIR if your install differs from
# the default Steam/Proton path.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mods_dir="${BALATRO_MODS_DIR:-$HOME/.local/share/Steam/steamapps/compatdata/2379780/pfx/drive_c/users/steamuser/AppData/Roaming/Balatro/Mods}"
target="$mods_dir/balatrobot"

if [[ ! -d "$repo_root/third_party/balatrobot" ]]; then
  echo "third_party/balatrobot is missing; run: git submodule update --init --recursive" >&2
  exit 1
fi

mkdir -p "$mods_dir"

if [[ -e "$target" || -L "$target" ]]; then
  echo "$target already exists; remove it first or set BALATRO_MODS_DIR" >&2
  exit 1
fi

ln -s "$repo_root/third_party/balatrobot" "$target"
echo "linked $target -> $repo_root/third_party/balatrobot"
