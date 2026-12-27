#!/usr/bin/env bash
# Take GenRyk back out of the applications menu. Leaves the code alone.
set -euo pipefail

apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
icons="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"

rm -f "$apps/genryk.desktop"
rm -f "$icons"/*/apps/genryk.png "$icons/scalable/apps/genryk.svg"

command -v update-desktop-database >/dev/null 2>&1 && \
    update-desktop-database "$apps" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && \
    gtk-update-icon-cache -f -t "$icons" >/dev/null 2>&1 || true

echo "GenRyk removed from the menu. The code in this folder is untouched."
