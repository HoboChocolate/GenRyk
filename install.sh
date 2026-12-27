#!/usr/bin/env bash
# Put GenRyk in the applications menu, for this user only. No root needed.
set -euo pipefail

here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
icons="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"

mkdir -p "$apps"
chmod +x "$here/bin/genryk"

# Icons go in one directory per size; the theme picks whichever fits.
for png in "$here"/assets/icons/genryk-*.png; do
    size="$(basename "$png" .png)"
    size="${size#genryk-}"
    mkdir -p "$icons/${size}x${size}/apps"
    install -m 644 "$png" "$icons/${size}x${size}/apps/genryk.png"
done
mkdir -p "$icons/scalable/apps"
install -m 644 "$here/assets/genryk.svg" "$icons/scalable/apps/genryk.svg"

cat > "$apps/genryk.desktop" <<DESKTOP
[Desktop Entry]
Version=1.0
Type=Application
Name=GenRyk
GenericName=Continent generator
Comment=Grow a continent, then carve it into countries
Exec=$here/bin/genryk
Path=$here
Icon=genryk
Terminal=false
Categories=Graphics;Education;Science;
Keywords=map;terrain;continent;generator;worldbuilding;
StartupNotify=true
StartupWMClass=GenRyk
DESKTOP
chmod 644 "$apps/genryk.desktop"

# Harmless if either tool is missing; the menu picks the entry up regardless.
command -v update-desktop-database >/dev/null 2>&1 && \
    update-desktop-database "$apps" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && \
    gtk-update-icon-cache -f -t "$icons" >/dev/null 2>&1 || true

echo "GenRyk installed for ${USER:-$(id -un)}."
echo "  Menu:     look under Graphics, or search for GenRyk"
echo "  Terminal: $here/bin/genryk"
echo "  Remove:   $here/uninstall.sh"
