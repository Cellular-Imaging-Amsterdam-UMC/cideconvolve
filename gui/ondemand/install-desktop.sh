#!/usr/bin/env bash
# Install persistent per-user menu and optional XFCE desktop entries.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in ''|--desktop) ;; *) echo 'Usage: install-desktop.sh [--desktop]' >&2; exit 2;; esac
[[ "$#" -le 1 ]] || { echo 'Too many arguments.' >&2; exit 2; }
[[ "$root" != *$'\n'* && "$root" != *$'\r'* ]] || { echo 'Installation path contains a newline.' >&2; exit 2; }
menu="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p -- "$menu"
escape_exec() {
    local value="$1"
    value="${value//\\/\\\\}"; value="${value//\"/\\\"}"
    value="${value//\$/\\\$}"; value="${value//\`/\\\`}"
    value="${value//%/%%}"
    printf '%s' "$value"
}
mark_trusted() {
    local file="$1"
    chmod u+x "$file"
    if command -v gio >/dev/null; then
        gio set -t boolean "$file" metadata::trusted true 2>/dev/null || true
        gio set -t string "$file" metadata::xfce-exe-checksum \
            "$(sha256sum "$file" | awk '{print $1}')" 2>/dev/null || true
    fi
}
# String-valued desktop fields use backslash escapes too.
escape_value() {
    local value="$1"
    value="${value//\\/\\\\}"
    printf '%s' "$value"
}
target="$menu/cideconvolve.desktop"
# Remove only our old entry, so a previous read-only copy can be refreshed.
rm -f -- "$target"
cat > "$target" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=CIDeconvolve
Comment=Full microscopy deconvolution GUI in the current OnDemand desktop
Exec=bash "$(escape_exec "$root/gui/ondemand/start.sh")"
Icon=$(escape_value "$root/gui/icon.svg")
Terminal=true
Categories=Science;Biology;
StartupNotify=false
EOF
mark_trusted "$target"
echo "Installed $target"
if [[ "${1:-}" == --desktop ]]; then
    desktop="$(xdg-user-dir DESKTOP 2>/dev/null || printf '%s/Desktop' "$HOME")"
    # An unconfigured xdg-user-dir can return HOME; choose Desktop explicitly.
    if [[ -z "$desktop" || "$desktop" == "$HOME" ]]; then desktop="$HOME/Desktop"; fi
    mkdir -p -- "$desktop"
    rm -f -- "$desktop/cideconvolve.desktop"
    cp -- "$target" "$desktop/cideconvolve.desktop"
    mark_trusted "$desktop/cideconvolve.desktop"
    echo "Installed $desktop/cideconvolve.desktop"
fi
if command -v update-desktop-database >/dev/null; then update-desktop-database "$menu"; fi
echo 'Launch from Applications > Science or the desktop. If XFCE asks, choose Allow Launching.'
