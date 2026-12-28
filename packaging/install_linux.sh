#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPIMAGE_SRC="${1:-$PROJECT_ROOT/dist/Roblox-UGC-Studio-x86_64.AppImage}"
INSTALL_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
INSTALL_BIN="$INSTALL_DIR/roblox-ugc-studio"

if [[ "${1:-}" == "--uninstall" ]]; then
  echo "==> Uninstalling Roblox UGC Studio..."
  if [[ -x "$INSTALL_BIN" ]]; then
    APPIMAGE_EXTRACT_AND_RUN=1 "$INSTALL_BIN" --uninstall-desktop || true
    rm -f "$INSTALL_BIN"
    echo "Removed binary: $INSTALL_BIN"
  else
    rm -f "${XDG_DATA_HOME:-$HOME/.local/share}/applications/roblox-ugc-studio.desktop"
    rm -f "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps/roblox-ugc-studio.png"
    rm -f "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/512x512/apps/roblox-ugc-studio.png"
    echo "Desktop entry cleaned up (binary was not present at $INSTALL_BIN)."
  fi
  echo "==> Uninstall complete."
  exit 0
fi

if [[ ! -f "$APPIMAGE_SRC" ]]; then
  echo "ERROR: AppImage not found at: $APPIMAGE_SRC" >&2
  echo "Build it first with ./packaging/build_appimage.sh or pass its path as an argument." >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
cp -f "$APPIMAGE_SRC" "$INSTALL_BIN"
chmod +x "$INSTALL_BIN"

echo "==> Installing desktop entry and icons..."
if ! "$INSTALL_BIN" --install-desktop 2>/dev/null; then
  echo "==> FUSE unavailable; retrying desktop registration with APPIMAGE_EXTRACT_AND_RUN=1..."
  APPIMAGE_EXTRACT_AND_RUN=1 "$INSTALL_BIN" --install-desktop
fi

echo ""
echo "==> Installed Roblox UGC Studio!"
echo "    Binary: $INSTALL_BIN"
echo "    Launch: roblox-ugc-studio  (or pick 'Roblox UGC Studio' from your app launcher)"
if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
  echo "    Note: Add $INSTALL_DIR to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")."
fi
echo ""
echo "CachyOS / Arch Linux tips:"
echo "  - For native AppImage mounting: sudo pacman -S fuse3"
echo "  - Without FUSE: run with APPIMAGE_EXTRACT_AND_RUN=1 roblox-ugc-studio"
echo "  - Wayland (KDE Plasma 6 / Hyprland / Sway) is detected automatically."
