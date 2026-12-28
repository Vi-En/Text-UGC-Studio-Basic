#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

BUILD_DIR="$PROJECT_ROOT/packaging/build"
APPDIR="$BUILD_DIR/AppDir"
DIST_DIR="$PROJECT_ROOT/dist"
APPIMAGE_OUT="$DIST_DIR/Roblox-UGC-Studio-x86_64.AppImage"
APPIMAGETOOL="$PROJECT_ROOT/packaging/tools/appimagetool-x86_64.AppImage"
RUNTIME_FILE="$PROJECT_ROOT/packaging/tools/runtime-x86_64"
ICON_SRC="$PROJECT_ROOT/packaging/assets/roblox-ugc-studio.png"

if [[ ! -x "$PROJECT_ROOT/.venv/bin/pyinstaller" ]]; then
  echo "ERROR: PyInstaller not found in .venv. Run: .venv/bin/python3 -m pip install -r requirements-build.txt" >&2
  exit 1
fi
if [[ ! -f "$APPIMAGETOOL" || ! -f "$PROJECT_ROOT/bundled_models/rmbg-1.4.onnx" ]]; then
  echo "==> Fetching missing build dependencies..."
  "$PROJECT_ROOT/packaging/fetch_build_deps.sh"
fi
chmod +x "$APPIMAGETOOL"

EXTRA_DATA_ARGS=()
if [[ -d "$PROJECT_ROOT/bundled_fonts" ]]; then
  EXTRA_DATA_ARGS+=(--add-data "$PROJECT_ROOT/bundled_fonts:bundled_fonts")
fi
if [[ -f "$PROJECT_ROOT/storage/fonts/Impact.ttf" ]]; then
  EXTRA_DATA_ARGS+=(--add-data "$PROJECT_ROOT/storage/fonts/Impact.ttf:bundled_fonts")
else
  echo "==> Note: storage/fonts/Impact.ttf not found; using bundled Anton fallback font."
fi

echo "==> Cleaning previous build artifacts..."
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR" "$DIST_DIR"

echo "==> Freezing backend + offline PWA frontend with PyInstaller (--onedir)..."
"$PROJECT_ROOT/.venv/bin/pyinstaller" \
  --name roblox-ugc-studio \
  --onedir \
  --noconfirm \
  --clean \
  --distpath "$BUILD_DIR/pyi_dist" \
  --workpath "$BUILD_DIR/pyi_work" \
  --specpath "$BUILD_DIR" \
  --paths "$PROJECT_ROOT" \
  --add-data "$PROJECT_ROOT/frontend:frontend" \
  "${EXTRA_DATA_ARGS[@]}" \
  --add-data "$PROJECT_ROOT/bundled_models:bundled_models" \
  --collect-submodules backend \
  --collect-submodules uvicorn \
  --collect-submodules fastapi \
  --collect-submodules starlette \
  --collect-submodules pydantic \
  --collect-submodules multipart \
  --collect-submodules python_multipart \
  --collect-data trimesh \
  --collect-all shapely \
  --collect-all mapbox_earcut \
  --collect-all cv2 \
  --collect-all PIL \
  --collect-all fontTools \
  --collect-all onnxruntime \
  --hidden-import httpx \
  --hidden-import starlette.testclient \
  --exclude-module pytest \
  --exclude-module _pytest \
  --exclude-module tkinter \
  --exclude-module matplotlib \
  --exclude-module scipy \
  "$PROJECT_ROOT/packaging/launcher.py"

echo "==> Assembling AppDir..."
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a "$BUILD_DIR/pyi_dist/roblox-ugc-studio" "$APPDIR/usr/bin/roblox-ugc-studio"

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/roblox-ugc-studio/roblox-ugc-studio" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/roblox-ugc-studio.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Roblox UGC Studio
Comment=Offline Roblox R6 UGC iMessage Text Bubble & Cutout Studio
Exec=roblox-ugc-studio
Icon=roblox-ugc-studio
Terminal=false
Categories=Graphics;3DGraphics;
StartupWMClass=RobloxUGCStudio
StartupNotify=true
EOF

cp "$ICON_SRC" "$APPDIR/roblox-ugc-studio.png"
cp "$ICON_SRC" "$APPDIR/.DirIcon"
cp "$ICON_SRC" "$APPDIR/usr/share/icons/hicolor/256x256/apps/roblox-ugc-studio.png"

if command -v desktop-file-validate >/dev/null 2>&1; then
  echo "==> Validating desktop entry..."
  desktop-file-validate "$APPDIR/roblox-ugc-studio.desktop"
fi

echo "==> Packaging Type-2 AppImage..."
rm -f "$APPIMAGE_OUT"
RUNTIME_ARGS=()
if [[ -f "$RUNTIME_FILE" ]]; then
  RUNTIME_ARGS=(--runtime-file "$RUNTIME_FILE")
fi
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" "${RUNTIME_ARGS[@]}" --no-appstream "$APPDIR" "$APPIMAGE_OUT"
chmod +x "$APPIMAGE_OUT"

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$DIST_DIR" && sha256sum "$(basename "$APPIMAGE_OUT")" > "$(basename "$APPIMAGE_OUT").sha256")
fi

echo "==> DONE!"
ls -lh "$APPIMAGE_OUT"
file "$APPIMAGE_OUT" || true
