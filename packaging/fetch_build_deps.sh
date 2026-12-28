#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

RMBG_URL="https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_fp16.onnx"
RMBG_SHA256="9fdfdb41866d872e0acf4a010c35c1a8547bf0eebe0d1544406bbf1c824cb59d"
RMBG_DST="$PROJECT_ROOT/bundled_models/rmbg-1.4.onnx"

TOOLS_DIR="$PROJECT_ROOT/packaging/tools"
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64"
APPIMAGETOOL_DST="$TOOLS_DIR/appimagetool-x86_64.AppImage"
RUNTIME_DST="$TOOLS_DIR/runtime-x86_64"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "$PROJECT_ROOT/.venv/bin/python3" ]]; then
  PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python3"
fi

mkdir -p "$PROJECT_ROOT/bundled_models" "$TOOLS_DIR"

# 1. FP16 BRIA RMBG-1.4 neural background matting model (84.1 MB)
if [[ ! -f "$RMBG_DST" ]]; then
  echo "==> Downloading FP16 RMBG-1.4 ONNX model..."
  curl -fL --retry 3 -o "${RMBG_DST}.tmp" "$RMBG_URL"
  mv -f "${RMBG_DST}.tmp" "$RMBG_DST"
fi

if command -v sha256sum >/dev/null 2>&1; then
  actual_sha="$(sha256sum "$RMBG_DST" | awk '{print $1}')"
  if [[ "$actual_sha" != "$RMBG_SHA256" ]]; then
    echo "WARNING: RMBG-1.4 SHA-256 mismatch!" >&2
    echo "  Expected: $RMBG_SHA256" >&2
    echo "  Actual:   $actual_sha" >&2
    exit 1
  fi
  echo "==> Verified RMBG-1.4 FP16 checksum OK"
fi

# 2. AppImage packaging tools
if [[ ! -f "$APPIMAGETOOL_DST" ]]; then
  echo "==> Downloading appimagetool-x86_64.AppImage..."
  curl -fL --retry 3 -o "$APPIMAGETOOL_DST" "$APPIMAGETOOL_URL"
  chmod +x "$APPIMAGETOOL_DST"
fi

if [[ ! -f "$RUNTIME_DST" ]]; then
  echo "==> Downloading type2 AppImage runtime-x86_64..."
  curl -fL --retry 3 -o "$RUNTIME_DST" "$RUNTIME_URL"
fi

# 3. Offline vendored Three.js modules (only if missing)
if [[ ! -f "$PROJECT_ROOT/frontend/vendor/three/build/three.module.js" ]]; then
  echo "==> Vendoring Three.js for offline PWA..."
  "$PYTHON_BIN" "$PROJECT_ROOT/packaging/vendor_three.py"
fi

# 4. PWA & AppImage icons (only if missing)
if [[ ! -f "$PROJECT_ROOT/frontend/icons/icon-512.png" || ! -f "$PROJECT_ROOT/packaging/assets/roblox-ugc-studio.png" ]]; then
  echo "==> Generating PWA & desktop icons..."
  "$PYTHON_BIN" "$PROJECT_ROOT/packaging/generate_icons.py"
fi

echo "==> All build dependencies are ready."
