# Text UGC Studio

A local Linux desktop tool for building Roblox Marketplace-ready speech bubble and character cutout accessories across the **Hat**, **Left Shoulder**, and **Right Shoulder** slots. Geometry, text layout, texture atlas packing, and background removal run inside a built-in Python engine (`trimesh`, `shapely`, `mapbox-earcut`, `fonttools`, `Pillow`, `OpenCV`, `onnxruntime`), so Blender is not required.

![Text UGC Studio workspace](docs/screenshots/workspace-overview.png)

## More Views

| Double bubble & Cutout tab | Fit & Rig tab (dark backdrop) |
| --- | --- |
| ![Double bubble and cutout controls](docs/screenshots/double-bubble-cutout.png) | ![Fit and Rig view](docs/screenshots/fit-rig-dark.png) |

## What it does

- **Three-slot preview rig:** Displays Hat, Left Shoulder, and Right Shoulder together on `BlockyCharacter.fbx` with Roblox attachment boxes, head-height tail guide, and `WASD` / `Q` / `E` camera movement.
- **Strict bounding-box clamping:** Uses official Classic (`Hat 3×4×3`, `Shoulders 3×3×3`) and Normal/Rthro limits with a 98.5% safety margin and 6-decimal OBJ vertex verification before export. Returns HTTP 422 instead of exporting out-of-bounds geometry.
- **iMessage-style single and double bubbles:** Adjustable corner rounding, border width (`0` for borderless), depth, independent X/Y scaling, vertical gap, and `Align Tail` / `Stacked` / `Staggered` layouts. Shoulder tails mirror toward the head; Hat tails point downward by default.
- **Supersampled textured text with mesh fallbacks:** Defaults to 4× supersampled anti-aliased text packed into a `1024×1024` or `2048×2048` atlas with Voronoi edge dilation to avoid mipmap bleeding. `Flush` (inlaid vector) and `3D Raised` mesh modes remain available.
- **Offline background removal (`RMBG-1.4`):** Uses an FP16 ONNX build of `briaai/RMBG-1.4` with RGB guided filtering and SHA-256 cached probability maps for fast sensitivity tweaks. Includes `Flood-Fill`, `GrabCut`, and `Keep PNG Alpha` modes.
- **Non-destructive crop & cutout placement:** Cropping slices the cached full-canvas mask without re-running background removal. Hat and Shoulders keep separate anchor/offset settings (`Top`, `Bottom`, `Side`, `Ledge` for double-bubble shelves, or `Only`), plus `Solid` (border color), `Image`, or `Cull` backside options.
- **Flat Roblox-ready ZIP exports:** Exports `<name>_<slot>.obj`, `.mtl`, `.png`, and metadata straight at the root of the archive (no subfolders or nested zips), with per-slot MeshPart names (`o Name [HAT]`) and optional baked avatar height.
- **Thumbnail check & Studio camera script:** Live `150` / `420` / `768` local preview with text size, fill, contrast, and atlas readouts, plus a copyable Luau script for Roblox Studio's `ThumbnailConfiguration`.

## Install on Linux / CachyOS

Download `Roblox-UGC-Studio-x86_64.AppImage` from [Releases](../../releases) (or build it below) and run:

```bash
chmod +x Roblox-UGC-Studio-x86_64.AppImage
./packaging/install_linux.sh ./Roblox-UGC-Studio-x86_64.AppImage
```

This copies the AppImage to `~/.local/bin/roblox-ugc-studio`, installs the `.desktop` entry and icons under `~/.local/share`, and refreshes the desktop cache.

Notes for Arch / CachyOS:
- Install `fuse3` (`sudo pacman -S fuse3`) for native AppImage mounting, or prefix commands with `APPIMAGE_EXTRACT_AND_RUN=1`.
- Wayland sessions automatically pass `--ozone-platform-hint=auto` to Chromium-based browsers.
- Browser lookup prefers native `brave`, `chromium`, `google-chrome`, `vivaldi`, `helium`, `thorium-browser`, and `ungoogled-chromium`, then Flatpak builds, then `cachy-browser` / `zen-browser` / `librewolf` / `firefox` / `xdg-open`.
- To uninstall: `./packaging/install_linux.sh --uninstall`

There is also a `PKGBUILD` at `packaging/aur/PKGBUILD` (update `sha256sums` for your release before running `makepkg -si`).

## Run from source

```bash
python3 -m venv .venv
.venv/bin/python3 -m pip install --upgrade pip
.venv/bin/python3 -m pip install -r requirements.txt

.venv/bin/uvicorn backend.app:app --reload --port 8000
```

Open `http://127.0.0.1:8000` (or launch a standalone app window with `.venv/bin/python3 packaging/launcher.py`).

### Custom fonts

Drop any `.ttf` or `.otf` file into `storage/fonts/` or click **+ Import Font** in the Design tab (multiple files supported; imported fonts can also be removed directly from the UI). Bundled open-source presets include **Anton** (UGC bold), **Inter Bold / SemiBold** (iMessage style), **Roboto Bold / Medium** (Messenger style), and **Plus Jakarta Sans** (modern chat style). If `storage/fonts/Impact.ttf` exists locally it is automatically selected as the default.

### Tests

```bash
.venv/bin/python3 -m pytest -v
```

## Build the AppImage

```bash
.venv/bin/python3 -m pip install -r requirements-build.txt

# Downloads FP16 RMBG-1.4 ONNX weights, appimagetool, and runtime
./packaging/fetch_build_deps.sh

# Produces dist/Roblox-UGC-Studio-x86_64.AppImage and .sha256
./packaging/build_appimage.sh

# Smoke-test the bundled app
env ROBLOX_UGC_DATA_DIR=/tmp/ugc_test APPIMAGE_EXTRACT_AND_RUN=1 \
  ./dist/Roblox-UGC-Studio-x86_64.AppImage --check-self
```

## Privacy & Legal

- **Offline only / zero telemetry:** Runs locally on `127.0.0.1` with no analytics, crash reporting, tracking, or outbound requests. Responses include a strict Content-Security-Policy (`connect-src 'self' blob: data:`) and `Referrer-Policy: no-referrer`.
- **Non-affiliation:** Independent open-source tool; not affiliated with or endorsed by Roblox Corporation, Apple Inc., Meta Platforms, Inc., or BRIA AI.
- **Commercial AI note:** The optional `briaai/RMBG-1.4` model restricts commercial use unless separately licensed from BRIA AI. For permissive commercial background removal, use `Flood-Fill (Lab)`, `GrabCut (Photo)`, or `Keep PNG Alpha`.
- See [NOTICE](NOTICE) and the in-app **Legal** modal for full third-party font and component notices.

## License

- Application code: [MIT](LICENSE)
- Vendored Three.js (`frontend/vendor/three/`): MIT
- Bundled open-source fonts (`bundled_fonts/` — Anton, Inter, Roboto, Plus Jakarta Sans): SIL Open Font License 1.1
- `briaai/RMBG-1.4` ONNX model (fetched at build time, not checked into git): subject to BRIA AI's [RMBG-1.4 license](https://huggingface.co/briaai/RMBG-1.4)
