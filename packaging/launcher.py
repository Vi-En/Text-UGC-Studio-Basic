#!/usr/bin/env python3
"""Standalone desktop PWA launcher for Roblox UGC Text & Cutout Studio (AppImage & dev)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

# Ensure project root is importable when executed directly in dev mode
if not getattr(sys, "frozen", False):
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

import uvicorn  # noqa: E402

from backend.app import app  # noqa: E402
from backend.config import (  # noqa: E402
    BUNDLE_DIR,
    FRONTEND_DIR,
    IS_FROZEN,
    RMBG_MODEL_PATH,
    STORAGE_DIR,
    discover_fonts,
    resolve_font_path,
)

APP_VERSION = "1.0.3"
DEFAULT_PORT = 18765
BROWSER_CANDIDATES = (
    "brave",
    "brave-browser",
    "google-chrome",
    "google-chrome-stable",
    "google-chrome-beta",
    "chromium",
    "chromium-browser",
    "ungoogled-chromium",
    "thorium-browser",
    "vivaldi",
    "vivaldi-stable",
    "microsoft-edge",
    "opera",
    "helium",
)
FLATPAK_BROWSER_IDS = (
    "com.brave.Browser",
    "org.chromium.Chromium",
    "com.google.Chrome",
)
NON_CHROMIUM_BROWSERS = (
    "cachy-browser",
    "zen-browser",
    "librewolf",
    "firefox",
)


def _is_healthy_studio(port: int, timeout: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok"
    except Exception:
        return False


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _pick_free_port(preferred: int) -> int:
    if _port_is_free(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_chromium_browser() -> Optional[str]:
    for name in BROWSER_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
    return None


def _find_flatpak_browser() -> Optional[str]:
    if not shutil.which("flatpak"):
        return None
    for app_id in FLATPAK_BROWSER_IDS:
        try:
            res = subprocess.run(
                ["flatpak", "info", app_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            if res.returncode == 0:
                return app_id
        except Exception:
            continue
    return None


def _is_wayland_session(env: Optional[dict] = None) -> bool:
    e = env if env is not None else os.environ
    return bool(e.get("WAYLAND_DISPLAY")) or str(e.get("XDG_SESSION_TYPE", "")).lower() == "wayland"


def _build_browser_cmd(
    browser: str,
    url: str,
    pwa_profile: Path,
    env: Optional[dict] = None,
) -> list[str]:
    cmd = [
        browser,
        f"--app={url}",
        f"--user-data-dir={pwa_profile}",
        "--class=RobloxUGCStudio",
        "--name=RobloxUGCStudio",
        "--window-size=1440,900",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-component-update",
        "--disable-domain-reliability",
        "--metrics-recording-only",
        "--disable-breakpad",
        "--no-pings",
    ]
    if _is_wayland_session(env):
        cmd.append("--ozone-platform-hint=auto")
    return cmd


def _run_self_check() -> int:
    """Verify bundled frontend, Three.js vendor files, Impact font, AI model, and live FastAPI pipeline."""
    required_files = [
        FRONTEND_DIR / "index.html",
        FRONTEND_DIR / "manifest.webmanifest",
        FRONTEND_DIR / "sw.js",
        FRONTEND_DIR / "app.js",
        FRONTEND_DIR / "style.css",
        FRONTEND_DIR / "icons" / "icon-192.png",
        FRONTEND_DIR / "icons" / "icon-512.png",
        FRONTEND_DIR / "icons" / "icon-maskable-512.png",
        FRONTEND_DIR / "assets" / "BlockyCharacter.fbx",
        FRONTEND_DIR / "vendor" / "three" / "build" / "three.module.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "controls" / "OrbitControls.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "loaders" / "GLTFLoader.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "loaders" / "FBXLoader.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "utils" / "BufferGeometryUtils.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "libs" / "fflate.module.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "curves" / "NURBSCurve.js",
        FRONTEND_DIR / "vendor" / "three" / "examples" / "jsm" / "curves" / "NURBSUtils.js",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        print(json.dumps({"ok": False, "error": "Missing bundled files", "missing": missing}, indent=2))
        return 1

    fonts = discover_fonts()
    default_font = resolve_font_path(None)

    from fastapi.testclient import TestClient

    client = TestClient(app)
    r_health = client.get("/api/health")
    r_root = client.get("/")
    r_manifest = client.get("/manifest.webmanifest")
    r_sw = client.get("/sw.js")
    r_three = client.get("/static/vendor/three/build/three.module.js")
    r_preview = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "bubble_1": {"text": "Hello!"},
        },
    )
    r_export = client.post(
        "/api/export",
        json={
            "slot": "hat",
            "tail_side": "bottom",
            "bubble_1": {"text": "Hello!"},
        },
    )

    checks = {
        "health_status": r_health.status_code,
        "root_status": r_root.status_code,
        "root_no_cdn": "cdn.jsdelivr.net" not in r_root.text,
        "manifest_status": r_manifest.status_code,
        "sw_status": r_sw.status_code,
        "sw_scope_header": r_sw.headers.get("service-worker-allowed"),
        "three_status": r_three.status_code,
        "preview_all_status": r_preview.status_code,
        "export_zip_status": r_export.status_code,
        "export_zip_bytes": len(r_export.content),
    }

    ok = (
        r_health.status_code == 200
        and r_root.status_code == 200
        and checks["root_no_cdn"]
        and r_manifest.status_code == 200
        and r_sw.status_code == 200
        and checks["sw_scope_header"] == "/"
        and r_three.status_code == 200
        and r_preview.status_code == 200
        and r_export.status_code == 200
        and len(r_export.content) > 500
    )

    rmbg_ready = RMBG_MODEL_PATH.exists()
    rmbg_mb = round(RMBG_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if rmbg_ready else 0.0
    summary = {
        "ok": ok,
        "version": APP_VERSION,
        "frozen": IS_FROZEN,
        "engine": "standalone-headless-python",
        "ai_matting_ready": rmbg_ready,
        "rmbg_model_mb": rmbg_mb,
        "bundle_dir": str(BUNDLE_DIR),
        "storage_dir": str(STORAGE_DIR),
        "default_font": str(default_font),
        "fonts_discovered": len(fonts),
        "browser_detected": _find_chromium_browser(),
        "flatpak_browser_detected": _find_flatpak_browser(),
        "wayland_session": _is_wayland_session(),
        "checks": checks,
    }
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


def _refresh_desktop_caches(apps_dir: Path, hicolor_root: Path) -> None:
    if shutil.which("update-desktop-database"):
        subprocess.run(
            ["update-desktop-database", str(apps_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    if shutil.which("gtk-update-icon-cache"):
        subprocess.run(
            ["gtk-update-icon-cache", "-q", "-t", "-f", str(hicolor_root)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _install_desktop_entry() -> int:
    appimage_path = os.environ.get("APPIMAGE")
    exec_target = appimage_path if appimage_path else str(Path(sys.executable).resolve())

    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")).expanduser()
    apps_dir = xdg_data / "applications"
    hicolor_root = xdg_data / "icons" / "hicolor"
    icons_256 = hicolor_root / "256x256" / "apps"
    icons_512 = hicolor_root / "512x512" / "apps"
    apps_dir.mkdir(parents=True, exist_ok=True)
    icons_256.mkdir(parents=True, exist_ok=True)
    icons_512.mkdir(parents=True, exist_ok=True)

    icon_src_512 = FRONTEND_DIR / "icons" / "icon-512.png"
    icon_src_192 = FRONTEND_DIR / "icons" / "icon-192.png"
    icon_dst_256 = icons_256 / "roblox-ugc-studio.png"
    icon_dst_512 = icons_512 / "roblox-ugc-studio.png"
    if icon_src_512.exists():
        shutil.copy2(icon_src_512, icon_dst_512)
        shutil.copy2(icon_src_512, icon_dst_256)
    elif icon_src_192.exists():
        shutil.copy2(icon_src_192, icon_dst_256)

    desktop_path = apps_dir / "roblox-ugc-studio.desktop"
    desktop_content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Roblox UGC Studio\n"
        "Comment=Offline Roblox R6 UGC iMessage Text Bubble & Cutout Studio\n"
        f'Exec="{exec_target}" %U\n'
        "Icon=roblox-ugc-studio\n"
        "Terminal=false\n"
        "Categories=Graphics;3DGraphics;\n"
        "StartupWMClass=RobloxUGCStudio\n"
        "StartupNotify=true\n"
    )
    desktop_path.write_text(desktop_content, encoding="utf-8")
    desktop_path.chmod(0o755)
    _refresh_desktop_caches(apps_dir, hicolor_root)
    print(f"Installed desktop entry: {desktop_path}")
    print(f"Installed icons: {icon_dst_256}, {icon_dst_512}")
    return 0


def _uninstall_desktop_entry() -> int:
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")).expanduser()
    apps_dir = xdg_data / "applications"
    hicolor_root = xdg_data / "icons" / "hicolor"
    for p in (
        apps_dir / "roblox-ugc-studio.desktop",
        hicolor_root / "256x256" / "apps" / "roblox-ugc-studio.png",
        hicolor_root / "512x512" / "apps" / "roblox-ugc-studio.png",
    ):
        if p.exists():
            p.unlink()
            print(f"Removed: {p}")
    _refresh_desktop_caches(apps_dir, hicolor_root)
    return 0


def _launch_pwa_window(url: str) -> Optional[subprocess.Popen]:
    pwa_profile = STORAGE_DIR / "pwa-profile"
    pwa_profile.mkdir(parents=True, exist_ok=True)

    browser = _find_chromium_browser()
    if browser:
        cmd = _build_browser_cmd(browser, url, pwa_profile)
        try:
            return subprocess.Popen(cmd)
        except Exception as exc:
            print(f"Warning: could not launch standalone PWA window ({exc}); trying fallback.", file=sys.stderr)

    flatpak_id = _find_flatpak_browser()
    if flatpak_id:
        fp_cmd = [
            "flatpak",
            "run",
            flatpak_id,
            f"--app={url}",
            "--class=RobloxUGCStudio",
            "--name=RobloxUGCStudio",
            "--window-size=1440,900",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        if _is_wayland_session():
            fp_cmd.append("--ozone-platform-hint=auto")
        try:
            return subprocess.Popen(fp_cmd)
        except Exception as exc:
            print(f"Warning: could not launch Flatpak browser ({exc}); trying fallback.", file=sys.stderr)

    for fallback_name in NON_CHROMIUM_BROWSERS:
        found = shutil.which(fallback_name)
        if found:
            try:
                return subprocess.Popen([found, url])
            except Exception:
                continue

    if shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", url])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Roblox UGC Text & Cutout Studio PWA Launcher")
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Preferred localhost port (default: {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Run backend server only without opening a browser window")
    parser.add_argument("--check-self", action="store_true", help="Run internal frozen bundle & pipeline self-check and exit")
    parser.add_argument("--install-desktop", action="store_true", help="Install desktop launcher entry & icons into ~/.local/share")
    parser.add_argument("--uninstall-desktop", action="store_true", help="Remove desktop launcher entry & icons from ~/.local/share")
    args = parser.parse_args()

    if args.version:
        print(f"Roblox UGC Text & Cutout Studio v{APP_VERSION}")
        return 0
    if args.check_self:
        return _run_self_check()
    if args.install_desktop:
        return _install_desktop_entry()
    if args.uninstall_desktop:
        return _uninstall_desktop_entry()

    # Reuse already-running Studio instance cleanly if healthy on preferred port
    if not args.no_browser and _is_healthy_studio(args.port):
        url = f"http://127.0.0.1:{args.port}"
        proc = _launch_pwa_window(url)
        if proc is not None:
            proc.wait()
        return 0

    port = _pick_free_port(args.port)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    stop_event = threading.Event()

    def _handle_signal(_sig, _frame):
        stop_event.set()
        server.should_exit = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if args.no_browser:
        print(f"Roblox UGC Studio running at http://127.0.0.1:{port} (data: {STORAGE_DIR})", flush=True)
        server.run()
        return 0

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait until FastAPI health endpoint responds
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and not stop_event.is_set():
        if _is_healthy_studio(port):
            break
        time.sleep(0.12)

    if not _is_healthy_studio(port):
        print(f"ERROR: Backend failed to start on http://127.0.0.1:{port}", file=sys.stderr)
        server.should_exit = True
        thread.join(timeout=3.0)
        return 1

    url = f"http://127.0.0.1:{port}"
    proc = _launch_pwa_window(url)
    if proc is not None:
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
    else:
        print(f"Opened {url} via system browser. Press Ctrl+C to quit.", flush=True)
        try:
            while not stop_event.is_set() and thread.is_alive():
                time.sleep(0.3)
        except KeyboardInterrupt:
            pass

    server.should_exit = True
    thread.join(timeout=4.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
