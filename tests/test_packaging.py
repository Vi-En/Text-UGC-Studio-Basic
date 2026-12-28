from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app
from backend.config import BASE_DIR, RMBG_MODEL_PATH


def _load_launcher_module():
    spec = importlib.util.spec_from_file_location("ugc_studio_launcher", BASE_DIR / "packaging" / "launcher.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_health_exposes_standalone_engine_and_ai_status():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["engine"] == "standalone-headless-python"
    assert isinstance(data["ai_matting"], bool)


def test_service_worker_app_shell_and_manifest_icons_serve_200():
    client = TestClient(app)

    sw_txt = (BASE_DIR / "frontend" / "sw.js").read_text(encoding="utf-8")
    m = re.search(r"const APP_SHELL = \[(.*?)\];", sw_txt, flags=re.S)
    assert m is not None, "APP_SHELL array not found in sw.js"
    urls = re.findall(r"'([^']+)'", m.group(1))
    assert len(urls) >= 10
    for url in urls:
        res = client.get(url)
        assert res.status_code == 200, f"APP_SHELL asset missing: {url} (HTTP {res.status_code})"

    manifest = json.loads((BASE_DIR / "frontend" / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert manifest["display"] == "standalone"
    assert "standalone" in manifest.get("display_override", [])
    for icon in manifest["icons"]:
        res = client.get(icon["src"])
        assert res.status_code == 200, f"Manifest icon missing: {icon['src']}"


def test_launcher_wayland_and_x11_flags():
    launcher = _load_launcher_module()
    _build_browser_cmd = launcher._build_browser_cmd
    _is_wayland_session = launcher._is_wayland_session

    profile = Path("/tmp/ugc-test-profile")
    url = "http://127.0.0.1:18765"

    assert _is_wayland_session({"WAYLAND_DISPLAY": "wayland-1"}) is True
    assert _is_wayland_session({"XDG_SESSION_TYPE": "wayland"}) is True
    assert _is_wayland_session({"XDG_SESSION_TYPE": "x11"}) is False

    cmd_wl = _build_browser_cmd("brave", url, profile, env={"XDG_SESSION_TYPE": "wayland"})
    assert f"--app={url}" in cmd_wl
    assert "--class=RobloxUGCStudio" in cmd_wl
    assert "--ozone-platform-hint=auto" in cmd_wl

    cmd_x11 = _build_browser_cmd("chromium", url, profile, env={"XDG_SESSION_TYPE": "x11"})
    assert f"--app={url}" in cmd_x11
    assert "--class=RobloxUGCStudio" in cmd_x11
    assert "--ozone-platform-hint=auto" not in cmd_x11


def test_launcher_self_check_passes():
    res = subprocess.run(
        [sys.executable, str(BASE_DIR / "packaging" / "launcher.py"), "--check-self"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"--check-self failed:\n{res.stdout}\n{res.stderr}"
    summary = json.loads(res.stdout)
    assert summary["ok"] is True
    assert summary["engine"] == "standalone-headless-python"
    assert summary["ai_matting_ready"] is RMBG_MODEL_PATH.exists()


def test_github_and_cachyos_packaging_files_exist_and_parse():
    required = [
        BASE_DIR / ".gitignore",
        BASE_DIR / "LICENSE",
        BASE_DIR / "README.md",
        BASE_DIR / "requirements.txt",
        BASE_DIR / "requirements-build.txt",
        BASE_DIR / ".github" / "workflows" / "ci-release.yml",
        BASE_DIR / "packaging" / "fetch_build_deps.sh",
        BASE_DIR / "packaging" / "build_appimage.sh",
        BASE_DIR / "packaging" / "install_linux.sh",
        BASE_DIR / "packaging" / "aur" / "PKGBUILD",
    ]
    for p in required:
        assert p.exists(), f"Missing packaging file: {p}"

    for sh in (
        BASE_DIR / "packaging" / "fetch_build_deps.sh",
        BASE_DIR / "packaging" / "build_appimage.sh",
        BASE_DIR / "packaging" / "install_linux.sh",
        BASE_DIR / "packaging" / "aur" / "PKGBUILD",
    ):
        r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert r.returncode == 0, f"bash -n failed for {sh}: {r.stderr}"


def test_zero_telemetry_no_external_urls_and_csp_headers():
    # 1. Scan non-vendor runtime source for outbound URLs
    url_re = re.compile(r"https?://[^\s'\"<>)]+")
    offenders = []
    for root in (BASE_DIR / "backend", BASE_DIR / "frontend"):
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".py", ".js", ".html", ".css"}:
                continue
            if "vendor" in path.parts or "__pycache__" in path.parts:
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for m in url_re.finditer(txt):
                u = m.group(0)
                if u.startswith("http://www.w3.org/") or u.startswith("http://127.0.0.1"):
                    continue
                offenders.append((str(path.relative_to(BASE_DIR)), u))
    assert not offenders, f"Found unexpected external URLs in runtime code: {offenders}"

    # 2. Verify CSP, Referrer-Policy, and /api/health telemetry flags
    client = TestClient(app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    csp = r_root.headers.get("content-security-policy", "")
    assert "connect-src 'self' blob: data:" in csp
    assert r_root.headers.get("referrer-policy") == "no-referrer"

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["telemetry"] is False
    assert h["offline_only"] is True

    # 3. Verify launcher passes offline/no-telemetry browser flags
    launcher = _load_launcher_module()
    cmd = launcher._build_browser_cmd("brave", "http://127.0.0.1:18765", Path("/tmp/ugc-test"), env={})
    for flag in ("--disable-background-networking", "--disable-sync", "--no-pings"):
        assert flag in cmd, f"Missing privacy flag in browser launcher: {flag}"

    # 4. Verify NOTICE legal file exists
    assert (BASE_DIR / "NOTICE").exists()
