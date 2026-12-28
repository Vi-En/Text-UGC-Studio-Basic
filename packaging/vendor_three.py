#!/usr/bin/env python3
"""Download Three.js 0.170.0 ES modules and recursively vendor all relative imports locally."""
from __future__ import annotations

import posixpath
import re
import sys
import urllib.request
from collections import deque
from pathlib import Path

BASE_URL = "https://cdn.jsdelivr.net/npm/three@0.170.0/"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "frontend" / "vendor" / "three"

ENTRY_FILES = [
    "build/three.module.js",
    "examples/jsm/controls/OrbitControls.js",
    "examples/jsm/loaders/GLTFLoader.js",
    "examples/jsm/loaders/FBXLoader.js",
]

IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"](\.[^'"]+)['"]"""
    r"""|import\s*\(\s*['"](\.[^'"]+)['"]\s*\)""",
    re.MULTILINE,
)


def extract_relative_imports(js_text: str) -> list[str]:
    found: list[str] = []
    for m in IMPORT_RE.finditer(js_text):
        spec = m.group(1) or m.group(2)
        if spec:
            found.append(spec)
    return found


def resolve_rel(current_rel: str, spec: str) -> str:
    cur_dir = posixpath.dirname(current_rel)
    joined = posixpath.normpath(posixpath.join(cur_dir, spec))
    return joined.lstrip("/")


def fetch_file(rel_path: str) -> Path:
    dest = OUT_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = BASE_URL + rel_path
    print(f"Downloading {url} -> {dest.relative_to(PROJECT_ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "RobloxUGCStudioPackager/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def main() -> int:
    queue: deque[str] = deque(ENTRY_FILES)
    visited: set[str] = set()
    downloaded_count = 0

    while queue:
        rel = queue.popleft()
        if rel in visited:
            continue
        visited.add(rel)

        # Bare 'three' module import inside JSM resolves via importmap at runtime; only crawl relative paths
        dest = fetch_file(rel)
        downloaded_count += 1
        text = dest.read_text(encoding="utf-8", errors="ignore")
        for spec in extract_relative_imports(text):
            resolved = resolve_rel(rel, spec)
            if resolved not in visited:
                queue.append(resolved)

    # Final verification pass: every relative import must exist on disk
    missing: list[tuple[str, str]] = []
    for rel in sorted(visited):
        path = OUT_DIR / rel
        if not path.exists():
            missing.append((rel, "<missing file>"))
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for spec in extract_relative_imports(text):
            target = OUT_DIR / resolve_rel(rel, spec)
            if not target.exists():
                missing.append((rel, spec))

    if missing:
        print("ERROR: Unresolved relative imports:", missing, file=sys.stderr)
        return 1

    print(f"SUCCESS: Vendored {downloaded_count} Three.js files with 0 unresolved relative imports.")
    for rel in sorted(visited):
        sz = (OUT_DIR / rel).stat().st_size
        print(f"  - {rel} ({sz:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
