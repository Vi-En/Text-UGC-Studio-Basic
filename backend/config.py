from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

IS_FROZEN = bool(getattr(sys, "frozen", False))
if IS_FROZEN:
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
else:
    BUNDLE_DIR = Path(__file__).resolve().parent.parent

BASE_DIR = BUNDLE_DIR
FRONTEND_DIR = BUNDLE_DIR / "frontend"
BUNDLED_FONTS_DIR = BUNDLE_DIR / "bundled_fonts"
BUNDLED_MODELS_DIR = BUNDLE_DIR / "bundled_models"
RMBG_MODEL_PATH = BUNDLED_MODELS_DIR / "rmbg-1.4.onnx"

if os.environ.get("ROBLOX_UGC_DATA_DIR"):
    STORAGE_DIR = Path(os.environ["ROBLOX_UGC_DATA_DIR"]).expanduser()
elif IS_FROZEN:
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")).expanduser()
    STORAGE_DIR = xdg_data / "roblox-ugc-studio"
else:
    STORAGE_DIR = BASE_DIR / "storage"

TEMPLATES_DIR = STORAGE_DIR / "templates"
CUTOUTS_DIR = STORAGE_DIR / "cutouts"
FONTS_DIR = STORAGE_DIR / "fonts"

for _d in (STORAGE_DIR, TEMPLATES_DIR, CUTOUTS_DIR, FONTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Official Roblox UGC Rigid Accessory bounding box limits (Width X, Height Y, Depth Z in studs)
# Source: Roblox Creator Documentation (Accessory Specifications)
ROBLOX_BOUNDS: Dict[str, Dict[str, Dict[str, object]]] = {
    "classic": {
        "hat": {
            "label": "Hat",
            "attachment": "HatAttachment",
            "size": (3.00, 4.00, 3.00),
        },
        "left_shoulder": {
            "label": "Left Shoulder",
            "attachment": "LeftShoulderAttachment",
            "size": (3.00, 3.00, 3.00),
        },
        "right_shoulder": {
            "label": "Right Shoulder",
            "attachment": "RightShoulderAttachment",
            "size": (3.00, 3.00, 3.00),
        },
    },
    "normal": {
        "hat": {
            "label": "Hat",
            "attachment": "HatAttachment",
            "size": (1.87, 2.50, 1.87),
        },
        "left_shoulder": {
            "label": "Left Shoulder",
            "attachment": "LeftShoulderAttachment",
            "size": (2.67, 4.40, 3.09),
        },
        "right_shoulder": {
            "label": "Right Shoulder",
            "attachment": "RightShoulderAttachment",
            "size": (2.67, 4.40, 3.09),
        },
    },
}

# Official Roblox Classic R6 Attachment coordinates (world space, feet on y = 0, facing +Z):
#   HatAttachment (R6 Head center 4.5 + (0, 0.6, 0)):   ( 0.000, 5.100, 0.000)
#   LeftShoulderAttachment (R6 Left Arm (0, 1, 0)):     (+1.500, 4.000, 0.000)  [character's left]
#   RightShoulderAttachment (R6 Right Arm (0, 1, 0)):   (-1.500, 4.000, 0.000)  [character's right]
# Note: Anchoring Hat to Classic R6 (5.100) rather than BlockyCharacter.fbx's R15 Hat_Att (5.147)
# ensures exported Hats pass BOTH Classic R6 AND R15 rig validation without exceeding +2.00 studs.
# Similarly, anchoring Shoulders at ±1.500, 4.000 avoids R15's armpit offset (±1.02, 3.725).
R6_ATTACHMENTS: Dict[str, Dict[str, object]] = {
    "hat": {
        "label": "Hat",
        "attachment": "HatAttachment",
        "position": [0.0, 5.100, 0.0],
        "color": "#38bdf8",
    },
    "left_shoulder": {
        "label": "Left Shoulder",
        "attachment": "LeftShoulderAttachment",
        "position": [1.500, 4.000, 0.0],
        "color": "#a78bfa",
    },
    "right_shoulder": {
        "label": "Right Shoulder",
        "attachment": "RightShoulderAttachment",
        "position": [-1.500, 4.000, 0.0],
        "color": "#f472b6",
    },
}

# Exact reference geometry measured directly from BlockyCharacter.fbx (feet on y = 0, facing +Z)
R6_HEAD_CENTER_Y = 4.540
R6_HEAD_HEIGHT = 1.203  # Head_Geo spans y in [3.939, 5.142], x in [-0.598, +0.598]
R6_SHOULDER_TOP_Y = 3.953
DEFAULT_HAT_CLEARANCE_Y = 0.40  # Clearance above R6 HatAttachment (5.100) -> bubble bottom y >= 5.500 (above Head_Geo top 5.142)
DEFAULT_SHOULDER_GAP_X = 0.94   # 10% tighter hair clearance past head edge 0.598 (0.382 -> 0.342 studs)
DEFAULT_TAIL_HEIGHT_PCT = -10.0 # Head middle (4.540) minus 10% of head height (0.120) = y 4.420
DOUBLE_LINE_TAIL_DROP_PCT = 20.0 # Allow double-line/double-bubble shoulder tails to drop 20% below guide before shrinking
CUTOUT_TAIL_DROP_PCT = 15.0      # Allow top-cutout shoulder bubbles to drop 15% below guide before shrinking text

MAX_TRIANGLES = 4000
TARGET_BASE_TRIANGLES = 3000    # Target cap for bubble+text so cutouts keep >= 1,000 tris headroom
ATLAS_SIZE = 2048               # Official Roblox Marketplace max texture resolution
SUPPORTED_ATLAS_SIZES = (1024, 2048)
BOUNDING_BOX_USAGE_RATIO = 0.985  # Strict 1.5% safety inset on X, Y, Z axes (float32 / UGCValidation / R6 & R15 safe)
SAFETY_EPSILON = 0.005  # legacy margin constant retained for compatibility
DEFAULT_FUSION_EMBED = 0.035  # studs overlap so cutout stays fused to bubble

SYSTEM_FONT_DIRS = [
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
]

PREFERRED_FONT_KEYWORDS = [
    "Impact",
    "NotoSans-Bold",
    "NotoSans-Regular",
    "LiberationSans-Bold",
    "LiberationSans-Regular",
    "DejaVuSans-Bold",
    "DejaVuSans",
    "Roboto",
    "Ubuntu",
    "Inter",
    "Cantarell",
    "NimbusSans",
]


def get_slot_bounds(slot: str, body_scale: str = "classic") -> Tuple[float, float, float]:
    scale_map = ROBLOX_BOUNDS.get(body_scale, ROBLOX_BOUNDS["classic"])
    spec = scale_map.get(slot, scale_map["hat"])
    sx, sy, sz = spec["size"]  # type: ignore[misc]
    return float(sx), float(sy), float(sz)


def get_slot_attachment(slot: str, body_scale: str = "classic") -> str:
    scale_map = ROBLOX_BOUNDS.get(body_scale, ROBLOX_BOUNDS["classic"])
    spec = scale_map.get(slot, scale_map["hat"])
    return str(spec["attachment"])


def _font_id_for_path(path: Path) -> str:
    h = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem)
    return f"{stem}_{h}"


def _is_good_latin_font(path: Path) -> bool:
    name_lower = path.name.lower()
    if path.suffix.lower() not in {".ttf", ".otf"}:
        return False
    skip_tokens = (
        "emoji",
        "fontawesome",
        "symbol",
        "brahmi",
        "nabataean",
        "yezidi",
        "khmer",
        "myanmar",
        "gujarati",
        "gurmukhi",
        "armenian",
        "adlam",
        "aboriginal",
        "devanagari",
        "bengali",
        "tamil",
        "telugu",
        "kannada",
        "malayalam",
        "sinhala",
        "thai",
        "lao",
        "tibetan",
        "arabic",
        "hebrew",
        "cjk",
        "nerd",
    )
    if any(tok in name_lower for tok in skip_tokens):
        return False
    return True


def discover_fonts() -> List[Dict[str, str]]:
    """Return discovered fonts with Impact strictly first as the default."""
    results: List[Dict[str, str]] = []
    seen_ids = set()

    # 1. Gather bundled & user-uploaded fonts together with deterministic priority
    bundled_priority = {
        "impact": (0, "Impact (Default)"),
        "anton-regular": (1, "Anton — UGC Bold (Bundled)"),
        "inter-bold": (2, "Inter Bold — iMessage Style"),
        "inter-semibold": (3, "Inter SemiBold — iMessage Style"),
        "roboto-bold": (4, "Roboto Bold — Messenger Style"),
        "roboto-medium": (5, "Roboto Medium — Messenger Style"),
        "plusjakartasans-bold": (6, "Plus Jakarta Sans — Chat Style"),
    }
    candidates_custom: List[Tuple[int, str, Path, str, str]] = []
    for fdir, default_src in ((BUNDLED_FONTS_DIR, "bundled"), (FONTS_DIR, "uploaded")):
        if not fdir.exists():
            continue
        for p in fdir.iterdir():
            if not p.is_file() or p.suffix.lower() not in {".ttf", ".otf"}:
                continue
            stem_low = p.stem.lower()
            if stem_low in bundled_priority and (stem_low == "impact" or default_src == "bundled"):
                rank, label = bundled_priority[stem_low]
                src = "bundled"
            else:
                rank = 7
                label = f"{p.stem} (Imported)"
                src = default_src
            candidates_custom.append((rank, stem_low, p, src, label))

    candidates_custom.sort(key=lambda item: (item[0], item[1]))
    for _rank, _stem_low, p, src, label in candidates_custom:
        fid = p.stem
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        results.append(
            {
                "id": fid,
                "name": label,
                "path": str(p),
                "source": src,
            }
        )

    # 2. System fonts
    candidates: List[Tuple[int, str, Path]] = []
    for root in SYSTEM_FONT_DIRS:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or not _is_good_latin_font(p):
                continue
            rank = 100
            for idx, kw in enumerate(PREFERRED_FONT_KEYWORDS):
                if kw.lower() in p.name.lower():
                    rank = idx
                    break
            if rank == 100 and "sans" in p.name.lower():
                rank = 50
            if "italic" in p.name.lower() or "oblique" in p.name.lower():
                rank += 20
            candidates.append((rank, p.stem.lower(), p))

    candidates.sort(key=lambda item: (item[0], item[1]))
    seen_names = {r["id"].lower() for r in results}
    for _, _, p in candidates:
        if p.stem.lower() in seen_names:
            continue
        seen_names.add(p.stem.lower())
        fid = _font_id_for_path(p)
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        pretty = p.stem.replace("-", " ").replace("_", " ")
        results.append(
            {
                "id": fid,
                "name": pretty,
                "path": str(p),
                "source": "system",
            }
        )
        if len(results) >= 40:
            break

    return results


def resolve_font_path(font_id: str | None) -> Path:
    fonts = discover_fonts()
    if font_id:
        for f in fonts:
            if f["id"] == font_id or Path(f["path"]).stem == font_id:
                return Path(f["path"])
        for fdir in (BUNDLED_FONTS_DIR, FONTS_DIR):
            for ext in (".ttf", ".otf"):
                cand = fdir / f"{font_id}{ext}"
                if cand.exists():
                    return cand
    if fonts:
        return Path(fonts[0]["path"])
    raise FileNotFoundError("No usable TTF/OTF font found on the system.")
