#!/usr/bin/env python3
"""Generate studio-grade PWA and AppImage PNG icons using Pillow and bundled Impact.ttf."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FONT_PATH = PROJECT_ROOT / "storage" / "fonts" / "Impact.ttf"
FRONTEND_ICONS = PROJECT_ROOT / "frontend" / "icons"
PKG_ASSETS = PROJECT_ROOT / "packaging" / "assets"


def _make_gradient_bg(size: int, maskable: bool) -> Image.Image:
    """Create dark obsidian studio background with subtle indigo->sky radial accent."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()
    cx, cy = size * 0.5, size * 0.36
    max_d = size * 0.78

    for y in range(size):
        for x in range(size):
            # Subtle vertical dark gradient
            ty = y / max(1, size - 1)
            r = int(15 + (9 - 15) * ty)
            g = int(20 + (12 - 20) * ty)
            b = int(34 + (20 - 34) * ty)

            # Soft blue-indigo studio glow from top-left
            d = (((x - cx) ** 2 + (y - cy) ** 2) ** 0.5) / max_d
            glow = max(0.0, 1.0 - d) ** 1.8
            r = min(255, int(r + glow * 34))
            g = min(255, int(g + glow * 44))
            b = min(255, int(b + glow * 92))
            px[x, y] = (r, g, b, 255)

    if maskable:
        return img

    # Rounded squircle mask for standalone icons
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    pad = int(size * 0.03)
    rad = int(size * 0.22)
    md.rounded_rectangle([pad, pad, size - pad - 1, size - pad - 1], radius=rad, fill=255)

    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)

    # Crisp subtle rim highlight
    od = ImageDraw.Draw(out)
    od.rounded_rectangle(
        [pad + 1, pad + 1, size - pad - 2, size - pad - 2],
        radius=rad,
        outline=(129, 140, 248, 95),
        width=max(2, size // 128),
    )
    return out


def _render_icon(size: int, maskable: bool = False) -> Image.Image:
    # Render at 2x for crisp anti-aliasing, then downsample with Lanczos
    s = size * 2
    img = _make_gradient_bg(s, maskable=maskable)
    draw = ImageDraw.Draw(img)

    # Safe scale factor keeps maskable icons fully inside Android/Linux circular safe zone
    k = 0.72 if maskable else 0.84
    cx, cy = s * 0.5, s * 0.47

    bw = s * 0.74 * k
    bh = s * 0.46 * k
    x0, y0 = cx - bw * 0.5, cy - bh * 0.5
    x1, y1 = cx + bw * 0.5, cy + bh * 0.5
    r = bh * 0.5

    # Soft shadow under speech bubble
    shadow_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    sh_off = int(s * 0.022)
    sd.rounded_rectangle([x0, y0 + sh_off, x1, y1 + sh_off], radius=r, fill=(0, 0, 0, 120))

    # Downward iMessage-style swoop tail
    tw = bw * 0.14
    th = bh * 0.30
    tx_mid = cx
    tail_pts = [
        (tx_mid - tw * 0.65, y1 - bh * 0.08),
        (tx_mid + tw * 0.75, y1 - bh * 0.08),
        (tx_mid + tw * 0.25, y1 + th * 0.55),
        (tx_mid - tw * 0.22, y1 + th),
        (tx_mid - tw * 0.36, y1 + th * 0.52),
    ]
    sd.polygon([(p[0], p[1] + sh_off) for p in tail_pts], fill=(0, 0, 0, 120))
    img = Image.alpha_composite(img, shadow_layer)
    draw = ImageDraw.Draw(img)

    # Crisp indigo->blue outer halo pill (matches app badge aesthetic)
    halo = max(4, int(s * 0.020 * k))
    draw.rounded_rectangle(
        [x0 - halo, y0 - halo, x1 + halo, y1 + halo],
        radius=r + halo,
        fill=(56, 189, 248, 255),
    )
    halo_tail = [
        (tx_mid - tw * 0.65 - halo * 0.5, y1 - bh * 0.08),
        (tx_mid + tw * 0.75 + halo * 0.5, y1 - bh * 0.08),
        (tx_mid + tw * 0.25 + halo * 0.7, y1 + th * 0.55 + halo * 0.4),
        (tx_mid - tw * 0.22, y1 + th + halo * 1.1),
        (tx_mid - tw * 0.36 - halo * 0.7, y1 + th * 0.52 + halo * 0.4),
    ]
    draw.polygon(halo_tail, fill=(56, 189, 248, 255))

    # Crisp white full-pill iMessage bubble body + downward tail
    draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=(248, 250, 252, 255))
    draw.polygon(tail_pts, fill=(248, 250, 252, 255))

    # Bold "UGC" label centered inside the pill using bundled Impact.ttf
    font_px = int(bh * 0.64)
    if FONT_PATH.exists():
        font = ImageFont.truetype(str(FONT_PATH), font_px)
    else:
        font = ImageFont.load_default()

    label = "UGC"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw_txt = bbox[2] - bbox[0]
    th_txt = bbox[3] - bbox[1]
    tx = cx - tw_txt * 0.5 - bbox[0]
    ty = cy - th_txt * 0.5 - bbox[1]
    draw.text((tx, ty), label, font=font, fill=(15, 23, 42, 255))

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> int:
    FRONTEND_ICONS.mkdir(parents=True, exist_ok=True)
    PKG_ASSETS.mkdir(parents=True, exist_ok=True)

    outputs = [
        (FRONTEND_ICONS / "icon-192.png", 192, False),
        (FRONTEND_ICONS / "icon-512.png", 512, False),
        (FRONTEND_ICONS / "icon-maskable-512.png", 512, True),
        (PKG_ASSETS / "roblox-ugc-studio.png", 256, False),
    ]
    for path, sz, maskable in outputs:
        icon = _render_icon(sz, maskable=maskable)
        icon.save(path, format="PNG")
        print(f"Generated {path.relative_to(PROJECT_ROOT)} ({sz}x{sz}, maskable={maskable})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
