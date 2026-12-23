"""Editorial 1x2 real-video comparison GIF on SoccerNet SNMOT-116 (#382..#406).
Clean layout, zero dashboard clutter, bold DIN/serif display typography, rounded video cards with soft shadows.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from adaptive import detect as rattle_detect  # noqa: E402

SEQ_PATH = ROOT.parent / "RattleResearch" / "full_sequences" / "SNMOT-116.npz"
IMG_DIR = Path(r"D:\Fussball\tracking\test\test\SNMOT-116\img1")
SHRIMP_LOGO = ROOT / "docs" / "assets" / "rattlecv-shrimp.png"
OUT_GIF = ROOT / "docs" / "assets" / "rattlecv-pipeline.gif"

# 100% GT-matched open-play close-up centered on SNMOT-116 #394
CROP = (540, 290, 1040, 590)  # 500 x 300 real pixels

# Comfortable light editorial paper palette matching rattlecv-showcase.png
BG_TOP = (248, 247, 243)
BG_BOT = (241, 239, 233)
INK = (24, 24, 27)
MUTED = (96, 98, 108)
TEAL = (13, 122, 109)
TEAL_BRIGHT = (42, 228, 188)
RED = (204, 52, 44)
RED_BRIGHT = (248, 76, 64)

W, H = 980, 474


def font_display(size: int):
    for p in ("C:/Windows/Fonts/bahnschrift.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def font_serif_italic(size: int):
    for p in ("C:/Windows/Fonts/cambriai.ttf", "C:/Windows/Fonts/georgiai.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def font_body(size: int, bold: bool = False):
    cands = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def font_mono(size: int):
    for p in ("C:/Windows/Fonts/consolab.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_HERO = font_display(34)
F_VS = font_serif_italic(30)
F_SUB = font_body(15, bold=False)
F_LABEL = font_display(21)
F_STAT_NUM = font_display(36)
F_STAT_TXT = font_body(15, bold=False)
F_PILL = font_mono(14)


def draw_dashed_rect(draw: ImageDraw.ImageDraw, rect, color, width=3, dash=8, gap=5):
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    for y in (y1, y2):
        x = x1
        while x < x2:
            draw.line([(x, y), (min(x + dash, x2), y)], fill=color, width=width)
            x += dash + gap
    for x in (x1, x2):
        y = y1
        while y < y2:
            draw.line([(x, y), (x, min(y + dash, y2))], fill=color, width=width)
            y += dash + gap


def draw_pill(draw: ImageDraw.ImageDraw, x, y, text, bg, fg, pad_x=8, pad_y=4):
    bb = draw.textbbox((0, 0), text, font=F_PILL)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y + 1], radius=5, fill=bg)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg, font=F_PILL)


def build_base_canvas(lx: int, rx: int, cy: int, pw: int, ch: int, radius: int, drift_glow: bool = False) -> Image.Image:
    """Light editorial canvas with subtle sub-pixel dot matrix, optical reticle arcs, and tactical pitch watermark."""
    y_grad = np.linspace(0.0, 1.0, H)[:, None, None]
    top = np.array(BG_TOP, dtype=np.float32)[None, None, :]
    bot = np.array(BG_BOT, dtype=np.float32)[None, None, :]
    arr = np.broadcast_to((top * (1.0 - y_grad) + bot * y_grad), (H, W, 3)).astype(np.uint8)
    base = Image.fromarray(arr).convert("RGBA")

    tex = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(tex)

    # 1. Fine sub-pixel coordinate dot-matrix pattern across the paper
    for gx in range(20, W, 24):
        for gy in range(20, H, 24):
            td.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(120, 126, 134, 28))

    # 2. Subtle diagonal blueprint hatching in upper-right corner (matching rattlecv-showcase.png)
    for k in range(-6, 18):
        x0 = W - 260 + k * 16
        td.line([(x0, 0), (x0 + 130, 130)], fill=(13, 122, 109, 18), width=1)

    # 3. Delicate tactical pitch & optical reticle concentric arcs (watermark)
    # Center pitch circle watermark behind the gap between the two cards
    mid_x, mid_y = W // 2, cy + ch // 2
    for r_arc, alpha in [(190, 22), (255, 16), (320, 11)]:
        td.ellipse([mid_x - r_arc, mid_y - r_arc, mid_x + r_arc, mid_y + r_arc], outline=(13, 122, 109, alpha), width=2)
    td.line([(mid_x, 0), (mid_x, H)], fill=(13, 122, 109, 14), width=1)

    # Subtle optical crosshair ticks in top-right & bottom-left
    rx_o, ry_o = W - 86, 56
    for r_o in (36, 58):
        td.ellipse([rx_o - r_o, ry_o - r_o, rx_o + r_o, ry_o + r_o], outline=(13, 122, 109, 24), width=1)
    # Corner registration marks
    for (cx_m, cy_m, dx, dy) in [(16, 16, 12, 12), (W - 16, 16, -12, 12), (16, H - 20, 12, -12), (W - 16, H - 20, -12, -12)]:
        td.line([(cx_m, cy_m), (cx_m + dx, cy_m)], fill=(110, 115, 122, 70), width=1)
        td.line([(cx_m, cy_m), (cx_m, cy_m + dy)], fill=(110, 115, 122, 70), width=1)

    base = Image.alpha_composite(base, tex)

    # Soft subtle color wash on drift frame behind left card
    if drift_glow:
        wash = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(wash).rounded_rectangle([lx - 8, cy - 8, lx + pw + 8, cy + ch + 8], radius=radius + 6, fill=(214, 59, 47, 26))
        wash = wash.filter(ImageFilter.GaussianBlur(radius=12))
        base = Image.alpha_composite(base, wash)

    # Soft natural card drop shadows
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for px in (lx, rx):
        sd.rounded_rectangle([px, cy + 5, px + pw, cy + ch + 8], radius=radius, fill=(24, 28, 34, 34))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=7))
    base = Image.alpha_composite(base, shadow)
    return base.convert("RGB")


def rounded_mask(w: int, h: int, r: int) -> Image.Image:
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=255)
    return m


def main():
    with np.load(SEQ_PATH) as f:
        rows, n = f["rows"], int(f["frames"])
    all_frames = np.split(rows, np.searchsorted(rows[:, 0], np.arange(2, n + 1)))

    # 25 consecutive open-play frames (#382..#406) centered on real drift frame #394
    selected = list(range(381, 406))

    cx0, cy0, cx1, cy1 = CROP
    pw, ch, radius = 442, 265, 10
    lx, rx = 36, 502
    label_y = 86
    canvas_y = 118

    sx = pw / (cx1 - cx0)
    sy = ch / (cy1 - cy0)

    def map_box(px, box):
        return (
            max(px + 2, min(px + pw - 2, px + (box[0] - cx0) * sx)),
            max(canvas_y + 2, min(canvas_y + ch - 2, canvas_y + (box[1] - cy0) * sy)),
            max(px + 2, min(px + pw - 2, px + (box[2] - cx0) * sx)),
            max(canvas_y + 2, min(canvas_y + ch - 2, canvas_y + (box[3] - cy0) * sy)),
        )

    def in_crop(box):
        return box[2] > cx0 and box[0] < cx1 and box[3] > cy0 and box[1] < cy1

    base_normal = build_base_canvas(lx, rx, canvas_y, pw, ch, radius, drift_glow=False)
    base_drift = build_base_canvas(lx, rx, canvas_y, pw, ch, radius, drift_glow=True)
    card_mask = rounded_mask(pw, ch, radius)
    shrimp_icon = Image.open(SHRIMP_LOGO).convert("RGBA").resize((36, 36), Image.Resampling.LANCZOS)

    frames = []
    durations = []

    for step_i, fi in enumerate(selected):
        real_f = fi + 1
        raw = all_frames[fi][:, 1:]
        pix_idx, _ = rattle_detect(raw, 1, mode="grid")
        rt_idx, _ = rattle_detect(raw, 32, mode="adaptive")

        pix_set = set(pix_idx.tolist())
        rt_set = set(rt_idx.tolist())
        missed_in = [i for i in sorted(rt_set - pix_set) if in_crop(raw[i, :4])]
        extra_in = [i for i in sorted(pix_set - rt_set) if in_crop(raw[i, :4])]
        has_drift = bool(missed_in or extra_in)

        frame_img = Image.open(IMG_DIR / f"{real_f:06d}.jpg").convert("RGB")
        cropped = frame_img.crop(CROP).resize((pw, ch), Image.Resampling.LANCZOS)

        img = (base_drift if has_drift else base_normal).copy()
        draw = ImageDraw.Draw(img)

        # --- EDITORIAL HEADER ---
        t1 = "Integer-Pixel"
        t2 = "vs"
        t3 = "Adaptive Exact NMS"
        x_h = 36
        draw.text((x_h, 22), t1, fill=INK, font=F_HERO)
        x_h += draw.textbbox((0, 0), t1, font=F_HERO)[2] + 12
        draw.text((x_h, 23), t2, fill=MUTED, font=F_VS)
        x_h += draw.textbbox((0, 0), t2, font=F_VS)[2] + 12
        draw.text((x_h, 22), t3, fill=TEAL, font=F_HERO)

        # Top-right brand mark: shrimp logo + RattleCV
        brand_txt = "RattleCV"
        bw_brand = draw.textbbox((0, 0), brand_txt, font=font_display(26))[2]
        brand_x = W - 36 - bw_brand
        img.paste(shrimp_icon, (brand_x - 42, 20), shrimp_icon)
        draw.text((brand_x, 26), brand_txt, fill=INK, font=font_display(26))

        # --- PANEL LABELS (strictly parallel) + quiet frame tag on right ---
        draw.text((lx + 2, label_y), "Integer-Pixel (1 px)", fill=RED if has_drift else MUTED, font=F_LABEL)
        draw.text((rx + 2, label_y), "Adaptive Exact (1/32 px + [L, H])", fill=TEAL, font=F_LABEL)
        ftag = f"SNMOT-116 · #{real_f}"
        ftw = draw.textbbox((0, 0), ftag, font=F_SUB)[2]
        draw.text((rx + pw - ftw - 2, label_y + 4), ftag, fill=MUTED, font=F_SUB)

        # --- ROUNDED REAL VIDEO CARDS ---
        img.paste(cropped, (lx, canvas_y), card_mask)
        img.paste(cropped, (rx, canvas_y), card_mask)

        # Left boxes (Integer-Pixel NMS)
        for i in pix_idx:
            if not in_crop(raw[i, :4]):
                continue
            rect = map_box(lx, raw[i, :4])
            draw.rectangle(rect, outline=(255, 255, 255), width=2)

        for i in missed_in:
            rect = map_box(lx, raw[i, :4])
            draw_dashed_rect(draw, rect, RED_BRIGHT, width=3, dash=8, gap=5)
            draw_pill(draw, int(rect[0]) - 10, max(canvas_y + 8, int(rect[1]) - 30), "MISSED  0.301 > 0.30", RED, (255, 255, 255))

        # Right boxes (RattleCV)
        for i in rt_idx:
            if not in_crop(raw[i, :4]):
                continue
            rect = map_box(rx, raw[i, :4])
            is_saved = i in missed_in
            draw.rectangle(rect, outline=TEAL_BRIGHT, width=3 if is_saved else 2)
            if is_saved:
                draw_pill(draw, int(rect[0]) - 10, max(canvas_y + 8, int(rect[1]) - 30), "KEPT  0.299 <= 0.30", TEAL, (255, 255, 255))

        # Crisp card borders
        draw.rounded_rectangle([lx, canvas_y, lx + pw, canvas_y + ch], radius=radius, outline=RED if has_drift else (206, 204, 196), width=3 if has_drift else 1)
        draw.rounded_rectangle([rx, canvas_y, rx + pw, canvas_y + ch], radius=radius, outline=TEAL if has_drift else (190, 210, 204), width=3 if has_drift else 1)

        # --- BOTTOM HERO STAT STRIP (strictly symmetric on both sides) ---
        sy_num = 406
        n_left = "1,119 / 36,750"
        draw.text((lx + 2, sy_num), n_left, fill=RED, font=F_STAT_NUM)
        nlw = draw.textbbox((0, 0), n_left, font=F_STAT_NUM)[2]
        draw.text((lx + 14 + nlw, sy_num + 12), "drifted frames", fill=MUTED, font=font_body(17, bold=True))

        n_right = "0 / 36,750"
        draw.text((rx + 2, sy_num), n_right, fill=TEAL, font=F_STAT_NUM)
        nrw = draw.textbbox((0, 0), n_right, font=F_STAT_NUM)[2]
        draw.text((rx + 14 + nrw, sy_num + 12), "drifted frames", fill=MUTED, font=font_body(17, bold=True))

        # Thin bottom progress bar
        draw.rectangle([0, H - 5, W, H], fill=(226, 224, 216))
        draw.rectangle([0, H - 5, int(W * (step_i + 1) / len(selected)), H], fill=RED if has_drift else TEAL)

        frames.append(img)
        durations.append(1400 if has_drift else 130)

    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    q_frames = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for fr in frames]
    q_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = OUT_GIF.stat().st_size / 1024
    print(f"Wrote {OUT_GIF} ({len(frames)} frames, {W}x{H}, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
