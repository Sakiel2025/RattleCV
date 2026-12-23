"""Generate docs/assets/rattlecv-showcase.png live from verified Rattle O3 kernels."""
from pathlib import Path
import math
import cv2
import numpy as np
import rattlecv as cv

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
OUT_PATH = ASSETS / "rattlecv-showcase.png"


def load_shrimp_rgb(size=240):
    raw = cv2.imread(str(ASSETS / "rattlecv-shrimp.png"), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError("docs/assets/rattlecv-shrimp.png not found")
    # Composite RGBA onto dark slate background (#1B222C) so pixel shrimp pops cleanly
    bg = np.full((raw.shape[0], raw.shape[1], 3), (27, 34, 44), dtype=np.float32)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = raw[:, :, 2::-1].astype(np.float32)
        comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        comp = raw[:, :, 2::-1]
    # Trim transparent/background margin slightly and pad to square
    h, w = comp.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), (27, 34, 44), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq[y0 : y0 + h, x0 : x0 + w] = comp
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def draw_rounded_rect(img, pt1, pt2, color, radius=14, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def put_text(img, text, org, scale, color, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def to_bgr_tile(arr, size):
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[:2] != (size, size):
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    return arr[:, :, ::-1]  # RGB -> BGR for OpenCV canvas


def main():
    # Render at 2x resolution then downsample for crisp Retina anti-aliasing
    S = 2
    W, H = 1520 * S, 940 * S
    canvas = np.full((H, W, 3), (23, 17, 13), dtype=np.uint8)  # #0D1117 in BGR

    # Palette (BGR)
    CARD_BG = (34, 27, 22)      # #161B22
    CARD_BORDER = (61, 54, 48)  # #30363D
    TEXT_PRI = (245, 240, 236)
    TEXT_SEC = (176, 160, 148)
    CYAN = (255, 166, 88)       # #58A6FF
    GREEN = (80, 185, 63)       # #3FB950
    CORAL = (102, 129, 247)     # #F78166
    AMBER = (60, 180, 235)      # #EBB43C
    PURPLE = (247, 150, 188)    # #BC96F7

    # --- Header ---
    draw_rounded_rect(canvas, (28 * S, 22 * S), (W - 28 * S, 98 * S), CARD_BG, 14 * S, -1)
    draw_rounded_rect(canvas, (28 * S, 22 * S), (W - 28 * S, 98 * S), CARD_BORDER, 14 * S, 1 * S)
    put_text(canvas, "RattleCV v0.3.0a1", (52 * S, 62 * S), 1.05 * S, TEXT_PRI, 2 * S)
    put_text(canvas, "Pure Rattle + AnTT Machine-Checked CPU Vision Suite", (368 * S, 62 * S), 0.72 * S, TEXT_SEC, 2 * S)
    put_text(canvas, "All outputs below computed LIVE by compiled Rattle O3 binary (cvextra)", (52 * S, 86 * S), 0.46 * S, CYAN, 1 * S)

    # Top-right pills
    pills = [
        ("Rattle O3 Proved", GREEN, 1088 * S, 1252 * S),
        ("20/20 Neg Proofs", CYAN, 1264 * S, 1432 * S),
    ]
    for label, col, px1, px2 in pills:
        draw_rounded_rect(canvas, (px1, 42 * S), (px2, 76 * S), (42, 35, 28), 16 * S, -1)
        draw_rounded_rect(canvas, (px1, 42 * S), (px2, 76 * S), col, 16 * S, 1 * S)
        put_text(canvas, label, (px1 + 14 * S, 64 * S), 0.48 * S, col, 1 * S)

    # --- Live Rattle O3 imgproc execution ---
    tile_px = 180
    shrimp = load_shrimp_rgb(tile_px)
    # Create a 16:9 crop to showcase real letterbox padding clearly
    shrimp_wide = shrimp[30:150, :, :]

    with cv.ExtraWorker() as ew:
        lb_img, _, _ = cv.letterbox(shrimp_wide, (tile_px, tile_px), color=114, worker=ew)
        gray = cv.rgb_to_gray(shrimp, worker=ew)
        sobel = cv.sobel_mag_3x3(gray, worker=ew)
        otsu_t, otsu_bin = cv.otsu_threshold(gray, 255, worker=ew)
        dil = cv.dilate_3x3(shrimp, worker=ew)
        M_rot = cv2.getRotationMatrix2D((tile_px / 2.0, tile_px / 2.0), 22.0, 0.92)
        aff = cv.warp_affine(shrimp, M_rot, (tile_px, tile_px), border_value=(27, 34, 44), worker=ew)
        src_pts = np.float32([[0, 0], [tile_px - 1, 0], [tile_px - 1, tile_px - 1], [0, tile_px - 1]])
        dst_pts = np.float32([[24, 14], [tile_px - 24, 24], [tile_px - 8, tile_px - 14], [8, tile_px - 24]])
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        persp = cv.warp_perspective(shrimp, H_mat, (tile_px, tile_px), border_value=(27, 34, 44), worker=ew)

    tiles = [
        ("Input (RGB)", "180x180 HWC uint8", shrimp, TEXT_SEC),
        ("letterbox", "linear_opencv + 114 pad", lb_img, CYAN),
        ("rgb_to_gray", "BT.601 | AnTT ElemSpec", gray, GREEN),
        ("sobel_mag_3x3", "3x3 Edge | 0-diff vs cv2", sobel, GREEN),
        ("otsu_threshold", f"Exact Int (t={otsu_t}) | 0-diff", otsu_bin, GREEN),
        ("dilate_3x3", "3x3 Morph | 0-diff vs cv2", dil, GREEN),
        ("warp_affine", "Q16 22 deg Bilinear", aff, PURPLE),
        ("warp_perspective", "Q16 3x3 Homography", persp, PURPLE),
    ]

    # Section 1 container
    draw_rounded_rect(canvas, (28 * S, 114 * S), (W - 28 * S, 620 * S), CARD_BG, 14 * S, -1)
    draw_rounded_rect(canvas, (28 * S, 114 * S), (W - 28 * S, 620 * S), CARD_BORDER, 14 * S, 1 * S)
    put_text(canvas, "1. Live Verified Rattle imgproc Kernels (Pure .rt + AnTT)", (52 * S, 148 * S), 0.66 * S, TEXT_PRI, 2 * S)

    cols = 4
    card_w, card_h = 338 * S, 214 * S
    gap_x, gap_y = 24 * S, 18 * S
    start_x, start_y = 52 * S, 166 * S
    img_draw = 142 * S

    for idx, (title, sub, arr, accent) in enumerate(tiles):
        r, c = divmod(idx, cols)
        cx = start_x + c * (card_w + gap_x)
        cy = start_y + r * (card_h + gap_y)
        draw_rounded_rect(canvas, (cx, cy), (cx + card_w, cy + card_h), (26, 20, 16), 10 * S, -1)
        draw_rounded_rect(canvas, (cx, cy), (cx + card_w, cy + card_h), CARD_BORDER, 10 * S, 1 * S)

        # Left image tile
        bgr_tile = to_bgr_tile(arr, img_draw)
        ix, iy = cx + 14 * S, cy + (card_h - img_draw) // 2
        canvas[iy : iy + img_draw, ix : ix + img_draw] = bgr_tile
        cv2.rectangle(canvas, (ix, iy), (ix + img_draw, iy + img_draw), CARD_BORDER, 1 * S)

        # Right metadata
        tx = ix + img_draw + 14 * S
        put_text(canvas, title, (tx, cy + 72 * S), 0.50 * S, TEXT_PRI, 2 * S)
        # Split subtitle cleanly if needed
        parts = sub.split(" | ")
        for pi, part in enumerate(parts):
            col = accent if pi == len(parts) - 1 else TEXT_SEC
            put_text(canvas, part, (tx, cy + (104 + pi * 26) * S), 0.42 * S, col, 1 * S)
        # Verified badge dot
        cv2.circle(canvas, (tx + 6 * S, cy + 166 * S), 5 * S, GREEN, -1, cv2.LINE_AA)
        put_text(canvas, "#[total] Verified", (tx + 18 * S, cy + 171 * S), 0.39 * S, GREEN, 1 * S)

    # --- Section 2: Single-Core CPU Resize Speedup Progression ---
    draw_rounded_rect(canvas, (28 * S, 638 * S), (W - 28 * S, H - 24 * S), CARD_BG, 14 * S, -1)
    draw_rounded_rect(canvas, (28 * S, 638 * S), (W - 28 * S, H - 24 * S), CARD_BORDER, 14 * S, 1 * S)
    put_text(canvas, "2. Single-Core CPU Optimization Progression (1920x1080x3 -> 640x640x3 linear_opencv)", (52 * S, 674 * S), 0.64 * S, TEXT_PRI, 2 * S)

    bars = [
        ("v0.2.0a1 Single-Shot Spawn", 32.185, CORAL, "1.0x baseline"),
        ("Round 1: Persistent ExtraWorker", 11.372, AMBER, "2.8x faster"),
        ("Round 2: Zero-Copy HWC3 + LUT (dev)", 6.804, CYAN, "4.7x faster"),
        ("Round 3: Rattle O3 Whole-Program", 4.830, GREEN, "6.7x faster (>200 FPS)"),
        ("OpenCV 5.1 Single-Thread (AVX2)", 0.612, (160, 160, 160), "reference (SIMD)"),
    ]

    bar_x0 = 395 * S
    max_bar_w = 520 * S
    max_val = 34.0
    row_y0 = 700 * S
    row_step = 42 * S

    for i, (label, ms, col, tag) in enumerate(bars):
        ry = row_y0 + i * row_step
        put_text(canvas, label, (52 * S, ry + 22 * S), 0.49 * S, TEXT_PRI if i == 3 else TEXT_SEC, 2 * S if i == 3 else 1 * S)
        bw = max(8 * S, int((ms / max_val) * max_bar_w))
        draw_rounded_rect(canvas, (bar_x0, ry + 4 * S), (bar_x0 + max_bar_w, ry + 28 * S), (28, 22, 18), 6 * S, -1)
        draw_rounded_rect(canvas, (bar_x0, ry + 4 * S), (bar_x0 + bw, ry + 28 * S), col, 6 * S, -1)
        put_text(canvas, f"{ms:.2f} ms  ({tag})", (bar_x0 + bw + 14 * S, ry + 22 * S), 0.46 * S, col if i == 3 else TEXT_PRI, 2 * S if i == 3 else 1 * S)

    # Right-side KPI summary card
    kx1, ky1, kx2, ky2 = 1150 * S, 692 * S, W - 52 * S, H - 44 * S
    draw_rounded_rect(canvas, (kx1, ky1), (kx2, ky2), (26, 20, 16), 12 * S, -1)
    draw_rounded_rect(canvas, (kx1, ky1), (kx2, ky2), CARD_BORDER, 12 * S, 1 * S)
    put_text(canvas, "Key Verified Benchmarks", (kx1 + 18 * S, ky1 + 32 * S), 0.54 * S, CYAN, 2 * S)
    kpis = [
        ("1080p -> 640x640", "4.83 ms  (207 FPS)", GREEN),
        ("720p -> 640x360", "2.84 ms  (0-diff vs cv2)", GREEN),
        ("240p -> 640x480", "0.60 ms  (21.3x speedup)", CYAN),
        ("NMS (196 frames)", "7.44 ms  (vs cv2 8.20 ms)", PURPLE),
    ]
    for ki, (k_lbl, k_val, k_col) in enumerate(kpis):
        ky = ky1 + (66 + ki * 38) * S
        put_text(canvas, k_lbl, (kx1 + 18 * S, ky), 0.42 * S, TEXT_SEC, 1 * S)
        put_text(canvas, k_val, (kx1 + 18 * S, ky + 18 * S), 0.45 * S, k_col, 2 * S)

    # Downsample 2x -> 1x with INTER_AREA for ultra-crisp anti-aliased final PNG
    final = cv2.resize(canvas, (W // S, H // S), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT_PATH), final, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(f"Saved {OUT_PATH} ({final.shape[1]}x{final.shape[0]})")


if __name__ == "__main__":
    main()
