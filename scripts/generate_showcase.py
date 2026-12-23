"""Generate docs/assets/rattlecv-showcase.png live from verified Rattle O3 kernels."""
from pathlib import Path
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
    bg = np.full((raw.shape[0], raw.shape[1], 3), (27, 34, 44), dtype=np.float32)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = raw[:, :, 2::-1].astype(np.float32)
        comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        comp = raw[:, :, 2::-1]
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
    return arr[:, :, ::-1]


def main():
    S = 2
    W, H = 1520 * S, 940 * S
    canvas = np.full((H, W, 3), (23, 17, 13), dtype=np.uint8)  # #0D1117 BGR

    CARD_BG = (34, 27, 22)
    INNER_BG = (26, 20, 16)
    CARD_BORDER = (61, 54, 48)
    TEXT_PRI = (245, 240, 236)
    TEXT_SEC = (176, 160, 148)
    CYAN = (255, 166, 88)       # #58A6FF
    GREEN = (80, 185, 63)       # #3FB950
    CORAL = (102, 129, 247)     # #F78166
    AMBER = (60, 180, 235)      # #EBB43C
    PURPLE = (247, 150, 188)    # #BC96F7
    GRAY_BAR = (145, 138, 132)

    # --- Header ---
    draw_rounded_rect(canvas, (28 * S, 22 * S), (W - 28 * S, 98 * S), CARD_BG, 14 * S, -1)
    draw_rounded_rect(canvas, (28 * S, 22 * S), (W - 28 * S, 98 * S), CARD_BORDER, 14 * S, 1 * S)
    put_text(canvas, "RattleCV", (52 * S, 62 * S), 1.15 * S, TEXT_PRI, 2 * S)
    put_text(canvas, "Formally Verified CPU Computer Vision Suite (Pure Rattle + AnTT)", (246 * S, 62 * S), 0.70 * S, TEXT_SEC, 2 * S)
    put_text(canvas, "See it. Box it. Prove it.  |  Live outputs rendered by compiled Rattle O3 binary", (52 * S, 86 * S), 0.45 * S, CYAN, 1 * S)

    pills = [
        ("AnTT Machine-Checked", GREEN, 1054 * S, 1262 * S),
        ("20/20 Neg Proofs", CYAN, 1274 * S, 1446 * S),
    ]
    for label, col, px1, px2 in pills:
        draw_rounded_rect(canvas, (px1, 42 * S), (px2, 76 * S), (42, 35, 28), 16 * S, -1)
        draw_rounded_rect(canvas, (px1, 42 * S), (px2, 76 * S), col, 16 * S, 1 * S)
        put_text(canvas, label, (px1 + 14 * S, 64 * S), 0.46 * S, col, 1 * S)

    # --- Live Rattle O3 imgproc execution ---
    tile_px = 180
    shrimp = load_shrimp_rgb(tile_px)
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

    # --- Section 1: Live Verified imgproc Gallery ---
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
        draw_rounded_rect(canvas, (cx, cy), (cx + card_w, cy + card_h), INNER_BG, 10 * S, -1)
        draw_rounded_rect(canvas, (cx, cy), (cx + card_w, cy + card_h), CARD_BORDER, 10 * S, 1 * S)

        bgr_tile = to_bgr_tile(arr, img_draw)
        ix, iy = cx + 14 * S, cy + (card_h - img_draw) // 2
        canvas[iy : iy + img_draw, ix : ix + img_draw] = bgr_tile
        cv2.rectangle(canvas, (ix, iy), (ix + img_draw, iy + img_draw), CARD_BORDER, 1 * S)

        tx = ix + img_draw + 14 * S
        put_text(canvas, title, (tx, cy + 72 * S), 0.50 * S, TEXT_PRI, 2 * S)
        parts = sub.split(" | ")
        for pi, part in enumerate(parts):
            col = accent if pi == len(parts) - 1 else TEXT_SEC
            put_text(canvas, part, (tx, cy + (104 + pi * 26) * S), 0.42 * S, col, 1 * S)
        cv2.circle(canvas, (tx + 6 * S, cy + 166 * S), 5 * S, GREEN, -1, cv2.LINE_AA)
        put_text(canvas, "#[total] Verified", (tx + 18 * S, cy + 171 * S), 0.39 * S, GREEN, 1 * S)

    # --- Section 2: RattleCV vs OpenCV 5.1 Head-to-Head ---
    draw_rounded_rect(canvas, (28 * S, 638 * S), (W - 28 * S, H - 24 * S), CARD_BG, 14 * S, -1)
    draw_rounded_rect(canvas, (28 * S, 638 * S), (W - 28 * S, H - 24 * S), CARD_BORDER, 14 * S, 1 * S)
    put_text(canvas, "2. RattleCV vs OpenCV 5.1 — Single-Core CPU Performance & Formal Guarantees", (52 * S, 672 * S), 0.64 * S, TEXT_PRI, 2 * S)

    # Sub-panel A: Multi-Class NMS (196 SoccerNet frames, NumPy xyxy)
    ax1, ay1, ax2, ay2 = 52 * S, 690 * S, 512 * S, H - 42 * S
    draw_rounded_rect(canvas, (ax1, ay1), (ax2, ay2), INNER_BG, 10 * S, -1)
    draw_rounded_rect(canvas, (ax1, ay1), (ax2, ay2), CARD_BORDER, 10 * S, 1 * S)
    put_text(canvas, "Multi-Class NMS (196 frames, 32.7k boxes)", (ax1 + 16 * S, ay1 + 30 * S), 0.48 * S, CYAN, 2 * S)
    nms_bars = [
        ("RattleCV (NumPy xyxy)", 7.44, GREEN, "7.44 ms  (Faster!)"),
        ("OpenCV 5.1 (NumPy xyxy)", 8.20, GRAY_BAR, "8.20 ms"),
        ("OpenCV 5.1 (xywh array)", 20.14, CORAL, "20.14 ms"),
        ("OpenCV 5.1 (pre-built list)", 5.51, AMBER, "5.51 ms"),
    ]
    for i, (lbl, ms, col, val_s) in enumerate(nms_bars):
        by = ay1 + (52 + i * 38) * S
        put_text(canvas, lbl, (ax1 + 16 * S, by + 10 * S), 0.40 * S, TEXT_PRI if i == 0 else TEXT_SEC, 2 * S if i == 0 else 1 * S)
        bx0 = ax1 + 16 * S
        bw_max = 260 * S
        bw = max(6 * S, int((ms / 22.0) * bw_max))
        draw_rounded_rect(canvas, (bx0, by + 16 * S), (bx0 + bw_max, by + 28 * S), (36, 30, 25), 4 * S, -1)
        draw_rounded_rect(canvas, (bx0, by + 16 * S), (bx0 + bw, by + 28 * S), col, 4 * S, -1)
        put_text(canvas, val_s, (bx0 + bw_max + 12 * S, by + 26 * S), 0.40 * S, col if i == 0 else TEXT_PRI, 2 * S if i == 0 else 1 * S)

    # Sub-panel B: Whole-Image Resize (Single-Core CPU)
    bx1, by1, bx2, by2 = 532 * S, 690 * S, 1002 * S, H - 42 * S
    draw_rounded_rect(canvas, (bx1, by1), (bx2, by2), INNER_BG, 10 * S, -1)
    draw_rounded_rect(canvas, (bx1, by1), (bx2, by2), CARD_BORDER, 10 * S, 1 * S)
    put_text(canvas, "Whole-Image Resize (1 CPU Core, HWC3)", (bx1 + 16 * S, by1 + 30 * S), 0.48 * S, CYAN, 2 * S)
    rz_bars = [
        ("RattleCV 1080p->640x640", 4.83, GREEN, "4.83 ms  (207 FPS)"),
        ("OpenCV 5.1 1080p->640x640", 0.61, GRAY_BAR, "0.61 ms  (AVX2)"),
        ("RattleCV 720p->640x360", 2.84, CYAN, "2.84 ms  (0-diff)"),
        ("OpenCV 5.1 720p->640x360", 0.24, GRAY_BAR, "0.24 ms  (AVX2)"),
    ]
    for i, (lbl, ms, col, val_s) in enumerate(rz_bars):
        by = by1 + (52 + i * 38) * S
        put_text(canvas, lbl, (bx1 + 16 * S, by + 10 * S), 0.40 * S, TEXT_PRI if i in (0, 2) else TEXT_SEC, 2 * S if i == 0 else 1 * S)
        bar_x = bx1 + 16 * S
        bw_max = 260 * S
        bw = max(6 * S, int((ms / 5.2) * bw_max))
        draw_rounded_rect(canvas, (bar_x, by + 16 * S), (bar_x + bw_max, by + 28 * S), (36, 30, 25), 4 * S, -1)
        draw_rounded_rect(canvas, (bar_x, by + 16 * S), (bar_x + bw, by + 28 * S), col, 4 * S, -1)
        put_text(canvas, val_s, (bar_x + bw_max + 12 * S, by + 26 * S), 0.40 * S, col if i in (0, 2) else TEXT_PRI, 2 * S if i == 0 else 1 * S)

    # Sub-panel C: Formal Verification vs OpenCV C++
    cx1, cy1, cx2, cy2 = 1022 * S, 690 * S, W - 52 * S, H - 42 * S
    draw_rounded_rect(canvas, (cx1, cy1), (cx2, cy2), INNER_BG, 10 * S, -1)
    draw_rounded_rect(canvas, (cx1, cy1), (cx2, cy2), CARD_BORDER, 10 * S, 1 * S)
    put_text(canvas, "Formal Guarantees vs OpenCV C++", (cx1 + 16 * S, cy1 + 30 * S), 0.48 * S, PURPLE, 2 * S)
    put_text(canvas, "Property", (cx1 + 16 * S, cy1 + 58 * S), 0.39 * S, TEXT_SEC, 1 * S)
    put_text(canvas, "RattleCV", (cx1 + 215 * S, cy1 + 58 * S), 0.39 * S, GREEN, 2 * S)
    put_text(canvas, "OpenCV", (cx1 + 345 * S, cy1 + 58 * S), 0.39 * S, TEXT_SEC, 1 * S)
    cv2.line(canvas, (cx1 + 16 * S, cy1 + 66 * S), (cx2 - 16 * S, cy1 + 66 * S), CARD_BORDER, 1 * S)

    rows = [
        ("Memory / OOB / Overflow", "AnTT Proved", "Unproved"),
        ("Exact Rational IoU/NMS", "0/36,750 diff", "Float32"),
        ("Loop Termination", "#[total] Proved", "Unproved"),
        ("Pixel-Exact Parity Ops", "5 ops 0-diff", "Reference"),
    ]
    for ri, (prop, r_val, cv_val) in enumerate(rows):
        ry = cy1 + (92 + ri * 30) * S
        put_text(canvas, prop, (cx1 + 16 * S, ry), 0.40 * S, TEXT_PRI, 1 * S)
        put_text(canvas, r_val, (cx1 + 215 * S, ry), 0.40 * S, GREEN, 2 * S)
        put_text(canvas, cv_val, (cx1 + 345 * S, ry), 0.40 * S, TEXT_SEC, 1 * S)

    final = cv2.resize(canvas, (W // S, H // S), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT_PATH), final, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(f"Saved {OUT_PATH} ({final.shape[1]}x{final.shape[0]})")


if __name__ == "__main__":
    main()
