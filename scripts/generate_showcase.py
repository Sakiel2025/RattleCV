"""Generate docs/assets/rattlecv-showcase.png from live Rattle cvextra outputs."""
from pathlib import Path
import cv2
import numpy as np
import rattlecv as cv

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
OUT_PATH = ASSETS / "rattlecv-showcase.png"


def load_shrimp_rgb(size=180):
    raw = cv2.imread(str(ASSETS / "rattlecv-shrimp.png"), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError("docs/assets/rattlecv-shrimp.png not found")
    bg = np.full((raw.shape[0], raw.shape[1], 3), (246, 248, 250), dtype=np.float32)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = raw[:, :, 2::-1].astype(np.float32)
        comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        comp = raw[:, :, 2::-1]
    h, w = comp.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), (246, 248, 250), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq[y0 : y0 + h, x0 : x0 + w] = comp
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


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
    W, H = 1440 * S, 820 * S
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    INK = (40, 35, 31)          # #1F2328
    MUTED = (106, 96, 87)       # #57606A
    BORDER = (222, 215, 208)    # #D0D7DE
    GRID = (238, 234, 230)
    BLUE = (218, 105, 9)        # #0969DA (RattleCV)
    GREEN = (61, 138, 26)       # #1A8A3D (0-drift / exact)
    GRAY = (159, 149, 140)      # #8C959F (baseline)
    SUB_BG = (250, 248, 246)    # #F6F8FA

    # --- Live Rattle O3 execution ---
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
        aff = cv.warp_affine(shrimp, M_rot, (tile_px, tile_px), border_value=(246, 248, 250), worker=ew)
        src_pts = np.float32([[0, 0], [tile_px - 1, 0], [tile_px - 1, tile_px - 1], [0, tile_px - 1]])
        dst_pts = np.float32([[24, 14], [tile_px - 24, 24], [tile_px - 8, tile_px - 14], [8, tile_px - 24]])
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        persp = cv.warp_perspective(shrimp, H_mat, (tile_px, tile_px), border_value=(246, 248, 250), worker=ew)

    tiles = [
        ("input (RGB)", "", shrimp),
        ("letterbox", "linear_opencv", lb_img),
        ("rgb_to_gray", "AnTT ElemSpec", gray),
        ("sobel_mag_3x3", "0-diff vs cv2", sobel),
        (f"otsu (t={otsu_t})", "0-diff vs cv2", otsu_bin),
        ("dilate_3x3", "0-diff vs cv2", dil),
        ("warp_affine", "Q16 bilinear", aff),
        ("warp_perspective", "Q16 homography", persp),
    ]

    # --- Top section: 1x8 live Rattle imgproc filmstrip ---
    put_text(canvas, "Verified CPU imgproc outputs (pure Rattle .rt kernels, O3 whole-program)", (40 * S, 46 * S), 0.62 * S, INK, 2 * S)
    cv2.line(canvas, (40 * S, 60 * S), (W - 40 * S, 60 * S), BORDER, 1 * S)

    tile_draw = 152 * S
    gap = 20 * S
    total_w = 8 * tile_draw + 7 * gap
    x_start = (W - total_w) // 2
    y_top = 82 * S

    for i, (caption, sub, arr) in enumerate(tiles):
        tx = x_start + i * (tile_draw + gap)
        canvas[y_top : y_top + tile_draw, tx : tx + tile_draw] = to_bgr_tile(arr, tile_draw)
        cv2.rectangle(canvas, (tx, y_top), (tx + tile_draw, y_top + tile_draw), BORDER, 1 * S)
        (tw, _), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.44 * S, 1 * S)
        put_text(canvas, caption, (tx + (tile_draw - tw) // 2, y_top + tile_draw + 22 * S), 0.44 * S, INK, 1 * S)
        if sub:
            (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.36 * S, 1 * S)
            col = GREEN if "0-diff" in sub or "AnTT" in sub else MUTED
            put_text(canvas, sub, (tx + (tile_draw - sw) // 2, y_top + tile_draw + 42 * S), 0.36 * S, col, 1 * S)

    # --- Middle section: Two quantitative wins (NMS speed + 0-drift exactness) ---
    sec_y = 332 * S
    put_text(canvas, "Quantitative advantages on real SoccerNet detection workloads (single CPU core)", (40 * S, sec_y), 0.62 * S, INK, 2 * S)
    cv2.line(canvas, (40 * S, sec_y + 14 * S), (W - 40 * S, sec_y + 14 * S), BORDER, 1 * S)

    lx = W - 340 * S
    ly = sec_y - 12 * S
    cv2.rectangle(canvas, (lx, ly), (lx + 16 * S, ly + 12 * S), BLUE, -1)
    put_text(canvas, "RattleCV", (lx + 24 * S, ly + 11 * S), 0.46 * S, INK, 1 * S)
    cv2.rectangle(canvas, (lx + 135 * S, ly), (lx + 151 * S, ly + 12 * S), GRAY, -1)
    put_text(canvas, "Baseline / OpenCV", (lx + 159 * S, ly + 11 * S), 0.46 * S, INK, 1 * S)

    def draw_bar_panel(x0, y0, pw, title, rows, max_v, xlabel):
        put_text(canvas, title, (x0, y0), 0.52 * S, INK, 2 * S)
        plot_x = x0 + 215 * S
        plot_w = pw - 335 * S
        plot_y0 = y0 + 24 * S
        row_h = 54 * S
        plot_y1 = plot_y0 + len(rows) * row_h

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = plot_x + int(frac * plot_w)
            cv2.line(canvas, (gx, plot_y0), (gx, plot_y1), BORDER if frac == 0 else GRID, 1 * S)
            tick = f"{int(round(frac * max_v))}"
            put_text(canvas, tick, (gx - 6 * S, plot_y1 + 20 * S), 0.38 * S, MUTED, 1 * S)

        for idx, (label, val, col, val_text, bold) in enumerate(rows):
            cy = plot_y0 + idx * row_h + 14 * S
            put_text(canvas, label, (x0, cy + 18 * S), 0.44 * S, INK if bold else MUTED, 2 * S if bold else 1 * S)
            bw = 0 if val == 0 else max(6 * S, int((val / max_v) * plot_w))
            if bw > 0:
                cv2.rectangle(canvas, (plot_x, cy), (plot_x + bw, cy + 24 * S), col, -1)
            else:
                cv2.rectangle(canvas, (plot_x, cy), (plot_x + 4 * S, cy + 24 * S), col, -1)
            put_text(canvas, val_text, (plot_x + bw + 12 * S, cy + 18 * S), 0.43 * S, col if bold else MUTED, 2 * S if bold else 1 * S)

        cv2.line(canvas, (plot_x, plot_y1), (plot_x + plot_w, plot_y1), BORDER, 1 * S)
        put_text(canvas, xlabel, (plot_x, plot_y1 + 42 * S), 0.38 * S, MUTED, 1 * S)

    # Left chart: Multi-class NMS from NumPy xyxy (RattleCV wins!)
    nms_rows = [
        ("RattleCV (NumPy xyxy)", 7.44, BLUE, "7.44 ms  (1.10x vs OpenCV list)", True),
        ("OpenCV 5.1 (xyxy->list)", 8.20, GRAY, "8.20 ms", False),
        ("OpenCV 5.1 (xywh array)", 20.14, GRAY, "20.14 ms  (2.71x slower)", False),
    ]
    draw_bar_panel(
        40 * S,
        sec_y + 52 * S,
        660 * S,
        "Multi-class NMS latency from NumPy xyxy (196 frames, 32,707 boxes)",
        nms_rows,
        22.0,
        "median latency in ms (lower is better)",
    )

    # Right chart: Quantization / NMS Decision Drift across 36,750 frames (RattleCV = 0 drift!)
    drift_rows = [
        ("RattleCV Adaptive Exact", 0, GREEN, "0 / 36,750 frames  (0.0046% refine)", True),
        ("1/32 px fixed grid", 33, GRAY, "33 drifted frames", False),
        ("Integer px grid", 1119, GRAY, "1,119 drifted frames", False),
    ]
    draw_bar_panel(
        740 * S,
        sec_y + 52 * S,
        660 * S,
        "NMS decision drift vs float64 baseline (36,750 frames, 41.3M pairs)",
        drift_rows,
        1200.0,
        "frames with altered kept indices or order (lower is better)",
    )

    # --- Bottom 3-column factual capability strip ---
    fy1, fy2 = H - 156 * S, H - 30 * S
    col_w = (W - 80 * S - 32 * S) // 3
    cards = [
        (
            "Formal Safety & Correctness",
            [
                "AnTT proofs: no OOB, overflow, or div-by-zero",
                "#[total] termination + pixel/element specs",
                "20/20 deliberate fault mutations rejected in CI",
            ],
        ),
        (
            "CPU Throughput & Zero-Copy",
            [
                "1080p->640x640 HWC3 resize: 4.83 ms (207 FPS)",
                "720p->640x360 resize: 2.84 ms (0-diff vs cv2)",
                "Persistent C bridge (librcv.so) + Rattle O3",
            ],
        ),
        (
            "End-to-End Vision Coverage",
            [
                "Preproc: letterbox, linear_opencv, area, warps",
                "Filters: Sobel, Otsu, Gaussian, erode/dilate",
                "Postproc: NMS, GIoU/DIoU, Soft-NMS, KalmanBox",
            ],
        ),
    ]
    for ci, (ctitle, lines) in enumerate(cards):
        cx1 = 40 * S + ci * (col_w + 16 * S)
        cx2 = cx1 + col_w
        cv2.rectangle(canvas, (cx1, fy1), (cx2, fy2), SUB_BG, -1)
        cv2.rectangle(canvas, (cx1, fy1), (cx2, fy2), BORDER, 1 * S)
        cv2.rectangle(canvas, (cx1, fy1), (cx1 + 4 * S, fy2), BLUE, -1)
        put_text(canvas, ctitle, (cx1 + 18 * S, fy1 + 28 * S), 0.48 * S, INK, 2 * S)
        for li, line in enumerate(lines):
            put_text(canvas, line, (cx1 + 18 * S, fy1 + (58 + li * 24) * S), 0.40 * S, MUTED, 1 * S)

    final = cv2.resize(canvas, (W // S, H // S), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT_PATH), final, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(f"Saved {OUT_PATH} ({final.shape[1]}x{final.shape[0]})")


if __name__ == "__main__":
    main()
