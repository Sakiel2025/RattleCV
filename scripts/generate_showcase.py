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
    # Composite RGBA onto clean light neutral background (#F6F8FA)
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
    W, H = 1440 * S, 800 * S
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    # Restrained paper / engineering palette (BGR)
    INK = (40, 35, 31)          # #1F2328
    MUTED = (106, 96, 87)       # #57606A
    BORDER = (222, 215, 208)    # #D0D7DE
    GRID = (238, 234, 230)
    BLUE = (218, 105, 9)        # #0969DA (RattleCV)
    GRAY = (159, 149, 140)      # #8C959F (OpenCV)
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
        ("input (RGB)", shrimp),
        ("letterbox", lb_img),
        ("rgb_to_gray", gray),
        ("sobel_mag_3x3", sobel),
        (f"otsu (t={otsu_t})", otsu_bin),
        ("dilate_3x3", dil),
        ("warp_affine", aff),
        ("warp_perspective", persp),
    ]

    # --- Top section: 1x8 or 2x4 clean image strip ---
    # 1x8 horizontal filmstrip looks super clean and publication-grade!
    put_text(canvas, "imgproc outputs (executed by compiled Rattle binary)", (40 * S, 48 * S), 0.62 * S, INK, 2 * S)
    cv2.line(canvas, (40 * S, 62 * S), (W - 40 * S, 62 * S), BORDER, 1 * S)

    tile_draw = 152 * S
    gap = 20 * S
    total_w = 8 * tile_draw + 7 * gap
    x_start = (W - total_w) // 2
    y_top = 86 * S

    for i, (caption, arr) in enumerate(tiles):
        tx = x_start + i * (tile_draw + gap)
        canvas[y_top : y_top + tile_draw, tx : tx + tile_draw] = to_bgr_tile(arr, tile_draw)
        cv2.rectangle(canvas, (tx, y_top), (tx + tile_draw, y_top + tile_draw), BORDER, 1 * S)
        # Center caption under tile
        (tw, _), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.44 * S, 1 * S)
        put_text(canvas, caption, (tx + (tile_draw - tw) // 2, y_top + tile_draw + 24 * S), 0.44 * S, INK, 1 * S)

    # --- Bottom section: Two-panel paper-style CPU comparison ---
    sec_y = 320 * S
    put_text(canvas, "Single-core CPU comparison: RattleCV vs OpenCV 5.1 (i9-14900HX, WSL2, taskset -c 2)", (40 * S, sec_y), 0.62 * S, INK, 2 * S)
    cv2.line(canvas, (40 * S, sec_y + 14 * S), (W - 40 * S, sec_y + 14 * S), BORDER, 1 * S)

    # Legend (top right of bottom section)
    lx = W - 340 * S
    ly = sec_y - 12 * S
    cv2.rectangle(canvas, (lx, ly), (lx + 16 * S, ly + 12 * S), BLUE, -1)
    put_text(canvas, "RattleCV", (lx + 24 * S, ly + 11 * S), 0.46 * S, INK, 1 * S)
    cv2.rectangle(canvas, (lx + 135 * S, ly), (lx + 151 * S, ly + 12 * S), GRAY, -1)
    put_text(canvas, "OpenCV 5.1", (lx + 159 * S, ly + 11 * S), 0.46 * S, INK, 1 * S)

    def draw_bar_panel(x0, y0, pw, title, rows, max_v, unit="ms"):
        put_text(canvas, title, (x0, y0), 0.54 * S, INK, 2 * S)
        plot_x = x0 + 210 * S
        plot_w = pw - 295 * S
        plot_y0 = y0 + 22 * S
        row_h = 48 * S
        plot_y1 = plot_y0 + len(rows) * row_h

        # Subtle vertical gridlines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = plot_x + int(frac * plot_w)
            cv2.line(canvas, (gx, plot_y0), (gx, plot_y1), BORDER if frac == 0 else GRID, 1 * S)
            tick = f"{frac * max_v:.0f}" if max_v >= 10 else f"{frac * max_v:.1f}"
            put_text(canvas, tick, (gx - 8 * S, plot_y1 + 20 * S), 0.38 * S, MUTED, 1 * S)

        for idx, (label, val, is_rattle, note) in enumerate(rows):
            cy = plot_y0 + idx * row_h + 12 * S
            put_text(canvas, label, (x0, cy + 17 * S), 0.44 * S, INK if is_rattle else MUTED, 1 * S)
            bw = max(4 * S, int((val / max_v) * plot_w))
            col = BLUE if is_rattle else GRAY
            cv2.rectangle(canvas, (plot_x, cy), (plot_x + bw, cy + 22 * S), col, -1)
            txt = f"{val:.2f} {unit}" + (f" ({note})" if note else "")
            put_text(canvas, txt, (plot_x + bw + 10 * S, cy + 17 * S), 0.42 * S, INK if is_rattle else MUTED, 2 * S if is_rattle else 1 * S)

        cv2.line(canvas, (plot_x, plot_y1), (plot_x + plot_w, plot_y1), BORDER, 1 * S)
        put_text(canvas, "median latency (ms, lower is better)", (plot_x, plot_y1 + 42 * S), 0.38 * S, MUTED, 1 * S)

    # Left chart: NMS
    nms_rows = [
        ("RattleCV (xyxy)", 7.44, True, ""),
        ("OpenCV (xyxy->list)", 8.20, False, ""),
        ("OpenCV (xywh array)", 20.14, False, ""),
        ("OpenCV (xywh list)", 5.51, False, ""),
    ]
    draw_bar_panel(40 * S, sec_y + 52 * S, 640 * S, "Multi-class NMS (196 SoccerNet frames, 32,707 boxes)", nms_rows, 22.0)

    # Right chart: Resize
    rz_rows = [
        ("RattleCV 1080p->640", 4.83, True, "207 FPS"),
        ("OpenCV 1080p->640", 0.61, False, "AVX2"),
        ("RattleCV 720p->360", 2.84, True, "0-diff"),
        ("OpenCV 720p->360", 0.24, False, "AVX2"),
    ]
    draw_bar_panel(740 * S, sec_y + 52 * S, 660 * S, "Whole-image HWC3 bilinear resize (linear_opencv vs INTER_LINEAR)", rz_rows, 5.2)

    # --- Compact factual footer strip ---
    fy = H - 96 * S
    cv2.rectangle(canvas, (40 * S, fy), (W - 40 * S, H - 30 * S), SUB_BG, -1)
    cv2.rectangle(canvas, (40 * S, fy), (W - 40 * S, H - 30 * S), BORDER, 1 * S)
    put_text(
        canvas,
        "Verification scope: AnTT machine-checked bounds, overflow, termination (#[total]), pixel specs, and 20/20 negative controls.",
        (60 * S, fy + 26 * S),
        0.44 * S,
        INK,
        1 * S,
    )
    put_text(
        canvas,
        "Numerical parity: 0/36,750 frame drift in adaptive NMS; byte-exact vs OpenCV 5.1 on sobel_mag_3x3, otsu_threshold, erode_3x3, dilate_3x3, rotate.",
        (60 * S, fy + 50 * S),
        0.43 * S,
        MUTED,
        1 * S,
    )

    final = cv2.resize(canvas, (W // S, H // S), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT_PATH), final, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(f"Saved {OUT_PATH} ({final.shape[1]}x{final.shape[0]})")


if __name__ == "__main__":
    main()
