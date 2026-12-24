"""Interactive demo for the RattleCV branded WebGUI & verified drawing/filtering pipeline.

Run:
    python3 python/demo_gui.py

Then open the printed http://127.0.0.1:<port>/ URL in your browser (works from WSL2 & SSH!).
Drag the live trackbars to tune verified Gaussian blur + Canny thresholds in real time,
switch to "Compare" mode to scrub the split curtain, hover pixels for live (x, y) RGB,
or press 'q' / Esc in the browser window to exit.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import rattlecv as cv


def make_demo_scene(w: int = 384, h: int = 256) -> np.ndarray:
    """Create a clean editorial-toned scene annotated with verified Rattle drawing ops."""
    canvas = np.full((h, w, 3), [247, 246, 242], dtype=np.uint8)
    # Subtle grid lines
    for x in range(32, w, 32):
        canvas = cv.draw_line(canvas, (x, 0), (x, h - 1), (229, 226, 217))
    for y in range(32, h, 32):
        canvas = cv.draw_line(canvas, (0, y), (w - 1, y), (229, 226, 217))
    # Geometric shapes + detection box
    canvas = cv.draw_rect(canvas, (28, 56), (176, 196), (15, 118, 110), thickness=3)
    canvas = cv.draw_circle(canvas, (102, 126), 44, (194, 65, 12), filled=True)
    canvas = cv.draw_circle(canvas, (278, 134), 56, (24, 24, 27), filled=False)
    canvas = cv.draw_rect(canvas, (238, 94), (318, 174), (15, 118, 110), thickness=2)
    canvas = cv.draw_line(canvas, (176, 126), (238, 134), (194, 65, 12))
    # Verified 5x7 bitmap labels
    canvas = cv.draw_rect(canvas, (28, 34), (176, 54), (15, 118, 110), thickness=0)
    canvas = cv.draw_text(canvas, "RATTLECV PROVED", (34, 40), (255, 255, 255), scale=1)
    canvas = cv.draw_text(canvas, "SEE IT. BOX IT. PROVE IT.", (28, 218), (24, 24, 27), scale=2)
    return canvas


def main():
    with cv.ExtraWorker() as ew:
        scene = make_demo_scene()
        gray = cv.rgb_to_gray(scene, worker=ew)

        params = {"blur": 1, "low": 40, "high": 120}

        def render_edges():
            ksize = 2 * params["blur"] + 1
            t0 = time.perf_counter()
            blurred = cv.gaussian_blur(gray, ksize, worker=ew) if ksize > 1 else gray
            edges = cv.canny(blurred, params["low"], max(params["low"] + 1, params["high"]), worker=ew)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cv.imshow(
                "Verified Canny",
                edges,
                meta=f"proved = True · k={ksize} · {dt_ms:.2f} ms",
                worker=ew,
            )

        url = cv.imshow("Original Scene", scene, meta="proved = True · draw_* + encode_bmp", port=int(os.environ.get("RATTLECV_GUI_PORT", "0")), worker=ew)
        render_edges()

        def on_blur(v):
            params["blur"] = v
            render_edges()

        def on_low(v):
            params["low"] = v
            render_edges()

        def on_high(v):
            params["high"] = v
            render_edges()

        cv.create_trackbar("blur_radius", "Verified Canny", params["blur"], 7, on_blur)
        cv.create_trackbar("canny_low", "Verified Canny", params["low"], 250, on_low)
        cv.create_trackbar("canny_high", "Verified Canny", params["high"], 255, on_high)

        print(f"Open {url} in your browser. Press 'q' or Esc in the browser (or Ctrl-C here) to quit.")
        try:
            while True:
                k = cv.wait_key(500)
                if k in (27, ord("q"), ord("Q")):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            cv.destroy_all_windows()


if __name__ == "__main__":
    main()
