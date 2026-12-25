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
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import rattlecv as rcv


def make_demo_scene(w: int = 384, h: int = 256) -> np.ndarray:
    """Create a rich scene with soft gradients, textures, and crisp shapes so blur/Canny sliders have obvious visual effect."""
    yy, xx = np.mgrid[0:h, 0:w]
    # Soft warm-paper gradient + gentle wave texture so Canny thresholds visibly sweep from dense to sparse edges
    wave = (14.0 * np.sin(xx * 0.14) * np.cos(yy * 0.14)).astype(np.int16)
    r = np.clip(242 - (xx * 24) // w + wave, 0, 255).astype(np.uint8)
    g = np.clip(240 - (yy * 28) // h + wave, 0, 255).astype(np.uint8)
    b = np.clip(232 + (xx * 14) // w - wave, 0, 255).astype(np.uint8)
    canvas = np.stack([r, g, b], axis=-1)
    # Geometric shapes + detection box
    canvas = rcv.draw_rect(canvas, (28, 56), (176, 196), (15, 118, 110), thickness=3)
    canvas = rcv.draw_circle(canvas, (102, 126), 44, (194, 65, 12), filled=True)
    canvas = rcv.draw_circle(canvas, (278, 134), 56, (24, 24, 27), filled=False)
    canvas = rcv.draw_rect(canvas, (238, 94), (318, 174), (15, 118, 110), thickness=2)
    canvas = rcv.draw_line(canvas, (176, 126), (238, 134), (194, 65, 12))
    # Verified 5x7 bitmap labels
    canvas = rcv.draw_rect(canvas, (28, 34), (176, 54), (15, 118, 110), thickness=0)
    canvas = rcv.draw_text(canvas, "RATTLECV PROVED", (34, 40), (255, 255, 255), scale=1)
    canvas = rcv.draw_text(canvas, "CLICK TO DRAW", (28, 218), (24, 24, 27), scale=2)
    return canvas


def main():
    with rcv.ExtraWorker() as ew:
        ew_lock = threading.Lock()
        scene = [make_demo_scene()]
        gray = [rcv.rgb_to_gray(scene[0], worker=ew)]

        params = {"blur": 1, "low": 25, "high": 90}

        def render_edges(note="click to mark"):
            with ew_lock:
                ksize = 2 * params["blur"] + 1
                t0 = time.perf_counter()
                blurred = rcv.gaussian_blur(gray[0], ksize, worker=ew) if ksize > 1 else gray[0]
                edges = rcv.canny(blurred, params["low"], max(params["low"] + 1, params["high"]), worker=ew)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                # Every parameter change is a sample too. Publish both sides together.
                rcv.imshow("Original", scene[0], meta=note, history=60, history_group=1)
                rcv.imshow(
                    "Canny",
                    edges,
                    history=60, history_group=1,
                    meta=f"k={ksize} · {dt_ms:.1f}ms",
                )

        url = rcv.serve(port=int(os.environ.get("RATTLECV_GUI_PORT", "0")))
        rcv.named_window("Original")
        rcv.named_window("Canny")

        def on_mouse(event, x, y, flags, param):
            if event == rcv.EVENT_LBUTTONDOWN:
                with ew_lock:
                    scene[0] = rcv.draw_circle(scene[0], (x, y), 6, (194, 65, 12), filled=True, worker=ew)
                    gray[0] = rcv.rgb_to_gray(scene[0], worker=ew)
                render_edges(f"dot ({x},{y})")

        rcv.set_mouse_callback("Original", on_mouse)

        def on_blur(v):
            params["blur"] = v
            render_edges()

        def on_low(v):
            params["low"] = v
            render_edges()

        def on_high(v):
            params["high"] = v
            render_edges()

        rcv.create_trackbar("blur_radius", "Canny", params["blur"], 7, on_blur)
        rcv.create_trackbar("canny_low", "Canny", params["low"], 250, on_low)
        rcv.create_trackbar("canny_high", "Canny", params["high"], 255, on_high)

        render_edges()
        print(f"Open {url} in your browser. Press 'q' or Esc in the browser (or Ctrl-C here) to quit.")
        try:
            while True:
                k = rcv.wait_key(500)
                if k in (27, ord("q"), ord("Q")):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            rcv.destroy_all_windows()


if __name__ == "__main__":
    main()
