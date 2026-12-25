"""Interactive CV debugging, numerical inspection & reproducible validation tools for RattleCV.

Built on top of verified Rattle kernels (`op 102` diff heatmap, `encode_bmp`, `encode_qoi`,
`draw_rect`, `draw_circle`, `draw_text`, `adaptive_detect`) and the pure-Rattle `cvgui` server:
  - diff_heatmap / compare: exact pixel-wise error analysis (MAE, RMSE, PSNR, max_loc, heatmap)
  - inspect_detections: interactive NMS decision & numerical divergence inspector
  - tensor_view: multi-dimensional float/int/bool tensor & optical-flow viewer with NaN/Inf detection
  - capture_on: rolling ring-buffer anomaly clip capturer (QOI lossless)
  - pipeline: step-by-step visual pipeline profiler context manager
  - export_case / verify_case: self-contained reproducible failure bundle export & checksum check
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import platform
import re
import struct
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

from ._gui import (
    EVENT_LBUTTONDOWN,
    EVENT_MOUSEMOVE,
    create_trackbar,
    display_overlay,
    display_status_bar,
    imshow,
    set_mouse_callback,
)
from ._imgproc import (
    _exec,
    draw_circle,
    draw_rect,
    draw_text,
    encode_bmp,
    encode_qoi,
)


def _import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("rattlecv debugging tools require numpy") from exc
    return np


def _to_u8_rgb(np, image):
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("expected uint8 image")
    if arr.ndim == 2:
        return np.ascontiguousarray(np.stack([arr, arr, arr], axis=-1))
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    raise ValueError("expected shape (H, W) or (H, W, 3)")


def diff_heatmap(reference, result, *, threshold=1, gain=8, worker=None):
    """Verified Rattle `op 102` exact pixel-wise diff statistics and amplified heatmap.

    Returns ``(heatmap_rgb, stats_dict)``.
    """
    np = _import_numpy()
    a = _to_u8_rgb(np, reference)
    b = _to_u8_rgb(np, result)
    if a.shape != b.shape:
        raise ValueError(f"image shapes must match: {a.shape} != {b.shape}")
    h, w, _ = a.shape
    if not (1 <= w <= 8192 and 1 <= h <= 8192):
        raise ValueError('image dimensions must be in [1, 8192]')
    th = max(0, min(255, int(threshold)))
    gn = max(1, min(64, int(gain)))
    n = 3 * w * h
    out = np.empty(33 + n, dtype=np.uint8)
    payload = struct.pack("<5H", 102, w, h, th, gn) + a.tobytes() + b.tobytes()
    _exec(payload, out, worker)
    raw = out.tobytes()
    max_d, changed, sum_abs, sum_sq, max_x, max_y = struct.unpack("<BQQQII", raw[:33])
    heatmap = np.frombuffer(raw[33:], dtype=np.uint8).reshape(h, w, 3).copy()
    total_vals = float(3 * w * h)
    total_pix = float(w * h)
    mae = sum_abs / total_vals
    mse = sum_sq / total_vals
    rmse = math.sqrt(mse)
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    # The kernel counts threshold crossings. Exact equality is independent of the slider.
    different = changed
    if th > 1 and max_d:
        different = sum(int(np.count_nonzero(np.any(a[i:i+128] != b[i:i+128], axis=2)))
                        for i in range(0, h, 128))
    exact_pct = 100.0 * (1.0 - different / total_pix)
    stats = {
        "max_error": int(max_d),
        "max_loc": (int(max_x), int(max_y)),
        "changed_pixels": int(changed),
        "total_pixels": int(w * h),
        "exact_match_pct": round(exact_pct, 4),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "psnr": float("inf") if math.isinf(psnr) else round(psnr, 4),
    }
    return heatmap, stats


def compare(name, reference, result, *, threshold=1, gain=8, port=0, open_browser=False, worker=None):
    """Interactive Image Diff analyzer backed by verified Rattle `op 102`.

    Displays Reference, Result, and amplified Difference Heatmap (with max-error locator
    and live `error_threshold` / `gain` trackbars). Returns the exact error statistics dict.
    """
    np = _import_numpy()
    a = _to_u8_rgb(np, reference)
    b = _to_u8_rgb(np, result)
    state = {"th": max(0, min(255, int(threshold))), "gain": max(1, min(64, int(gain)))}
    lock = threading.Lock()
    latest = [{}]

    win_ref = f"{name} · Ref"
    win_res = f"{name} · Result"
    win_diff = f"{name} · Diff"

    url = imshow(win_ref, a, meta="reference", port=port, open_browser=open_browser)
    imshow(win_res, b, meta="result")

    def _render():
        with lock:
            hmap, st = diff_heatmap(a, b, threshold=state["th"], gain=state["gain"], worker=worker)
            latest[0] = st
            vis = hmap
            if st["max_error"] > 0:
                vis = draw_circle(vis, st["max_loc"], 8, (255, 255, 255), filled=False, worker=worker)
            psnr_s = "inf" if math.isinf(st["psnr"]) else f"{st['psnr']:.1f}dB"
            meta = f"max={st['max_error']} · exact={st['exact_match_pct']:.2f}% · PSNR={psnr_s}"
            imshow(win_diff, vis, meta=meta)
            display_status_bar(
                win_diff,
                f"MAE={st['mae']:.4f} RMSE={st['rmse']:.4f} changed={st['changed_pixels']} max@{st['max_loc']}",
            )

    _render()

    def _on_th(v):
        state["th"] = v
        _render()

    def _on_gain(v):
        state["gain"] = max(1, v)
        _render()

    create_trackbar("err_thresh", win_diff, state["th"], 255, _on_th)
    create_trackbar("gain", win_diff, state["gain"], 64, _on_gain)
    out = dict(latest[0])
    out["url"] = url
    return out


def _exact_iou_fraction(box_a, box_b) -> Fraction:
    ax1, ay1, ax2, ay2 = (Fraction(float(v)) for v in box_a)
    bx1, by1, bx2, by2 = (Fraction(float(v)) for v in box_b)
    iw = max(Fraction(0), min(ax2, bx2) - max(ax1, bx1))
    ih = max(Fraction(0), min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return Fraction(0)
    area_a = max(Fraction(0), ax2 - ax1) * max(Fraction(0), ay2 - ay1)
    area_b = max(Fraction(0), bx2 - bx1) * max(Fraction(0), by2 - by1)
    union = area_a + area_b - inter
    return Fraction(0) if union <= 0 else inter / union


def _fp32_iou(np, box_a, box_b) -> float:
    a = np.asarray(box_a, dtype=np.float32)
    b = np.asarray(box_b, dtype=np.float32)
    iw = max(np.float32(0.0), min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(np.float32(0.0), min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return 0.0 if union <= 0 else float(inter / union)


def inspect_detections(
    name,
    image,
    boxes,
    scores,
    classes,
    *,
    iou_threshold=0.5,
    confidence=0.25,
    class_names=None,
    port=0,
    open_browser=False,
    worker=None,
):
    """Interactive Detection & NMS Decision Inspector with FP32 vs Exact Rational divergence check.

    Displays color-coded boxes (green=Kept, red=Suppressed, yellow=Conf-Filtered), attaches live
    confidence & IoU trackbars, and inspects any clicked box's exact suppression reason.
    """
    np = _import_numpy()
    from adaptive import detect as adaptive_detect

    base_rgb = _to_u8_rgb(np, image)
    boxes_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    classes_arr = np.asarray(classes, dtype=np.float64).reshape(-1)
    n = len(boxes_arr)
    if len(scores_arr) != n or len(classes_arr) != n:
        raise ValueError("boxes, scores, and classes must have identical length")

    params = {
        "conf_pct": max(0, min(100, int(round(float(confidence) * 100)))),
        "iou_pct": max(0, min(100, int(round(float(iou_threshold) * 100)))),
    }
    lock = threading.Lock()
    trace_store: list[dict] = []
    report: dict = {}
    # Match adaptive.detect's stable u16 ordering, including scores tied after rounding.
    rows6 = np.column_stack([boxes_arr, classes_arr, scores_arr])
    scores_q = np.rint(scores_arr * 65535)
    order = np.argsort(-scores_q, kind="stable").tolist()
    max_coord = float(boxes_arr.max()) if n else 1.0
    scale = 1
    while scale * 2 <= 65536 and max_coord * (scale * 2) <= 65535.0:
        scale *= 2

    def _compute_and_render():
        with lock:
            conf_t = params["conf_pct"] / 100.0
            iou_t = float(np.float32(params["iou_pct"] / 100.0))
            iou_frac = Fraction(params["iou_pct"], 100)
            minimum_q = round(conf_t * 65535)
            kept_arr, _ = adaptive_detect(
                rows6,
                scale=scale,
                minimum=conf_t,
                p=params["iou_pct"],
                q=100,
                mode="adaptive",
            )
            kept_ids = [int(i) for i in kept_arr.tolist()]
            kept_set = set(kept_ids)
            kept_so_far: list[int] = []
            traces: list[dict] = []
            divergences: list[dict] = []
            n_sup, n_filt = 0, 0

            for rank, idx in enumerate(order):
                sc = float(scores_arr[idx])
                cls = int(classes_arr[idx])
                bx = boxes_arr[idx]
                if scores_q[idx] < minimum_q:
                    n_filt += 1
                    traces.append({
                        "id": idx, "rank": rank, "class": cls, "score": sc,
                        "box": bx.tolist(), "status": "filtered",
                        "suppressed_by": None, "fp32_iou": 0.0, "exact_iou": 0.0, "divergence": False,
                    })
                    continue
                if idx in kept_set:
                    kept_so_far.append(idx)
                    traces.append({
                        "id": idx, "rank": rank, "class": cls, "score": sc,
                        "box": bx.tolist(), "status": "kept",
                        "suppressed_by": None, "fp32_iou": 0.0, "exact_iou": 0.0, "divergence": False,
                    })
                else:
                    n_sup += 1
                    sup_by = None
                    best_exact = Fraction(0)
                    best_fp32 = 0.0
                    for k in kept_so_far:
                        if int(classes_arr[k]) != cls:
                            continue
                        prev = boxes_arr[k]
                        if prev[2] <= bx[0] or bx[2] <= prev[0] or prev[3] <= bx[1] or bx[3] <= prev[1]:
                            continue
                        ex = _exact_iou_fraction(prev, bx)
                        if ex > iou_frac:
                            sup_by = k
                            best_exact = ex
                            best_fp32 = _fp32_iou(np, prev, bx)
                            break
                    div = (best_fp32 > iou_t) != (best_exact > iou_frac)
                    entry = {
                        "id": idx, "rank": rank, "class": cls, "score": sc,
                        "box": bx.tolist(), "status": "suppressed",
                        "suppressed_by": sup_by, "fp32_iou": round(best_fp32, 6),
                        "exact_iou": round(float(best_exact), 6), "divergence": div,
                    }
                    traces.append(entry)
                    if div:
                        divergences.append(entry)

            # Render filtered -> suppressed -> kept so kept boxes stay crisp on top
            vis = base_rgb.copy()
            for st_key, color, thick in (
                ("filtered", (202, 138, 4), 1),
                ("suppressed", (220, 38, 38), 1),
                ("kept", (15, 118, 110), 2),
            ):
                for tr in traces:
                    if tr["status"] != st_key:
                        continue
                    x1, y1, x2, y2 = [int(round(v)) for v in tr["box"]]
                    vis = draw_rect(vis, (x1, y1), (x2, y2), color, thickness=thick, worker=worker)
                    if st_key == "kept":
                        lbl = f"#{tr['id']} {tr['score']:.2f}"
                        vis = draw_text(vis, lbl, (x1 + 2, max(0, y1 - 9)), color, scale=1, worker=worker)

            meta = f"kept={len(kept_ids)} sup={n_sup} filt={n_filt}"
            if divergences:
                meta += f" · div={len(divergences)}"
            url = imshow(name, vis, meta=meta, port=port, open_browser=open_browser)
            trace_store[:] = traces
            report.update({
                "url": url,
                "kept": kept_ids,
                "suppressed_count": n_sup,
                "filtered_count": n_filt,
                "divergences": divergences,
                "traces": traces,
            })

    _compute_and_render()

    def _on_mouse(ev, x, y, flags, param):
        if ev != EVENT_LBUTTONDOWN:
            return
        hit = None
        for tr in trace_store:
            x1, y1, x2, y2 = tr["box"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                hit = tr
                if tr["status"] == "suppressed":
                    break
        if hit is None:
            display_overlay(name, "", 0)
            return
        cls = hit["class"]
        try:
            cname = class_names[cls] if class_names is not None else str(cls)
        except (KeyError, IndexError):
            cname = str(cls)
        msg = f"#{hit['id']} cls={cname} sc={hit['score']:.3f} [{hit['status']}]"
        if hit["status"] == "suppressed":
            msg += f" by #{hit['suppressed_by']} exactIoU={hit['exact_iou']:.4f} fp32={hit['fp32_iou']:.4f}"
            if hit["divergence"]:
                msg += " !DIVERGENCE"
        display_overlay(name, msg, 4000)
        display_status_bar(name, msg)

    set_mouse_callback(name, _on_mouse)
    create_trackbar("conf_%", name, params["conf_pct"], 100, lambda v: (params.__setitem__("conf_pct", v), _compute_and_render()))
    create_trackbar("iou_%", name, params["iou_pct"], 100, lambda v: (params.__setitem__("iou_pct", v), _compute_and_render()))
    return report


def tensor_view(name, tensor, *, colormap="turbo", max_channels=16, port=0, open_browser=False):
    """Native multi-dimensional tensor viewer (float16/32/64, int16/32, uint16, bool, CHW/NCHW, flow).

    Detects NaN/+Inf/-Inf anomalies (highlighted in magenta) and preserves raw values on mouse hover.
    Returns a statistics dict with shape, dtype, min, max, mean, nan_count, pos_inf, neg_inf.
    """
    np = _import_numpy()
    arr = np.asarray(tensor)
    if not arr.size:
        raise ValueError("tensor must not be empty")
    f = arr.astype(np.float64, copy=True)
    nan_cnt = int(np.isnan(f).sum())
    pinf_cnt = int(np.isposinf(f).sum())
    ninf_cnt = int(np.isneginf(f).sum())
    finite = f[np.isfinite(f)]
    mn = float(finite.min()) if finite.size else 0.0
    mx = float(finite.max()) if finite.size else 0.0
    mean = float(finite.mean()) if finite.size else 0.0

    # Reduce to 2D canvas for display while preserving a raw-value lookup grid
    tiled = False
    if arr.ndim == 2:
        raw_2d = f
    elif arr.ndim == 3 and arr.shape[2] == 2:
        # Optical flow (H, W, 2) -> magnitude
        raw_2d = np.hypot(f[:, :, 0], f[:, :, 1])
    elif arr.ndim == 3 and arr.shape[2] == 3:
        raw_2d = f
    elif arr.ndim in (3, 4):
        tiled = True
        chw = f[0] if arr.ndim == 4 else f
        c, h, w = chw.shape
        k = min(c, max(1, int(max_channels)))
        cols = int(math.ceil(math.sqrt(k)))
        rows = int(math.ceil(k / cols))
        grid = np.full((rows * h, cols * w), mn, dtype=np.float64)
        for idx in range(k):
            r, col = divmod(idx, cols)
            grid[r * h : (r + 1) * h, col * w : (col + 1) * w] = chw[idx]
        raw_2d = grid
    else:
        raise ValueError(f"unsupported tensor rank {arr.ndim} for shape {arr.shape}")

    anom = f" NaN={nan_cnt} Inf={pinf_cnt + ninf_cnt}" if (nan_cnt + pinf_cnt + ninf_cnt) > 0 else ""
    meta = f"{arr.dtype} {list(arr.shape)}{anom}"
    url = imshow(name, raw_2d, meta=meta, normalize="auto", colormap=colormap, port=port, open_browser=open_browser)
    display_status_bar(name, f"min={mn:.4g} max={mx:.4g} mean={mean:.4g}{anom}")

    def _on_hover(ev, x, y, flags, param):
        if ev == EVENT_MOUSEMOVE and 0 <= y < raw_2d.shape[0] and 0 <= x < raw_2d.shape[1]:
            label = f"raw({x},{y})"
            if tiled:
                channel = (y // h) * cols + x // w
                if channel >= k:
                    display_status_bar(name, "Unused tile")
                    return
                label = f"channel={channel} raw({x % w},{y % h})"
            if f.ndim == 3 and f.shape[2] == 2:
                u, v = f[y, x]
                display_status_bar(name, f"{label} u={u:.6g} v={v:.6g} magnitude={raw_2d[y, x]:.6g}")
                return
            val = raw_2d[y, x]
            val_s = f"{float(val):.6g}" if np.ndim(val) == 0 else ",".join(f"{float(v):.4g}" for v in val)
            display_status_bar(name, f"{label} = {val_s}")

    set_mouse_callback(name, _on_hover)
    return {
        "url": url,
        "shape": tuple(arr.shape),
        "dtype": str(arr.dtype),
        "min": mn,
        "max": mx,
        "mean": mean,
        "nan_count": nan_cnt,
        "pos_inf_count": pinf_cnt,
        "neg_inf_count": ninf_cnt,
    }


class _AnomalyCapturer:
    def __init__(self):
        self.buffers: dict[str, collections.deque] = {}
        self.active: dict[str, dict] = {}

    def step(self, winname, frame, condition, *, out_dir="rattlecv_captures", before=30, after=30, worker=None):
        np = _import_numpy()
        rgb = _to_u8_rgb(np, frame)
        qoi = encode_qoi(rgb, worker=worker)
        capacity = max(0, int(before))
        buf = self.buffers.get(winname)
        if buf is None or buf.maxlen != capacity:
            buf = self.buffers[winname] = collections.deque(buf or (), maxlen=capacity)
        saved_dir = None

        if winname in self.active:
            rec = self.active[winname]
            rec["frames"].append(qoi)
            rec["remaining"] -= 1
            if rec["remaining"] <= 0:
                saved_dir = self._flush(winname, rec)
                del self.active[winname]
        elif condition:
            rec = {
                "out_dir": Path(out_dir),
                "frames": list(buf) + [qoi],
                "trigger_index": len(buf),
                "remaining": max(0, int(after)),
                "shape": rgb.shape,
            }
            if rec["remaining"] == 0:
                saved_dir = self._flush(winname, rec)
            else:
                self.active[winname] = rec
        buf.append(qoi)
        return saved_dir

    def _flush(self, winname, rec) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        rec["out_dir"].mkdir(parents=True, exist_ok=True)
        prefix = re.sub(r"[^\w.-]", "_", str(winname))[:48]
        clip_dir = Path(tempfile.mkdtemp(prefix=f"{prefix}_{ts}_", dir=rec["out_dir"]))
        for i, qoi in enumerate(rec["frames"]):
            (clip_dir / f"frame_{i:04d}.qoi").write_bytes(qoi)
        meta = {
            "window": winname,
            "frame_count": len(rec["frames"]),
            "trigger_index": rec["trigger_index"],
            "shape": list(rec["shape"]),
            "codec": "qoi",
        }
        (clip_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return str(clip_dir)


_CAPTURER = _AnomalyCapturer()


def capture_on(winname, frame, condition, *, out_dir="rattlecv_captures", before=30, after=30, worker=None):
    """Rolling ring-buffer anomaly clip capturer (saves QOI lossless frames before & after trigger)."""
    return _CAPTURER.step(winname, frame, bool(condition), out_dir=out_dir, before=before, after=after, worker=worker)


class PipelineInspector:
    """Context manager for timing and visually inspecting multi-step CV pipelines in `cvgui`."""

    def __init__(self, name: str, *, show: bool = True, port: int = 0):
        self.name = str(name)
        self.show = bool(show)
        self.port = int(port)
        self.steps: list[dict] = []
        self.url: str | None = None

    def __enter__(self) -> "PipelineInspector":
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def step(self, step_name: str, fn, *args, proved: bool = False, **kwargs):
        """Record a step. Set proved=True only for operations covered by a proof."""
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        shape = tuple(getattr(out, "shape", ()))
        dtype = str(getattr(out, "dtype", type(out).__name__))
        nbytes = int(getattr(out, "nbytes", 0))
        info = {
            "name": str(step_name),
            "ms": round(dt_ms, 3),
            "shape": shape,
            "dtype": dtype,
            "nbytes": nbytes,
            "proved": bool(proved),
        }
        self.steps.append(info)
        if self.show and (len(shape) == 2 or (len(shape) == 3 and shape[2] == 3)) and all(shape):
            badge = f"{'proved · ' if proved else ''}{dt_ms:.2f}ms"
            self.url = imshow(f"{self.name} · {step_name}", out, meta=badge, port=self.port)
        return out

    def summary(self) -> list[dict]:
        return list(self.steps)


def pipeline(name: str, *, show: bool = True, port: int = 0) -> PipelineInspector:
    """Create a visual Pipeline Inspector context manager (`with cv.pipeline('Demo') as p: ...`)."""
    return PipelineInspector(name, show=show, port=port)


def export_case(out_dir, *, name: str, inputs: dict, output=None, reference=None, params=None, worker=None) -> str:
    """Export a self-contained reproducible failure bundle with SHA-256 checksums and `reproduce.py`.

    Sanitized by default: records no private host paths, environment variables, or credentials.
    """
    np = _import_numpy()
    from . import __version__

    case_dir = Path(out_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    for key in inputs:
        if not isinstance(key, str) or not key or re.search(r"[/\\:\x00]", key):
            raise ValueError("input names must be nonempty filename components")
    files: list[str] = []

    for k, v in inputs.items():
        fname = f"input_{k}.npy"
        np.save(case_dir / fname, np.asarray(v), allow_pickle=False)
        files.append(fname)

    if output is not None:
        arr_out = np.asarray(output)
        np.save(case_dir / "output.npy", arr_out, allow_pickle=False)
        files.append("output.npy")
        if arr_out.dtype == np.uint8 and arr_out.size and (
            arr_out.ndim == 2 or (arr_out.ndim == 3 and arr_out.shape[2] == 3)
        ):
            rgb = _to_u8_rgb(np, arr_out)
            (case_dir / "preview.bmp").write_bytes(encode_bmp(rgb, worker=worker))
            files.append("preview.bmp")

    if reference is not None:
        np.save(case_dir / "reference.npy", np.asarray(reference), allow_pickle=False)
        files.append("reference.npy")

    (case_dir / "parameters.json").write_text(json.dumps(params or {}, indent=2), encoding="utf-8")
    files.append("parameters.json")

    env_info = {
        "rattlecv_version": __version__,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.system(),
        "machine": platform.machine(),
    }
    (case_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    files.append("environment.json")

    meta = {
        "case_name": str(name),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": sorted(inputs.keys()),
        "has_output": output is not None,
        "has_reference": reference is not None,
    }
    (case_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    files.append("metadata.json")

    repro = '''"""Load a recorded RattleCV case and compare its saved images."""
import json
from pathlib import Path
import numpy as np
import rattlecv as rcv

HERE = Path(__file__).resolve().parent
params = json.loads((HERE / "parameters.json").read_text(encoding="utf-8"))
meta = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
inputs = {k: np.load(HERE / f"input_{k}.npy") for k in meta["inputs"]}
print("Loaded case:", meta["case_name"], "inputs:", {k: (v.shape, str(v.dtype)) for k, v in inputs.items()}, "params:", params)
if meta["has_output"] and meta["has_reference"]:
    out = np.load(HERE / "output.npy")
    ref = np.load(HERE / "reference.npy")
    if (out.dtype == np.uint8 and ref.dtype == np.uint8 and out.shape == ref.shape
            and out.size and (out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 3))):
        _, stats = rcv.diff_heatmap(ref, out)
        print("Verified diff stats:", stats)
'''
    (case_dir / "reproduce.py").write_text(repro, encoding="utf-8")
    files.append("reproduce.py")

    checksums = {}
    for fname in sorted(files):
        checksums[fname] = hashlib.sha256((case_dir / fname).read_bytes()).hexdigest()
    (case_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    return str(case_dir)


def verify_case(case_dir) -> bool:
    """Verify SHA-256 integrity of all files in an exported RattleCV reproducible case bundle."""
    cdir = Path(case_dir)
    try:
        checksums = json.loads((cdir / "checksums.json").read_text(encoding="utf-8"))
        required = {"metadata.json", "parameters.json", "environment.json", "reproduce.py"}
        if not isinstance(checksums, dict) or not required.issubset(checksums):
            return False
        for fname, expected in checksums.items():
            path = cdir / fname
            if not fname or re.search(r"[/\\:\x00]", fname) or path.is_symlink() or not path.is_file():
                return False
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                return False
        meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
        required.update(f"input_{key}.npy" for key in meta["inputs"])
        for field in ("output", "reference"):
            if meta[f"has_{field}"]:
                required.add(f"{field}.npy")
        return required.issubset(checksums)
    except (OSError, ValueError, KeyError, TypeError):
        return False
