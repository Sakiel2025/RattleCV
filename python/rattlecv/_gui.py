"""Thin Python IPC bindings for the pure-Rattle native GUI server (`cvgui`) and
verified ANSI terminal preview (`op 101`).

Provides interactive window management, live streaming, trackbars, buttons, overlays,
status bars, mouse callbacks, ROI selection, keyboard capture, and terminal preview.
"""

from __future__ import annotations

import os
import queue
import struct
import subprocess
import threading
import webbrowser
from pathlib import Path

from ._imgproc import _exec_var_encode
from ._resize import resize

# OpenCV-compatible window flags
WINDOW_NORMAL = 0
WINDOW_AUTOSIZE = 1
WINDOW_FULLSCREEN = 1

# OpenCV-compatible window property IDs
WND_PROP_FULLSCREEN = 0
WND_PROP_AUTOSIZE = 1
WND_PROP_ASPECT_RATIO = 2
WND_PROP_VISIBLE = 4
WND_PROP_TOPMOST = 5

# OpenCV-compatible button types
QT_PUSH_BUTTON = 0
QT_CHECKBOX = 1

# OpenCV-compatible mouse event constants
EVENT_MOUSEMOVE = 0
EVENT_LBUTTONDOWN = 1
EVENT_RBUTTONDOWN = 2
EVENT_LBUTTONUP = 4
EVENT_RBUTTONUP = 5
EVENT_LBUTTONDBLCLK = 7
EVENT_MOUSEWHEEL = 10


def _import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("rattlecv GUI requires numpy") from exc
    return np


def _find_logo_bytes() -> bytes | None:
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "_assets" / "rattlecv-shrimp.png",
        here.parents[2] / "docs" / "assets" / "rattlecv-shrimp.png",
    ]
    for path in candidates:
        if path.is_file():
            try:
                return path.read_bytes()
            except OSError:
                continue
    return None


def _find_cvgui_binary() -> str:
    env = os.environ.get("RATTLECV_GUI_BIN")
    if env and os.path.isfile(env):
        return os.path.realpath(env)
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "_bin" / "cvgui",
        here.parents[2] / "bazel-bin" / "gui_cli" / "cvgui",
    ]
    for path in candidates:
        if path.is_file():
            return os.path.realpath(str(path))
    raise FileNotFoundError(
        "Rattle cvgui binary not found. Build //gui_cli:cvgui or set RATTLECV_GUI_BIN."
    )


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class _RattleGuiClient:
    def __init__(self):
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.reader: threading.Thread | None = None
        self.url: str | None = None
        self.announced = False
        # Trackbar mirror: win -> tb -> [val, min_val, max_val]
        self.trackbar_vals: dict[str, dict[str, list[int]]] = {}
        self.trackbar_cbs: dict[str, dict[str, object]] = {}
        # Window mirror for instant getters & save/loadWindowParameters
        self.win_meta: dict[str, dict[str, object]] = {}
        self.saved_params: dict[str, dict[str, object]] = {}
        self.button_cbs: dict[str, tuple[object, object]] = {}
        self.mouse_cbs: dict[str, tuple[object, object]] = {}
        self.keys: queue.Queue[int] = queue.Queue()
        self.roi_queue: queue.Queue[tuple[str, tuple[int, int, int, int]]] = queue.Queue()

    def _send(self, data: bytes):
        with self.write_lock:
            if self.proc is None or self.proc.stdin is None:
                raise RuntimeError("cvgui server is not running")
            self.proc.stdin.write(data)
            self.proc.stdin.flush()

    def _read_loop(self, stdout):
        try:
            while True:
                hdr = _read_exact(stdout, 1)
                if not hdr:
                    return
                ev = hdr[0]
                if ev == 2:
                    # KEY (i32 LE)
                    b = _read_exact(stdout, 4)
                    if not b:
                        return
                    code = struct.unpack("<i", b)[0]
                    self.keys.put(code)
                elif ev == 3:
                    # TRACKBAR
                    wlen_b = _read_exact(stdout, 2)
                    if not wlen_b:
                        return
                    wlen = struct.unpack("<H", wlen_b)[0]
                    wname = (_read_exact(stdout, wlen) or b"").decode("utf-8", errors="replace")
                    tlen_b = _read_exact(stdout, 2)
                    if not tlen_b:
                        return
                    tlen = struct.unpack("<H", tlen_b)[0]
                    tname = (_read_exact(stdout, tlen) or b"").decode("utf-8", errors="replace")
                    val_b = _read_exact(stdout, 4)
                    if not val_b:
                        return
                    val = struct.unpack("<i", val_b)[0]
                    cb = None
                    with self.lock:
                        cur = self.trackbar_vals.get(wname, {}).get(tname)
                        if cur is not None:
                            cur[0] = val
                        cb = self.trackbar_cbs.get(wname, {}).get(tname)
                    if cb is not None:
                        try:
                            cb(val)
                        except Exception:
                            pass
                elif ev == 4:
                    # MOUSE
                    wlen_b = _read_exact(stdout, 2)
                    if not wlen_b:
                        return
                    wlen = struct.unpack("<H", wlen_b)[0]
                    wname = (_read_exact(stdout, wlen) or b"").decode("utf-8", errors="replace")
                    rest = _read_exact(stdout, 13)
                    if not rest:
                        return
                    ev_t, mx, my, flags = struct.unpack("<B3i", rest)
                    with self.lock:
                        entry = self.mouse_cbs.get(wname)
                    if entry is not None:
                        cb, param = entry
                        if cb is not None:
                            try:
                                cb(ev_t, mx, my, flags, param)
                            except Exception:
                                pass
                elif ev == 5:
                    # ROI
                    wlen_b = _read_exact(stdout, 2)
                    if not wlen_b:
                        return
                    wlen = struct.unpack("<H", wlen_b)[0]
                    wname = (_read_exact(stdout, wlen) or b"").decode("utf-8", errors="replace")
                    rect_b = _read_exact(stdout, 16)
                    if not rect_b:
                        return
                    rx, ry, rw, rh = struct.unpack("<4I", rect_b)
                    self.roi_queue.put((wname, (int(rx), int(ry), int(rw), int(rh))))
                elif ev == 6:
                    # BUTTON
                    blen_b = _read_exact(stdout, 2)
                    if not blen_b:
                        return
                    blen = struct.unpack("<H", blen_b)[0]
                    bname = (_read_exact(stdout, blen) or b"").decode("utf-8", errors="replace")
                    st_b = _read_exact(stdout, 1)
                    if not st_b:
                        return
                    st_val = st_b[0]
                    with self.lock:
                        entry = self.button_cbs.get(bname)
                    if entry is not None:
                        cb, udata = entry
                        if cb is not None:
                            try:
                                cb(int(st_val), udata)
                            except Exception:
                                pass
                else:
                    return
        except Exception:
            return

    def ensure_started(self, port: int = 0, open_browser: bool = False) -> str:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None and self.url is not None:
                return self.url
            bin_path = _find_cvgui_binary()
            proc = subprocess.Popen(
                [bin_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(struct.pack("<H", int(port)))
            proc.stdin.flush()
            ready = _read_exact(proc.stdout, 3)
            if not ready or ready[0] != 1:
                proc.kill()
                raise RuntimeError("Failed to start Rattle cvgui native server")
            actual_port = struct.unpack("<H", ready[1:3])[0]
            url = f"http://127.0.0.1:{actual_port}/"
            self.win_meta.clear()  # A restarted server has no windows.
            self.proc = proc
            self.url = url
            logo = _find_logo_bytes()
            if logo:
                proc.stdin.write(struct.pack("<BI", 1, len(logo)) + logo)
                proc.stdin.flush()
            self.reader = threading.Thread(target=self._read_loop, args=(proc.stdout,), name="rattlecv-gui-ev", daemon=True)
            self.reader.start()
            if not self.announced:
                self.announced = True
                print(f"[RattleCV GUI] Rattle native server running at {url}", flush=True)
            if open_browser:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
            return url

    def shutdown(self):
        with self.lock:
            proc = self.proc
            self.proc = None
            self.reader = None
            self.url = None
            self.announced = False
            self.trackbar_vals.clear()
            self.trackbar_cbs.clear()
            self.win_meta.clear()
            self.button_cbs.clear()
            self.mouse_cbs.clear()
            while not self.keys.empty():
                try:
                    self.keys.get_nowait()
                except queue.Empty:
                    break
            while not self.roi_queue.empty():
                try:
                    self.roi_queue.get_nowait()
                except queue.Empty:
                    break
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"\xff")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


_GUI = _RattleGuiClient()


def current_ui_framework():
    """Return the active GUI backend name (OpenCV currentUIFramework counterpart)."""
    return "RATTLECV_NATIVE_WEBGUI"


def start_window_thread():
    """Eagerly start the Rattle `cvgui` server (OpenCV startWindowThread counterpart)."""
    _GUI.ensure_started()
    return 0


def named_window(winname, flags=WINDOW_AUTOSIZE):
    """Create a named window in the Rattle `cvgui` server (OpenCV namedWindow counterpart)."""
    wname = str(winname)
    _GUI.ensure_started()
    with _GUI.lock:
        wm = _GUI.win_meta.setdefault(
            wname,
            {"title": wname, "x": 0, "y": 0, "w": 0, "h": 0, "disp_w": 0, "disp_h": 0, "flags": int(flags), "fullscreen": 0},
        )
        wm["flags"] = int(flags)
    wb = wname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 8, len(wb)) + wb + struct.pack("<i", int(flags)))


def serve(port=8765, host="127.0.0.1", open_browser=False):
    """Start the Rattle `cvgui` server on a chosen local port and print an SSH tunnel hint.

    Always binds to loopback (`127.0.0.1`) by default so remote servers stay private behind SSH forwarding.
    """
    _ = host  # cvgui binds loopback 127.0.0.1 for security
    url = _GUI.ensure_started(port=int(port), open_browser=open_browser)
    actual_port = int(url.rstrip("/").split(":")[-1])
    print(f"[RattleCV Remote] SSH tunnel: ssh -L {actual_port}:127.0.0.1:{actual_port} <user>@<host>", flush=True)
    return url


def _set_window_option(wname, key, value, command, fmt):
    # The native server ignores option packets for windows that do not yet exist.
    wb = wname.encode("utf-8")
    if len(wb) > 65535:
        raise ValueError("window name too long")
    _GUI.ensure_started()
    with _GUI.lock:
        exists = wname in _GUI.win_meta
    if not exists:
        named_window(wname)
    with _GUI.lock:
        wm = _GUI.win_meta[wname]
        if wm.get(key, 0) != value:
            _GUI._send(struct.pack("<BH", command, len(wb)) + wb + struct.pack(fmt, value))
            wm[key] = value


def enable_history(winname, max_frames=120):
    """Keep up to 600 QOI frames, or pass zero to clear and disable history."""
    cap = max(0, min(600, int(max_frames)))
    _set_window_option(str(winname), "history", cap, 18, "<I")
    return cap


def set_inspect(winname, enabled=True):
    """Open or close the built-in Pixel Inspector side panel for a window."""
    _set_window_option(str(winname), "inspect", int(bool(enabled)), 19, "<B")


def _normalize_for_display(np, arr, normalize, colormap="turbo"):
    """Convert float/int16/uint16/bool arrays into uint8 RGB/Gray for display while keeping uint8 untouched."""
    if arr.dtype == np.uint8 and normalize is None:
        return arr
    if arr.dtype == np.bool_:
        return (arr.astype(np.uint8) * 255)
    f = arr.astype(np.float64, copy=False)
    nan_mask = np.isnan(f)
    inf_mask = np.isinf(f)
    bad = nan_mask | inf_mask
    finite = f[~bad]
    if finite.size == 0:
        norm = np.zeros(f.shape, dtype=np.float64)
    else:
        lo = float(finite.min())
        hi = float(finite.max())
        if hi > lo:
            norm = np.clip((np.where(bad, lo, f) - lo) / (hi - lo), 0.0, 1.0)
        else:
            norm = np.zeros(f.shape, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        out = np.round(norm * 255.0).astype(np.uint8)
        if np.any(bad):
            out[np.any(bad, axis=2)] = [255, 0, 255]
        return out
    if arr.ndim == 2:
        if colormap == "gray":
            u8 = np.round(norm * 255.0).astype(np.uint8)
            if not np.any(bad):
                return u8
            rgb = np.stack([u8, u8, u8], axis=-1)
            rgb[bad] = [255, 0, 255]
            return rgb
        # Clean perceptual thermal/turbo-like LUT (zero external deps)
        t = norm
        r = np.clip(np.round((0.15 + 1.65 * t - 0.8 * t * t) * 255.0), 0, 255).astype(np.uint8)
        g = np.clip(np.round((np.sin(t * np.pi) * 0.92 + 0.08 * t) * 255.0), 0, 255).astype(np.uint8)
        b = np.clip(np.round((0.55 + 0.45 * np.cos(t * np.pi)) * (1.0 - 0.7 * t) * 255.0), 0, 255).astype(np.uint8)
        rgb = np.stack([r, g, b], axis=-1)
        if np.any(bad):
            rgb[bad] = [255, 0, 255]
        return rgb
    raise ValueError("imshow expects 2D (H, W) or 3D (H, W, 3) array; use tensor_view() for higher-rank tensors")


def imshow(winname, image, *, meta=None, inspect=False, history=0, history_group=None, normalize=None, colormap="turbo", port=0, open_browser=False, worker=None):
    """Display an HW/HWC3 image. Use the same positive history_group for windows
    updated once per sample to link replay by distance from live. Zero unlinks.
    """
    _ = worker
    np = _import_numpy()
    raw = np.asarray(image)
    if raw.dtype != np.uint8 and normalize is None:
        normalize = "auto"
    arr = np.ascontiguousarray(_normalize_for_display(np, raw, normalize, colormap=colormap))
    if arr.ndim == 2:
        h, w = arr.shape
        ch = 1
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, ch = arr.shape
    else:
        raise ValueError("imshow expects shape (H, W) or (H, W, 3)")
    if not (1 <= w <= 8192 and 1 <= h <= 8192):
        raise ValueError("image dimensions must be in [1, 8192]")

    wname = str(winname)
    name_b = wname.encode("utf-8")
    meta_b = ("" if meta is None else str(meta)).encode("utf-8")
    if len(name_b) > 65535 or len(meta_b) > 65535:
        raise ValueError("window name or meta string too long")
    url = _GUI.ensure_started(port=port, open_browser=open_browser)
    if int(history) > 0:
        enable_history(wname, history)
    if history_group is not None:
        group = int(history_group)
        if not 0 <= group <= 0xffffffff:
            raise ValueError("history_group must be an unsigned 32-bit integer")
        _set_window_option(wname, "history_group", group, 20, "<I")
    if inspect:
        set_inspect(wname)
    with _GUI.lock:
        wm = _GUI.win_meta.setdefault(
            wname,
            {"title": wname, "x": 0, "y": 0, "w": int(w), "h": int(h), "disp_w": 0, "disp_h": 0, "flags": WINDOW_AUTOSIZE, "fullscreen": 0, "history": 0},
        )
        wm["w"] = int(w)
        wm["h"] = int(h)
    pkt = (
        struct.pack("<BH", 2, len(name_b))
        + name_b
        + struct.pack("<H", len(meta_b))
        + meta_b
        + struct.pack("<HHB", w, h, ch)
        + arr.tobytes()
    )
    _GUI._send(pkt)
    return url


def resize_window(winname, width, height):
    """Set explicit display dimensions for a window (OpenCV resizeWindow counterpart)."""
    wname = str(winname)
    dw, dh = int(width), int(height)
    with _GUI.lock:
        if wname in _GUI.win_meta:
            _GUI.win_meta[wname]["disp_w"] = max(0, dw)
            _GUI.win_meta[wname]["disp_h"] = max(0, dh)
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 9, len(wb)) + wb + struct.pack("<ii", dw, dh))


def move_window(winname, x, y):
    """Record window coordinates (OpenCV moveWindow counterpart)."""
    wname = str(winname)
    px, py = int(x), int(y)
    with _GUI.lock:
        if wname in _GUI.win_meta:
            _GUI.win_meta[wname]["x"] = px
            _GUI.win_meta[wname]["y"] = py
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 10, len(wb)) + wb + struct.pack("<ii", px, py))


def set_window_title(winname, title):
    """Update the displayed title of a window (OpenCV setWindowTitle counterpart)."""
    wname = str(winname)
    tstr = str(title)
    with _GUI.lock:
        if wname in _GUI.win_meta:
            _GUI.win_meta[wname]["title"] = tstr
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    tb = tstr.encode("utf-8")
    _GUI._send(struct.pack("<BH", 11, len(wb)) + wb + struct.pack("<H", len(tb)) + tb)


def set_window_property(winname, prop_id, prop_value):
    """Set a window property (OpenCV setWindowProperty counterpart)."""
    wname = str(winname)
    pid, pval = int(prop_id), int(prop_value)
    with _GUI.lock:
        if wname in _GUI.win_meta:
            if pid == WND_PROP_FULLSCREEN:
                _GUI.win_meta[wname]["fullscreen"] = 1 if pval != 0 else 0
            elif pid == WND_PROP_AUTOSIZE:
                _GUI.win_meta[wname]["flags"] = pval
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 12, len(wb)) + wb + struct.pack("<ii", pid, pval))


def get_window_property(winname, prop_id):
    """Query a window property (OpenCV getWindowProperty counterpart)."""
    wname = str(winname)
    pid = int(prop_id)
    with _GUI.lock:
        wm = _GUI.win_meta.get(wname)
        if wm is None:
            return -1.0
        if pid == WND_PROP_VISIBLE:
            return 1.0
        if pid == WND_PROP_FULLSCREEN:
            return float(wm["fullscreen"])
        if pid == WND_PROP_AUTOSIZE:
            return float(wm["flags"])
        if pid == WND_PROP_ASPECT_RATIO:
            w, h = int(wm["w"]), int(wm["h"])
            return float(w) / float(h) if h > 0 else 0.0
        return 0.0


def get_window_image_rect(winname):
    """Return ``(x, y, width, height)`` of a window (OpenCV getWindowImageRect counterpart)."""
    with _GUI.lock:
        wm = _GUI.win_meta.get(str(winname))
        if wm is None:
            return (0, 0, 0, 0)
        w = int(wm["disp_w"]) or int(wm["w"])
        h = int(wm["disp_h"]) or int(wm["h"])
        return (int(wm["x"]), int(wm["y"]), w, h)


def save_window_parameters(winname):
    """Snapshot window geometry, title, and trackbars (OpenCV saveWindowParameters counterpart)."""
    wname = str(winname)
    with _GUI.lock:
        wm = _GUI.win_meta.get(wname)
        if wm is not None:
            tbs = {k: list(v) for k, v in _GUI.trackbar_vals.get(wname, {}).items()}
            _GUI.saved_params[wname] = {"meta": dict(wm), "trackbars": tbs}


def load_window_parameters(winname):
    """Restore window geometry, title, and trackbars (OpenCV loadWindowParameters counterpart)."""
    wname = str(winname)
    with _GUI.lock:
        snap = _GUI.saved_params.get(wname)
    if snap is None:
        return
    m = snap["meta"]
    if m.get("disp_w") and m.get("disp_h"):
        resize_window(wname, m["disp_w"], m["disp_h"])
    move_window(wname, m.get("x", 0), m.get("y", 0))
    if m.get("title"):
        set_window_title(wname, m["title"])
    for tb_name, vals in snap["trackbars"].items():
        try:
            set_trackbar_min(tb_name, wname, vals[1])
            set_trackbar_max(tb_name, wname, vals[2])
            set_trackbar_pos(tb_name, wname, vals[0])
        except KeyError:
            pass


def create_trackbar(trackbar_name, winname, value, count, on_change=None):
    """Attach an interactive slider to a RattleCV GUI window (OpenCV createTrackbar counterpart)."""
    max_val = max(0, int(count))
    val = max(0, min(max_val, int(value)))
    wname = str(winname)
    tname = str(trackbar_name)
    with _GUI.lock:
        _GUI.trackbar_vals.setdefault(wname, {})[tname] = [val, 0, max_val]
        _GUI.trackbar_cbs.setdefault(wname, {})[tname] = on_change
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    tb = tname.encode("utf-8")
    pkt = struct.pack("<BH", 3, len(wb)) + wb + struct.pack("<H", len(tb)) + tb + struct.pack("<ii", val, max_val)
    _GUI._send(pkt)
    return val


def get_trackbar_pos(trackbar_name, winname):
    """Return the current integer value of a RattleCV GUI trackbar."""
    with _GUI.lock:
        cur = _GUI.trackbar_vals.get(str(winname), {}).get(str(trackbar_name))
        if cur is None:
            raise KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")
        return cur[0]


def set_trackbar_pos(trackbar_name, winname, pos):
    """Update a RattleCV GUI trackbar value programmatically."""
    wname = str(winname)
    tname = str(trackbar_name)
    with _GUI.lock:
        cur = _GUI.trackbar_vals.get(wname, {}).get(tname)
        if cur is None:
            raise KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")
        clamped = max(cur[1], min(cur[2], int(pos)))
        cur[0] = clamped
    wb = wname.encode("utf-8")
    tb = tname.encode("utf-8")
    pkt = struct.pack("<BH", 4, len(wb)) + wb + struct.pack("<H", len(tb)) + tb + struct.pack("<i", clamped)
    _GUI._send(pkt)
    return clamped


def set_trackbar_min(trackbar_name, winname, minval):
    """Set the minimum value of a trackbar (OpenCV setTrackbarMin counterpart)."""
    wname = str(winname)
    tname = str(trackbar_name)
    mv = int(minval)
    with _GUI.lock:
        cur = _GUI.trackbar_vals.get(wname, {}).get(tname)
        if cur is None:
            raise KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")
        cur[1] = mv
        if cur[0] < mv:
            cur[0] = mv
    wb = wname.encode("utf-8")
    tb = tname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 13, len(wb)) + wb + struct.pack("<H", len(tb)) + tb + struct.pack("<i", mv))


def set_trackbar_max(trackbar_name, winname, maxval):
    """Set the maximum value of a trackbar (OpenCV setTrackbarMax counterpart)."""
    wname = str(winname)
    tname = str(trackbar_name)
    mv = int(maxval)
    with _GUI.lock:
        cur = _GUI.trackbar_vals.get(wname, {}).get(tname)
        if cur is None:
            raise KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")
        cur[2] = mv
        if cur[0] > mv:
            cur[0] = mv
    wb = wname.encode("utf-8")
    tb = tname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 14, len(wb)) + wb + struct.pack("<H", len(tb)) + tb + struct.pack("<i", mv))


def create_button(bar_name, on_change=None, user_data=None, button_type=QT_PUSH_BUTTON, initial_button_state=False):
    """Add an interactive push button or toggle checkbox to the toolbar (OpenCV createButton counterpart)."""
    bname = str(bar_name)
    kind = 1 if int(button_type) == QT_CHECKBOX else 0
    init_st = 1 if initial_button_state else 0
    with _GUI.lock:
        _GUI.button_cbs[bname] = (on_change, user_data)
    _GUI.ensure_started()
    bb = bname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 15, len(bb)) + bb + struct.pack("<BB", kind, init_st))
    return 1


def display_overlay(winname, text, delayms=0):
    """Display an overlay text banner over a window (OpenCV displayOverlay counterpart)."""
    wname = str(winname)
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    tb = str(text).encode("utf-8")
    _GUI._send(struct.pack("<BH", 16, len(wb)) + wb + struct.pack("<H", len(tb)) + tb)
    if int(delayms) > 0:
        def _clear():
            try:
                _GUI._send(struct.pack("<BH", 16, len(wb)) + wb + struct.pack("<H", 0))
            except Exception:
                pass
        t = threading.Timer(int(delayms) / 1000.0, _clear)
        t.daemon = True
        t.start()


def display_status_bar(winname, text, delayms=0):
    """Display text in a window's status bar footer (OpenCV displayStatusBar counterpart)."""
    wname = str(winname)
    _GUI.ensure_started()
    wb = wname.encode("utf-8")
    tb = str(text).encode("utf-8")
    _GUI._send(struct.pack("<BH", 17, len(wb)) + wb + struct.pack("<H", len(tb)) + tb)
    if int(delayms) > 0:
        def _clear():
            try:
                _GUI._send(struct.pack("<BH", 17, len(wb)) + wb + struct.pack("<H", 0))
            except Exception:
                pass
        t = threading.Timer(int(delayms) / 1000.0, _clear)
        t.daemon = True
        t.start()


def set_mouse_callback(winname, on_mouse, param=None):
    """Register a mouse callback ``on_mouse(event, x, y, flags, param)`` (OpenCV setMouseCallback counterpart)."""
    with _GUI.lock:
        if on_mouse is None:
            _GUI.mouse_cbs.pop(str(winname), None)
        else:
            _GUI.mouse_cbs[str(winname)] = (on_mouse, param)


def select_roi(winname, image=None, show_crosshair=True, from_center=False, *, timeout=None):
    """Interactively drag a bounding box on ``winname`` (OpenCV selectROI counterpart).

    Coordinates are normalized and clamped inside the verified Rattle ``clamp_roi_rect`` kernel.
    Returns ``(x, y, w, h)`` (or ``(0, 0, 0, 0)`` on timeout).
    """
    wname = str(winname)
    if image is not None:
        imshow(wname, image)
    else:
        _GUI.ensure_started()
    wb = wname.encode("utf-8")
    _GUI._send(struct.pack("<BH", 6, len(wb)) + wb)
    try:
        while True:
            got_win, rect = _GUI.roi_queue.get(block=True, timeout=timeout)
            if got_win == wname:
                return rect
    except queue.Empty:
        try:
            _GUI._send(b"\x07")
        except Exception:
            pass
        return (0, 0, 0, 0)


def select_rois(winname, image=None, show_crosshair=True, from_center=False, *, timeout=None):
    """Interactively drag multiple ROIs until Esc/Enter or empty box (OpenCV selectROIs counterpart)."""
    rois = []
    if image is not None:
        imshow(winname, image)
    while True:
        rect = select_roi(winname, timeout=timeout)
        if rect[2] == 0 or rect[3] == 0:
            break
        rois.append(rect)
        k = poll_key()
        if k in (27, 13):
            break
    return rois


def wait_key_ex(delay=0):
    """Wait for a full keycode (including arrow/special keys) from `cvgui` (OpenCV waitKeyEx counterpart)."""
    ms = int(delay)
    try:
        if ms <= 0:
            return int(_GUI.keys.get(block=True))
        return int(_GUI.keys.get(block=True, timeout=ms / 1000.0))
    except queue.Empty:
        return -1


def wait_key(delay=0):
    """Wait for an 8-bit keycode from `cvgui` (OpenCV waitKey counterpart)."""
    code = wait_key_ex(delay)
    return -1 if code < 0 else (code & 0xFF)


def poll_key():
    """Non-blocking immediate key poll (OpenCV pollKey counterpart)."""
    try:
        return int(_GUI.keys.get_nowait()) & 0xFF
    except queue.Empty:
        return -1


def destroy_window(winname):
    """Close a single window in the Rattle `cvgui` server."""
    wname = str(winname)
    with _GUI.lock:
        _GUI.trackbar_vals.pop(wname, None)
        _GUI.trackbar_cbs.pop(wname, None)
        _GUI.win_meta.pop(wname, None)
        _GUI.mouse_cbs.pop(wname, None)
        running = _GUI.proc is not None and _GUI.proc.poll() is None
    if running:
        wb = wname.encode("utf-8")
        _GUI._send(struct.pack("<BH", 5, len(wb)) + wb)


def destroy_all_windows():
    """Close all windows and shut down the Rattle `cvgui` server."""
    _GUI.shutdown()


def term_show(image, width=64, *, worker=None):
    """Render a uint8 HW/HWC3 image to an ANSI 24-bit TrueColor half-block string for terminals.

    Both downscaling (`resize`) and ANSI escape rendering (`render_term_halfblock_ansi`, op 101)
    execute in formally verified Rattle kernels.
    """
    np = _import_numpy()
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("term_show expects a uint8 image")
    if arr.ndim == 2:
        h, w = arr.shape
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w = arr.shape[:2]
        rgb = np.ascontiguousarray(arr)
    else:
        raise ValueError("term_show expects shape (H, W) or (H, W, 3)")
    tw = max(1, min(int(width), w, 512))
    th = max(2, min(512, int(round(h * (tw / float(w))))))
    if th % 2 != 0:
        th = th + 1 if th < 512 else 512
    small = np.ascontiguousarray(resize(rgb, (tw, th), interpolation="bilinear", worker=worker))
    raw = _exec_var_encode(struct.pack("<3H", 101, tw, th), small, worker)
    return raw.decode("utf-8")
