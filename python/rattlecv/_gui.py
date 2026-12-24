"""Thin Python IPC bindings for the pure-Rattle native GUI server (`cvgui`) and
verified ANSI terminal preview (`op 101`).

Zero Python HTTP server or pixel loops:
- HTTP/1.1 server, real-time multipart/x-mixed-replace BMP streaming, verified BMP encoding
  (`encode_bmp_rgb24`), verified ROI clamping (`clamp_roi_rect`), and verified HTTP parsers
  all execute inside the standalone Rattle binary `cvgui`.
- `term_show` runs verified Rattle `resize` + `render_term_halfblock_ansi` (`op 101`).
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
        self.trackbar_vals: dict[str, dict[str, tuple[int, int]]] = {}
        self.trackbar_cbs: dict[str, dict[str, object]] = {}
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
                    # KEY
                    b = _read_exact(stdout, 1)
                    if not b:
                        return
                    self.keys.put(b[0])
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
                            self.trackbar_vals[wname][tname] = (val, cur[1])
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


def imshow(winname, image, *, meta=None, port=0, open_browser=False, worker=None):
    """Display a uint8 HW (gray) or HWC3 (RGB) image in the pure-Rattle native WebGUI (`cvgui`).

    BMP encoding (`encode_bmp_rgb24`), HTTP serving, and real-time multipart streaming all run
    directly inside the Rattle `cvgui` binary. Returns the local viewer URL.
    """
    _ = worker
    np = _import_numpy()
    arr = np.ascontiguousarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("imshow expects a uint8 image")
    if arr.ndim == 2:
        h, w = arr.shape
        ch = 1
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, ch = arr.shape
    else:
        raise ValueError("imshow expects shape (H, W) or (H, W, 3)")
    if not (1 <= w <= 8192 and 1 <= h <= 8192):
        raise ValueError("image dimensions must be in [1, 8192]")

    url = _GUI.ensure_started(port=port, open_browser=open_browser)
    name_b = str(winname).encode("utf-8")
    meta_b = ("" if meta is None else str(meta)).encode("utf-8")
    if len(name_b) > 65535 or len(meta_b) > 65535:
        raise ValueError("window name or meta string too long")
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


def create_trackbar(trackbar_name, winname, value, count, on_change=None):
    """Attach an interactive slider to a RattleCV GUI window (OpenCV createTrackbar counterpart)."""
    max_val = max(0, int(count))
    val = max(0, min(max_val, int(value)))
    wname = str(winname)
    tname = str(trackbar_name)
    with _GUI.lock:
        _GUI.trackbar_vals.setdefault(wname, {})[tname] = (val, max_val)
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
        clamped = max(0, min(cur[1], int(pos)))
        _GUI.trackbar_vals[wname][tname] = (clamped, cur[1])
    wb = wname.encode("utf-8")
    tb = tname.encode("utf-8")
    pkt = struct.pack("<BH", 4, len(wb)) + wb + struct.pack("<H", len(tb)) + tb + struct.pack("<i", clamped)
    _GUI._send(pkt)
    return clamped


def set_mouse_callback(winname, on_mouse, param=None):
    """Register a mouse callback ``on_mouse(event, x, y, flags, param)`` (OpenCV setMouseCallback counterpart)."""
    with _GUI.lock:
        if on_mouse is None:
            _GUI.mouse_cbs.pop(str(winname), None)
        else:
            _GUI.mouse_cbs[str(winname)] = (on_mouse, param)


def select_roi(winname, image=None, *, timeout=None):
    """Interactively drag a bounding box on ``winname`` in the RattleCV GUI (OpenCV selectROI counterpart).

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


def wait_key(delay=0):
    """Wait for a key press captured by the Rattle `cvgui` server (OpenCV waitKey counterpart)."""
    ms = int(delay)
    try:
        if ms <= 0:
            return int(_GUI.keys.get(block=True))
        return int(_GUI.keys.get(block=True, timeout=ms / 1000.0))
    except queue.Empty:
        return -1


def destroy_window(winname):
    """Close a single window in the Rattle `cvgui` server."""
    wname = str(winname)
    with _GUI.lock:
        _GUI.trackbar_vals.pop(wname, None)
        _GUI.trackbar_cbs.pop(wname, None)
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
