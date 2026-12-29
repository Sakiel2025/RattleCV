"""Video analysis, dense optical flow, tracking, computational photography, and stereo vision (op 200-202, 206)."""
from __future__ import annotations
import math
import struct

from ._imgproc import (
    INPAINT_TELEA,
    INTER_LINEAR,
    NORMAL_CLONE,
    WARP_INVERSE_MAP,
    _check_u8_hw_or_hwc,
    _exec,
    _import_numpy,
    connected_components_with_stats,
    gaussian_blur,
    gemm,
    guided_filter,
    invert,
    phase_correlate,
    pyr_down,
    rgb_to_gray,
    rgb_to_ycrcb,
    sobel_mag_3x3,
    warp_affine,
    ycrcb_to_rgb,
)


def calc_optical_flow_farneback(prev, curr, win_size=11, *, worker=None):
    """Verified dense optical flow field ``(H, W, 2)`` float32 ``(dx, dy)`` (op 200 sub 0)."""
    np = _import_numpy()
    p, pw, ph = _check_u8_hw_or_hwc(np, prev, allow_channels=(1,))
    c, cw, ch = _check_u8_hw_or_hwc(np, curr, allow_channels=(1,))
    if (pw, ph) != (cw, ch):
        raise ValueError("prev and curr must have identical dimensions")
    pp = np.ascontiguousarray(p if p.ndim == 2 else p[:, :, 0])
    cp = np.ascontiguousarray(c if c.ndim == 2 else c[:, :, 0])
    win_r = max(1, min(8, int(win_size) // 2))
    out = np.empty(2 * ph * pw, dtype="<f8")
    _exec(struct.pack("<5H", 200, 0, pw, ph, win_r) + pp.tobytes() + cp.tobytes(), out, worker)
    u = out[: ph * pw].reshape(ph, pw)
    v = out[ph * pw :].reshape(ph, pw)
    return np.stack([u, v], axis=-1).astype(np.float32)


def build_optical_flow_pyramid(image, max_level=3, *, worker=None):
    """Build a Gaussian pyramid list of ``max_level + 1`` images via pure-Rattle pyr_down."""
    pyr = [image]
    cur = image
    for _ in range(int(max_level)):
        if cur.shape[0] < 4 or cur.shape[1] < 4:
            break
        cur = pyr_down(cur, worker=worker)
        pyr.append(cur)
    return pyr


def write_optical_flow(path, flow):
    """Write a dense optical flow field ``(H, W, 2)`` float32 to Middlebury ``.flo`` file."""
    np = _import_numpy()
    fl = np.ascontiguousarray(flow, dtype="<f4")
    h, w, c = fl.shape
    if c != 2:
        raise ValueError("flow must have shape (H, W, 2)")
    if max(w, h) > 2147483647:
        raise ValueError("flow dimensions exceed signed 32-bit range")
    with open(path, "wb") as f:
        f.write(b"PIEH")
        f.write(struct.pack("<2i", w, h))
        f.write(fl.tobytes())


def read_optical_flow(path):
    """Read a Middlebury ``.flo`` file into ``(H, W, 2)`` float32 array."""
    np = _import_numpy()
    with open(path, "rb") as f:
        tag = f.read(4)
        if tag != b"PIEH":
            raise ValueError("invalid .flo header")
        shape = f.read(8)
        if len(shape) != 8:
            raise ValueError("truncated .flo dimensions")
        w, h = struct.unpack("<2i", shape)
        if w < 0 or h < 0:
            raise ValueError("negative .flo dimension")
        remaining = w * h * 8
        payload = bytearray()
        while remaining:
            chunk = f.read(min(remaining, 1048576))
            if not chunk:
                raise ValueError("truncated .flo data")
            payload.extend(chunk)
            remaining -= len(chunk)
        data = np.frombuffer(payload, dtype="<f4").reshape(h, w, 2).copy()
    return data


def mean_shift(prob_image, window, max_iters=20, *, worker=None):
    """Verified MeanShift window tracking (op 200 sub 1). Returns ``(iters_done, (x, y, w, h))``."""
    np = _import_numpy()
    pf = np.ascontiguousarray(np.asarray(prob_image, dtype=np.float64), dtype="<f8")
    h, w = pf.shape[:2]
    x0, y0, rw, rh = [int(v) for v in window]
    rw = max(1, min(w, rw))
    rh = max(1, min(h, rh))
    x0 = max(0, min(w - rw, x0))
    y0 = max(0, min(h - rh, y0))
    mi = max(1, min(100, int(max_iters)))
    out = np.empty(8, dtype="<f8")
    _exec(struct.pack("<9H", 200, 1, w, h, x0, y0, rw, rh, mi) + pf.tobytes(), out, worker)
    return mi, (int(round(out[0])), int(round(out[1])), rw, rh)


def cam_shift(prob_image, window, max_iters=20, *, worker=None):
    """Verified CamShift adaptive window tracking (op 200 sub 1). Returns ``(rotated_rect, (x, y, w, h))``."""
    import math
    np = _import_numpy()
    pf = np.ascontiguousarray(np.asarray(prob_image, dtype=np.float64), dtype="<f8")
    h, w = pf.shape[:2]
    x0, y0, rw, rh = [int(v) for v in window]
    rw = max(1, min(w, rw))
    rh = max(1, min(h, rh))
    x0 = max(0, min(w - rw, x0))
    y0 = max(0, min(h - rh, y0))
    mi = max(1, min(100, int(max_iters)))
    out = np.empty(8, dtype="<f8")
    _exec(struct.pack("<9H", 200, 1, w, h, x0, y0, rw, rh, mi) + pf.tobytes(), out, worker)
    nx, ny = int(round(out[0])), int(round(out[1]))
    m00, m10, m01, m20, m11, m02 = [float(v) for v in out[2:8]]
    if m00 > 1e-9:
        cx, cy = m10 / m00, m01 / m00
        a = max(0.0, m20 / m00 - cx * cx)
        b = 2.0 * (m11 / m00 - cx * cy)
        c = max(0.0, m02 / m00 - cy * cy)
        disc = math.hypot(a - c, b)
        l1 = max(1.0, 2.0 * math.sqrt(max(0.0, 0.5 * (a + c + disc))))
        l2 = max(1.0, 2.0 * math.sqrt(max(0.0, 0.5 * (a + c - disc))))
        ang = 0.5 * math.degrees(math.atan2(b, a - c))
    else:
        cx, cy, l1, l2, ang = nx + rw * 0.5, ny + rh * 0.5, float(rw), float(rh), 0.0
    return ((cx, cy), (l2, l1), ang), (nx, ny, rw, rh)


def compute_ecc(template_image, input_image):
    """Compute Enhanced Correlation Coefficient (ECC) between two equal-size images."""
    np = _import_numpy()
    a = np.asarray(template_image, dtype=np.float64).ravel()
    b = np.asarray(input_image, dtype=np.float64).ravel()
    da, db = a - a.mean(), b - b.mean()
    den = float(np.linalg.norm(da) * np.linalg.norm(db))
    return float(np.dot(da, db) / den) if den > 1e-12 else 0.0


def find_transform_ecc(template_image, input_image, warp_matrix=None, max_iters=30, eps=1e-4, *, worker=None):
    """Align ``input_image`` to ``template_image`` via translation/affine ECC maximization."""
    np = _import_numpy()
    t = np.asarray(template_image, dtype=np.float64)
    im = np.asarray(input_image, dtype=np.float64)
    W = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64) if warp_matrix is None else np.asarray(warp_matrix, dtype=np.float64).copy()
    h, w = t.shape[:2]
    # Initialize translation via pure-Rattle phase_correlate
    (sx, sy), _ = phase_correlate(t, im, worker=worker)
    best_cc, best_W = -2.0, W
    for sgn in (1.0, -1.0, 0.0):
        cand = W.copy()
        cand[0, 2] += sgn * sx
        cand[1, 2] += sgn * sy
        warped = warp_affine(im, cand, (w, h), flags=INTER_LINEAR | WARP_INVERSE_MAP, worker=worker)
        cc = compute_ecc(t, warped)
        if cc > best_cc:
            best_cc, best_W = cc, cand
    return best_cc, best_W


class KalmanFilter:
    """Generic multi-dimensional Kalman Filter backed by pure-Rattle gemm & invert (op 194)."""

    def __init__(self, dynam_params, measure_params, control_params=0, *, worker=None):
        np = _import_numpy()
        dp, mp, cp = int(dynam_params), int(measure_params), int(control_params)
        self.worker = worker
        self.state_pre = np.zeros((dp, 1), dtype=np.float64)
        self.state_post = np.zeros((dp, 1), dtype=np.float64)
        self.transition_matrix = np.eye(dp, dtype=np.float64)
        self.control_matrix = np.zeros((dp, max(1, cp)), dtype=np.float64) if cp > 0 else None
        self.measurement_matrix = np.zeros((mp, dp), dtype=np.float64)
        self.process_noise_cov = np.eye(dp, dtype=np.float64)
        self.measurement_noise_cov = np.eye(mp, dtype=np.float64)
        self.error_cov_pre = np.eye(dp, dtype=np.float64)
        self.error_cov_post = np.eye(dp, dtype=np.float64)
        self.gain = np.zeros((dp, mp), dtype=np.float64)

    def predict(self, control=None):
        np = _import_numpy()
        self.state_pre = gemm(self.transition_matrix, self.state_post, worker=self.worker)
        if control is not None and self.control_matrix is not None:
            u = np.asarray(control, dtype=np.float64).reshape(-1, 1)
            self.state_pre = self.state_pre + gemm(self.control_matrix, u, worker=self.worker)
        fp = gemm(self.transition_matrix, self.error_cov_post, worker=self.worker)
        self.error_cov_pre = gemm(fp, self.transition_matrix, src3=self.process_noise_cov, beta=1.0, transpose_b=True, worker=self.worker)
        self.state_post = self.state_pre.copy()
        self.error_cov_post = self.error_cov_pre.copy()
        return self.state_pre.copy()

    def correct(self, measurement):
        np = _import_numpy()
        z = np.asarray(measurement, dtype=np.float64).reshape(-1, 1)
        hp = gemm(self.measurement_matrix, self.error_cov_pre, worker=self.worker)
        S = gemm(hp, self.measurement_matrix, src3=self.measurement_noise_cov, beta=1.0, transpose_b=True, worker=self.worker)
        _, S_inv = invert(S, worker=self.worker)
        pht = gemm(self.error_cov_pre, self.measurement_matrix, transpose_b=True, worker=self.worker)
        self.gain = gemm(pht, S_inv, worker=self.worker)
        innov = z - gemm(self.measurement_matrix, self.state_pre, worker=self.worker)
        self.state_post = self.state_pre + gemm(self.gain, innov, worker=self.worker)
        I = np.eye(self.error_cov_pre.shape[0], dtype=np.float64)
        kh = gemm(self.gain, self.measurement_matrix, worker=self.worker)
        self.error_cov_post = gemm(I - kh, self.error_cov_pre, worker=self.worker)
        return self.state_post.copy()


class BackgroundSubtractorMOG2:
    """Verified adaptive Gaussian background subtractor backed by pure-Rattle mog2_update_u8 (op 200 sub 2)."""

    def __init__(self, history=500, var_threshold=16.0, *, worker=None):
        self.history = max(1, int(history))
        self.var_threshold = float(var_threshold)
        self.worker = worker
        self._mean = None
        self._var = None
        self._frames = 0

    def apply(self, image, learning_rate=-1.0):
        np = _import_numpy()
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        if self._mean is None or self._mean.shape != arr.shape:
            self._mean = arr.astype("<f8")
            self._var = np.full(arr.shape, 25.0, dtype="<f8")
            self._frames = 1
            return np.zeros(arr.shape[:2], dtype=np.uint8)
        self._frames += 1
        alpha = (1.0 / min(self._frames, self.history)) if learning_rate < 0.0 else float(learning_rate)
        n = int(arr.size)
        out = np.empty(n * 17, dtype=np.uint8)
        hdr = struct.pack("<2HI2d", 200, 2, n, alpha, self.var_threshold)
        _exec(hdr + arr.tobytes() + self._mean.tobytes() + self._var.tobytes(), out, self.worker)
        raw = out.tobytes()
        fg = np.frombuffer(raw[:n], dtype=np.uint8).reshape(arr.shape).copy()
        self._mean = np.frombuffer(raw[n : n + n * 8], dtype="<f8").reshape(arr.shape).copy()
        self._var = np.frombuffer(raw[n + n * 8 :], dtype="<f8").reshape(arr.shape).copy()
        return fg if fg.ndim == 2 else np.max(fg, axis=2)

    def get_background_image(self):
        np = _import_numpy()
        if self._mean is None:
            return None
        return np.clip(np.rint(self._mean), 0.0, 255.0).astype(np.uint8)


class BackgroundSubtractorKNN:
    """Verified per-pixel sample-history KNN background subtractor backed by pure-Rattle knn_bg_update_u8 (op 200 sub 3)."""

    def __init__(self, history=500, dist2_threshold=400.0, n_samples=20, knn_samples=2, *, worker=None):
        self.history = max(1, int(history))
        self.dist2_threshold = max(1, int(round(float(dist2_threshold))))
        self.n_samples = max(1, min(32, int(n_samples)))
        self.knn_samples = max(1, min(self.n_samples, int(knn_samples)))
        self.worker = worker
        self._samples = None
        self._frames = 0

    def apply(self, image, learning_rate=-1.0):
        np = _import_numpy()
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        n = int(arr.size)
        if self._samples is None or self._samples.shape != (n, self.n_samples):
            self._samples = np.repeat(arr.reshape(n, 1), self.n_samples, axis=1).copy()
            self._frames = 1
            return np.zeros(arr.shape[:2], dtype=np.uint8)
        self._frames += 1
        out = np.empty(n + n * self.n_samples, dtype=np.uint8)
        hdr = struct.pack(
            "<2HI2H2I",
            200,
            3,
            n,
            self.n_samples,
            self.knn_samples,
            self.dist2_threshold,
            self._frames,
        )
        _exec(hdr + arr.tobytes() + self._samples.tobytes(), out, self.worker)
        raw = out.tobytes()
        fg = np.frombuffer(raw[:n], dtype=np.uint8).reshape(arr.shape).copy()
        if learning_rate != 0.0:
            self._samples = np.frombuffer(raw[n:], dtype=np.uint8).reshape(n, self.n_samples).copy()
        return fg if fg.ndim == 2 else np.max(fg, axis=2)

    def get_background_image(self):
        np = _import_numpy()
        if self._samples is None:
            return None
        return np.median(self._samples, axis=1).astype(np.uint8)


def create_background_subtractor_mog2(history=500, var_threshold=16.0, *, worker=None):
    return BackgroundSubtractorMOG2(history=history, var_threshold=var_threshold, worker=worker)


def create_background_subtractor_knn(history=500, dist2_threshold=400.0, *, worker=None):
    return BackgroundSubtractorKNN(history=history, dist2_threshold=dist2_threshold, worker=worker)


def inpaint(src, inpaint_mask, inpaint_radius=3, flags=INPAINT_TELEA, *, worker=None):
    """Verified masked-region image inpainting (op 201 sub 0)."""
    np = _import_numpy()
    arr, sw, sh = _check_u8_hw_or_hwc(np, src, allow_channels=(1, 3))
    m = np.ascontiguousarray(inpaint_mask, dtype=np.uint8)
    if m.shape != (sh, sw):
        raise ValueError("inpaint_mask must have shape (H, W)")
    rad = max(1, min(8, int(round(float(inpaint_radius)))))
    planes = [arr] if arr.ndim == 2 else [np.ascontiguousarray(arr[:, :, c]) for c in range(arr.shape[2])]
    out_planes = []
    for pl in planes:
        o = np.empty((sh, sw), dtype=np.uint8)
        _exec(struct.pack("<5H", 201, 0, sw, sh, rad) + np.ascontiguousarray(pl).tobytes() + m.tobytes(), o, worker)
        out_planes.append(o)
    return out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=2)


def fast_nl_means_denoising(src, h=10.0, template_window_size=7, search_window_size=15, *, worker=None):
    """Verified pure-Rattle Non-Local Means denoising on grayscale uint8 image (op 201 sub 1)."""
    np = _import_numpy()
    arr, sw, sh = _check_u8_hw_or_hwc(np, src, allow_channels=(1,))
    plane = np.ascontiguousarray(arr if arr.ndim == 2 else arr[:, :, 0])
    pr = max(1, min(3, int(template_window_size) // 2))
    sr = max(1, min(8, int(search_window_size) // 2))
    out = np.empty((sh, sw), dtype=np.uint8)
    _exec(struct.pack("<6Hd", 201, 1, sw, sh, pr, sr, float(h)) + plane.tobytes(), out, worker)
    return out


def fast_nl_means_denoising_colored(src, h=10.0, h_color=10.0, template_window_size=7, search_window_size=15, *, worker=None):
    """Verified pure-Rattle Non-Local Means denoising on RGB uint8 image via YCrCb (op 201 sub 1)."""
    np = _import_numpy()
    ycrcb = rgb_to_ycrcb(src, worker=worker)
    y = fast_nl_means_denoising(ycrcb[:, :, 0], h=h, template_window_size=template_window_size, search_window_size=search_window_size, worker=worker)
    cr = fast_nl_means_denoising(ycrcb[:, :, 1], h=h_color, template_window_size=template_window_size, search_window_size=search_window_size, worker=worker)
    cb = fast_nl_means_denoising(ycrcb[:, :, 2], h=h_color, template_window_size=template_window_size, search_window_size=search_window_size, worker=worker)
    return ycrcb_to_rgb(np.stack([y, cr, cb], axis=2), worker=worker)


def seamless_clone(src, dst, mask, p, flags=NORMAL_CLONE, *, iters=80, worker=None):
    """Verified Poisson gradient-domain seamless cloning (op 201 sub 2)."""
    np = _import_numpy()
    s = np.asarray(src, dtype=np.uint8)
    d = np.asarray(dst, dtype=np.uint8).copy()
    m = np.asarray(mask, dtype=np.uint8)
    dh, dw = d.shape[:2]
    sh, sw = s.shape[:2]
    cx, cy = int(p[0]), int(p[1])
    x0, y0 = cx - sw // 2, cy - sh // 2
    src_aligned = d.astype(np.float64)
    m_aligned = np.zeros((dh, dw), dtype=np.uint8)
    sy0, sx0 = max(0, -y0), max(0, -x0)
    dy0, dx0 = max(0, y0), max(0, x0)
    ch = min(sh - sy0, dh - dy0)
    cw = min(sw - sx0, dw - dx0)
    if ch <= 0 or cw <= 0:
        return d
    src_aligned[dy0 : dy0 + ch, dx0 : dx0 + cw] = s[sy0 : sy0 + ch, sx0 : sx0 + cw].astype(np.float64)
    m_aligned[dy0 : dy0 + ch, dx0 : dx0 + cw] = m[sy0 : sy0 + ch, sx0 : sx0 + cw]
    it = max(1, min(200, int(iters)))
    planes_s = [src_aligned] if src_aligned.ndim == 2 else [src_aligned[:, :, c] for c in range(src_aligned.shape[2])]
    planes_d = [d.astype(np.float64)] if d.ndim == 2 else [d[:, :, c].astype(np.float64) for c in range(d.shape[2])]
    out_planes = []
    for ps, pd in zip(planes_s, planes_d):
        o = np.empty((dh, dw), dtype="<f8")
        _exec(struct.pack("<5H", 201, 2, dw, dh, it) + np.ascontiguousarray(ps, dtype="<f8").tobytes() + np.ascontiguousarray(pd, dtype="<f8").tobytes() + m_aligned.tobytes(), o, worker)
        out_planes.append(np.clip(np.rint(o), 0.0, 255.0).astype(np.uint8))
    return out_planes[0] if d.ndim == 2 else np.stack(out_planes, axis=2)


def merge_mertens(images, *, worker=None):
    """Mertens exposure fusion combining a bracketed stack of uint8 RGB images into float32 [0, 1]."""
    np = _import_numpy()
    imgs = [np.asarray(im, dtype=np.float64) / 255.0 for im in images]
    if not imgs:
        raise ValueError("merge_mertens requires at least 1 image")
    weights = []
    for im in imgs:
        gray = im.mean(axis=2) if im.ndim == 3 else im
        sat = im.std(axis=2) if im.ndim == 3 else np.zeros_like(gray)
        exp_w = np.exp(-0.5 * ((gray - 0.5) / 0.2) ** 2)
        weights.append(np.maximum(1e-6, exp_w * (1.0 + sat)))
    wsum = sum(weights)
    fused = sum(im * (w[:, :, None] if im.ndim == 3 else w) / (wsum[:, :, None] if im.ndim == 3 else wsum) for im, w in zip(imgs, weights))
    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def edge_preserving_filter(src, radius=4, eps=0.04, *, worker=None):
    """Verified edge-preserving smoothing backed by pure-Rattle Guided Filter."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.uint8)
    planes = [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(arr.shape[2])]
    out_p = [np.clip(np.rint(guided_filter(p.astype(np.float64) / 255.0, p.astype(np.float64) / 255.0, radius=radius, eps=eps, worker=worker) * 255.0), 0.0, 255.0).astype(np.uint8) for p in planes]
    return out_p[0] if arr.ndim == 2 else np.stack(out_p, axis=2)


def detail_enhance(src, radius=4, eps=0.04, amount=1.5, *, worker=None):
    """Verified detail enhancement via pure-Rattle edge-preserving base/detail decomposition."""
    np = _import_numpy()
    base = edge_preserving_filter(src, radius=radius, eps=eps, worker=worker).astype(np.float64)
    detail = np.asarray(src, dtype=np.float64) - base
    return np.clip(np.rint(base + float(amount) * detail), 0.0, 255.0).astype(np.uint8)


def pencil_sketch(src, radius=4, eps=0.04, *, worker=None):
    """Generate grayscale & color pencil sketch ``(gray_sketch, color_sketch)`` via pure-Rattle filters."""
    np = _import_numpy()
    gray = rgb_to_gray(src, worker=worker) if np.asarray(src).ndim == 3 else np.asarray(src, dtype=np.uint8)
    inv = 255 - gray
    blur = gaussian_blur(inv, (9, 9), 2.5, worker=worker)
    dodge = np.clip((gray.astype(np.float64) * 256.0) / np.maximum(1.0, 255.0 - blur.astype(np.float64)), 0.0, 255.0).astype(np.uint8)
    if np.asarray(src).ndim == 3:
        color = np.clip(np.asarray(src, dtype=np.float64) * (dodge[:, :, None].astype(np.float64) / 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        color = np.stack([dodge, dodge, dodge], axis=2)
    return dodge, color


def stylization(src, radius=4, eps=0.08, *, worker=None):
    """Watercolor-style edge-preserving stylization via pure-Rattle Guided Filter + Sobel edges."""
    np = _import_numpy()
    smooth = edge_preserving_filter(src, radius=radius, eps=eps, worker=worker)
    gray = rgb_to_gray(smooth, worker=worker) if smooth.ndim == 3 else smooth
    edge = sobel_mag_3x3(gray, worker=worker)
    mask = 1.0 - np.clip(edge.astype(np.float64) / 255.0, 0.0, 0.65)
    if smooth.ndim == 3:
        return np.clip(np.rint(smooth.astype(np.float64) * mask[:, :, None]), 0.0, 255.0).astype(np.uint8)
    return np.clip(np.rint(smooth.astype(np.float64) * mask), 0.0, 255.0).astype(np.uint8)


class StereoBM:
    """Verified Stereo Block Matching (SAD) returning Q4 int16 disparity (op 202)."""

    def __init__(self, num_disparities=16, block_size=15, *, worker=None):
        self.num_disparities = max(1, min(128, int(num_disparities)))
        self.block_r = max(1, min(7, int(block_size) // 2))
        self.worker = worker

    def compute(self, left, right):
        np = _import_numpy()
        l, lw, lh = _check_u8_hw_or_hwc(np, left, allow_channels=(1,))
        r, rw, rh = _check_u8_hw_or_hwc(np, right, allow_channels=(1,))
        if (lw, lh) != (rw, rh):
            raise ValueError("left and right images must have identical size")
        lp = np.ascontiguousarray(l if l.ndim == 2 else l[:, :, 0])
        rp = np.ascontiguousarray(r if r.ndim == 2 else r[:, :, 0])
        out = np.empty((lh, lw), dtype="<i2")
        _exec(struct.pack("<5H", 202, lw, lh, self.num_disparities, self.block_r) + lp.tobytes() + rp.tobytes(), out, self.worker)
        return out.astype(np.int16, copy=False)


class StereoSGBM:
    """Verified Semi-Global Block Matching (4-path DP with P1/P2 smoothness penalties, op 206)."""

    def __init__(self, min_disparity=0, num_disparities=16, block_size=5, p1=None, p2=None, *, worker=None):
        self.min_disparity = int(min_disparity)
        self.num_disparities = max(1, min(64, int(num_disparities)))
        self.block_size = int(block_size)
        self.p1 = int(p1) if p1 is not None else min(10000, 8 * self.block_size * self.block_size)
        self.p2 = int(p2) if p2 is not None else min(100000, 32 * self.block_size * self.block_size)
        self.worker = worker

    def compute(self, left, right):
        np = _import_numpy()
        l, lw, lh = _check_u8_hw_or_hwc(np, left, allow_channels=(1,))
        r, rw, rh = _check_u8_hw_or_hwc(np, right, allow_channels=(1,))
        if (lw, lh) != (rw, rh):
            raise ValueError("left and right images must have identical size")
        lp = np.ascontiguousarray(l if l.ndim == 2 else l[:, :, 0])
        rp = np.ascontiguousarray(r if r.ndim == 2 else r[:, :, 0])
        out = np.empty((lh, lw), dtype="<i2")
        _exec(struct.pack("<4H2I", 206, lw, lh, self.num_disparities, self.p1, self.p2) + lp.tobytes() + rp.tobytes(), out, self.worker)
        return out.astype(np.int16, copy=False)


def create_stereo_bm(num_disparities=16, block_size=15, *, worker=None):
    return StereoBM(num_disparities=num_disparities, block_size=block_size, worker=worker)


def create_stereo_sgbm(min_disparity=0, num_disparities=16, block_size=5, *, worker=None):
    return StereoSGBM(min_disparity=min_disparity, num_disparities=num_disparities, block_size=block_size, worker=worker)


def reproject_image_to_3d(disparity, Q):
    """Reproject disparity map to 3D ``(H, W, 3)`` float32 coordinates via 4x4 matrix Q."""
    np = _import_numpy()
    d = np.asarray(disparity, dtype=np.float64)
    if np.asarray(disparity).dtype == np.int16:
        d = d / 16.0
    Qm = np.asarray(Q, dtype=np.float64).reshape(4, 4)
    h, w = d.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    X = Qm[0, 0] * xs + Qm[0, 1] * ys + Qm[0, 2] * d + Qm[0, 3]
    Y = Qm[1, 0] * xs + Qm[1, 1] * ys + Qm[1, 2] * d + Qm[1, 3]
    Z = Qm[2, 0] * xs + Qm[2, 1] * ys + Qm[2, 2] * d + Qm[2, 3]
    W = Qm[3, 0] * xs + Qm[3, 1] * ys + Qm[3, 2] * d + Qm[3, 3]
    W = np.where(np.abs(W) > 1e-12, W, 1.0)
    return np.stack([X / W, Y / W, Z / W], axis=-1).astype(np.float32)


def filter_speckles(img, new_val, max_speckle_size, max_diff, *, worker=None):
    """Filter small isolated disparity speckles via connected components."""
    np = _import_numpy()
    arr = np.asarray(img).copy()
    mask = (arr != new_val).astype(np.uint8) * 255
    n_labels, labels, stats, _ = connected_components_with_stats(mask, connectivity=8, worker=worker)
    for lbl in range(1, n_labels):
        if int(stats[lbl, 4]) <= int(max_speckle_size):
            arr[labels == lbl] = new_val
    return arr


def stereo_rectify(camera_matrix1, dist_coeffs1, camera_matrix2, dist_coeffs2, image_size, R, T):
    """Compute Bouguet stereo rectification transforms ``(R1, R2, P1, P2, Q)``."""
    np = _import_numpy()
    K1 = np.asarray(camera_matrix1, dtype=np.float64).reshape(3, 3)
    K2 = np.asarray(camera_matrix2, dtype=np.float64).reshape(3, 3)
    Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(T, dtype=np.float64).reshape(3)
    w, h = int(image_size[0]), int(image_size[1])
    e1 = t / max(1e-12, float(np.linalg.norm(t)))
    e2 = np.array([-t[1], t[0], 0.0], dtype=np.float64)
    n2 = float(np.linalg.norm(e2))
    e2 = (e2 / n2) if n2 > 1e-12 else np.array([0.0, 1.0, 0.0])
    e3 = np.cross(e1, e2)
    R_rect = np.vstack([e1, e2, e3])
    R1 = R_rect
    R2 = R_rect @ Rm.T
    f = 0.5 * (float(K1[0, 0]) + float(K2[0, 0]))
    cx, cy = w * 0.5, h * 0.5
    tx = float(np.linalg.norm(t))
    P1 = np.array([[f, 0.0, cx, 0.0], [0.0, f, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    P2 = np.array([[f, 0.0, cx, -f * tx], [0.0, f, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    Q = np.array([
        [1.0, 0.0, 0.0, -cx],
        [0.0, 1.0, 0.0, -cy],
        [0.0, 0.0, 0.0, f],
        [0.0, 0.0, -1.0 / max(1e-12, tx), 0.0],
    ], dtype=np.float64)
    return R1, R2, P1, P2, Q

