"""Verified CPU imgproc operators backed by Rattle vision kernels."""
import operator
import struct

from ._extra import _run


def _import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("imgproc operators require rattlecv[numpy]") from exc
    return np


def _exec(payload, out_buf, worker):
    if worker is not None:
        worker.exchange_into(payload, out_buf)
        return out_buf
    raw = _run(payload)
    if len(raw) != out_buf.nbytes:
        raise RuntimeError("incorrect cvextra response size")
    out_buf.view(dtype="u1").ravel()[:] = memoryview(raw).cast("B")
    return out_buf


def _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4), min_side=1):
    src = np.asarray(image)
    if src.dtype != np.uint8:
        raise TypeError("expected uint8 image")
    if src.ndim == 2:
        sh, sw = src.shape
    elif src.ndim == 3 and src.shape[2] in allow_channels:
        sh, sw = src.shape[:2]
    else:
        raise ValueError(f"expected HW or HWC with channels in {allow_channels}")
    if not (min_side <= sw <= 8192 and min_side <= sh <= 8192):
        raise ValueError(f"dimensions must be in [{min_side}, 8192]")
    return src, sw, sh


def rgb_to_gray(image, *, worker=None):
    """Convert uint8 HWC (3-channel RGB) image to HW grayscale using verified BT.601 fixed-point."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 RGB image")
    sh, sw = src.shape[:2]
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("dimensions must be in [1, 8192]")
    payload = struct.pack("<3H", 10, sw, sh) + src.tobytes()
    out = np.empty((sh, sw), dtype=np.uint8)
    return _exec(payload, out, worker)


def swap_rb(image, *, worker=None):
    """Swap R and B channels (RGB <-> BGR) on a uint8 HxWx3 image."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 image")
    sh, sw = src.shape[:2]
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("dimensions must be in [1, 8192]")
    payload = struct.pack("<3H", 11, sw, sh) + src.tobytes()
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    return _exec(payload, out, worker)


def copy_make_border(image, top, bottom, left, right, value=0, *, worker=None):
    """Pad a uint8 HW or HWC image with constant border value(s)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    pads = []
    for p in (top, bottom, left, right):
        if isinstance(p, (bool, np.bool_)):
            raise TypeError("border sizes must be integers")
        p = operator.index(p)
        if p < 0:
            raise ValueError("border sizes must be non-negative")
        pads.append(p)
    top, bottom, left, right = pads
    dw, dh = sw + left + right, sh + top + bottom
    if dw > 8192 or dh > 8192:
        raise ValueError("padded dimensions must be <= 8192")
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        vals = [int(value)] * len(planes)
    else:
        vals = [operator.index(v) for v in value]
        if len(vals) != len(planes):
            raise ValueError("border value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border value must be in [0, 255]")
    payload = b"".join(
        struct.pack("<8H", 12, sw, sh, top, bottom, left, right, v) + plane.tobytes()
        for plane, v in zip(planes, vals)
    )
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def flip(image, flip_code=1, *, worker=None):
    """Flip uint8 HW or HWC image: flip_code > 0 horizontal, == 0 vertical."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if isinstance(flip_code, (bool, np.bool_)):
        raise TypeError("flip_code must be an integer")
    flip_code = operator.index(flip_code)
    if flip_code > 0:
        op = 13
    elif flip_code == 0:
        op = 14
    else:
        raise ValueError("flip_code must be > 0 (horizontal) or == 0 (vertical)")
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<3H", op, sw, sh)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def threshold_binary(image, thresh, maxval=255, *, worker=None):
    """Binary threshold (OpenCV THRESH_BINARY) for uint8 or uint16 HW/HWC images."""
    np = _import_numpy()
    src = np.asarray(image)
    if src.dtype == np.uint16:
        if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] not in (1, 3, 4)):
            raise ValueError("expected HW or HWC with channels in (1, 3, 4)")
        sh, sw = src.shape[:2]
        if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
            raise ValueError("dimensions must be in [1, 8192]")
        if any(isinstance(x, (bool, np.bool_)) for x in (thresh, maxval)):
            raise TypeError("thresh and maxval must be integers")
        thresh, maxval = operator.index(thresh), operator.index(maxval)
        if not (0 <= thresh <= 65535 and 0 <= maxval <= 65535):
            raise ValueError("thresh and maxval must be in [0, 65535] for uint16")
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        header = struct.pack("<5H", 41, sw, sh, thresh, maxval)
        payload = b"".join(header + np.ascontiguousarray(plane, dtype="<u2").tobytes() for plane in planes)
        out_planes = np.empty((len(planes), sh, sw), dtype="<u2")
        _exec(payload, out_planes, worker)
        res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(np.uint16, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if any(isinstance(x, (bool, np.bool_)) for x in (thresh, maxval)):
        raise TypeError("thresh and maxval must be integers")
    thresh, maxval = operator.index(thresh), operator.index(maxval)
    if not (0 <= thresh <= 255 and 0 <= maxval <= 255):
        raise ValueError("thresh and maxval must be in [0, 255]")
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<5H", 15, sw, sh, thresh, maxval)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def box_blur_3x3(image, *, worker=None):
    """Verified 3x3 box blur on uint8 HW or HWC image (border pixels copied)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, min_side=3)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<3H", 16, sw, sh)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def conv3x3_i32(image, kernel, *, worker=None):
    """Verified 3x3 integer convolution returning int32 array (border pixels zeroed)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,), min_side=3)
    k = np.asarray(kernel, dtype=np.int16).ravel()
    if k.size != 9:
        raise ValueError("kernel must have exactly 9 int16 elements")
    plane = src if src.ndim == 2 else src[:, :, 0]
    header = struct.pack("<3H9h", 17, sw, sh, *(int(v) for v in k))
    payload = header + plane.tobytes()
    out = np.empty((sh, sw), dtype=np.int32)
    _exec(payload, out, worker)
    return out if src.ndim == 2 else out[:, :, None]


ROTATE_90_CLOCKWISE = 0
ROTATE_180 = 1
ROTATE_90_COUNTERCLOCKWISE = 2


def _planar_op(image, op, worker):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if worker is not None and src.ndim == 2:
        src_c = np.ascontiguousarray(src)
        out = np.empty((sh, sw), dtype=np.uint8)
        worker.exchange_hdr_into(struct.pack("<3H", op, sw, sh), src_c, out)
        return out
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<3H", op, sw, sh)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def gaussian_blur_3x3(image, *, worker=None):
    """Verified 3x3 Gaussian blur [1,2,1;2,4,2;1,2,1]/16 with BORDER_REPLICATE."""
    return _planar_op(image, 22, worker)


def erode_3x3(image, *, worker=None):
    """Verified 3x3 morphological erosion with BORDER_REPLICATE."""
    return _planar_op(image, 23, worker)


def dilate_3x3(image, *, worker=None):
    """Verified 3x3 morphological dilation with BORDER_REPLICATE."""
    return _planar_op(image, 24, worker)


def rotate(image, rotate_code, *, worker=None):
    """Rotate uint8 HW or HWC image by 90 CW (0), 180 (1), or 90 CCW (2)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if isinstance(rotate_code, (bool, np.bool_)):
        raise TypeError("rotate_code must be an integer")
    code = operator.index(rotate_code)
    if code not in (0, 1, 2):
        raise ValueError("rotate_code must be 0 (90 CW), 1 (180), or 2 (90 CCW)")
    dw, dh = (sw, sh) if code == 1 else (sh, sw)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<4H", 25, sw, sh, code)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def warp_affine(image, matrix, dsize, border_value=0, *, worker=None):
    """Verified Q16 bilinear affine warp matching cv2.warpAffine(image, M, dsize).

    ``matrix`` is a 2x3 forward affine matrix mapping source (x, y) -> dst (x', y').
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    dw, dh = dsize
    if any(isinstance(x, (bool, np.bool_)) for x in (dw, dh)):
        raise TypeError("dsize must be integers")
    dw, dh = operator.index(dw), operator.index(dh)
    if not (1 <= dw <= 8192 and 1 <= dh <= 8192):
        raise ValueError("dsize dimensions must be in [1, 8192]")
    M = np.asarray(matrix, dtype=np.float64)
    if M.shape != (2, 3):
        raise ValueError("matrix must have shape (2, 3)")
    M3 = np.vstack([M, [0.0, 0.0, 1.0]])
    inv = np.linalg.inv(M3)[:2, :]
    q16 = np.rint(inv * 65536.0).astype(np.int64)
    if np.any(q16 < -(1 << 31)) or np.any(q16 >= (1 << 31)):
        raise ValueError("inverse affine coefficients overflow int32 Q16")
    a, b, tx = int(q16[0, 0]), int(q16[0, 1]), int(q16[0, 2])
    c_val, d_val, ty = int(q16[1, 0]), int(q16[1, 1]), int(q16[1, 2])

    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(border_value, (int, np.integer)) and not isinstance(border_value, (bool, np.bool_)):
        vals = [int(border_value)] * len(planes)
    else:
        vals = [operator.index(v) for v in border_value]
        if len(vals) != len(planes):
            raise ValueError("border_value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border_value must be in [0, 255]")

    payload = b"".join(
        struct.pack("<5H6iH", 26, sw, sh, dw, dh, a, b, tx, c_val, d_val, ty, v) + plane.tobytes()
        for plane, v in zip(planes, vals)
    )
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def letterbox(image, dsize=(640, 640), color=114, *, worker=None):
    """Verified YOLO letterbox preprocessing: aspect-preserving resize + constant border pad.

    Returns ``(padded_image, scale, (pad_left, pad_top))``.
    """
    from ._resize import resize

    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    dw, dh = operator.index(dsize[0]), operator.index(dsize[1])
    scale = min(dw / sw, dh / sh)
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    resized = src if (nw == sw and nh == sh) else resize(src, (nw, nh), "linear_opencv", worker=worker)
    pad_w = dw - nw
    pad_h = dh - nh
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    padded = copy_make_border(resized, top, bottom, left, right, value=color, worker=worker)
    return padded, scale, (left, top)


def sobel_mag_3x3(image, *, worker=None):
    """Verified 3x3 Sobel gradient magnitude: min(255, |Gx| + |Gy|) with BORDER_REPLICATE."""
    return _planar_op(image, 27, worker)


def otsu_threshold(image, maxval=255, *, worker=None):
    """Verified exact-integer Otsu thresholding on uint8 HW grayscale image.

    Returns ``(threshold_u8, binary_image)``.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    if isinstance(maxval, (bool, np.bool_)):
        raise TypeError("maxval must be an integer")
    maxval = operator.index(maxval)
    if not (0 <= maxval <= 255):
        raise ValueError("maxval must be in [0, 255]")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<4H", 28, sw, sh, maxval)
    out = np.empty(1 + sw * sh, dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    thresh = int(out[0])
    binary = out[1:].reshape(sh, sw).copy()
    return thresh, (binary if src.ndim == 2 else binary[:, :, None])


def warp_perspective(image, matrix, dsize, border_value=0, *, worker=None):
    """Verified Q16 bilinear perspective (homography) warp matching cv2.warpPerspective.

    ``matrix`` is a 3x3 forward homography mapping source -> dst.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    dw, dh = dsize
    if any(isinstance(x, (bool, np.bool_)) for x in (dw, dh)):
        raise TypeError("dsize must be integers")
    dw, dh = operator.index(dw), operator.index(dh)
    if not (1 <= dw <= 8192 and 1 <= dh <= 8192):
        raise ValueError("dsize dimensions must be in [1, 8192]")
    H = np.asarray(matrix, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError("matrix must have shape (3, 3)")
    inv = np.linalg.inv(H)
    if abs(inv[2, 2]) > 1e-12:
        inv = inv / inv[2, 2]
    q16 = np.rint(inv * 65536.0).astype(np.int64).ravel()
    if np.any(q16 < -(1 << 31)) or np.any(q16 >= (1 << 31)):
        raise ValueError("inverse homography coefficients overflow int32 Q16")
    coeffs = [int(v) for v in q16]

    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(border_value, (int, np.integer)) and not isinstance(border_value, (bool, np.bool_)):
        vals = [int(border_value)] * len(planes)
    else:
        vals = [operator.index(v) for v in border_value]
        if len(vals) != len(planes):
            raise ValueError("border_value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border_value must be in [0, 255]")

    payload = b"".join(
        struct.pack("<5H9iH", 29, sw, sh, dw, dh, *coeffs, v) + plane.tobytes()
        for plane, v in zip(planes, vals)
    )
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def clip_rect(rect, img_w, img_h, *, worker=None):
    """Clip a valid u16 (x1, y1, x2, y2) rect to [0, img_w] x [0, img_h] via verified Rattle kernel."""
    payload = struct.pack("<7H", 30, *rect, img_w, img_h)
    raw = worker.exchange(payload, 9) if worker is not None else _run(payload)
    if raw[0] == 0:
        return None
    return struct.unpack("<4H", raw[1:9])


def letterbox_unmap_rect(rect, pad_x, pad_y, scaled_w, scaled_h, orig_w, orig_h, *, worker=None):
    """Map a network-space u16 rect back to original image coordinates via verified Rattle kernel."""
    payload = struct.pack("<11H", 31, *rect, pad_x, pad_y, scaled_w, scaled_h, orig_w, orig_h)
    raw = worker.exchange(payload, 9) if worker is not None else _run(payload)
    if raw[0] == 0:
        return None
    return struct.unpack("<4H", raw[1:9])


class KalmanBox:
    """Verified Q8 fixed-point constant-velocity bounding-box Kalman filter backed by tracker::KalmanBox."""

    def __init__(self, rect, init_var_p=1000, init_var_v=100):
        x1, y1, x2, y2 = rect
        if not (x1 < x2 and y1 < y2):
            raise ValueError("rect must satisfy x1 < x2 and y1 < y2")
        self.state = [
            (int(x1) * 256, 0, int(init_var_p), int(init_var_v)),
            (int(y1) * 256, 0, int(init_var_p), int(init_var_v)),
            (int(x2) * 256, 0, int(init_var_p), int(init_var_v)),
            (int(y2) * 256, 0, int(init_var_p), int(init_var_v)),
        ]

    def step(self, measurement=None, *, dt_q8=256, q_pos=50, q_vel=10, r_meas=500, worker=None):
        """Run verified predict (+ optional measurement update) and return estimated (x1, y1, x2, y2) or None."""
        parts = [struct.pack("<H", 32)]
        for loc, vel, vp, vv in self.state:
            parts.append(struct.pack("<qqQQ", loc, vel, vp, vv))
        if measurement is not None:
            mx1, my1, mx2, my2 = measurement
            parts.append(struct.pack("<HII5HI", dt_q8, q_pos, q_vel, 1, mx1, my1, mx2, my2, r_meas))
        else:
            parts.append(struct.pack("<HII5HI", dt_q8, q_pos, q_vel, 0, 0, 0, 1, 1, r_meas))
        payload = b"".join(parts)
        raw = worker.exchange(payload, 137) if worker is not None else _run(payload)
        new_state = []
        for i in range(4):
            new_state.append(struct.unpack_from("<qqQQ", raw, i * 32))
        self.state = new_state
        if raw[128] == 0:
            return None
        return struct.unpack_from("<4H", raw, 129)


def rgb_to_hsv(image, *, worker=None):
    """Convert uint8 HxWx3 RGB image to OpenCV 8-bit HSV (H in [0, 179], S/V in [0, 255])."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 RGB image")
    sh, sw = src.shape[:2]
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("dimensions must be in [1, 8192]")
    header = struct.pack("<3H", 34, sw, sh)
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, src, out)
        return out
    return _exec(header + src.tobytes(), out, None)


def calc_hist(image, *, worker=None):
    """Compute verified 256-bin uint32 histogram of a uint8 grayscale HW image."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 35, sw, sh)
    out = np.empty(256, dtype="<u4")
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out.astype(np.uint32, copy=False)


def equalize_hist(image, *, worker=None):
    """Verified exact-integer histogram equalization (matches cv2.equalizeHist)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 36, sw, sh)
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def canny(image, threshold1, threshold2, *, worker=None):
    """Verified 3x3 Canny edge detector (L1 Sobel + 4-dir NMS + double-threshold hysteresis)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    if any(isinstance(x, (bool, np.bool_)) for x in (threshold1, threshold2)):
        raise TypeError("thresholds must be integers")
    lo, hi = operator.index(threshold1), operator.index(threshold2)
    if lo > hi:
        lo, hi = hi, lo
    if not (0 <= lo <= hi <= 65535):
        raise ValueError("thresholds must be in [0, 65535]")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<5H", 37, sw, sh, lo, hi)
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def undistort(image, camera_matrix, dist_coeffs, border_value=0, *, worker=None):
    """Verified Q16 radial lens undistortion (Brown-Conrady k1, k2) with bilinear sampling."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    K = np.asarray(camera_matrix, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError("camera_matrix must have shape (3, 3)")
    D = np.asarray(dist_coeffs, dtype=np.float64).ravel()
    k1 = float(D[0]) if D.size >= 1 else 0.0
    k2 = float(D[1]) if D.size >= 2 else 0.0
    vals_f = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], k1, k2]
    q16 = [int(round(v * 65536.0)) for v in vals_f]
    if q16[0] <= 0 or q16[1] <= 0:
        raise ValueError("focal lengths fx, fy must be positive")
    if any(v < -(1 << 31) or v >= (1 << 31) for v in q16):
        raise ValueError("camera/distortion coefficients overflow int32 Q16")
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(border_value, (int, np.integer)) and not isinstance(border_value, (bool, np.bool_)):
        bvals = [int(border_value)] * len(planes)
    else:
        bvals = [operator.index(v) for v in border_value]
        if len(bvals) != len(planes):
            raise ValueError("border_value length must match channel count")
    if any(not (0 <= v <= 255) for v in bvals):
        raise ValueError("border_value must be in [0, 255]")
    payload = b"".join(
        struct.pack("<3H6iH", 38, sw, sh, *q16, bv) + plane.tobytes()
        for plane, bv in zip(planes, bvals)
    )
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def crop_roi(image, x, y, width, height, *, stride=None, worker=None):
    """Verified strided multi-channel ROI crop backed by vision::ImageLayout + copy_roi_u8."""
    np = _import_numpy()
    src = np.asarray(image)
    if src.dtype != np.uint8:
        raise TypeError("expected uint8 image")
    if src.ndim == 2:
        sh, sw = src.shape
        ch = 1
    elif src.ndim == 3 and src.shape[2] in (1, 3, 4):
        sh, sw, ch = src.shape
    else:
        raise ValueError("expected HW or HWC with channels in (1, 3, 4)")
    rx, ry, rw, rh = operator.index(x), operator.index(y), operator.index(width), operator.index(height)
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("image dimensions must be in [1, 8192]")
    if rw <= 0 or rh <= 0 or rx < 0 or ry < 0 or rx + rw > sw or ry + rh > sh:
        raise ValueError("ROI out of image bounds")
    if stride is None:
        raw_src = np.ascontiguousarray(src)
        row_stride = sw * ch
    else:
        row_stride = operator.index(stride)
        if row_stride < sw * ch or row_stride > 32768:
            raise ValueError("stride must be in [width * channels, 32768]")
        raw_src = np.ascontiguousarray(src).ravel()
        if raw_src.size < sh * row_stride:
            raise ValueError("buffer smaller than height * stride")
    header = struct.pack("<9H", 39, sw, sh, row_stride, ch, rx, ry, rw, rh)
    out_shape = (rh, rw) if src.ndim == 2 else (rh, rw, ch)
    out = np.empty(out_shape, dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, raw_src.ravel()[: sh * row_stride], out)
        return out
    return _exec(header + raw_src.ravel()[: sh * row_stride].tobytes(), out, None)


def rect32_iou_above(a, b, p, q, *, worker=None):
    """Exact overflow-free u32-coordinate IoU > p/q comparison via verified Rattle kernel."""
    payload = struct.pack("<H8I2H", 42, *a, *b, p, q)
    raw = worker.exchange(payload, 1) if worker is not None else _run(payload)
    return bool(raw[0])
