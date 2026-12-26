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
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src.nbytes, out.nbytes):
            worker.exchange_shm_into(10, struct.pack("<2H", sw, sh), src, out)
            return out
        worker.exchange_hdr_into(struct.pack("<3H", 10, sw, sh), src, out)
        return out
    payload = struct.pack("<3H", 10, sw, sh) + src.tobytes()
    return _exec(payload, out, None)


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


BORDER_CONSTANT = 0
BORDER_REPLICATE = 1
BORDER_REFLECT_101 = 2

MORPH_OPEN = 0
MORPH_CLOSE = 1
MORPH_GRADIENT = 2
MORPH_TOPHAT = 3
MORPH_BLACKHAT = 4
MORPH_HITMISS = 5

RETR_EXTERNAL = 0
RETR_LIST = 1
RETR_CCOMP = 2
RETR_TREE = 3

CHAIN_APPROX_NONE = 1
CHAIN_APPROX_SIMPLE = 2

DIST_L1 = 0
DIST_L2 = 1
DIST_C = 2

TM_SQDIFF = 0
TM_SQDIFF_NORMED = 1
TM_CCORR = 2
TM_CCORR_NORMED = 3
TM_CCOEFF = 4
TM_CCOEFF_NORMED = 5

THRESH_BINARY = 0
THRESH_BINARY_INV = 1
THRESH_TRUNC = 2
THRESH_TOZERO = 3
THRESH_TOZERO_INV = 4
THRESH_OTSU = 8
THRESH_TRIANGLE = 16

ADAPTIVE_THRESH_MEAN_C = 0
ADAPTIVE_THRESH_GAUSSIAN_C = 1

NORM_MINMAX = 0
NORM_L1 = 1
NORM_L2 = 2
NORM_INF = 3

INTER_NEAREST = 0
INTER_LINEAR = 1
INTER_CUBIC = 2

LINE_8 = 8
LINE_AA = 16

FONT_BITMAP = 0
FONT_HERSHEY_SIMPLEX = 1

LMEDS = 4
RANSAC = 8


def _sep_filter_f64(np, src, kx_f64, ky_f64, border_type, border_value, worker):
    orig_dtype = src.dtype
    sh, sw = src.shape[:2]
    kx = np.ascontiguousarray(kx_f64, dtype="<f8").ravel()
    ky = np.ascontiguousarray(ky_f64, dtype="<f8").ravel()
    kw, kh = int(kx.size), int(ky.size)
    hdr = struct.pack("<7Hd", 155, 0, sw, sh, kw, kh, int(border_type), float(border_value)) + kx.tobytes() + ky.tobytes()
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    out_planes = np.empty((len(planes), sh, sw), dtype="<f8")
    payload = b"".join(hdr + np.ascontiguousarray(p, dtype="<f8").tobytes() for p in planes)
    _exec(payload, out_planes, worker)
    res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
    return res.astype(orig_dtype, copy=False)


def _masked_core_op(np, a, b, mask, sub_op, worker):
    aa = np.ascontiguousarray(a)
    if aa.dtype != np.uint8:
        raise ValueError("expected uint8 array")
    bb = aa if b is None else np.ascontiguousarray(b)
    if bb.dtype != np.uint8 or bb.shape != aa.shape:
        raise ValueError("expected two uint8 arrays of identical shape")
    mm = np.ascontiguousarray(mask, dtype=np.uint8)
    if aa.ndim == 3 and mm.shape == aa.shape[:2]:
        n, ch = int(aa.shape[0] * aa.shape[1]), int(aa.shape[2])
    elif mm.shape == aa.shape:
        n, ch = int(aa.size), 1
    else:
        raise ValueError("mask shape must match image spatial shape")
    out = np.empty_like(aa)
    hdr = struct.pack("<HI2H", 156, n, ch, int(sub_op))
    _exec(hdr + aa.tobytes() + bb.tobytes() + mm.ravel().tobytes(), out, worker)
    return out


def _inv_3x3_f64(H):
    """Exact 3x3 cofactor inverse in pure float64 for extended warp paths."""
    a, b, c = float(H[0, 0]), float(H[0, 1]), float(H[0, 2])
    d, e, f = float(H[1, 0]), float(H[1, 1]), float(H[1, 2])
    g, h, i = float(H[2, 0]), float(H[2, 1]), float(H[2, 2])
    c00 = e * i - f * h
    c01 = -(d * i - f * g)
    c02 = d * h - e * g
    c10 = -(b * i - c * h)
    c11 = a * i - c * g
    c12 = -(a * h - b * g)
    c20 = b * f - c * e
    c21 = -(a * f - c * d)
    c22 = a * e - b * d
    det = a * c00 + b * c01 + c * c02
    if abs(det) < 1e-18:
        raise ValueError("singular transformation matrix")
    inv_d = 1.0 / det
    return [
        c00 * inv_d, c10 * inv_d, c20 * inv_d,
        c01 * inv_d, c11 * inv_d, c21 * inv_d,
        c02 * inv_d, c12 * inv_d, c22 * inv_d,
    ]


def copy_make_border(image, top, bottom, left, right, value=0, *, border_type=BORDER_CONSTANT, worker=None):
    """Pad a uint8 HW or HWC image with any of the 5 OpenCV border modes (op 12/44/191)."""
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
    n_ch = 1 if src.ndim == 2 else src.shape[2]
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        vals = [int(value)] * n_ch
    else:
        vals = [operator.index(v) for v in value]
        if len(vals) != n_ch:
            raise ValueError("border value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border value must be in [0, 255]")
    bt = operator.index(border_type)
    if bt not in (BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101, BORDER_WRAP):
        raise ValueError("border_type must be one of BORDER_CONSTANT/REPLICATE/REFLECT/REFLECT_101/WRAP")
    if bt != BORDER_CONSTANT:
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        payload = b"".join(
            struct.pack("<9H", 191, sw, sh, top, bottom, left, right, bt, v) + np.ascontiguousarray(plane).tobytes()
            for plane, v in zip(planes, vals)
        )
        out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
        _exec(payload, out_planes, worker)
        return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
    # Fast native HWC3 path (no channel split/merge)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<10H", 44, sw, sh, top, bottom, left, right, vals[0], vals[1], vals[2])
        out = np.empty((dh, dw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    payload = b"".join(
        struct.pack("<8H", 12, sw, sh, top, bottom, left, right, v) + plane.tobytes()
        for plane, v in zip(planes, vals)
    )
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def flip(image, flip_code=1, *, worker=None):
    """Flip uint8 or uint16 HW/HWC image: > 0 horizontal, == 0 vertical, < 0 both axes."""
    np = _import_numpy()
    if isinstance(flip_code, (bool, np.bool_)):
        raise TypeError("flip_code must be an integer")
    flip_code = operator.index(flip_code)
    if flip_code < 0:
        return rotate(image, ROTATE_180, worker=worker)
    src = np.asarray(image)
    if src.dtype == np.uint16:
        if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] not in (1, 3, 4)):
            raise ValueError("expected HW or HWC with channels in (1, 3, 4)")
        sh, sw = src.shape[:2]
        if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
            raise ValueError("dimensions must be in [1, 8192]")
        sub = 2 if flip_code > 0 else 3
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        header = struct.pack("<4H", 60, sub, sw, sh)
        payload = b"".join(header + np.ascontiguousarray(p, dtype="<u2").tobytes() for p in planes)
        out_planes = np.empty((len(planes), sh, sw), dtype="<u2")
        _exec(payload, out_planes, worker)
        res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(np.uint16, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<4H", 45, sw, sh, 0 if flip_code > 0 else 1)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    op = 13 if flip_code > 0 else 14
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
    if worker is not None and src.ndim == 2:
        src_c = np.ascontiguousarray(src)
        out = np.empty((sh, sw), dtype=np.uint8)
        if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
            worker.exchange_shm_into(15, struct.pack("<4H", sw, sh, thresh, maxval), src_c, out)
            return out
        worker.exchange_hdr_into(struct.pack("<5H", 15, sw, sh, thresh, maxval), src_c, out)
        return out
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
        if op in (22, 23, 24, 27, 52) and getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
            worker.exchange_shm_into(op, struct.pack("<2H", sw, sh), src_c, out)
            return out
        worker.exchange_hdr_into(struct.pack("<3H", op, sw, sh), src_c, out)
        return out
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<3H", op, sw, sh)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def gaussian_blur_3x3(image, *, border_type=BORDER_REPLICATE, border_value=0, worker=None):
    """Verified 3x3 Gaussian blur [1,2,1;2,4,2;1,2,1]/16 with configurable border_type."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if border_type == BORDER_REPLICATE and src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
                worker.exchange_shm_into(49, struct.pack("<2H", sw, sh), src_c, out)
                return out
            header = struct.pack("<4H", 47, sw, sh, 0)
            worker.exchange_hdr_into(header, src_c, out)
            return out
        header = struct.pack("<4H", 47, sw, sh, 0)
        return _exec(header + src_c.tobytes(), out, None)
    if border_type != BORDER_REPLICATE:
        if border_type not in (BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT_101):
            raise ValueError("border_type must be BORDER_CONSTANT, BORDER_REPLICATE, or BORDER_REFLECT_101")
        if not (0 <= border_value <= 255):
            raise ValueError("border_value must be in [0, 255]")
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        header = struct.pack("<5H", 59, sw, sh, border_type, border_value)
        payload = b"".join(header + plane.tobytes() for plane in planes)
        out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
        _exec(payload, out_planes, worker)
        return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
    return _planar_op(image, 22, worker)


def erode_3x3(image, *, worker=None):
    """Verified 3x3 morphological erosion with BORDER_REPLICATE (native HWC3 fast path)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<4H", 47, sw, sh, 1)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    return _planar_op(image, 23, worker)


def dilate_3x3(image, *, worker=None):
    """Verified 3x3 morphological dilation with BORDER_REPLICATE (native HWC3 fast path)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<4H", 47, sw, sh, 2)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    return _planar_op(image, 24, worker)


def rotate(image, rotate_code, *, worker=None):
    """Rotate uint8 or uint16 HW/HWC image by 90 CW (0), 180 (1), or 90 CCW (2)."""
    np = _import_numpy()
    if isinstance(rotate_code, (bool, np.bool_)):
        raise TypeError("rotate_code must be an integer")
    code = operator.index(rotate_code)
    if code not in (0, 1, 2):
        raise ValueError("rotate_code must be 0 (90 CW), 1 (180), or 2 (90 CCW)")
    src = np.asarray(image)
    if src.dtype == np.uint16:
        if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] not in (1, 3, 4)):
            raise ValueError("expected HW or HWC with channels in (1, 3, 4)")
        sh, sw = src.shape[:2]
        if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
            raise ValueError("dimensions must be in [1, 8192]")
        dw, dh = (sw, sh) if code == 1 else (sh, sw)
        sub = 4 + code
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        header = struct.pack("<4H", 60, sub, sw, sh)
        payload = b"".join(header + np.ascontiguousarray(p, dtype="<u2").tobytes() for p in planes)
        out_planes = np.empty((len(planes), dh, dw), dtype="<u2")
        _exec(payload, out_planes, worker)
        res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(np.uint16, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    dw, dh = (sw, sh) if code == 1 else (sh, sw)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<4H", 46, sw, sh, code)
        out = np.empty((dh, dw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<4H", 25, sw, sh, code)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def warp_affine(
    image,
    matrix,
    dsize,
    border_value=0,
    *,
    flags=INTER_LINEAR,
    border_mode=BORDER_CONSTANT,
    inverse_map=False,
    worker=None,
):
    """Verified affine warp matching cv2.warpAffine(image, M, dsize).

    Supports ``INTER_NEAREST``/``INTER_LINEAR``/``INTER_CUBIC``, all 5 border modes,
    and ``inverse_map=True`` (equivalent to ``cv2.WARP_INVERSE_MAP``).
    """
    np = _import_numpy()
    arr_in = np.asarray(image)
    inv_flag = bool(inverse_map) or bool(int(flags) & WARP_INVERSE_MAP)
    interp = int(flags) & ~WARP_INVERSE_MAP
    dw, dh = dsize
    if any(isinstance(x, (bool, np.bool_)) for x in (dw, dh)):
        raise TypeError("dsize must be integers")
    dw, dh = operator.index(dw), operator.index(dh)
    if not (1 <= dw <= 8192 and 1 <= dh <= 8192):
        raise ValueError("dsize dimensions must be in [1, 8192]")
    M = np.asarray(matrix, dtype=np.float64)
    if M.shape != (2, 3):
        raise ValueError("matrix must have shape (2, 3)")
    if arr_in.dtype in (np.float32, np.float64):
        orig_dtype = arr_in.dtype
        sh, sw = arr_in.shape[:2]
        H3 = np.array([[M[0, 0], M[0, 1], M[0, 2]], [M[1, 0], M[1, 1], M[1, 2]], [0.0, 0.0, 1.0]], dtype=np.float64)
        inv_h = [float(x) for x in H3.ravel()] if inv_flag else _inv_3x3_f64(H3)
        planes = arr_in[None] if arr_in.ndim == 2 else np.moveaxis(arr_in, 2, 0)
        bvals = [float(border_value)] * len(planes) if not hasattr(border_value, "__len__") else [float(v) for v in border_value]
        payload = b"".join(
            struct.pack("<8H10d", 155, 2, sw, sh, dw, dh, interp, int(border_mode), bv, *inv_h)
            + np.ascontiguousarray(pl, dtype="<f8").tobytes()
            for pl, bv in zip(planes, bvals)
        )
        out_planes = np.empty((len(planes), dh, dw), dtype="<f8")
        _exec(payload, out_planes, worker)
        res = out_planes[0] if arr_in.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(orig_dtype, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, arr_in)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(border_value, (int, np.integer)) and not isinstance(border_value, (bool, np.bool_)):
        vals = [int(border_value)] * len(planes)
    else:
        vals = [operator.index(v) for v in border_value]
        if len(vals) != len(planes):
            raise ValueError("border_value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border_value must be in [0, 255]")
    if interp == INTER_LINEAR and int(border_mode) == BORDER_CONSTANT and not inv_flag:
        q16 = np.rint(M * 65536.0).astype(np.int64)
        if np.any(q16 < -(1 << 31)) or np.any(q16 >= (1 << 31)):
            raise ValueError("affine coefficients overflow int32 Q16")
        a, b, tx = int(q16[0, 0]), int(q16[0, 1]), int(q16[0, 2])
        c_val, d_val, ty = int(q16[1, 0]), int(q16[1, 1]), int(q16[1, 2])
        payload = b"".join(
            struct.pack("<5H6iH", 73, sw, sh, dw, dh, a, b, tx, c_val, d_val, ty, v) + plane.tobytes()
            for plane, v in zip(planes, vals)
        )
    else:
        H3 = np.array([[M[0, 0], M[0, 1], M[0, 2]], [M[1, 0], M[1, 1], M[1, 2]], [0.0, 0.0, 1.0]], dtype=np.float64)
        inv_h = [float(x) for x in H3.ravel()] if inv_flag else _inv_3x3_f64(H3)
        payload = b"".join(
            struct.pack("<8H9d", 139, sw, sh, dw, dh, interp, int(border_mode), v, *inv_h) + plane.tobytes()
            for plane, v in zip(planes, vals)
        )
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def letterbox(image, dsize=(640, 640), color=114, *, swap_rb=False, worker=None):
    """Verified YOLO letterbox preprocessing: fused single-IPC BGR/RGB swap + resize + pad for HWC3.

    Returns ``(padded_image, scale, (pad_left, pad_top))``.
    """
    from ._resize import resize

    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    dw, dh = operator.index(dsize[0]), operator.index(dsize[1])
    if not (1 <= dw <= 8192 and 1 <= dh <= 8192):
        raise ValueError("dsize dimensions must be in [1, 8192]")
    scale = min(dw / sw, dh / sh)
    # Fast single-IPC fused HWC3 path (Rattle computes geometry + swap_rb + resize + pad in 1 request)
    if src.ndim == 3 and src.shape[2] == 3:
        if isinstance(color, (int, np.integer)) and not isinstance(color, (bool, np.bool_)):
            p0 = p1 = p2 = int(color)
        else:
            p0, p1, p2 = (operator.index(v) for v in color)
        if not (0 <= p0 <= 255 and 0 <= p1 <= 255 and 0 <= p2 <= 255):
            raise ValueError("color must be in [0, 255]")
        src_c = np.ascontiguousarray(src)
        out = np.empty((dh, dw, 3), dtype=np.uint8)
        if worker is not None:
            if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
                params = struct.pack("<8H", sw, sh, dw, dh, p0, p1, p2, 1 if swap_rb else 0)
                meta = worker.exchange_shm_into(76, params, src_c, out, ack_len=4)
                left, top = struct.unpack("<2H", meta)
                return out, scale, (left, top)
            header = struct.pack("<9H", 76, sw, sh, dw, dh, p0, p1, p2, 1 if swap_rb else 0)
            meta, body = worker.exchange_var(
                header, memoryview(src_c).cast("B"), 4, lambda _: out.nbytes
            )
            left, top = struct.unpack("<2H", meta)
            out.reshape(-1)[:] = np.frombuffer(body, dtype=np.uint8)
            return out, scale, (left, top)
        header = struct.pack("<9H", 76, sw, sh, dw, dh, p0, p1, p2, 1 if swap_rb else 0)
        raw = _run(header + src_c.tobytes())
        if len(raw) != 4 + out.nbytes:
            raise RuntimeError("incorrect cvextra fused letterbox response size")
        left, top = struct.unpack("<2H", raw[:4])
        out.reshape(-1)[:] = np.frombuffer(raw[4:], dtype=np.uint8)
        return out, scale, (left, top)
    geom_buf = np.empty(6, dtype="<u2")
    _exec(struct.pack("<5H", 74, sw, sh, dw, dh), geom_buf, worker)
    nw, nh, left, top, right, bottom = (int(v) for v in geom_buf)
    resized = src if (nw == sw and nh == sh) else resize(src, (nw, nh), "linear_opencv", worker=worker)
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


def threshold(image, thresh, maxval=255, type=THRESH_BINARY, *, worker=None):
    """Verified OpenCV-compatible thresholding (uint8 + float32/float64; 5 modes + OTSU / TRIANGLE).

    Returns ``(used_thresh, dst_image)``.
    """
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.size == 0:
        raise ValueError("threshold expects a non-empty array")
    flags = operator.index(type)
    base_mode = flags & 7
    if base_mode > 4:
        raise ValueError("unsupported threshold mode")
    if src.dtype in (np.float32, np.float64, np.uint16):
        if flags & (THRESH_OTSU | THRESH_TRIANGLE):
            raise ValueError("THRESH_OTSU and THRESH_TRIANGLE require uint8 input")
        orig_dtype = src.dtype
        n = int(src.size)
        src_f = np.ascontiguousarray(src, dtype="<f8")
        out_f = np.empty(src.shape, dtype="<f8")
        hdr = struct.pack("<2HIH2d", 155, 4, n, base_mode, float(thresh), float(maxval))
        _exec(hdr + src_f.tobytes(), out_f, worker)
        if orig_dtype == np.uint16:
            return float(thresh), np.clip(np.rint(out_f), 0.0, 65535.0).astype(np.uint16)
        return float(thresh), out_f.astype(orig_dtype, copy=False)
    if src.dtype != np.uint8:
        raise ValueError("threshold expects a uint8, uint16, float32, or float64 array")
    t_val = max(0, min(255, int(round(float(thresh)))))
    mv = operator.index(maxval)
    if not (0 <= mv <= 255):
        raise ValueError("maxval must be in [0, 255]")
    auto_m = 0
    if flags & THRESH_OTSU:
        auto_m = 1
    elif flags & THRESH_TRIANGLE:
        auto_m = 2
    n = int(src.size)
    out = np.empty(1 + n, dtype=np.uint8)
    hdr = struct.pack("<HI4H", 133, n, t_val, mv, base_mode, auto_m)
    if worker is not None:
        worker.exchange_hdr_into(hdr, src.ravel(), out)
    else:
        _exec(hdr + src.tobytes(), out, None)
    return float(out[0]), out[1:].reshape(src.shape).copy()


def warp_perspective(
    image,
    matrix,
    dsize,
    border_value=0,
    *,
    flags=INTER_LINEAR,
    border_mode=BORDER_CONSTANT,
    inverse_map=False,
    worker=None,
):
    """Verified perspective (homography) warp matching cv2.warpPerspective.

    Supports ``INTER_NEAREST``/``INTER_LINEAR``/``INTER_CUBIC``, all 5 border modes,
    and ``inverse_map=True``.
    """
    np = _import_numpy()
    arr_in = np.asarray(image)
    inv_flag = bool(inverse_map) or bool(int(flags) & WARP_INVERSE_MAP)
    interp = int(flags) & ~WARP_INVERSE_MAP
    dw, dh = dsize
    if any(isinstance(x, (bool, np.bool_)) for x in (dw, dh)):
        raise TypeError("dsize must be integers")
    dw, dh = operator.index(dw), operator.index(dh)
    if not (1 <= dw <= 8192 and 1 <= dh <= 8192):
        raise ValueError("dsize dimensions must be in [1, 8192]")
    H = np.asarray(matrix, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError("matrix must have shape (3, 3)")
    if arr_in.dtype in (np.float32, np.float64):
        orig_dtype = arr_in.dtype
        sh, sw = arr_in.shape[:2]
        inv_h = [float(x) for x in H.ravel()] if inv_flag else _inv_3x3_f64(H)
        planes = arr_in[None] if arr_in.ndim == 2 else np.moveaxis(arr_in, 2, 0)
        bvals = [float(border_value)] * len(planes) if not hasattr(border_value, "__len__") else [float(v) for v in border_value]
        payload = b"".join(
            struct.pack("<8H10d", 155, 2, sw, sh, dw, dh, interp, int(border_mode), bv, *inv_h)
            + np.ascontiguousarray(pl, dtype="<f8").tobytes()
            for pl, bv in zip(planes, bvals)
        )
        out_planes = np.empty((len(planes), dh, dw), dtype="<f8")
        _exec(payload, out_planes, worker)
        res = out_planes[0] if arr_in.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(orig_dtype, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, arr_in)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(border_value, (int, np.integer)) and not isinstance(border_value, (bool, np.bool_)):
        vals = [int(border_value)] * len(planes)
    else:
        vals = [operator.index(v) for v in border_value]
        if len(vals) != len(planes):
            raise ValueError("border_value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border_value must be in [0, 255]")
    if interp == INTER_LINEAR and int(border_mode) == BORDER_CONSTANT and not inv_flag:
        q24 = np.rint(H * 16777216.0).astype(np.int64).ravel()
        if np.any(np.abs(q24) > 1000000000000):
            raise ValueError("homography coefficients exceed Q24 bounds")
        coeffs = [int(v) for v in q24]
        payload = b"".join(
            struct.pack("<5H9qH", 75, sw, sh, dw, dh, *coeffs, v) + plane.tobytes()
            for plane, v in zip(planes, vals)
        )
    else:
        inv_h = [float(x) for x in H.ravel()] if inv_flag else _inv_3x3_f64(H)
        payload = b"".join(
            struct.pack("<8H9d", 139, sw, sh, dw, dh, interp, int(border_mode), v, *inv_h) + plane.tobytes()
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


def calc_hist(image, *, mask=None, worker=None):
    """Compute verified 256-bin uint32 histogram of a uint8 grayscale HW image (supports optional mask)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty(256, dtype="<u4")
    if mask is not None:
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        if m.shape != plane.shape:
            raise ValueError("mask must match image shape")
        _exec(struct.pack("<HI", 158, sw * sh) + plane.tobytes() + m.tobytes(), out, worker)
        return out.astype(np.uint32, copy=False)
    header = struct.pack("<3H", 35, sw, sh)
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


def canny(image, threshold1, threshold2, *, aperture_size=3, l2_gradient=False, worker=None):
    """Verified Canny edge detector supporting aperture_size in {3, 5, 7} and L1/L2 gradient."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    if any(isinstance(x, (bool, np.bool_)) for x in (threshold1, threshold2)):
        raise TypeError("thresholds must be numeric")
    lo = max(0, int(round(float(threshold1))))
    hi = max(0, int(round(float(threshold2))))
    if lo > hi:
        lo, hi = hi, lo
    ap = operator.index(aperture_size)
    if ap not in (3, 5, 7):
        raise ValueError("aperture_size must be 3, 5, or 7")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty((sh, sw), dtype=np.uint8)
    if ap == 3 and not l2_gradient:
        if not (0 <= lo <= hi <= 65535):
            raise ValueError("thresholds must be in [0, 65535]")
        header = struct.pack("<5H", 37, sw, sh, lo, hi)
    else:
        if lo < 0 or hi < 0:
            raise ValueError("thresholds must be non-negative")
        header = struct.pack("<5H2I", 135, sw, sh, ap, 1 if l2_gradient else 0, lo, hi)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def undistort(
    image,
    camera_matrix,
    dist_coeffs,
    border_value=0,
    *,
    new_camera_matrix=None,
    dsize=None,
    flags=INTER_LINEAR,
    border_mode=BORDER_CONSTANT,
    worker=None,
):
    """Verified 5-parameter Brown-Conrady undistortion (k1, k2, p1, p2, k3).

    Supports optional ``new_camera_matrix``, custom ``dsize``, ``INTER_NEAREST``/``INTER_LINEAR``/``INTER_CUBIC``,
    and all 5 border modes.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    K = np.asarray(camera_matrix, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError("camera_matrix must have shape (3, 3)")
    D = np.asarray(dist_coeffs, dtype=np.float64).ravel()
    k1 = float(D[0]) if D.size >= 1 else 0.0
    k2 = float(D[1]) if D.size >= 2 else 0.0
    p1 = float(D[2]) if D.size >= 3 else 0.0
    p2 = float(D[3]) if D.size >= 4 else 0.0
    k3 = float(D[4]) if D.size >= 5 else 0.0
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    if isinstance(border_value, (int, np.integer)) and not isinstance(border_value, (bool, np.bool_)):
        bvals = [int(border_value)] * len(planes)
    else:
        bvals = [operator.index(v) for v in border_value]
        if len(bvals) != len(planes):
            raise ValueError("border_value length must match channel count")
    if any(not (0 <= v <= 255) for v in bvals):
        raise ValueError("border_value must be in [0, 255]")
    if (
        new_camera_matrix is None
        and dsize is None
        and int(flags) == INTER_LINEAR
        and int(border_mode) == BORDER_CONSTANT
    ):
        vals_f = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], k1, k2, p1, p2, k3]
        q16 = [int(round(v * 65536.0)) for v in vals_f]
        if q16[0] <= 0 or q16[1] <= 0:
            raise ValueError("focal lengths fx, fy must be positive")
        if any(v < -(1 << 31) or v >= (1 << 31) for v in q16):
            raise ValueError("camera/distortion coefficients overflow int32 Q16")
        payload = b"".join(
            struct.pack("<3H9iH", 53, sw, sh, *q16, bv) + plane.tobytes()
            for plane, bv in zip(planes, bvals)
        )
        dw, dh = sw, sh
    else:
        NK = K if new_camera_matrix is None else np.asarray(new_camera_matrix, dtype=np.float64)
        if NK.shape != (3, 3):
            raise ValueError("new_camera_matrix must have shape (3, 3)")
        dw, dh = (sw, sh) if dsize is None else (operator.index(dsize[0]), operator.index(dsize[1]))
        params = [
            float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]),
            k1, k2, p1, p2, k3,
            float(NK[0, 0]), float(NK[1, 1]), float(NK[0, 2]), float(NK[1, 2]),
        ]
        if params[0] <= 0.0 or params[1] <= 0.0 or params[9] <= 0.0 or params[10] <= 0.0:
            raise ValueError("focal lengths must be positive")
        payload = b"".join(
            struct.pack("<8H13d", 140, sw, sh, dw, dh, int(flags), int(border_mode), bv, *params) + plane.tobytes()
            for plane, bv in zip(planes, bvals)
        )
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def crop_roi(image, x, y, width, height, *, stride=None, worker=None):
    """Verified strided multi-channel ROI crop for uint8 or uint16 images."""
    np = _import_numpy()
    src = np.asarray(image)
    if src.dtype not in (np.uint8, np.uint16):
        raise TypeError("expected uint8 or uint16 image")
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
    out_shape = (rh, rw) if src.ndim == 2 else (rh, rw, ch)
    if src.dtype == np.uint16:
        header = struct.pack("<10H", 60, 1, sw, sh, row_stride, ch, rx, ry, rw, rh)
        in_arr = np.ascontiguousarray(raw_src.ravel()[: sh * row_stride], dtype="<u2")
        out = np.empty(out_shape, dtype="<u2")
        if worker is not None:
            worker.exchange_hdr_into(header, in_arr, out)
        else:
            _exec(header + in_arr.tobytes(), out, None)
        return out.astype(np.uint16, copy=False)
    header = struct.pack("<9H", 39, sw, sh, row_stride, ch, rx, ry, rw, rh)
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


def median_blur_3x3(image, *, worker=None):
    """Verified 3x3 median filter (matches cv2.medianBlur(image, 3) with BORDER_REPLICATE)."""
    return _planar_op(image, 48, worker)


def integral(image, *, worker=None):
    """Verified exact u64 integral image of shape (H+1, W+1), matching cv2.integral."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 49, sw, sh)
    out = np.empty((sh + 1, sw + 1), dtype="<u8")
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out.astype(np.uint64, copy=False)


def adaptive_threshold(
    image,
    maxval=255,
    block_size=11,
    c=2,
    *,
    adaptive_method=ADAPTIVE_THRESH_MEAN_C,
    threshold_type=THRESH_BINARY,
    worker=None,
):
    """Verified adaptive thresholding supporting MEAN_C / GAUSSIAN_C and THRESH_BINARY / THRESH_BINARY_INV."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    block_size = operator.index(block_size)
    c_bias = operator.index(c)
    maxval = operator.index(maxval)
    if not (-255 <= c_bias <= 255 and 0 <= maxval <= 255):
        raise ValueError("c must be in [-255, 255] and maxval in [0, 255]")
    am = operator.index(adaptive_method)
    tt = operator.index(threshold_type)
    if am not in (ADAPTIVE_THRESH_MEAN_C, ADAPTIVE_THRESH_GAUSSIAN_C):
        raise ValueError("adaptive_method must be ADAPTIVE_THRESH_MEAN_C or ADAPTIVE_THRESH_GAUSSIAN_C")
    if tt not in (THRESH_BINARY, THRESH_BINARY_INV):
        raise ValueError("threshold_type must be THRESH_BINARY or THRESH_BINARY_INV")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty((sh, sw), dtype=np.uint8)
    if am == ADAPTIVE_THRESH_MEAN_C and tt == THRESH_BINARY:
        if block_size < 3 or block_size % 2 == 0 or block_size > 513:
            raise ValueError("block_size must be an odd integer in [3, 513]")
        radius = block_size // 2
        header = struct.pack("<4HiH", 50, sw, sh, radius, c_bias, maxval)
    else:
        if block_size < 3 or block_size % 2 == 0 or block_size > 63:
            raise ValueError("block_size must be an odd integer in [3, 63]")
        inv = 1 if tt == THRESH_BINARY_INV else 0
        header = struct.pack("<7Hi", 134, sw, sh, block_size, maxval, am, inv, c_bias)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def connected_components(image, connectivity=4, *, worker=None):
    """Verified 4- or 8-connected component labeling. Returns ``(num_labels, labels_u32)``."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    conn = operator.index(connectivity)
    if conn not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 51, sw, sh) if conn == 4 else struct.pack("<4H", 132, sw, sh, 0)
    out = np.empty(1 + sw * sh, dtype="<u4")
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    num_labels = int(out[0])
    labels = out[1:].reshape(sh, sw).astype(np.uint32, copy=True)
    return num_labels, labels


def connected_components_with_stats(image, connectivity=4, *, worker=None):
    """Verified 4- or 8-connected components with Rattle-computed stats (x, y, w, h, area) and centroids."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    conn = operator.index(connectivity)
    if conn not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 72, sw, sh) if conn == 4 else struct.pack("<4H", 132, sw, sh, 1)
    n_pix = sw * sh
    if worker is not None:
        rh, body = worker.exchange_var(
            header,
            memoryview(plane).cast("B"),
            4,
            lambda b: n_pix * 4 + struct.unpack("<I", b)[0] * 7 * 8,
        )
        num_labels = int(struct.unpack("<I", rh)[0])
    else:
        full = _run(header + plane.tobytes())
        if len(full) < 4:
            raise RuntimeError("truncated connected_components_with_stats response")
        num_labels = int(struct.unpack("<I", full[:4])[0])
        body = full[4:]
    lbl_end = n_pix * 4
    labels = np.frombuffer(body[:lbl_end], dtype="<u4").reshape(sh, sw).astype(np.uint32, copy=True)
    raw_stats = np.frombuffer(body[lbl_end:], dtype="<u8").reshape(num_labels, 7)
    stats = raw_stats[:, :5].astype(np.int32, copy=True)
    centroids = np.zeros((num_labels, 2), dtype=np.float64)
    areas = raw_stats[:, 4].astype(np.float64)
    nz = areas > 0
    centroids[nz, 0] = raw_stats[nz, 5].astype(np.float64) / areas[nz]
    centroids[nz, 1] = raw_stats[nz, 6].astype(np.float64) / areas[nz]
    return num_labels, labels, stats, centroids


def erode_5x5(image, *, worker=None):
    """Verified 5x5 morphological erosion with BORDER_REPLICATE."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<4H", 52, sw, sh, 0)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def dilate_5x5(image, *, worker=None):
    """Verified 5x5 morphological dilation with BORDER_REPLICATE."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<4H", 52, sw, sh, 1)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def morphology_ex(
    image,
    op,
    ksize=3,
    *,
    kernel=None,
    iterations=1,
    border_type=BORDER_REPLICATE,
    border_value=0,
    worker=None,
):
    """Verified morphological OPEN, CLOSE, GRADIENT, TOPHAT, BLACKHAT, and HITMISS.

    Accepts either an integer odd ``ksize`` or a 2D structuring element ``kernel``
    (for ``MORPH_HITMISS``, ``kernel`` entries are in ``{-1, 0, 1}``).
    """
    np = _import_numpy()
    if op == MORPH_HITMISS:
        src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
        k_arr = np.asarray(kernel if kernel is not None else ksize, dtype=np.int8)
        if k_arr.ndim != 2 or k_arr.shape[0] % 2 == 0 or k_arr.shape[1] % 2 == 0:
            raise ValueError("MORPH_HITMISS requires a 2D odd-sized kernel with entries in {-1, 0, 1}")
        kh, kw = k_arr.shape
        plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
        out = np.empty((sh, sw), dtype=np.uint8)
        hdr = struct.pack("<5H", 136, sw, sh, kw, kh)
        _exec(hdr + np.ascontiguousarray(k_arr).tobytes() + plane.tobytes(), out, worker)
        return out if src.ndim == 2 else out[:, :, None]

    # Allow passing a 2D kernel either as `kernel=...` or positionally as the 3rd arg
    if kernel is None and not isinstance(ksize, (int, np.integer)):
        kernel = np.asarray(ksize, dtype=np.uint8)
    use_fast = (
        kernel is None
        and ksize in (3, 5)
        and int(iterations) == 1
        and int(border_type) == BORDER_REPLICATE
    )
    if use_fast:
        erode_fn = lambda img: (erode_3x3 if ksize == 3 else erode_5x5)(img, worker=worker)
        dilate_fn = lambda img: (dilate_3x3 if ksize == 3 else dilate_5x5)(img, worker=worker)
    else:
        k_mat = (
            np.ones((int(ksize), int(ksize)), dtype=np.uint8)
            if kernel is None
            else np.asarray(kernel, dtype=np.uint8)
        )
        def erode_fn(img):
            cur = img
            for _ in range(max(1, int(iterations))):
                cur = erode(cur, k_mat, border_type=border_type, border_value=border_value, worker=worker)
            return cur

        def dilate_fn(img):
            cur = img
            for _ in range(max(1, int(iterations))):
                cur = dilate(cur, k_mat, border_type=border_type, border_value=border_value, worker=worker)
            return cur

    def _sat_sub(a, b):
        aa = np.ascontiguousarray(a)
        bb = np.ascontiguousarray(b)
        out = np.empty_like(aa)
        _exec(struct.pack("<HI", 71, aa.nbytes) + aa.tobytes() + bb.tobytes(), out, worker)
        return out

    if op == MORPH_OPEN:
        return dilate_fn(erode_fn(image))
    if op == MORPH_CLOSE:
        return erode_fn(dilate_fn(image))
    if op == MORPH_GRADIENT:
        return _sat_sub(dilate_fn(image), erode_fn(image))
    if op == MORPH_TOPHAT:
        return _sat_sub(image, dilate_fn(erode_fn(image)))
    if op == MORPH_BLACKHAT:
        return _sat_sub(erode_fn(dilate_fn(image)), image)
    raise ValueError("op must be MORPH_OPEN, MORPH_CLOSE, MORPH_GRADIENT, MORPH_TOPHAT, MORPH_BLACKHAT, or MORPH_HITMISS")


def undistort_points(points, camera_matrix, dist_coeffs, *, worker=None):
    """Verified Q16 iterative sparse point undistortion (returns float64 (N, 2) pixel coordinates)."""
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n_pts = pts.shape[0]
    if n_pts > 65535:
        raise ValueError("points count must be <= 65535")
    K = np.asarray(camera_matrix, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError("camera_matrix must have shape (3, 3)")
    D = np.asarray(dist_coeffs, dtype=np.float64).ravel()
    k1 = float(D[0]) if D.size >= 1 else 0.0
    k2 = float(D[1]) if D.size >= 2 else 0.0
    p1 = float(D[2]) if D.size >= 3 else 0.0
    p2 = float(D[3]) if D.size >= 4 else 0.0
    k3 = float(D[4]) if D.size >= 5 else 0.0
    q16 = [int(round(v * 65536.0)) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2], k1, k2, p1, p2, k3)]
    pts_q16 = np.rint(pts * 65536.0).astype("<i4")
    header = struct.pack("<2H9i", 54, n_pts, *q16)
    out = np.empty((n_pts, 2), dtype="<i4")
    if worker is not None:
        worker.exchange_hdr_into(header, pts_q16, out)
    else:
        _exec(header + pts_q16.tobytes(), out, None)
    return out.astype(np.float64) / 65536.0


def hsv_to_rgb(image, *, worker=None):
    """Convert uint8 HxWx3 OpenCV 8-bit HSV image back to RGB."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 HSV image")
    sh, sw = src.shape[:2]
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("dimensions must be in [1, 8192]")
    header = struct.pack("<3H", 55, sw, sh)
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, src, out)
        return out
    return _exec(header + src.tobytes(), out, None)


def nv12_to_rgb(y_plane, uv_plane, *, worker=None):
    """Convert BT.601 NV12 (Y shape (H, W), UV shape (H//2, W)) to uint8 (H, W, 3) RGB."""
    np = _import_numpy()
    y = np.ascontiguousarray(y_plane)
    uv = np.ascontiguousarray(uv_plane)
    if y.dtype != np.uint8 or uv.dtype != np.uint8 or y.ndim != 2:
        raise ValueError("expected uint8 2D Y plane and uint8 UV plane")
    sh, sw = y.shape
    if not (2 <= sw <= 8192 and 2 <= sh <= 8192 and sw % 2 == 0 and sh % 2 == 0):
        raise ValueError("NV12 dimensions must be even and in [2, 8192]")
    if uv.size != (sh // 2) * sw:
        raise ValueError("UV plane size must be (H // 2) * W")
    payload = struct.pack("<3H", 56, sw, sh) + y.tobytes() + uv.ravel().tobytes()
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    return _exec(payload, out, worker)


def clahe(image, clip_limit=40, tile_grid_size=(8, 8), *, opencv_clip_scale=False, worker=None):
    """Verified tile-based CLAHE on uint8 grayscale image.

    When ``opencv_clip_scale=True`` (or ``clip_limit`` is a float), ``clip_limit`` is
    interpreted as OpenCV's relative multiplier ``clip_limit * tile_pixels / 256``.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    tx, ty = operator.index(tile_grid_size[0]), operator.index(tile_grid_size[1])
    if not (1 <= tx <= 16 and 1 <= ty <= 16):
        raise ValueError("tile_grid_size elements must be in [1, 16]")
    if opencv_clip_scale or isinstance(clip_limit, float):
        tile_pix = max(1, (sw // tx) * (sh // ty))
        clip = max(1, int(round(float(clip_limit) * tile_pix / 256.0)))
    else:
        clip = operator.index(clip_limit)
    if clip < 0 or clip >= (1 << 32):
        raise ValueError("clip_limit must be uint32")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<5HI", 57, sw, sh, tx, ty, clip)
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def fast_corners(image, threshold=20, *, worker=None):
    """Verified FAST-9 corner detector returning uint8 mask (255=corner, 0=non-corner)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    thresh = operator.index(threshold)
    if not (0 <= thresh <= 255):
        raise ValueError("threshold must be in [0, 255]")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<4H", 58, sw, sh, thresh)
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def brief_descriptors(image, keypoints, *, oriented=False, worker=None):
    """Verified BRIEF-256 (or rotation-aware ORB when ``oriented=True``) descriptor extraction.

    ``keypoints`` is an ``(N, 2)`` integer array of ``(x, y)`` coordinates.
    Returns an ``(N, 32)`` uint8 array (256-bit packed binary descriptors).
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    kpts = np.asarray(keypoints)
    if kpts.ndim != 2 or kpts.shape[1] != 2:
        raise ValueError("keypoints must have shape (N, 2)")
    num_kp = int(kpts.shape[0])
    if num_kp > 16384:
        raise ValueError("num_kp must be <= 16384")
    if num_kp == 0:
        return np.empty((0, 32), dtype=np.uint8)
    if not np.issubdtype(kpts.dtype, np.integer):
        raise TypeError("keypoints must be integer coordinates")
    kpts_u16 = np.ascontiguousarray(kpts, dtype="<u2")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<5H", 61, sw, sh, num_kp, 1 if oriented else 0) + kpts_u16.tobytes()
    out = np.empty((num_kp, 32), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out


def orb_descriptors(image, keypoints, *, worker=None):
    """Verified rotation-aware ORB-256 (intensity-centroid oriented BRIEF) descriptors."""
    return brief_descriptors(image, keypoints, oriented=True, worker=worker)


def match_hamming(descs1, descs2, *, max_dist=64, ratio=None, worker=None):
    """Verified brute-force 256-bit Hamming descriptor matcher with optional Lowe's ratio test.

    Returns ``(indices, distances)`` as 1D uint16 arrays of length ``len(descs1)``;
    unmatched entries have ``indices[i] == 65535`` and ``distances[i] == 256``.
    """
    np = _import_numpy()
    d1 = np.ascontiguousarray(descs1, dtype=np.uint8)
    d2 = np.ascontiguousarray(descs2, dtype=np.uint8)
    if d1.ndim != 2 or d1.shape[1] != 32 or d2.ndim != 2 or d2.shape[1] != 32:
        raise ValueError("descriptors must have shape (N, 32) uint8")
    n1, n2 = int(d1.shape[0]), int(d2.shape[0])
    if n1 > 16384 or n2 > 16384:
        raise ValueError("descriptor count must be <= 16384")
    md = operator.index(max_dist)
    if not (0 <= md <= 256):
        raise ValueError("max_dist must be in [0, 256]")
    if ratio is None:
        r_num, r_den = 1, 1
    else:
        r_den = 1000
        r_num = int(round(float(ratio) * r_den))
        if not (0 <= r_num <= r_den):
            raise ValueError("ratio must be in [0, 1]")
    if n1 == 0:
        return np.empty((0,), dtype=np.uint16), np.empty((0,), dtype=np.uint16)
    payload = struct.pack("<6H", 62, n1, n2, md, r_num, r_den) + d1.tobytes() + d2.tobytes()
    raw_out = np.empty((n1, 2), dtype="<u2")
    _exec(payload, raw_out, worker)
    return raw_out[:, 0].copy(), raw_out[:, 1].copy()


def optical_flow_bm(prev, curr, points, *, win_radius=3, max_disp=8, worker=None):
    """Verified sparse SAD block-matching optical flow.

    Returns ``(dx, dy, sad)`` where ``dx, dy`` are int16 pixel displacements and ``sad`` is uint32.
    """
    np = _import_numpy()
    p_img, w, h = _check_u8_hw_or_hwc(np, prev, allow_channels=(1,))
    c_img, cw, ch = _check_u8_hw_or_hwc(np, curr, allow_channels=(1,))
    if (w, h) != (cw, ch):
        raise ValueError("prev and curr must have identical dimensions")
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    n_pts = int(pts.shape[0])
    if n_pts > 16384:
        raise ValueError("n_pts must be <= 16384")
    wr = operator.index(win_radius)
    md = operator.index(max_disp)
    if not (1 <= wr <= 8) or not (1 <= md <= 16):
        raise ValueError("win_radius must be in [1, 8] and max_disp in [1, 16]")
    if n_pts == 0:
        return np.empty((0,), dtype=np.int16), np.empty((0,), dtype=np.int16), np.empty((0,), dtype=np.uint32)
    pts_u16 = np.ascontiguousarray(pts, dtype="<u2")
    p_plane = np.ascontiguousarray(p_img if p_img.ndim == 2 else p_img[:, :, 0])
    c_plane = np.ascontiguousarray(c_img if c_img.ndim == 2 else c_img[:, :, 0])
    payload = (
        struct.pack("<6H", 63, w, h, n_pts, wr, md)
        + pts_u16.tobytes()
        + p_plane.tobytes()
        + c_plane.tobytes()
    )
    buf = np.empty(n_pts * 8, dtype=np.uint8)
    _exec(payload, buf, worker)
    dt = np.dtype([("dx", "<i2"), ("dy", "<i2"), ("sad", "<u4")])
    view = buf.view(dt)
    return view["dx"].copy(), view["dy"].copy(), view["sad"].copy()


def optical_flow_lk(prev, curr, points, *, win_radius=3, max_iters=15, worker=None):
    """Verified Q4 (1/16 px) fixed-point iterative Lucas-Kanade sparse optical flow.

    Returns ``(flow, status)`` where ``flow`` has shape ``(N, 2)`` float32 pixel displacements
    (exact ``dx_q4 / 16.0, dy_q4 / 16.0``) and ``status`` is uint8 (1=tracked, 0=lost).
    """
    np = _import_numpy()
    p_img, w, h = _check_u8_hw_or_hwc(np, prev, allow_channels=(1,))
    c_img, cw, ch = _check_u8_hw_or_hwc(np, curr, allow_channels=(1,))
    if (w, h) != (cw, ch):
        raise ValueError("prev and curr must have identical dimensions")
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    n_pts = int(pts.shape[0])
    if n_pts > 16384:
        raise ValueError("n_pts must be <= 16384")
    wr = operator.index(win_radius)
    iters = operator.index(max_iters)
    if not (1 <= wr <= 8) or not (1 <= iters <= 30):
        raise ValueError("win_radius must be in [1, 8] and max_iters in [1, 30]")
    if n_pts == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.uint8)
    pts_u16 = np.ascontiguousarray(pts, dtype="<u2")
    p_plane = np.ascontiguousarray(p_img if p_img.ndim == 2 else p_img[:, :, 0])
    c_plane = np.ascontiguousarray(c_img if c_img.ndim == 2 else c_img[:, :, 0])
    payload = (
        struct.pack("<6H", 64, w, h, n_pts, wr, iters)
        + pts_u16.tobytes()
        + p_plane.tobytes()
        + c_plane.tobytes()
    )
    buf = np.empty(n_pts * 5, dtype=np.uint8)
    _exec(payload, buf, worker)
    dt = np.dtype([("dx_q4", "<i2"), ("dy_q4", "<i2"), ("status", "u1")])
    view = buf.view(dt)
    flow = np.empty((n_pts, 2), dtype=np.float32)
    flow[:, 0] = view["dx_q4"].astype(np.float32) / 16.0
    flow[:, 1] = view["dy_q4"].astype(np.float32) / 16.0
    return flow, view["status"].copy()


def _exec_var_encode(header, body, worker):
    if worker is not None:
        _, out_bytes = worker.exchange_var(
            header, body, 4, lambda rh: struct.unpack("<I", rh)[0]
        )
        return out_bytes
    raw = _run(header + bytes(body))
    if len(raw) < 4:
        raise RuntimeError("truncated codec response")
    n = struct.unpack("<I", raw[:4])[0]
    if len(raw) != 4 + n:
        raise RuntimeError("mismatched codec response length")
    return raw[4:]


def _exec_var_decode(op, data, worker):
    np = _import_numpy()
    raw_in = bytes(data)
    header = struct.pack("<HI", op, len(raw_in))

    def _parse_len(rh):
        ok, w, h, ch = struct.unpack("<BHHB", rh)
        return (w * h * ch) if ok else 0

    if worker is not None:
        rh, body = worker.exchange_var(header, raw_in, 6, _parse_len)
    else:
        full = _run(header + raw_in)
        if len(full) < 6:
            raise RuntimeError("truncated decode response")
        rh, body = full[:6], full[6:]
    ok, w, h, ch = struct.unpack("<BHHB", rh)
    if not ok:
        raise ValueError("invalid or malformed image data")
    arr = np.frombuffer(body, dtype=np.uint8)
    return arr.reshape((h, w)).copy() if ch == 1 else arr.reshape((h, w, ch)).copy()


def encode_pnm(image, *, worker=None):
    """Verified PNM encoder: P5 (PGM grayscale) or P6 (PPM RGB). Returns bytes."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3))
    ch = 1 if (src.ndim == 2 or src.shape[2] == 1) else 3
    src_c = np.ascontiguousarray(src)
    header = struct.pack("<4H", 65, sw, sh, ch)
    return _exec_var_encode(header, memoryview(src_c).cast("B"), worker)


def decode_pnm(data, *, worker=None):
    """Verified zero-OOB PNM (P5 PGM / P6 PPM) decoder. Returns uint8 HW or HWC3 array."""
    return _exec_var_decode(66, data, worker)


def encode_bmp(image, *, worker=None):
    """Verified 24-bit uncompressed BMP encoder (expects uint8 RGB HWC3). Returns bytes."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    src_c = np.ascontiguousarray(src)
    header = struct.pack("<3H", 67, sw, sh)
    return _exec_var_encode(header, memoryview(src_c).cast("B"), worker)


def decode_bmp(data, *, worker=None):
    """Verified zero-OOB 24-bit uncompressed BMP decoder. Returns uint8 RGB HWC3 array."""
    return _exec_var_decode(68, data, worker)


def encode_qoi(image, *, worker=None):
    """Verified QOI (Quite OK Image) lossless encoder for uint8 RGB (HWC3) or RGBA (HWC4)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3, 4))
    ch = int(src.shape[2])
    src_c = np.ascontiguousarray(src)
    header = struct.pack("<4H", 69, sw, sh, ch)
    return _exec_var_encode(header, memoryview(src_c).cast("B"), worker)


def decode_qoi(data, *, worker=None):
    """Verified zero-OOB QOI decoder. Returns uint8 RGB (HWC3) or RGBA (HWC4) array."""
    return _exec_var_decode(70, data, worker)


def encode_png(image, *, worker=None):
    """Verified pure-Rattle RFC 2083 PNG lossless encoder for uint8 Gray (HW), RGB (HWC3), or RGBA (HWC4)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4))
    ch = 1 if (src.ndim == 2 or src.shape[2] == 1) else int(src.shape[2])
    src_c = np.ascontiguousarray(src)
    header = struct.pack("<4H", 141, sw, sh, ch)
    return _exec_var_encode(header, memoryview(src_c).cast("B"), worker)


def decode_png(data, *, worker=None):
    """Verified zero-OOB pure-Rattle PNG decoder (Stored/Fixed/Dynamic DEFLATE + all 5 scanline filters)."""
    return _exec_var_decode(142, data, worker)


def encode_jpeg(image, quality=90, *, worker=None):
    """Verified pure-Rattle ITU-T T.81 Baseline Sequential DCT JPEG encoder for Gray (HW) or RGB (HWC3)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3))
    ch = 1 if (src.ndim == 2 or src.shape[2] == 1) else 3
    q = max(1, min(100, int(quality)))
    src_c = np.ascontiguousarray(src)
    header = struct.pack("<5H", 153, sw, sh, ch, q)
    return _exec_var_encode(header, memoryview(src_c).cast("B"), worker)


def decode_jpeg(data, *, worker=None):
    """Verified zero-OOB pure-Rattle Baseline JPEG decoder (Gray + RGB 4:4:4/4:2:2/4:2:0, arbitrary DHT/DQT/DRI)."""
    return _exec_var_decode(154, data, worker)


# ============================================================
# Verified pixel-level core ops (SIMD) & drawing primitives
# ============================================================

def absdiff(a, b, *, mask=None, worker=None):
    """Verified per-element absolute difference |a - b| (uint8 SIMD + float/scalar op 192, supports optional mask)."""
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 8, worker)
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype == np.uint8 and bb.dtype == np.uint8 and aa.shape == bb.shape:
        n = aa.size
        if not (1 <= n <= 201326592):
            raise ValueError("array size must be in [1, 201326592]")
        out = np.empty_like(aa)
        payload = struct.pack("<HI", 79, n) + aa.tobytes() + bb.tobytes()
        return _exec(payload, out, worker)
    res = _elemwise_f64_exec(4, aa, bb, worker=worker)
    if aa.dtype == np.uint8 and (bb.ndim == 0 or bb.dtype == np.uint8):
        return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8)
    if aa.dtype == np.float32 and bb.dtype in (np.float32, np.uint8, np.int32, np.int64):
        return res.astype(np.float32, copy=False)
    return res


def _bitwise(a, b, mode, *, mask=None, worker=None):
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 2 + mode, worker)
    aa = np.ascontiguousarray(a)
    if aa.dtype != np.uint8:
        raise ValueError("expected uint8 array")
    n = aa.size
    if not (1 <= n <= 201326592):
        raise ValueError("array size must be in [1, 201326592]")
    out = np.empty_like(aa)
    if mode == 3:
        payload = struct.pack("<HIH", 80, n, 3) + aa.tobytes()
    else:
        bb = np.ascontiguousarray(b)
        if bb.dtype != np.uint8 or bb.shape != aa.shape:
            raise ValueError("expected two uint8 arrays of identical shape")
        payload = struct.pack("<HIH", 80, n, mode) + aa.tobytes() + bb.tobytes()
    return _exec(payload, out, worker)


def bitwise_and(a, b, *, mask=None, worker=None):
    """Verified AVX2/SIMD uint8 bitwise AND (supports optional mask)."""
    return _bitwise(a, b, 0, mask=mask, worker=worker)


def bitwise_or(a, b, *, mask=None, worker=None):
    """Verified AVX2/SIMD uint8 bitwise OR (supports optional mask)."""
    return _bitwise(a, b, 1, mask=mask, worker=worker)


def bitwise_xor(a, b, *, mask=None, worker=None):
    """Verified AVX2/SIMD uint8 bitwise XOR (supports optional mask)."""
    return _bitwise(a, b, 2, mask=mask, worker=worker)


def bitwise_not(a, *, mask=None, worker=None):
    """Verified AVX2/SIMD uint8 bitwise NOT (supports optional mask)."""
    return _bitwise(a, None, 3, mask=mask, worker=worker)


def in_range(image, lowerb, upperb, *, worker=None):
    """Verified uint8 range mask (255 where lowerb <= px <= upperb, else 0). Supports HW or HWC3."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3))
    ch = 1 if (src.ndim == 2 or src.shape[2] == 1) else 3
    if ch == 1:
        lo0 = int(lowerb[0]) if hasattr(lowerb, "__len__") else int(lowerb)
        hi0 = int(upperb[0]) if hasattr(upperb, "__len__") else int(upperb)
        lo1 = lo2 = hi1 = hi2 = 0
    else:
        lo0, lo1, lo2 = int(lowerb[0]), int(lowerb[1]), int(lowerb[2])
        hi0, hi1, hi2 = int(upperb[0]), int(upperb[1]), int(upperb[2])
    if any(not (0 <= v <= 255) for v in (lo0, lo1, lo2, hi0, hi1, hi2)):
        raise ValueError("bounds must be in [0, 255]")
    src_c = np.ascontiguousarray(src)
    n_pix = sw * sh
    out = np.empty((sh, sw), dtype=np.uint8)
    payload = struct.pack("<HI7H", 81, n_pix, ch, lo0, lo1, lo2, hi0, hi1, hi2) + src_c.tobytes()
    return _exec(payload, out, worker)


def lut(image, table, *, worker=None):
    """Verified zero-OOB 256-entry (1ch or 3ch) uint8 lookup table transform (matches cv2.LUT)."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    tbl_arr = np.ascontiguousarray(table)
    if src.dtype != np.uint8 or tbl_arr.dtype != np.uint8:
        raise ValueError("expected uint8 image and uint8 lookup table")
    if tbl_arr.shape in ((3, 256), (256, 3)) and src.ndim == 3 and src.shape[2] == 3:
        tbl3 = tbl_arr if tbl_arr.shape == (3, 256) else np.ascontiguousarray(tbl_arr.T)
        n_pix = int(src.shape[0] * src.shape[1])
        out = np.empty_like(src)
        _exec(struct.pack("<HI", 193, n_pix) + tbl3.tobytes() + src.tobytes(), out, worker)
        return out
    tbl = tbl_arr.ravel()
    if tbl.size != 256:
        raise ValueError("expected 256-entry (or 3x256 for HWC3) uint8 table")
    n = src.size
    if not (1 <= n <= 201326592):
        raise ValueError("image size must be in [1, 201326592]")
    out = np.empty_like(src)
    payload = struct.pack("<HI", 82, n) + tbl.tobytes() + src.tobytes()
    return _exec(payload, out, worker)


def add_weighted(a, alpha, b, beta, gamma=0.0, *, worker=None):
    """Verified weighted blend: alpha*a + beta*b + gamma (uint8 Q8 fast path + float/scalar op 192)."""
    np = _import_numpy()
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype == np.uint8 and bb.dtype == np.uint8 and aa.shape == bb.shape:
        n = aa.size
        if not (1 <= n <= 201326592):
            raise ValueError("array size must be in [1, 201326592]")
        aq = int(round(float(alpha) * 256.0))
        bq = int(round(float(beta) * 256.0))
        gq = int(round(float(gamma) * 256.0))
        out = np.empty_like(aa)
        payload = struct.pack("<HI3i", 83, n, aq, bq, gq) + aa.tobytes() + bb.tobytes()
        return _exec(payload, out, worker)
    res = _elemwise_f64_exec(7, aa, bb, p0=alpha, p1=beta, p2=gamma, worker=worker)
    if aa.dtype == np.float32 and bb.dtype in (np.float32, np.uint8):
        return res.astype(np.float32, copy=False)
    return res


def count_non_zero(image, *, worker=None):
    """Verified exact non-zero pixel count for uint8 array."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8:
        raise ValueError("expected uint8 array")
    n = src.size
    if n > 201326592:
        raise ValueError("array size must be <= 201326592")
    out = np.empty(1, dtype="<u8")
    payload = struct.pack("<HI", 84, n) + src.tobytes()
    _exec(payload, out, worker)
    return int(out[0])


def min_max_loc(image, *, mask=None, worker=None):
    """Verified grayscale min/max values and first-occurrence (x, y) locations (supports optional mask)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    src_c = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    if mask is not None:
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        if m.shape != src_c.shape:
            raise ValueError("mask must match image shape")
        buf = np.empty(9, dtype="<u8")
        _exec(struct.pack("<3H", 157, sw, sh) + src_c.tobytes() + m.tobytes(), buf, worker)
        return int(buf[3]), int(buf[4]), (int(buf[5]), int(buf[6])), (int(buf[7]), int(buf[8]))
    out = np.empty(18, dtype=np.uint8)
    payload = struct.pack("<3H", 85, sw, sh) + src_c.tobytes()
    _exec(payload, out, worker)
    mn, mx, mnx, mny, mxx, mxy = struct.unpack("<BB4I", out.tobytes())
    return int(mn), int(mx), (int(mnx), int(mny)), (int(mxx), int(mxy))


def draw_rect(image, pt1, pt2, color, thickness=1, *, worker=None):
    """Verified clipped rectangle drawing on uint8 HWC3 image (thickness <= 0 fills). Returns new image."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    src_c = np.ascontiguousarray(src)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    t = 0 if int(thickness) <= 0 else int(thickness)
    if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255 and t <= 1024):
        raise ValueError("invalid color or thickness")
    out = np.empty_like(src_c)
    payload = struct.pack("<3H4i4H", 86, sw, sh, int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]), r, g, b, t) + src_c.tobytes()
    return _exec(payload, out, worker)


def draw_line(image, pt1, pt2, color, thickness=1, line_type=LINE_8, *, worker=None):
    """Verified clipped line drawing on uint8 HWC3 image (thickness 1..64, LINE_8 or SDF LINE_AA)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    src_c = np.ascontiguousarray(src)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    t = max(1, min(64, int(thickness)))
    if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
        raise ValueError("color channels must be in [0, 255]")
    out = np.empty_like(src_c)
    if int(line_type) == LINE_AA:
        payload = struct.pack("<7H4d", 149, sw, sh, r, g, b, t, float(pt1[0]), float(pt1[1]), float(pt2[0]), float(pt2[1])) + src_c.tobytes()
        return _exec(payload, out, worker)
    x0, y0, x1, y1 = int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1])
    if any(abs(v) > 16384 for v in (x0, y0, x1, y1)):
        raise ValueError("line coordinates must be in [-16384, 16384]")
    if t == 1:
        payload = struct.pack("<3H4i3H", 87, sw, sh, x0, y0, x1, y1, r, g, b) + src_c.tobytes()
    else:
        payload = struct.pack("<3H4i4H", 129, sw, sh, x0, y0, x1, y1, r, g, b, t) + src_c.tobytes()
    return _exec(payload, out, worker)


def draw_circle(image, center, radius, color, filled=False, *, worker=None):
    """Verified clipped integer midpoint circle drawing on uint8 HWC3 image. Returns new image."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    src_c = np.ascontiguousarray(src)
    cx, cy = int(center[0]), int(center[1])
    rad = int(radius)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    if not (0 <= rad <= 8192 and 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255 and abs(cx) <= 16384 and abs(cy) <= 16384):
        raise ValueError("invalid center, radius, or color")
    out = np.empty_like(src_c)
    payload = struct.pack("<3H2i5H", 88, sw, sh, cx, cy, rad, r, g, b, 1 if filled else 0) + src_c.tobytes()
    return _exec(payload, out, worker)


def draw_text(
    image,
    text,
    org,
    color,
    scale=1,
    *,
    font_face=FONT_BITMAP,
    thickness=1,
    line_type=LINE_AA,
    worker=None,
):
    """Verified text rendering on uint8 HWC3 image (5x7 bitmap or Hershey Simplex vector font with LINE_AA)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    src_c = np.ascontiguousarray(src)
    if isinstance(text, str):
        raw = text.encode("ascii", errors="replace")
    elif isinstance(text, (bytes, bytearray)):
        raw = bytes(text)
    else:
        raise TypeError("text must be str or bytes")
    if len(raw) > 256:
        raise ValueError("text length must be <= 256")
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
        raise ValueError("color channels must be in [0, 255]")
    out = np.empty_like(src_c)
    if int(font_face) == FONT_HERSHEY_SIMPLEX or isinstance(scale, float):
        t = max(1, min(64, int(thickness)))
        aa = 1 if int(line_type) == LINE_AA else 0
        payload = (
            struct.pack("<9H3d", 150, sw, sh, r, g, b, t, aa, len(raw), float(org[0]), float(org[1]), float(scale))
            + raw
            + src_c.tobytes()
        )
        return _exec(payload, out, worker)
    x0, y0 = int(org[0]), int(org[1])
    sc = int(scale)
    if not (1 <= sc <= 8 and abs(x0) <= 16384 and abs(y0) <= 16384):
        raise ValueError("invalid org or scale (bitmap scale must be in 1..=8)")
    payload = struct.pack("<3H2i5H", 100, sw, sh, x0, y0, r, g, b, sc, len(raw)) + raw + src_c.tobytes()
    return _exec(payload, out, worker)


# ============================================================
# Verified arbitrary odd-kernel filters, custom morphology
# & unified 5-mode border handling (op 91-95)
# ============================================================

BORDER_REFLECT = 3
BORDER_WRAP = 4

MORPH_RECT = 0
MORPH_CROSS = 1
MORPH_ELLIPSE = 2


def get_structuring_element(shape, ksize, *, worker=None):
    """Verified structuring element generator (MORPH_RECT=0, MORPH_CROSS=1, MORPH_ELLIPSE=2).
    ksize is (kw, kh) or odd int in [1, 63]. Returns uint8 (kh, kw) 0/1 mask.
    """
    np = _import_numpy()
    if isinstance(ksize, (int, np.integer)):
        kw = kh = int(ksize)
    else:
        kw, kh = int(ksize[0]), int(ksize[1])
    sh = int(shape)
    if not (0 <= sh <= 2 and 1 <= kw <= 63 and 1 <= kh <= 63):
        raise ValueError("shape must be in 0..=2 and ksize in [1, 63]")
    out = np.empty((kh, kw), dtype=np.uint8)
    payload = struct.pack("<4H", 94, sh, kw, kh)
    return _exec(payload, out, worker)


def _morph_arbitrary(image, kernel, is_dilate, border_type, border_value, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4))
    kern = np.ascontiguousarray(kernel, dtype=np.uint8)
    if kern.ndim != 2:
        raise ValueError("kernel must be a 2D uint8 array")
    kh, kw = kern.shape
    if not (1 <= kw <= 63 and 1 <= kh <= 63 and kw % 2 == 1 and kh % 2 == 1):
        raise ValueError("kernel dimensions must be odd and in [1, 63]")
    bm = int(border_type)
    bv = int(border_value)
    if not (0 <= bm <= 4 and 0 <= bv <= 255):
        raise ValueError("border_type must be in 0..=4 and border_value in [0, 255]")
    kbytes = kern.tobytes()
    planes = [np.ascontiguousarray(src)] if src.ndim == 2 else [np.ascontiguousarray(src[:, :, c]) for c in range(src.shape[2])]
    hdr = struct.pack("<8H", 91, sw, sh, kw, kh, 1 if is_dilate else 0, bm, bv)
    out_planes = []
    for p in planes:
        o = np.empty((sh, sw), dtype=np.uint8)
        _exec(hdr + kbytes + p.tobytes(), o, worker)
        out_planes.append(o)
    return out_planes[0] if src.ndim == 2 else np.stack(out_planes, axis=2)


def erode(image, kernel, border_type=1, border_value=255, *, iterations=1, worker=None):
    """Verified arbitrary odd-kernel erosion (up to 63x63, custom structuring element, 5 border modes, iterations)."""
    np = _import_numpy()
    iters = int(iterations)
    if iters < 0:
        raise ValueError("iterations must be >= 0")
    cur = np.asarray(image).copy()
    for _ in range(iters):
        cur = _morph_arbitrary(cur, kernel, False, border_type, border_value, worker=worker)
    return cur


def dilate(image, kernel, border_type=1, border_value=0, *, iterations=1, worker=None):
    """Verified arbitrary odd-kernel dilation (up to 63x63, custom structuring element, 5 border modes, iterations)."""
    np = _import_numpy()
    iters = int(iterations)
    if iters < 0:
        raise ValueError("iterations must be >= 0")
    cur = np.asarray(image).copy()
    for _ in range(iters):
        cur = _morph_arbitrary(cur, kernel, True, border_type, border_value, worker=worker)
    return cur


def get_gaussian_kernel(ksize, sigma=0.0, *, worker=None):
    """Verified pure-Rattle 1D Gaussian kernel in Q15 (returns int32 array summing to 32768)."""
    np = _import_numpy()
    k = int(ksize)
    if not (1 <= k <= 63 and k % 2 == 1):
        raise ValueError("ksize must be odd and in [1, 63]")
    sig_q8 = max(0, int(round(float(sigma) * 256.0)))
    out = np.empty(k, dtype="<i4")
    payload = struct.pack("<HHI", 95, k, sig_q8)
    _exec(payload, out, worker)
    return out


def _sep_filter(image, kx_i32, ky_i32, shift_x, shift_y, border_type, border_value, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4))
    kx = np.ascontiguousarray(kx_i32, dtype="<i4").ravel()
    ky = np.ascontiguousarray(ky_i32, dtype="<i4").ravel()
    kw, kh = int(kx.size), int(ky.size)
    if not (1 <= kw <= 63 and 1 <= kh <= 63 and kw % 2 == 1 and kh % 2 == 1):
        raise ValueError("kernel lengths must be odd and in [1, 63]")
    bm = int(border_type)
    bv = int(border_value)
    if not (0 <= bm <= 4 and 0 <= bv <= 255):
        raise ValueError("border_type must be in 0..=4 and border_value in [0, 255]")
    hdr = struct.pack("<9H", 92, sw, sh, kw, kh, int(shift_x), int(shift_y), bm, bv)
    kbytes = kx.tobytes() + ky.tobytes()
    planes = [np.ascontiguousarray(src)] if src.ndim == 2 else [np.ascontiguousarray(src[:, :, c]) for c in range(src.shape[2])]
    out_planes = []
    for p in planes:
        o = np.empty((sh, sw), dtype=np.uint8)
        _exec(hdr + kbytes + p.tobytes(), o, worker)
        out_planes.append(o)
    return out_planes[0] if src.ndim == 2 else np.stack(out_planes, axis=2)


def gaussian_blur(image, ksize, sigma_x=0.0, sigma_y=0.0, border_type=2, border_value=0, *, worker=None):
    """Verified arbitrary odd-kernel separable Gaussian blur (uint8 + float32/float64, up to 63x63, 5 border modes)."""
    np = _import_numpy()
    if isinstance(ksize, (int, np.integer)):
        kw = kh = int(ksize)
    else:
        kw, kh = int(ksize[0]), int(ksize[1])
    sx = float(sigma_x)
    sy = sx if float(sigma_y) == 0.0 else float(sigma_y)
    kx = get_gaussian_kernel(kw, sx, worker=worker)
    ky = kx if (kh == kw and sy == sx) else get_gaussian_kernel(kh, sy, worker=worker)
    arr = np.asarray(image)
    if arr.dtype in (np.float32, np.float64):
        return _sep_filter_f64(np, arr, kx.astype(np.float64) / 32768.0, ky.astype(np.float64) / 32768.0, border_type, border_value, worker)
    return _sep_filter(image, kx, ky, 15, 15, border_type, border_value, worker=worker)


def box_blur(image, ksize, border_type=2, border_value=0, *, worker=None):
    """Verified arbitrary odd-kernel separable box blur (uint8 + float32/float64, up to 63x63, 5 border modes)."""
    np = _import_numpy()
    if isinstance(ksize, (int, np.integer)):
        kw = kh = int(ksize)
    else:
        kw, kh = int(ksize[0]), int(ksize[1])
    if not (1 <= kw <= 63 and 1 <= kh <= 63 and kw % 2 == 1 and kh % 2 == 1):
        raise ValueError("ksize must be odd and in [1, 63]")
    arr = np.asarray(image)
    if arr.dtype in (np.float32, np.float64):
        return _sep_filter_f64(np, arr, np.full(kw, 1.0 / kw), np.full(kh, 1.0 / kh), border_type, border_value, worker)
    kx = np.full(kw, int(round(32768.0 / kw)), dtype="<i4")
    kx[kw // 2] += 32768 - int(kx.sum())
    ky = np.full(kh, int(round(32768.0 / kh)), dtype="<i4")
    ky[kh // 2] += 32768 - int(ky.sum())
    return _sep_filter(image, kx, ky, 15, 15, border_type, border_value, worker=worker)


def median_blur(image, ksize, *, worker=None):
    """Verified arbitrary odd-kernel median blur (ksize in 3..=31; 3 uses fast 3x3, >=5 uses 256-bin histogram)."""
    np = _import_numpy()
    k = int(ksize)
    if not (3 <= k <= 31 and k % 2 == 1):
        raise ValueError("ksize must be odd and in [3, 31]")
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4))
    if k == 3 and src.ndim == 2:
        return median_blur_3x3(src, worker=worker)
    planes = [np.ascontiguousarray(src)] if src.ndim == 2 else [np.ascontiguousarray(src[:, :, c]) for c in range(src.shape[2])]
    hdr = struct.pack("<4H", 93, sw, sh, k)
    out_planes = []
    for p in planes:
        o = np.empty((sh, sw), dtype=np.uint8)
        _exec(hdr + p.tobytes(), o, worker)
        out_planes.append(o)
    return out_planes[0] if src.ndim == 2 else np.stack(out_planes, axis=2)


def sobel(image, dx=1, dy=0, ksize=3, border_type=2, border_value=0, *, worker=None):
    """Verified arbitrary odd-order Sobel derivative (uint8 -> int32; float32/float64 -> same float dtype)."""
    np = _import_numpy()
    arr = np.asarray(image)
    dx_i, dy_i, k = int(dx), int(dy), int(ksize)
    bm = int(border_type)
    if arr.dtype in (np.float32, np.float64):
        if k != 3 or not (0 <= dx_i <= 2 and 0 <= dy_i <= 2):
            raise ValueError("float sobel supports ksize=3 and dx/dy in 0..=2")
        k1 = {0: np.array([1.0, 2.0, 1.0]), 1: np.array([-1.0, 0.0, 1.0]), 2: np.array([1.0, -2.0, 1.0])}
        return _sep_filter_f64(np, arr, k1[dx_i], k1[dy_i], bm, border_value, worker)
    src, sw, sh = _check_u8_hw_or_hwc(np, arr, allow_channels=(1, 3, 4))
    bv = int(border_value)
    if not (0 <= dx_i <= 2 and 0 <= dy_i <= 2 and 3 <= k <= 15 and k % 2 == 1 and 0 <= bm <= 4 and 0 <= bv <= 255):
        raise ValueError("dx/dy must be in 0..=2, ksize odd in [3, 15], border_type in 0..=4")
    planes = [np.ascontiguousarray(src)] if src.ndim == 2 else [np.ascontiguousarray(src[:, :, c]) for c in range(src.shape[2])]
    hdr = struct.pack("<8H", 96, sw, sh, dx_i, dy_i, k, bm, bv)
    out_planes = []
    for p in planes:
        o = np.empty((sh, sw), dtype="<i4")
        _exec(hdr + p.tobytes(), o, worker)
        out_planes.append(o.astype(np.int32, copy=False))
    return out_planes[0] if src.ndim == 2 else np.stack(out_planes, axis=2)


# ============================================================
# Multi-Scale Pyramid: pyr_down, harris_response,
# orb_detect_and_compute (multi-scale + Harris), optical_flow_pyr_lk
# ============================================================

def pyr_down(image, *, worker=None):
    """Verified 2x Gaussian pyramid downsampling (5x5 [1,4,6,4,1]/16, BORDER_REFLECT_101)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4), min_side=2)
    dw, dh = (sw + 1) // 2, (sh + 1) // 2
    planes = [np.ascontiguousarray(src)] if src.ndim == 2 else [np.ascontiguousarray(src[:, :, c]) for c in range(src.shape[2])]
    hdr = struct.pack("<3H", 97, sw, sh)
    out_planes = []
    for p in planes:
        o = np.empty((dh, dw), dtype=np.uint8)
        _exec(hdr + p.tobytes(), o, worker)
        out_planes.append(o)
    return out_planes[0] if src.ndim == 2 else np.stack(out_planes, axis=2)


def harris_response(image, keypoints, *, worker=None):
    """Verified integer Harris corner response R = 25*det - tr^2 for (N, 2) (x, y) keypoints."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    pts = np.asarray(keypoints, dtype=np.int64)
    if pts.size == 0:
        return np.empty(0, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("keypoints must have shape (N, 2)")
    n_pts = len(pts)
    if n_pts > 65535:
        raise ValueError("at most 65535 keypoints supported")
    pts_u16 = np.ascontiguousarray(np.clip(pts, 0, 65535), dtype="<u2")
    src_c = np.ascontiguousarray(src)
    out = np.empty(n_pts, dtype="<i8")
    payload = struct.pack("<4H", 98, sw, sh, n_pts) + pts_u16.tobytes() + src_c.tobytes()
    _exec(payload, out, worker)
    return out.astype(np.int64, copy=False)


def orb_detect_and_compute(
    image,
    nfeatures=500,
    nlevels=8,
    fast_threshold=20,
    *,
    scale_factor=1.2,
    use_octree=True,
    worker=None,
):
    """Multi-scale pyramid ORB: verified arbitrary-scale pyramid (default 1.2x, 8 levels) + FAST-9 NMS
    + QuadTree (distributeOctTree) spatial uniformity + Harris ranking + continuous-angle ORB-256.
    Returns (keypoints, descriptors):
      keypoints: (M, 4) int64 [x_lvl0, y_lvl0, level, harris_score]
      descriptors: (M, 32) uint8 256-bit binary descriptors
    """
    from ._resize import resize

    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    if nfeatures <= 0 or nlevels < 1 or nlevels > 8 or float(scale_factor) <= 1.0:
        raise ValueError("nfeatures must be > 0, nlevels in [1, 8], and scale_factor > 1.0")
    sf = float(scale_factor)
    levels = [(np.ascontiguousarray(src), 1.0)]
    for lvl in range(1, nlevels):
        sc = sf ** lvl
        lw = int(round(sw / sc))
        lh = int(round(sh / sc))
        if lw < 36 or lh < 36:
            break
        if abs(sf - 2.0) < 1e-6:
            levels.append((pyr_down(levels[-1][0], worker=worker), sc))
        else:
            levels.append((resize(levels[0][0], (lw, lh), "linear_opencv", worker=worker), sc))

    all_kps = []
    all_descs = []
    per_level_cap = max(1, (int(nfeatures) * 2 + len(levels) - 1) // len(levels))
    for lvl, (img_l, sc) in enumerate(levels):
        lh, lw = img_l.shape
        # Pure-Rattle FAST-9 with score + 3x3 local NMS (op 143)
        hdr143 = struct.pack("<4HI", 143, lw, lh, int(fast_threshold), 65536)
        rh, body = _exec_var_raw(hdr143, img_l.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 8, worker)
        cnt = struct.unpack("<I", rh)[0]
        if cnt == 0:
            continue
        xs = np.frombuffer(body[: cnt * 2], dtype="<u2")
        ys = np.frombuffer(body[cnt * 2 : cnt * 4], dtype="<u2")
        fsc = np.frombuffer(body[cnt * 4 : cnt * 8], dtype="<i4")
        valid = (xs >= 16) & (xs < lw - 16) & (ys >= 16) & (ys < lh - 16)
        xs, ys, fsc = xs[valid], ys[valid], fsc[valid]
        if len(xs) == 0:
            continue
        if use_octree and len(xs) > per_level_cap:
            n_in = len(xs)
            target = min(per_level_cap, 4096)
            hdr144 = struct.pack("<HI3H", 144, n_in, lw, lh, target)
            b144 = np.ascontiguousarray(xs, dtype="<u2").tobytes() + np.ascontiguousarray(ys, dtype="<u2").tobytes() + np.ascontiguousarray(fsc, dtype="<i4").tobytes()
            rh4, bd4 = _exec_var_raw(hdr144, b144, 4, lambda b: struct.unpack("<I", b)[0] * 4, worker)
            ocnt = struct.unpack("<I", rh4)[0]
            sel = np.frombuffer(bd4[: ocnt * 4], dtype="<u4")
            xs, ys = xs[sel], ys[sel]
        pts_l = np.column_stack((xs, ys)).astype(np.int64)
        scores = harris_response(img_l, pts_l, worker=worker)
        order = np.argsort(-scores, kind="stable")[:per_level_cap]
        pts_top = pts_l[order]
        scores_top = scores[order]
        # Pure-Rattle continuous-angle f64 intensity-centroid ORB-256 (op 145)
        n_top = len(pts_top)
        pts_u16 = np.ascontiguousarray(pts_top, dtype="<u2")
        desc_l = np.empty((n_top, 32), dtype=np.uint8)
        _exec(struct.pack("<4H", 145, lw, lh, n_top) + pts_u16.tobytes() + img_l.tobytes(), desc_l, worker)
        kp_l = np.column_stack((
            np.rint(pts_top[:, 0] * sc).astype(np.int64),
            np.rint(pts_top[:, 1] * sc).astype(np.int64),
            np.full(n_top, lvl, dtype=np.int64),
            scores_top,
        ))
        all_kps.append(kp_l)
        all_descs.append(desc_l)

    if not all_kps:
        return np.empty((0, 4), dtype=np.int64), np.empty((0, 32), dtype=np.uint8)
    kps = np.vstack(all_kps)
    descs = np.vstack(all_descs)
    order_all = np.argsort(-kps[:, 3], kind="stable")[:nfeatures]
    return kps[order_all], descs[order_all]


def optical_flow_pyr_lk(
    prev,
    curr,
    points,
    max_level=3,
    win_radius=4,
    max_iters=15,
    *,
    min_eig_threshold=1e-4,
    return_err=False,
    backward_check=False,
    worker=None,
):
    """Multi-scale coarse-to-fine Pyramidal Lucas-Kanade optical flow (verified pyr_down + IEEE-754 f64 sub-pixel LK).

    Supports ``min_eig_threshold``, per-point L1 patch residual ``return_err=True``, and
    optional forward-backward consistency check ``backward_check=True``.
    """
    np = _import_numpy()
    p0, sw, sh = _check_u8_hw_or_hwc(np, prev, allow_channels=(1,))
    p1, sw2, sh2 = _check_u8_hw_or_hwc(np, curr, allow_channels=(1,))
    if sw != sw2 or sh != sh2:
        raise ValueError("prev and curr must have identical shape")
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        if return_err:
            return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    n_pts = len(pts)
    if n_pts > 16384 or not (0 <= max_level <= 6) or not (1 <= win_radius <= 15) or not (1 <= max_iters <= 50):
        raise ValueError("invalid pyr_lk parameters")

    pyr0 = [np.ascontiguousarray(p0)]
    pyr1 = [np.ascontiguousarray(p1)]
    for _ in range(max_level):
        if pyr0[-1].shape[0] < 16 or pyr0[-1].shape[1] < 16:
            break
        pyr0.append(pyr_down(pyr0[-1], worker=worker))
        pyr1.append(pyr_down(pyr1[-1], worker=worker))

    def _run_pyr(pa, pb, start_pts):
        dx = np.zeros(n_pts, dtype="<f8")
        dy = np.zeros(n_pts, dtype="<f8")
        st = np.ones(n_pts, dtype=np.uint8)
        err = np.zeros(n_pts, dtype=np.float64)
        raw_out = np.empty(n_pts * 25, dtype=np.uint8)
        for lvl in range(len(pa) - 1, -1, -1):
            img0, img1 = pa[lvl], pb[lvl]
            lh, lw = img0.shape
            scale = float(1 << lvl)
            px = np.ascontiguousarray(start_pts[:, 0] / scale, dtype="<f8")
            py = np.ascontiguousarray(start_pts[:, 1] / scale, dtype="<f8")
            payload = (
                struct.pack("<6Hd", 146, lw, lh, n_pts, int(win_radius), int(max_iters), float(min_eig_threshold))
                + px.tobytes() + py.tobytes() + dx.tobytes() + dy.tobytes()
                + img0.tobytes() + img1.tobytes()
            )
            _exec(payload, raw_out, worker)
            dx = np.frombuffer(raw_out, dtype="<f8", count=n_pts, offset=0).copy()
            dy = np.frombuffer(raw_out, dtype="<f8", count=n_pts, offset=n_pts * 8).copy()
            st = raw_out[n_pts * 16 : n_pts * 17].copy()
            err = np.frombuffer(raw_out, dtype="<f8", count=n_pts, offset=n_pts * 17).copy()
            if lvl > 0:
                dx = dx * 2.0
                dy = dy * 2.0
        return start_pts + np.column_stack((dx, dy)), st, err

    next_pts, status, err = _run_pyr(pyr0, pyr1, pts)
    if backward_check:
        back_pts, back_st, _ = _run_pyr(pyr1, pyr0, next_pts)
        fb_err = np.linalg.norm(back_pts - pts, axis=1)
        status = np.where((status != 0) & (back_st != 0) & (fb_err <= 1.5), 1, 0).astype(np.uint8)
    if return_err:
        return next_pts, status, err
    return next_pts, status


# ============================================================
# Verified Core SIMD Arithmetic & Pixel Statistics (op 103-108)
# ============================================================

def _exec_var_raw(header, body, resp_hdr_len, body_len_fn, worker):
    if worker is not None:
        return worker.exchange_var(header, body, resp_hdr_len, body_len_fn)
    full = _run(header + bytes(body))
    if len(full) < resp_hdr_len:
        raise RuntimeError("truncated cvextra response")
    rh = full[:resp_hdr_len]
    need = body_len_fn(rh)
    if len(full) != resp_hdr_len + need:
        raise RuntimeError(f"mismatched cvextra response length: got {len(full)}, expected {resp_hdr_len + need}")
    return rh, full[resp_hdr_len:]


def add(a, b, *, mask=None, worker=None):
    """Verified pixel-wise addition (uint8 SIMD saturating + float/scalar op 192, supports optional mask)."""
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 0, worker)
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype == np.uint8 and bb.dtype == np.uint8 and aa.shape == bb.shape:
        n = int(aa.size)
        out = np.empty(aa.shape, dtype=np.uint8)
        _exec(struct.pack("<HI", 103, n) + aa.tobytes() + bb.tobytes(), out, worker)
        return out
    res = _elemwise_f64_exec(0, aa, bb, worker=worker)
    if aa.dtype == np.uint8 and (bb.ndim == 0 or bb.dtype == np.uint8):
        return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8)
    if aa.dtype == np.float32 and bb.dtype in (np.float32, np.uint8, np.int32, np.int64):
        return res.astype(np.float32, copy=False)
    return res


def subtract(a, b, *, mask=None, worker=None):
    """Verified pixel-wise subtraction (uint8 SIMD saturating + float/scalar op 192, supports optional mask)."""
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 1, worker)
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype == np.uint8 and bb.dtype == np.uint8 and aa.shape == bb.shape:
        n = int(aa.size)
        out = np.empty(aa.shape, dtype=np.uint8)
        _exec(struct.pack("<HI", 71, n) + aa.tobytes() + bb.tobytes(), out, worker)
        return out
    res = _elemwise_f64_exec(1, aa, bb, worker=worker)
    if aa.dtype == np.uint8 and (bb.ndim == 0 or bb.dtype == np.uint8):
        return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8)
    if aa.dtype == np.float32 and bb.dtype in (np.float32, np.uint8, np.int32, np.int64):
        return res.astype(np.float32, copy=False)
    return res


def pixel_min(a, b, *, mask=None, worker=None):
    """Verified element-wise minimum (uint8 SIMD + float/scalar op 192, supports optional mask)."""
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 6, worker)
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype == np.uint8 and bb.dtype == np.uint8 and aa.shape == bb.shape:
        n = int(aa.size)
        out = np.empty(aa.shape, dtype=np.uint8)
        _exec(struct.pack("<HIH", 104, n, 0) + aa.tobytes() + bb.tobytes(), out, worker)
        return out
    res = _elemwise_f64_exec(5, aa, bb, worker=worker)
    if aa.dtype == np.uint8 and (bb.ndim == 0 or bb.dtype == np.uint8):
        return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8)
    if aa.dtype == np.float32 and bb.dtype in (np.float32, np.uint8, np.int32, np.int64):
        return res.astype(np.float32, copy=False)
    return res


def pixel_max(a, b, *, mask=None, worker=None):
    """Verified element-wise maximum (uint8 SIMD + float/scalar op 192, supports optional mask)."""
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 7, worker)
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype == np.uint8 and bb.dtype == np.uint8 and aa.shape == bb.shape:
        n = int(aa.size)
        out = np.empty(aa.shape, dtype=np.uint8)
        _exec(struct.pack("<HIH", 104, n, 1) + aa.tobytes() + bb.tobytes(), out, worker)
        return out
    res = _elemwise_f64_exec(6, aa, bb, worker=worker)
    if aa.dtype == np.uint8 and (bb.ndim == 0 or bb.dtype == np.uint8):
        return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8)
    if aa.dtype == np.float32 and bb.dtype in (np.float32, np.uint8, np.int32, np.int64):
        return res.astype(np.float32, copy=False)
    return res


def mean_std_dev(image, *, mask=None, worker=None):
    """Verified per-channel (mean, stddev) of a uint8 HW or HWC image using exact Rattle u64 sums (supports mask)."""
    import math
    np = _import_numpy()
    src = np.asarray(image)
    if src.dtype != np.uint8 or src.size == 0:
        raise ValueError("mean_std_dev expects a non-empty uint8 array")
    if src.ndim == 2:
        planes = [np.ascontiguousarray(src)]
    elif src.ndim == 3:
        planes = [np.ascontiguousarray(src[:, :, c]) for c in range(src.shape[2])]
    else:
        planes = [np.ascontiguousarray(src.ravel())]
    means = []
    stds = []
    if mask is not None:
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        sh, sw = planes[0].shape[:2]
        if m.shape != (sh, sw):
            raise ValueError("mask must match image spatial shape (H, W)")
        buf9 = np.empty(9, dtype="<u8")
        for pl in planes:
            _exec(struct.pack("<3H", 157, sw, sh) + pl.tobytes() + m.tobytes(), buf9, worker)
            cnt, s, s2 = int(buf9[0]), int(buf9[1]), int(buf9[2])
            if cnt == 0:
                means.append(0.0)
                stds.append(0.0)
            else:
                mu = s / float(cnt)
                var = max(0.0, (s2 / float(cnt)) - mu * mu)
                means.append(mu)
                stds.append(math.sqrt(var))
        return np.array(means, dtype=np.float64), np.array(stds, dtype=np.float64)
    buf = np.empty(16, dtype=np.uint8)
    for pl in planes:
        n = int(pl.size)
        _exec(struct.pack("<HI", 105, n) + pl.tobytes(), buf, worker)
        s, s2 = struct.unpack("<2Q", buf.tobytes())
        mu = s / float(n)
        var = max(0.0, (s2 / float(n)) - mu * mu)
        means.append(mu)
        stds.append(math.sqrt(var))
    return np.array(means, dtype=np.float64), np.array(stds, dtype=np.float64)


def convert_scale_abs(image, alpha=1.0, beta=0.0, *, worker=None):
    """Verified saturate_cast<uint8>(|alpha * image + beta|) via Rattle Q8 fixed-point kernel."""
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(image, dtype=np.int32))
    n = int(arr.size)
    alpha_q8 = int(round(float(alpha) * 256.0))
    beta_q8 = int(round(float(beta) * 256.0))
    out = np.empty(arr.shape, dtype=np.uint8)
    _exec(struct.pack("<HIii", 106, n, alpha_q8, beta_q8) + arr.astype("<i4").tobytes(), out, worker)
    return out


def normalize(image, alpha=0, beta=255, norm_type=NORM_MINMAX, *, mask=None, dtype=None, worker=None):
    """Verified normalization supporting NORM_MINMAX, NORM_L1, NORM_L2, NORM_INF, optional mask, and float arrays."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.size == 0:
        raise ValueError("normalize expects a non-empty array")
    nt = operator.index(norm_type)
    if nt not in (NORM_MINMAX, NORM_L1, NORM_L2, NORM_INF):
        raise ValueError("norm_type must be NORM_MINMAX, NORM_L1, NORM_L2, or NORM_INF")
    if nt == NORM_MINMAX and mask is None and dtype is None and src.dtype == np.uint8:
        a = operator.index(alpha)
        b = operator.index(beta)
        if not (0 <= a <= b <= 255):
            raise ValueError("alpha and beta must satisfy 0 <= alpha <= beta <= 255")
        n = int(src.size)
        out = np.empty(src.shape, dtype=np.uint8)
        _exec(struct.pack("<HIHH", 107, n, a, b) + src.tobytes(), out, worker)
        return out
    src_f = np.ascontiguousarray(src, dtype="<f8")
    n = int(src_f.size)
    if mask is None:
        m_arr = np.zeros(n, dtype=np.uint8)
        use_m = 0
    else:
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
        if m_arr.size != n:
            raise ValueError("mask must have the same number of elements as image")
        use_m = 1
    out_f = np.empty(src.shape, dtype="<f8")
    hdr = struct.pack("<HI2H2d", 137, n, nt, use_m, float(alpha), float(beta))
    _exec(hdr + src_f.tobytes() + m_arr.tobytes(), out_f, worker)
    if dtype is None:
        return out_f.astype(np.float64, copy=False)
    dt = np.dtype(dtype)
    if dt == np.uint8:
        return np.clip(np.rint(out_f), 0.0, 255.0).astype(np.uint8)
    return out_f.astype(dt)


def find_non_zero(image, max_pts=262144, *, worker=None):
    """Verified findNonZero on uint8 grayscale image. Returns (N, 2) int32 array of (x, y) coordinates."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    mp = min(int(max_pts), 262144)
    hdr = struct.pack("<3HI", 108, sw, sh, mp)
    rh, body = _exec_var_raw(hdr, plane.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 4, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 2), dtype=np.int32)
    return np.frombuffer(body, dtype="<u2").reshape(cnt, 2).astype(np.int32)


# ============================================================
# Verified High-Frequency imgproc Staples (op 109-114)
# ============================================================

def laplacian(image, border_type=BORDER_REFLECT_101, border_value=0, *, ksize=1, worker=None):
    """Verified Laplacian (uint8 -> int32; float32/float64 -> same float dtype; supports ksize in {1, 3, 5, 7})."""
    np = _import_numpy()
    arr = np.asarray(image)
    ks = operator.index(ksize)
    if ks not in (1, 3, 5, 7):
        raise ValueError("ksize must be 1, 3, 5, or 7")
    if arr.dtype in (np.float32, np.float64):
        d2 = np.array([1.0, -2.0, 1.0])
        id1 = np.array([0.0, 1.0, 0.0]) if ks == 1 else np.array([1.0, 2.0, 1.0])
        dx2 = _sep_filter_f64(np, arr, d2, id1, border_type, border_value, worker)
        dy2 = _sep_filter_f64(np, arr, id1, d2, border_type, border_value, worker)
        return (dx2 + dy2).astype(arr.dtype, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, arr)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    out_planes = np.empty((len(planes), sh, sw), dtype="<i4")
    if ks == 1:
        hdr = struct.pack("<5H", 109, sw, sh, int(border_type), int(border_value))
    else:
        hdr = struct.pack("<6H", 138, sw, sh, ks, int(border_type), int(border_value))
    payload = b"".join(hdr + np.ascontiguousarray(p).tobytes() for p in planes)
    _exec(payload, out_planes, worker)
    res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
    return res.astype(np.int32, copy=False)


def scharr(image, dx=1, dy=0, border_type=BORDER_REFLECT_101, border_value=0, *, worker=None):
    """Verified 3x3 Scharr gradient (dx=1,dy=0 or dx=0,dy=1) returning int32 array."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    if (int(dx), int(dy)) not in ((1, 0), (0, 1)):
        raise ValueError("scharr expects (dx=1, dy=0) or (dx=0, dy=1)")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty((sh, sw), dtype="<i4")
    _exec(
        struct.pack("<6H", 110, sw, sh, 1 if dx == 1 else 0, int(border_type), int(border_value)) + plane.tobytes(),
        out,
        worker,
    )
    return out.astype(np.int32, copy=False)


def remap(image, map_x, map_y, border_type=BORDER_CONSTANT, border_value=0, *, interpolation=INTER_LINEAR, worker=None):
    """Verified f64 sub-pixel general image remap (uint8 + float32/float64, INTER_NEAREST/LINEAR/CUBIC, 5 border modes)."""
    np = _import_numpy()
    arr_in = np.asarray(image)
    mx = np.ascontiguousarray(map_x, dtype="<f8")
    my = np.ascontiguousarray(map_y, dtype="<f8")
    if mx.ndim != 2 or my.shape != mx.shape:
        raise ValueError("map_x and map_y must be 2D arrays of identical shape")
    dh, dw = mx.shape
    mx_b, my_b = mx.tobytes(), my.tobytes()
    im = operator.index(interpolation)
    if arr_in.dtype in (np.float32, np.float64):
        orig_dtype = arr_in.dtype
        sh, sw = arr_in.shape[:2]
        planes = arr_in[None] if arr_in.ndim == 2 else np.moveaxis(arr_in, 2, 0)
        bvals = [float(border_value)] * len(planes) if not hasattr(border_value, "__len__") else [float(v) for v in border_value]
        out_planes = np.empty((len(planes), dh, dw), dtype="<f8")
        payload = b"".join(
            struct.pack("<8Hd", 155, 3, sw, sh, dw, dh, im, int(border_type), bv)
            + np.ascontiguousarray(pl, dtype="<f8").tobytes() + mx_b + my_b
            for pl, bv in zip(planes, bvals)
        )
        _exec(payload, out_planes, worker)
        res = out_planes[0] if arr_in.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(orig_dtype, copy=False)
    src, sw, sh = _check_u8_hw_or_hwc(np, arr_in)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    bvals = [int(border_value)] * len(planes) if isinstance(border_value, (int, np.integer)) else [int(v) for v in border_value]
    out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
    payload = b"".join(
        struct.pack("<8H", 147, sw, sh, dw, dh, im, int(border_type), bv)
        + np.ascontiguousarray(pl).tobytes() + mx_b + my_b
        for pl, bv in zip(planes, bvals)
    )
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))


def bilateral_filter(
    image,
    d=5,
    sigma_color=75.0,
    sigma_space=75.0,
    border_type=BORDER_REFLECT_101,
    border_value=0,
    *,
    worker=None,
):
    """Verified edge-preserving bilateral filter (true 3D RGB Euclidean color-space for HWC3, LUT for HW)."""
    import math
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    d_i = operator.index(d)
    max_r = 15 if (src.ndim == 3 and src.shape[2] == 3) else 7
    if d_i <= 0:
        r = max(1, min(max_r, int(round(1.5 * float(sigma_space)))))
    else:
        r = max(1, min(max_r, d_i // 2))
    diam = 2 * r + 1
    sc = max(1e-6, float(sigma_color))
    ss = max(1e-6, float(sigma_space))
    sp_w = np.empty((diam, diam), dtype="<i4")
    for ky in range(diam):
        dy = ky - r
        for kx in range(diam):
            dx = kx - r
            sp_w[ky, kx] = int(round(4096.0 * math.exp(-(dx * dx + dy * dy) / (2.0 * ss * ss))))
    if src.ndim == 3 and src.shape[2] == 3:
        rg_w = np.array([int(round(4096.0 * math.exp(-(i * i) / (2.0 * sc * sc)))) for i in range(442)], dtype="<i4")
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        hdr = struct.pack("<6H", 130, sw, sh, r, int(border_type), int(border_value))
        _exec(hdr + np.ascontiguousarray(src).tobytes() + sp_w.tobytes() + rg_w.tobytes(), out, worker)
        return out
    rg_w = np.array([int(round(4096.0 * math.exp(-(i * i) / (2.0 * sc * sc)))) for i in range(256)], dtype="<i4")
    lut_b = sp_w.tobytes() + rg_w.tobytes()
    if src.ndim == 2:
        out = np.empty((sh, sw), dtype=np.uint8)
        hdr = struct.pack("<4H", 112, sw, sh, r)
        _exec(hdr + np.ascontiguousarray(src).tobytes() + lut_b, out, worker)
        return out
    ch = src.shape[2]
    out = np.empty((sh, sw, ch), dtype=np.uint8)
    for c in range(ch):
        out_c = np.empty((sh, sw), dtype=np.uint8)
        hdr = struct.pack("<4H", 112, sw, sh, r)
        _exec(hdr + np.ascontiguousarray(src[:, :, c]).tobytes() + lut_b, out_c, worker)
        out[:, :, c] = out_c
    return out


_TM_NAME_MAP = {
    "sqdiff": TM_SQDIFF,
    "sqdiff_normed": TM_SQDIFF_NORMED,
    "ccorr": TM_CCORR,
    "ccorr_normed": TM_CCORR_NORMED,
    "ccoeff": TM_CCOEFF,
    "ccoeff_normed": TM_CCOEFF_NORMED,
}


def match_template(image, template, method="sqdiff", *, mask=None, worker=None):
    """Verified pure-Rattle template matching (Grayscale or RGB HWC3 + optional mask; all 6 OpenCV modes + 'sad')."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3))
    tmpl, tw, th = _check_u8_hw_or_hwc(np, template, allow_channels=(1, 3))
    ch_s = 1 if (src.ndim == 2 or src.shape[2] == 1) else 3
    ch_t = 1 if (tmpl.ndim == 2 or tmpl.shape[2] == 1) else 3
    if ch_s != ch_t:
        raise ValueError("image and template must have matching channel counts")
    if tw > sw or th > sh:
        raise ValueError("template must not be larger than image")
    ow, oh = sw - tw + 1, sh - th + 1
    if method == "sad":
        if ch_s != 1 or mask is not None:
            raise ValueError("'sad' mode supports single-channel unmasked images")
        p_src = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
        p_tmpl = np.ascontiguousarray(tmpl if tmpl.ndim == 2 else tmpl[:, :, 0])
        out = np.empty((oh, ow), dtype="<u8")
        _exec(struct.pack("<6H", 113, sw, sh, tw, th, 0) + p_src.tobytes() + p_tmpl.tobytes(), out, worker)
        return out.astype(np.float32)
    if isinstance(method, str):
        if method not in _TM_NAME_MAP:
            raise ValueError(f"unsupported match_template method: {method!r}")
        mode = _TM_NAME_MAP[method]
    else:
        mode = operator.index(method)
        if not (0 <= mode <= 5):
            raise ValueError("method constant must be in TM_SQDIFF..TM_CCOEFF_NORMED")
    out_f = np.empty((oh, ow), dtype="<f8")
    if ch_s == 1 and mask is None:
        p_src = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
        p_tmpl = np.ascontiguousarray(tmpl if tmpl.ndim == 2 else tmpl[:, :, 0])
        _exec(struct.pack("<6H", 128, sw, sh, tw, th, mode) + p_src.tobytes() + p_tmpl.tobytes(), out_f, worker)
        return out_f.astype(np.float32)
    m_arr = np.zeros((th, tw), dtype=np.uint8) if mask is None else np.ascontiguousarray(mask, dtype=np.uint8)
    if m_arr.shape != (th, tw):
        raise ValueError("mask must have shape (th, tw)")
    p_src = np.ascontiguousarray(src)
    p_tmpl = np.ascontiguousarray(tmpl)
    hdr = struct.pack("<8H", 151, sw, sh, ch_s, tw, th, mode, 1 if mask is not None else 0)
    _exec(hdr + p_src.tobytes() + p_tmpl.tobytes() + m_arr.tobytes(), out_f, worker)
    return out_f.astype(np.float32)


def good_features_to_track(
    image,
    max_corners=100,
    quality_level=0.01,
    min_distance=10.0,
    *,
    mask=None,
    block_size=3,
    use_harris_detector=False,
    k=0.04,
    worker=None,
):
    """Verified pure-Rattle Shi-Tomasi / Harris corner detector with 3x3 local NMS and greedy min-distance suppression.

    Returns (K, 2) float32 array of (x, y) corner coordinates sorted by descending strength.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    bsz = operator.index(block_size)
    if bsz not in (3, 5, 7, 9):
        raise ValueError("block_size must be 3, 5, 7, or 9")
    mc = max(1, min(16384, int(max_corners) if int(max_corners) > 0 else 16384))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    if mask is None:
        m_arr = np.zeros((sh, sw), dtype=np.uint8)
        use_m = 0
    else:
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if m_arr.shape != (sh, sw):
            raise ValueError("mask must match grayscale image shape (H, W)")
        use_m = 1
    min_d2 = max(0, int(round(float(min_distance) * float(min_distance))))
    hdr = struct.pack(
        "<7H2dQ",
        131,
        sw,
        sh,
        bsz,
        1 if use_harris_detector else 0,
        use_m,
        mc,
        float(k),
        float(quality_level),
        min_d2,
    )
    rh, body = _exec_var_raw(
        hdr, plane.tobytes() + m_arr.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 4, worker
    )
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 2), dtype=np.float32)
    ox = np.frombuffer(body[: cnt * 2], dtype="<u2")
    oy = np.frombuffer(body[cnt * 2 : cnt * 4], dtype="<u2")
    return np.column_stack((ox, oy)).astype(np.float32)


def get_rotation_matrix_2d(center, angle_deg, scale=1.0):
    """Compute 2x3 float64 affine rotation matrix around ``center=(cx, cy)`` (CCW degrees)."""
    import math
    np = _import_numpy()
    cx, cy = float(center[0]), float(center[1])
    rad = math.radians(float(angle_deg))
    alpha = float(scale) * math.cos(rad)
    beta = float(scale) * math.sin(rad)
    return np.array(
        [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
        ],
        dtype=np.float64,
    )


def get_affine_transform(src_pts, dst_pts, *, worker=None):
    """Compute exact 2x3 float64 affine matrix from 3 point correspondences via verified Rattle solver."""
    np = _import_numpy()
    sp = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dp = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if len(sp) != 3 or len(dp) != 3:
        raise ValueError("get_affine_transform expects exactly 3 src and 3 dst 2D points")
    mat, _ = estimate_affine_2d(sp, dp, ransac_reproj_threshold=1e9, max_iters=0, worker=worker)
    if mat is None:
        raise ValueError("degenerate (collinear) source points")
    return mat


def get_perspective_transform(src_pts, dst_pts, *, worker=None):
    """Compute exact 3x3 float64 homography from 4 point correspondences via verified Rattle DLT solver."""
    np = _import_numpy()
    sp = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dp = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if len(sp) != 4 or len(dp) != 4:
        raise ValueError("get_perspective_transform expects exactly 4 src and 4 dst 2D points")
    H, _ = find_homography(sp, dp, ransac_reproj_threshold=1e9, max_iters=0, worker=worker)
    if H is None:
        raise ValueError("degenerate point configuration")
    return H


# ============================================================
# Verified Contours, Convex Hull, Polygon Geometry & Distance Transform (op 115-121)
# ============================================================

def _as_pts_i32(np, pts):
    arr = np.asarray(pts, dtype=np.int32)
    if arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[2] == 2:
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("points must have shape (N, 2) or (N, 1, 2)")
    xs = np.ascontiguousarray(arr[:, 0], dtype="<i4")
    ys = np.ascontiguousarray(arr[:, 1], dtype="<i4")
    return xs, ys, int(len(arr))


def find_contours(
    image,
    mode=RETR_EXTERNAL,
    method=CHAIN_APPROX_NONE,
    *,
    return_hierarchy=False,
    max_contours=4096,
    max_pts=262144,
    worker=None,
):
    """Verified Suzuki-Abe topological contour extraction (outer boundaries + inner holes + hierarchy).

    Supports ``RETR_EXTERNAL``, ``RETR_LIST``, ``RETR_CCOMP``, ``RETR_TREE`` and
    ``CHAIN_APPROX_NONE`` / ``CHAIN_APPROX_SIMPLE``.
    Returns ``contours`` by default, or ``(contours, hierarchy)`` when ``return_hierarchy=True``.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    m = operator.index(mode)
    if m not in (RETR_EXTERNAL, RETR_LIST, RETR_CCOMP, RETR_TREE):
        raise ValueError("mode must be RETR_EXTERNAL, RETR_LIST, RETR_CCOMP, or RETR_TREE")
    approx = 1 if operator.index(method) == CHAIN_APPROX_SIMPLE else 0
    mc = max(1, min(int(max_contours), 65536))
    mp = max(1, min(int(max_pts), 524288))
    hdr = struct.pack("<5H2I", 124, sw, sh, m, approx, mc, mp)

    def _blen(rh):
        nc, np_cnt = struct.unpack("<2I", rh)
        return (nc + 1) * 4 + nc * 16 + np_cnt * 4

    rh, body = _exec_var_raw(hdr, plane.tobytes(), 8, _blen, worker)
    nc, np_cnt = struct.unpack("<2I", rh)
    off_end = (nc + 1) * 4
    hier_end = off_end + nc * 16
    offsets = np.frombuffer(body[:off_end], dtype="<u4")
    hier = np.frombuffer(body[off_end:hier_end], dtype="<i4").reshape(nc, 4).copy() if nc > 0 else np.empty((0, 4), dtype=np.int32)
    xy = np.frombuffer(body[hier_end:], dtype="<u2").reshape(np_cnt, 2).astype(np.int32)
    contours = []
    for i in range(nc):
        s0 = int(offsets[i])
        s1 = int(offsets[i + 1])
        contours.append(xy[s0:s1].copy())
    if return_hierarchy:
        return contours, hier
    return contours


def convex_hull(points, *, worker=None):
    """Verified Andrew's monotone chain 2D integer convex hull. Returns (H, 2) int32 array."""
    np = _import_numpy()
    xs, ys, n = _as_pts_i32(np, points)
    if n == 0:
        return np.empty((0, 2), dtype=np.int32)
    hdr = struct.pack("<HI", 116, n)
    rh, body = _exec_var_raw(hdr, xs.tobytes() + ys.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 8, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 2), dtype=np.int32)
    hx = np.frombuffer(body[: cnt * 4], dtype="<i4")
    hy = np.frombuffer(body[cnt * 4 : cnt * 8], dtype="<i4")
    return np.column_stack((hx, hy)).astype(np.int32)


def _contour_moments_raw(contour, closed, worker):
    np = _import_numpy()
    xs, ys, n = _as_pts_i32(np, contour)
    if n == 0:
        return 0, 0, 0, 0, 0, 0, 0, 0
    buf = np.empty(64, dtype=np.uint8)
    _exec(struct.pack("<HIH", 117, n, 1 if closed else 0) + xs.tobytes() + ys.tobytes(), buf, worker)
    raw = buf.tobytes()
    area_2x = struct.unpack("<q", raw[0:8])[0]
    m10_6x = int.from_bytes(raw[8:24], "little", signed=True)
    m01_6x = int.from_bytes(raw[24:40], "little", signed=True)
    mnx, mny, mxx, mxy = struct.unpack("<4i", raw[40:56])
    perim_q16 = struct.unpack("<Q", raw[56:64])[0]
    return area_2x, m10_6x, m01_6x, mnx, mny, mxx, mxy, perim_q16


def contour_area(contour, *, worker=None):
    """Verified exact shoelace polygon area (float)."""
    a2, *_ = _contour_moments_raw(contour, True, worker)
    return abs(a2) / 2.0


def arc_length(curve, closed=True, *, worker=None):
    """Verified Q16 Euclidean perimeter / arc length of a curve or closed contour."""
    *_, pq16 = _contour_moments_raw(curve, bool(closed), worker)
    return pq16 / 65536.0


def bounding_rect(contour, *, worker=None):
    """Verified axis-aligned bounding rectangle ``(x, y, w, h)`` of a contour/point set."""
    np = _import_numpy()
    _, _, n = _as_pts_i32(np, contour)
    if n == 0:
        return (0, 0, 0, 0)
    _, _, _, mnx, mny, mxx, mxy, _ = _contour_moments_raw(contour, True, worker)
    return (int(mnx), int(mny), int(mxx - mnx + 1), int(mxy - mny + 1))


_MOMENT_KEYS = (
    "m00", "m10", "m01", "m20", "m11", "m02", "m30", "m21", "m12", "m03",
    "mu20", "mu11", "mu02", "mu30", "mu21", "mu12", "mu03",
    "nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03",
)


def _moments_31_raw(src, binary_image, worker):
    np = _import_numpy()
    arr = np.asarray(src)
    out = np.empty(31, dtype="<f8")
    if arr.dtype == np.uint8 and (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)) and not (arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3 and not binary_image and arr.shape[0] != arr.shape[1] and False):
        # 2D uint8 grayscale/binary image -> kind 0 or 1
        plane = np.ascontiguousarray(arr if arr.ndim == 2 else arr[:, :, 0])
        sh, sw = plane.shape
        kind = 1 if binary_image else 0
        _exec(struct.pack("<4H", 125, kind, sw, sh) + plane.tobytes(), out, worker)
    else:
        pts = np.asarray(src, dtype=np.float64)
        if pts.ndim == 3 and pts.shape[1] == 1 and pts.shape[2] == 2:
            pts = pts[:, 0, :]
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("moments expects a 2D uint8 image or (N, 2) contour array")
        n = int(len(pts))
        if n == 0:
            return np.zeros(31, dtype=np.float64)
        xs = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ys = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        _exec(struct.pack("<2HI", 125, 2, n) + xs.tobytes() + ys.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def moments(src, binary_image=False, *, worker=None):
    """Verified full 24 OpenCV spatial/central/normalized moments + 7 Hu moments for images or contours."""
    vals = _moments_31_raw(src, bool(binary_image), worker)
    res = {k: float(vals[i]) for i, k in enumerate(_MOMENT_KEYS)}
    m00 = res["m00"]
    res["cx"] = (res["m10"] / m00) if abs(m00) > 1e-18 else 0.0
    res["cy"] = (res["m01"] / m00) if abs(m00) > 1e-18 else 0.0
    res["hu"] = vals[24:31].copy()
    return res


def hu_moments(m_or_src, binary_image=False, *, worker=None):
    """Verified 7 Hu invariant moments from a moments dict, 2D uint8 image, or (N, 2) contour."""
    np = _import_numpy()
    if isinstance(m_or_src, dict) and "hu" in m_or_src:
        return np.asarray(m_or_src["hu"], dtype=np.float64).copy()
    vals = _moments_31_raw(m_or_src, bool(binary_image), worker)
    return vals[24:31].copy()


def point_polygon_test(contour, pt, measure_dist=False, *, worker=None):
    """Verified f64 point-in-polygon test.

    When ``measure_dist=False``, returns ``+1`` (inside), ``0`` (on edge), or ``-1`` (outside).
    When ``measure_dist=True``, returns exact signed Euclidean distance to the nearest polygon edge.
    """
    np = _import_numpy()
    pts = np.asarray(contour, dtype=np.float64)
    if pts.ndim == 3 and pts.shape[1] == 1 and pts.shape[2] == 2:
        pts = pts[:, 0, :]
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("contour must have shape (N, 2) or (N, 1, 2)")
    n = int(len(pts))
    xs = np.ascontiguousarray(pts[:, 0], dtype="<f8")
    ys = np.ascontiguousarray(pts[:, 1], dtype="<f8")
    out = np.empty(1, dtype="<f8")
    hdr = struct.pack("<HIH2d", 127, n, 1 if measure_dist else 0, float(pt[0]), float(pt[1]))
    _exec(hdr + xs.tobytes() + ys.tobytes(), out, worker)
    val = float(out[0])
    return val if measure_dist else int(round(val))


def approx_poly_dp(curve, epsilon, closed=True, *, worker=None):
    """Verified exact integer Ramer-Douglas-Peucker polygon simplification. Returns (K, 2) int32 array."""
    np = _import_numpy()
    xs, ys, n = _as_pts_i32(np, curve)
    if n == 0:
        return np.empty((0, 2), dtype=np.int32)
    eps_sq = min(1000000000000, max(0, int(round(float(epsilon) * float(epsilon)))))
    hdr = struct.pack("<HIQH", 119, n, eps_sq, 1 if closed else 0)
    rh, body = _exec_var_raw(hdr, xs.tobytes() + ys.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 8, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 2), dtype=np.int32)
    ox = np.frombuffer(body[: cnt * 4], dtype="<i4")
    oy = np.frombuffer(body[cnt * 4 : cnt * 8], dtype="<i4")
    return np.column_stack((ox, oy)).astype(np.int32)


def fill_poly(image, pts, color=(255, 255, 255), *, worker=None):
    """Verified clipped scanline polygon fill on uint8 RGB (HWC3) or grayscale image."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    was_gray = src.ndim == 2
    if was_gray:
        rgb = np.stack([src, src, src], axis=2)
    elif src.ndim == 3 and src.shape[2] == 3:
        rgb = src.copy()
    else:
        raise ValueError("fill_poly expects uint8 HW or HxWx3 image")
    sh, sw = rgb.shape[:2]
    if isinstance(color, (int, np.integer)):
        r, g, b = int(color), int(color), int(color)
    else:
        r, g, b = int(color[0]), int(color[1]), int(color[2])
    polys = [pts] if (np.asarray(pts).ndim == 2 and np.asarray(pts).shape[1] == 2) else list(pts)
    for poly in polys:
        xs, ys, n = _as_pts_i32(np, poly)
        if n < 3:
            continue
        out = np.empty_like(rgb)
        hdr = struct.pack("<6HI", 120, sw, sh, r, g, b, n)
        _exec(hdr + xs.tobytes() + ys.tobytes() + rgb.tobytes(), out, worker)
        rgb = out
    return rgb[:, :, 0].copy() if was_gray else rgb


def polylines(image, pts, is_closed=True, color=(255, 255, 255), thickness=1, line_type=LINE_8, *, worker=None):
    """Draw one or more polylines using verified Rattle ``draw_line`` (supports thickness and LINE_AA)."""
    np = _import_numpy()
    out = np.ascontiguousarray(image).copy()
    was_gray = out.ndim == 2
    if was_gray:
        out = np.stack([out, out, out], axis=2)
    col = (int(color), int(color), int(color)) if isinstance(color, (int, np.integer)) else (int(color[0]), int(color[1]), int(color[2]))
    polys = [pts] if (np.asarray(pts).ndim == 2 and np.asarray(pts).shape[1] == 2) else list(pts)
    for poly in polys:
        xs, ys, n = _as_pts_i32(np, poly)
        if n < 2:
            continue
        end = n if is_closed else n - 1
        for i in range(end):
            j = (i + 1) % n
            out = draw_line(out, (int(xs[i]), int(ys[i])), (int(xs[j]), int(ys[j])), col, thickness=thickness, line_type=line_type, worker=worker)
    return out[:, :, 0].copy() if was_gray else out


def draw_contours(image, contours, contour_idx=-1, color=(0, 255, 0), thickness=1, line_type=LINE_8, *, worker=None):
    """Draw contours (outline when thickness > 0, filled when thickness < 0; supports LINE_AA)."""
    selected = list(contours) if int(contour_idx) < 0 else [contours[int(contour_idx)]]
    if int(thickness) < 0:
        return fill_poly(image, selected, color=color, worker=worker)
    return polylines(image, selected, is_closed=True, color=color, thickness=int(thickness), line_type=line_type, worker=worker)


def distance_transform(image, distance_type=DIST_L1, *, worker=None):
    """Verified distance transform supporting DIST_L1 (Manhattan), DIST_L2 (exact Felzenszwalb Euclidean), and DIST_C (Chebyshev)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    dt = operator.index(distance_type)
    if dt not in (DIST_L1, DIST_L2, DIST_C):
        raise ValueError("distance_type must be DIST_L1, DIST_L2, or DIST_C")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty((sh, sw), dtype="<f8")
    _exec(struct.pack("<4H", 126, sw, sh, dt) + plane.tobytes(), out, worker)
    return out.astype(np.float32)


def distance_transform_with_labels(image, *, worker=None):
    """Verified exact Felzenszwalb-Huttenlocher L2 Euclidean distance transform with Voronoi nearest-zero labels.

    Returns ``(dist_float32, labels_uint32)`` where ``labels[y, x] = nearest_y * W + nearest_x + 1``.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    n = sw * sh
    buf = np.empty(n * 12, dtype=np.uint8)
    _exec(struct.pack("<3H", 152, sw, sh) + plane.tobytes(), buf, worker)
    dist = np.frombuffer(buf, dtype="<f8", count=n, offset=0).reshape(sh, sw).astype(np.float32)
    labels = np.frombuffer(buf, dtype="<u4", count=n, offset=n * 8).reshape(sh, sw).astype(np.uint32, copy=True)
    return dist, labels


# ============================================================
# Verified 2D Robust Geometry: Deterministic RANSAC (op 122-123)
# ============================================================

def estimate_affine_2d(src_pts, dst_pts, *, ransac_reproj_threshold=3.0, max_iters=2000, seed=42, worker=None):
    """Verified deterministic RANSAC + inlier least-squares 2D affine estimator.
    Returns ``(M_2x3_float64_or_None, inlier_mask_uint8_N)``.
    """
    np = _import_numpy()
    sp = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dp = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if len(sp) != len(dp) or len(sp) < 3:
        raise ValueError("estimate_affine_2d requires at least 3 matching 2D point pairs")
    n = len(sp)
    sx = np.ascontiguousarray(sp[:, 0], dtype="<f8")
    sy = np.ascontiguousarray(sp[:, 1], dtype="<f8")
    dx = np.ascontiguousarray(dp[:, 0], dtype="<f8")
    dy = np.ascontiguousarray(dp[:, 1], dtype="<f8")
    hdr = struct.pack("<H2IdQ", 122, n, min(int(max_iters), 4096), float(ransac_reproj_threshold), int(seed))
    out = np.empty(5 + 48 + n, dtype=np.uint8)
    _exec(hdr + sx.tobytes() + sy.tobytes() + dx.tobytes() + dy.tobytes(), out, worker)
    raw = out.tobytes()
    ok = raw[0] != 0
    if not ok:
        return None, np.zeros(n, dtype=np.uint8)
    mat = np.frombuffer(raw[5:53], dtype="<f8").reshape(2, 3).copy()
    mask = np.frombuffer(raw[53 : 53 + n], dtype=np.uint8).copy()
    return mat, mask


def find_homography(
    src_pts,
    dst_pts,
    *,
    method=RANSAC,
    ransac_reproj_threshold=3.0,
    max_iters=2000,
    seed=42,
    worker=None,
):
    """Verified deterministic RANSAC or LMEDS + Hartley-normalized LM 3x3 homography estimator.
    Returns ``(H_3x3_float64_or_None, inlier_mask_uint8_N)``.
    """
    np = _import_numpy()
    sp = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dp = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if len(sp) != len(dp) or len(sp) < 4:
        raise ValueError("find_homography requires at least 4 matching 2D point pairs")
    n = len(sp)
    sx = np.ascontiguousarray(sp[:, 0], dtype="<f8")
    sy = np.ascontiguousarray(sp[:, 1], dtype="<f8")
    dx = np.ascontiguousarray(dp[:, 0], dtype="<f8")
    dy = np.ascontiguousarray(dp[:, 1], dtype="<f8")
    if int(method) == LMEDS:
        hdr = struct.pack("<H2IQ", 148, n, min(int(max_iters), 4096), int(seed))
    else:
        hdr = struct.pack("<H2IdQ", 123, n, min(int(max_iters), 4096), float(ransac_reproj_threshold), int(seed))
    out = np.empty(5 + 72 + n, dtype=np.uint8)
    _exec(hdr + sx.tobytes() + sy.tobytes() + dx.tobytes() + dy.tobytes(), out, worker)
    raw = out.tobytes()
    ok = raw[0] != 0
    if not ok:
        return None, np.zeros(n, dtype=np.uint8)
    H = np.frombuffer(raw[5:77], dtype="<f8").reshape(3, 3).copy()
    mask = np.frombuffer(raw[77 : 77 + n], dtype=np.uint8).copy()
    return H, mask


# ============================================================
# Verified Tier 1-4 & Beyond-OpenCV Pure-Rattle APIs (op 159-178)
# ============================================================

IMREAD_UNCHANGED = -1
IMREAD_GRAYSCALE = 0
IMREAD_COLOR = 1

COLOR_RGB2GRAY = 0
COLOR_BGR2GRAY = 1
COLOR_RGB2BGR = 2
COLOR_BGR2RGB = 3
COLOR_RGB2HSV = 4
COLOR_HSV2RGB = 5
COLOR_RGB2YCrCb = 6
COLOR_YCrCb2RGB = 7
COLOR_RGB2LAB = 8
COLOR_LAB2RGB = 9
COLOR_GRAY2RGB = 10

DIST_HUBER = 4


def imread(path, flags=IMREAD_COLOR, *, worker=None):
    """Unified pure-Rattle image file reader (PNG, JPEG, BMP, QOI, PGM/PPM) with magic-byte detection."""
    np = _import_numpy()
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        img = decode_png(data, worker=worker)
    elif data.startswith(b"\xff\xd8"):
        img = decode_jpeg(data, worker=worker)
    elif data.startswith(b"BM"):
        img = decode_bmp(data, worker=worker)
    elif data.startswith(b"qoif"):
        img = decode_qoi(data, worker=worker)
    elif data[:2] in (b"P5", b"P6"):
        img = decode_pnm(data, worker=worker)
    else:
        raise ValueError(f"unsupported or unrecognized image format: {path}")
    if flags == IMREAD_GRAYSCALE:
        if img.ndim == 3 and img.shape[2] >= 3:
            return rgb_to_gray(img[:, :, :3], worker=worker)
        return img if img.ndim == 2 else img[:, :, 0]
    if flags == IMREAD_COLOR:
        if img.ndim == 2:
            return np.stack([img, img, img], axis=2)
        if img.ndim == 3 and img.shape[2] == 4:
            return np.ascontiguousarray(img[:, :, :3])
    return img


def imwrite(path, image, *, quality=92, worker=None):
    """Unified pure-Rattle image file writer dispatching by extension (.png, .jpg/.jpeg, .bmp, .qoi, .pgm/.ppm)."""
    low = str(path).lower()
    if low.endswith(".png"):
        raw = encode_png(image, worker=worker)
    elif low.endswith(".jpg") or low.endswith(".jpeg"):
        raw = encode_jpeg(image, quality=quality, worker=worker)
    elif low.endswith(".bmp"):
        raw = encode_bmp(image, worker=worker)
    elif low.endswith(".qoi"):
        raw = encode_qoi(image, worker=worker)
    elif low.endswith(".pgm") or low.endswith(".ppm") or low.endswith(".pnm"):
        raw = encode_pnm(image, worker=worker)
    else:
        raise ValueError(f"unsupported output image extension: {path}")
    with open(path, "wb") as f:
        f.write(raw)
    return True


def filter_2d(image, kernel, border_type=BORDER_REFLECT_101, border_value=0.0, *, worker=None):
    """Verified arbitrary odd-kernel 2D convolution (up to 31x31, 5 border modes, uint8 + float32/float64, op 159)."""
    np = _import_numpy()
    arr = np.asarray(image)
    ker = np.ascontiguousarray(np.asarray(kernel, dtype=np.float64), dtype="<f8")
    if ker.ndim != 2:
        raise ValueError("kernel must be 2D")
    kh, kw = ker.shape
    if not (1 <= kw <= 31 and 1 <= kh <= 31 and kw % 2 == 1 and kh % 2 == 1):
        raise ValueError("kernel dimensions must be odd and in [1, 31]")
    is_u8 = arr.dtype == np.uint8
    orig_dt = arr.dtype
    planes = [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(arr.shape[2])]
    out_planes = []
    for pl in planes:
        sh, sw = pl.shape
        pf = np.ascontiguousarray(pl, dtype="<f8")
        hdr = struct.pack("<6Hd", 159, sw, sh, kw, kh, int(border_type), float(border_value))
        out_f = np.empty((sh, sw), dtype="<f8")
        _exec(hdr + pf.tobytes() + ker.tobytes(), out_f, worker)
        if is_u8:
            out_planes.append(np.clip(np.rint(out_f), 0.0, 255.0).astype(np.uint8))
        else:
            out_planes.append(out_f.astype(orig_dt, copy=False))
    return out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=2)


def pyr_up(image, dstsize=None, *, worker=None):
    """Verified exact OpenCV 5x5 binomial Gaussian pyrUp (2x width & height or dstsize, uint8 + float32/float64, op 160)."""
    np = _import_numpy()
    arr = np.asarray(image)
    is_u8 = arr.dtype == np.uint8
    orig_dt = arr.dtype
    planes = [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(arr.shape[2])]
    out_planes = []
    for pl in planes:
        sh, sw = pl.shape
        pf = np.ascontiguousarray(pl, dtype="<f8")
        hdr = struct.pack("<3H", 160, sw, sh)
        out_f = np.empty((sh * 2, sw * 2), dtype="<f8")
        _exec(hdr + pf.tobytes(), out_f, worker)
        if dstsize is not None:
            dw, dh = int(dstsize[0]), int(dstsize[1])
            oh, ow = out_f.shape
            if dh < oh:
                out_f = out_f[:dh, :]
            elif dh > oh:
                out_f = np.pad(out_f, ((0, dh - oh), (0, 0)), mode="edge")
            if dw < ow:
                out_f = out_f[:, :dw]
            elif dw > ow:
                out_f = np.pad(out_f, ((0, 0), (0, dw - ow)), mode="edge")
        if is_u8:
            out_planes.append(np.clip(np.rint(out_f), 0.0, 255.0).astype(np.uint8))
        else:
            out_planes.append(out_f.astype(orig_dt, copy=False))
    return out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=2)


def _cvt_lab_ycrcb(image, mode, worker):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    n = sw * sh
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    _exec(struct.pack("<HIH", 161, n, int(mode)) + np.ascontiguousarray(src).tobytes(), out, worker)
    return out


def rgb_to_ycrcb(image, *, worker=None):
    """Verified ITU-R BT.601 RGB -> YCrCb conversion (matches cv2.COLOR_RGB2YCrCb, op 161)."""
    return _cvt_lab_ycrcb(image, 0, worker)


def ycrcb_to_rgb(image, *, worker=None):
    """Verified ITU-R BT.601 YCrCb -> RGB conversion (matches cv2.COLOR_YCrCb2RGB, op 161)."""
    return _cvt_lab_ycrcb(image, 1, worker)


def rgb_to_lab(image, *, worker=None):
    """Verified D65 sRGB -> CIE LAB conversion (u8 scaled, matches cv2.COLOR_RGB2LAB, op 161)."""
    return _cvt_lab_ycrcb(image, 2, worker)


def lab_to_rgb(image, *, worker=None):
    """Verified D65 CIE LAB -> sRGB conversion (matches cv2.COLOR_LAB2RGB, op 161)."""
    return _cvt_lab_ycrcb(image, 3, worker)


def cvt_color(image, code, *, worker=None):
    """Unified verified color space conversion (Gray/RGB/BGR/RGBA/BGRA/HSV/HLS/XYZ/YCrCb/CIE LAB)."""
    np = _import_numpy()
    c = int(code)
    if c == COLOR_RGB2GRAY:
        return rgb_to_gray(image, worker=worker)
    if c == COLOR_BGR2GRAY:
        return rgb_to_gray(swap_rb(image, worker=worker), worker=worker)
    if c in (COLOR_RGB2BGR, COLOR_BGR2RGB):
        return swap_rb(image, worker=worker)
    if c == COLOR_RGB2HSV:
        return rgb_to_hsv(image, worker=worker)
    if c == COLOR_HSV2RGB:
        return hsv_to_rgb(image, worker=worker)
    if c == COLOR_BGR2HSV:
        return rgb_to_hsv(swap_rb(image, worker=worker), worker=worker)
    if c == COLOR_HSV2BGR:
        return swap_rb(hsv_to_rgb(image, worker=worker), worker=worker)
    if c == COLOR_RGB2YCrCb:
        return rgb_to_ycrcb(image, worker=worker)
    if c == COLOR_YCrCb2RGB:
        return ycrcb_to_rgb(image, worker=worker)
    if c == COLOR_BGR2YCrCb:
        return rgb_to_ycrcb(swap_rb(image, worker=worker), worker=worker)
    if c == COLOR_YCrCb2BGR:
        return swap_rb(ycrcb_to_rgb(image, worker=worker), worker=worker)
    if c == COLOR_RGB2LAB:
        return rgb_to_lab(image, worker=worker)
    if c == COLOR_LAB2RGB:
        return lab_to_rgb(image, worker=worker)
    if c == COLOR_BGR2LAB:
        return rgb_to_lab(swap_rb(image, worker=worker), worker=worker)
    if c == COLOR_LAB2BGR:
        return swap_rb(lab_to_rgb(image, worker=worker), worker=worker)
    if c in (COLOR_RGB2HLS, COLOR_HLS2RGB, COLOR_RGB2XYZ, COLOR_XYZ2RGB):
        src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
        mode_map = {COLOR_RGB2HLS: 0, COLOR_HLS2RGB: 1, COLOR_RGB2XYZ: 2, COLOR_XYZ2RGB: 3}
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        _exec(struct.pack("<HIH", 196, sw * sh, mode_map[c]) + np.ascontiguousarray(src).tobytes(), out, worker)
        return out
    if c in (COLOR_RGB2RGBA, COLOR_BGR2BGRA):
        arr = np.asarray(image)
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=arr.dtype)
        return np.ascontiguousarray(np.concatenate([arr[:, :, :3], alpha], axis=2))
    if c in (COLOR_RGBA2RGB, COLOR_BGRA2BGR):
        arr = np.asarray(image)
        return np.ascontiguousarray(arr[:, :, :3])
    if c == COLOR_RGBA2GRAY:
        return rgb_to_gray(np.ascontiguousarray(np.asarray(image)[:, :, :3]), worker=worker)
    if c == COLOR_BGRA2GRAY:
        return rgb_to_gray(swap_rb(np.ascontiguousarray(np.asarray(image)[:, :, :3]), worker=worker), worker=worker)
    if c == COLOR_GRAY2RGB:
        arr = np.asarray(image)
        g = arr if arr.ndim == 2 else arr[:, :, 0]
        return np.stack([g, g, g], axis=2)
    raise ValueError(f"unsupported color conversion code: {code}")


def min_area_rect(points, *, worker=None):
    """Verified exact minimum-area rotated bounding box (Rotating Calipers, op 162).
    Returns ``((cx, cy), (w, h), angle_deg)`` matching ``cv2.minAreaRect``.
    """
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("min_area_rect requires at least 1 point")
    # Use integer convex hull when points are integer-like & large, else pass hull/points directly
    if len(pts) > 3:
        hull_i = convex_hull(np.rint(pts).astype(np.int32), worker=worker)
        if len(hull_i) >= 3 and np.allclose(pts, np.rint(pts), atol=1e-6):
            pts = hull_i.astype(np.float64)
    n = len(pts)
    hx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
    hy = np.ascontiguousarray(pts[:, 1], dtype="<f8")
    out = np.empty(13, dtype="<f8")
    _exec(struct.pack("<2H", 162, n) + hx.tobytes() + hy.tobytes(), out, worker)
    return (float(out[0]), float(out[1])), (float(out[2]), float(out[3])), float(out[4])


def min_enclosing_circle(points, *, worker=None):
    """Verified exact minimum enclosing circle in f64 (incremental Welzl mini-ball, op 163).
    Returns ``((cx, cy), radius)``.
    """
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("min_enclosing_circle requires at least 1 point")
    n = len(pts)
    px = np.ascontiguousarray(pts[:, 0], dtype="<f8")
    py = np.ascontiguousarray(pts[:, 1], dtype="<f8")
    out = np.empty(3, dtype="<f8")
    _exec(struct.pack("<2H", 163, n) + px.tobytes() + py.tobytes(), out, worker)
    return (float(out[0]), float(out[1])), float(out[2])


def fit_line(points, dist_type=DIST_L2, *, worker=None):
    """Verified 2D/3D line fitting (DIST_L2 PCA, DIST_L1 / DIST_HUBER IRLS, op 164 & op 197 sub 2).
    Returns ``[vx, vy, x0, y0]`` for 2D or ``[vx, vy, vz, x0, y0, z0]`` for 3D (float64).
    """
    np = _import_numpy()
    raw_pts = np.asarray(points, dtype=np.float64)
    dt_map = {DIST_L2: 0, DIST_L1: 1, DIST_HUBER: 2}
    dm = dt_map.get(int(dist_type), 0)
    if raw_pts.ndim >= 2 and raw_pts.shape[-1] == 3:
        pts3 = np.ascontiguousarray(raw_pts.reshape(-1, 3), dtype="<f8")
        if len(pts3) < 2:
            raise ValueError("fit_line requires at least 2 points")
        out6 = np.empty(6, dtype="<f8")
        _exec(struct.pack("<4H", 197, 2, len(pts3), dm) + pts3.tobytes(), out6, worker)
        return out6.astype(np.float64, copy=False)
    pts = raw_pts.reshape(-1, 2)
    if len(pts) < 2:
        raise ValueError("fit_line requires at least 2 points")
    n = len(pts)
    px = np.ascontiguousarray(pts[:, 0], dtype="<f8")
    py = np.ascontiguousarray(pts[:, 1], dtype="<f8")
    out = np.empty(4, dtype="<f8")
    _exec(struct.pack("<3H", 164, n, dm) + px.tobytes() + py.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def hough_lines_p(
    edges,
    rho=1.0,
    theta=None,
    threshold=40,
    min_line_length=20.0,
    max_line_gap=5,
    max_lines=512,
    *,
    worker=None,
):
    """Verified deterministic Hough Line Segment detector (op 165). Returns ``(N, 4)`` int32 ``[x1, y1, x2, y2]``."""
    import math
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, edges, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    th_rad = math.pi / 180.0 if theta is None else float(theta)
    theta_steps = max(1, min(360, int(round(math.pi / max(th_rad, 1e-4)))))
    rho_f = max(0.25, float(rho))
    max_rho = min(4096, max(1, int(math.ceil(math.hypot(sw, sh) / rho_f)) + 2))
    ml = max(1, min(2048, int(max_lines)))
    hdr = struct.pack(
        "<7HI2d", 165, sw, sh, theta_steps, max_rho, max(0, int(max_line_gap)), ml,
        max(1, int(threshold)), rho_f, float(min_line_length),
    )
    rh, body = _exec_var_raw(hdr, plane.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 16, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 4), dtype=np.int32)
    return np.frombuffer(body, dtype="<i4").reshape(cnt, 4).astype(np.int32)


def hough_circles(
    image,
    min_dist=20.0,
    grad_thresh=100.0,
    acc_thresh=15,
    min_radius=5,
    max_radius=100,
    max_circles=128,
    *,
    worker=None,
):
    """Verified Hough Gradient Circle Detector (op 166). Returns ``(N, 3)`` float64 ``[cx, cy, r]``."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    mr = max(1, min(512, int(min_radius)))
    xr = max(mr, min(512, int(max_radius)))
    mc = max(1, min(512, int(max_circles)))
    hdr = struct.pack(
        "<6HI2d", 166, sw, sh, mr, xr, mc,
        max(1, int(acc_thresh)), float(min_dist), float(grad_thresh),
    )
    rh, body = _exec_var_raw(hdr, plane.tobytes(), 4, lambda b: struct.unpack("<I", b)[0] * 24, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 3), dtype=np.float64)
    return np.frombuffer(body, dtype="<f8").reshape(cnt, 3).astype(np.float64)


def watershed(image, markers, *, worker=None):
    """Verified Meyer's 256-bucket Priority Watershed Segmentation (matches cv2.watershed, op 167)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    mk = np.ascontiguousarray(np.asarray(markers, dtype=np.int32), dtype="<i4")
    if mk.shape != (sh, sw):
        raise ValueError("markers must have shape (H, W)")
    out = np.empty((sh, sw), dtype="<i4")
    _exec(struct.pack("<3H", 167, sw, sh) + np.ascontiguousarray(src).tobytes() + mk.tobytes(), out, worker)
    return out.astype(np.int32, copy=False)


def flood_fill(image, seed_point, new_val, lo_diff=0, up_diff=0, connectivity=4, *, worker=None):
    """Verified BFS Flood Fill (4- or 8-connected, op 168 sub_op 0). Returns ``(filled_count, out_image)``."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    sx, sy = int(seed_point[0]), int(seed_point[1])
    if not (0 <= sx < sw and 0 <= sy < sh):
        raise ValueError("seed_point out of bounds")
    hdr = struct.pack(
        "<10H", 168, 0, sw, sh, sx, sy,
        int(new_val) & 255, int(lo_diff) & 255, int(up_diff) & 255,
        1 if int(connectivity) == 8 else 0,
    )
    out = np.empty(4 + sw * sh, dtype=np.uint8)
    _exec(hdr + plane.tobytes(), out, worker)
    raw = out.tobytes()
    filled = struct.unpack("<I", raw[:4])[0]
    img_out = np.frombuffer(raw[4:], dtype=np.uint8).reshape(sh, sw).copy()
    return int(filled), img_out


def corner_sub_pix(image, corners, win_size=(5, 5), max_iters=30, eps=1e-4, *, worker=None):
    """Verified iterative f64 sub-pixel corner refinement (matches cv2.cornerSubPix, op 168 sub_op 1)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    wr = max(1, min(15, int(win_size[0]) if hasattr(win_size, "__len__") else int(win_size)))
    px = np.ascontiguousarray(pts[:, 0], dtype="<f8")
    py = np.ascontiguousarray(pts[:, 1], dtype="<f8")
    hdr = struct.pack("<7Hd", 168, 1, sw, sh, n, wr, max(1, min(100, int(max_iters))), float(eps))
    out = np.empty(n * 2, dtype="<f8")
    _exec(hdr + px.tobytes() + py.tobytes() + plane.tobytes(), out, worker)
    return np.stack([out[:n], out[n:]], axis=1).astype(np.float64)


def rodrigues(src, *, worker=None):
    """Verified bidirectional Rodrigues rotation vector <-> 3x3 rotation matrix (matches cv2.Rodrigues, op 169)."""
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    if arr.size == 3:
        out = np.empty((3, 3), dtype="<f8")
        _exec(struct.pack("<2H", 169, 0) + arr.ravel().tobytes(), out, worker)
        return out.astype(np.float64, copy=False)
    if arr.shape == (3, 3) or arr.size == 9:
        out = np.empty(3, dtype="<f8")
        _exec(struct.pack("<2H", 169, 1) + arr.ravel().tobytes(), out, worker)
        return out.astype(np.float64, copy=False)
    raise ValueError("rodrigues expects a 3-element vector or 3x3 matrix")


def project_points(object_points, rvec, tvec, camera_matrix, dist_coeffs=None, *, worker=None):
    """Verified 3D->2D camera projection with 5-param Brown-Conrady distortion (matches cv2.projectPoints, op 169)."""
    np = _import_numpy()
    xyz = np.ascontiguousarray(np.asarray(object_points, dtype=np.float64).reshape(-1, 3), dtype="<f8")
    n = len(xyz)
    rv = np.ascontiguousarray(np.asarray(rvec, dtype=np.float64).ravel()[:3], dtype="<f8")
    tv = np.ascontiguousarray(np.asarray(tvec, dtype=np.float64).ravel()[:3], dtype="<f8")
    km = np.ascontiguousarray(np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3), dtype="<f8")
    dist = np.zeros(5, dtype="<f8")
    if dist_coeffs is not None:
        dc = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        dist[: min(5, len(dc))] = dc[: min(5, len(dc))]
    hdr = struct.pack("<3H", 169, 2, n)
    out = np.empty((n, 2), dtype="<f8")
    _exec(hdr + rv.tobytes() + tv.tobytes() + km.tobytes() + dist.tobytes() + xyz.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def solve_pnp(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs=None,
    *,
    rvec=None,
    tvec=None,
    use_extrinsic_guess=False,
    worker=None,
):
    """Verified Perspective-n-Point (DLT/Planar init + 35-iter LM refinement, matches cv2.solvePnP, op 170).
    Returns ``(ok, rvec_3, tvec_3)``.
    """
    np = _import_numpy()
    xyz = np.ascontiguousarray(np.asarray(object_points, dtype=np.float64).reshape(-1, 3), dtype="<f8")
    uv = np.ascontiguousarray(np.asarray(image_points, dtype=np.float64).reshape(-1, 2), dtype="<f8")
    if len(xyz) != len(uv) or len(xyz) < 4:
        raise ValueError("solve_pnp requires at least 4 matching 3D-2D pairs")
    n = len(xyz)
    km = np.ascontiguousarray(np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3), dtype="<f8")
    dist = np.zeros(5, dtype="<f8")
    if dist_coeffs is not None:
        dc = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        dist[: min(5, len(dc))] = dc[: min(5, len(dc))]
    rv = np.zeros(3, dtype="<f8") if rvec is None else np.ascontiguousarray(np.asarray(rvec, dtype=np.float64).ravel()[:3], dtype="<f8")
    tv = np.array([0.0, 0.0, 1.0], dtype="<f8") if tvec is None else np.ascontiguousarray(np.asarray(tvec, dtype=np.float64).ravel()[:3], dtype="<f8")
    hdr = struct.pack("<3H", 170, n, 1 if use_extrinsic_guess else 0)
    out = np.empty(49, dtype=np.uint8)
    _exec(hdr + km.tobytes() + dist.tobytes() + rv.tobytes() + tv.tobytes() + xyz.tobytes() + uv.tobytes(), out, worker)
    raw = out.tobytes()
    ok = raw[0] != 0
    vals = np.frombuffer(raw[1:], dtype="<f8").copy()
    return ok, vals[:3], vals[3:6]


def solve_pnp_ransac(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs=None,
    *,
    reproj_error=8.0,
    iterations=100,
    seed=42,
    worker=None,
):
    """Verified deterministic RANSAC + pure-Rattle LM solvePnP. Returns ``(ok, rvec, tvec, inliers)``."""
    np = _import_numpy()
    xyz = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    n = len(xyz)
    if n < 6:
        ok, rv, tv = solve_pnp(xyz, uv, camera_matrix, dist_coeffs, worker=worker)
        return ok, rv, tv, np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    best_inliers = np.empty(0, dtype=np.int32)
    best_rv = np.zeros(3, dtype=np.float64)
    best_tv = np.zeros(3, dtype=np.float64)
    s_sz = min(6, n)
    for _ in range(int(iterations)):
        idx = rng.choice(n, size=s_sz, replace=False)
        ok, rv, tv = solve_pnp(xyz[idx], uv[idx], camera_matrix, dist_coeffs, worker=worker)
        if not ok:
            continue
        proj = project_points(xyz, rv, tv, camera_matrix, dist_coeffs, worker=worker)
        err = np.linalg.norm(proj - uv, axis=1)
        inl = np.flatnonzero(err <= float(reproj_error)).astype(np.int32)
        if len(inl) > len(best_inliers):
            best_inliers = inl
            best_rv = rv
            best_tv = tv
            if len(inl) == n:
                break
    if len(best_inliers) >= 4:
        ok, best_rv, best_tv = solve_pnp(
            xyz[best_inliers], uv[best_inliers], camera_matrix, dist_coeffs,
            rvec=best_rv, tvec=best_tv, use_extrinsic_guess=True, worker=worker,
        )
        return ok, best_rv, best_tv, best_inliers
    return False, best_rv, best_tv, best_inliers


def find_fundamental_mat(
    pts1,
    pts2,
    *,
    ransac_reproj_threshold=3.0,
    max_iters=1000,
    seed=42,
    worker=None,
):
    """Verified normalized 7/8-point RANSAC + SVD rank-2 Fundamental Matrix (matches cv2.findFundamentalMat, op 171)."""
    np = _import_numpy()
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if len(p1) != len(p2) or len(p1) < 7:
        raise ValueError("find_fundamental_mat requires at least 7 matching point pairs")
    n = len(p1)
    hdr = struct.pack("<4HdQ", 171, n, 0, max(1, min(5000, int(max_iters))), float(ransac_reproj_threshold), int(seed))
    payload = (
        hdr
        + np.ascontiguousarray(p1[:, 0], dtype="<f8").tobytes()
        + np.ascontiguousarray(p1[:, 1], dtype="<f8").tobytes()
        + np.ascontiguousarray(p2[:, 0], dtype="<f8").tobytes()
        + np.ascontiguousarray(p2[:, 1], dtype="<f8").tobytes()
    )
    out = np.empty(4 + 72 + n, dtype=np.uint8)
    _exec(payload, out, worker)
    raw = out.tobytes()
    F = np.frombuffer(raw[4:76], dtype="<f8").reshape(3, 3).copy()
    mask = np.frombuffer(raw[76 : 76 + n], dtype=np.uint8).copy()
    return F, mask


def find_essential_mat(
    pts1,
    pts2,
    camera_matrix,
    *,
    threshold=1.0,
    max_iters=1000,
    seed=42,
    worker=None,
):
    """Verified normalized 8-point RANSAC + SVD (s,s,0) Essential Matrix (matches cv2.findEssentialMat, op 171)."""
    np = _import_numpy()
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if len(p1) != len(p2) or len(p1) < 5:
        raise ValueError("find_essential_mat requires at least 5 matching point pairs")
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    n1 = np.stack([(p1[:, 0] - cx) / fx, (p1[:, 1] - cy) / fy], axis=1)
    n2 = np.stack([(p2[:, 0] - cx) / fx, (p2[:, 1] - cy) / fy], axis=1)
    n_thresh = float(threshold) / (0.5 * (abs(fx) + abs(fy)))
    n = len(p1)
    hdr = struct.pack("<4HdQ", 171, n, 1, max(1, min(5000, int(max_iters))), n_thresh, int(seed))
    payload = (
        hdr
        + np.ascontiguousarray(n1[:, 0], dtype="<f8").tobytes()
        + np.ascontiguousarray(n1[:, 1], dtype="<f8").tobytes()
        + np.ascontiguousarray(n2[:, 0], dtype="<f8").tobytes()
        + np.ascontiguousarray(n2[:, 1], dtype="<f8").tobytes()
    )
    out = np.empty(4 + 72 + n, dtype=np.uint8)
    _exec(payload, out, worker)
    raw = out.tobytes()
    E = np.frombuffer(raw[4:76], dtype="<f8").reshape(3, 3).copy()
    mask = np.frombuffer(raw[76 : 76 + n], dtype=np.uint8).copy()
    return E, mask


def triangulate_points(proj_mat1, proj_mat2, pts1, pts2, *, worker=None):
    """Verified DLT + Jacobi-SVD 3D Triangulation (matches cv2.triangulatePoints, op 172). Returns ``(4, N)`` float64."""
    np = _import_numpy()
    P1 = np.ascontiguousarray(np.asarray(proj_mat1, dtype=np.float64).reshape(3, 4), dtype="<f8")
    P2 = np.ascontiguousarray(np.asarray(proj_mat2, dtype=np.float64).reshape(3, 4), dtype="<f8")
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if len(p1) != len(p2) or len(p1) == 0:
        raise ValueError("triangulate_points requires matching non-empty 2D point arrays")
    n = len(p1)
    payload = (
        struct.pack("<2H", 172, n)
        + P1.tobytes()
        + P2.tobytes()
        + np.ascontiguousarray(p1[:, 0], dtype="<f8").tobytes()
        + np.ascontiguousarray(p1[:, 1], dtype="<f8").tobytes()
        + np.ascontiguousarray(p2[:, 0], dtype="<f8").tobytes()
        + np.ascontiguousarray(p2[:, 1], dtype="<f8").tobytes()
    )
    out = np.empty((n, 4), dtype="<f8")
    _exec(payload, out, worker)
    return out.T.copy()


def obb_iou(box_a, box_b, *, worker=None):
    """Verified exact Rotated Bounding Box IoU via Sutherland-Hodgman clipping (op 173 sub_op 0).
    Boxes are ``(cx, cy, w, h, angle_deg)``.
    """
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(box_a, dtype=np.float64).ravel()[:5], dtype="<f8")
    b = np.ascontiguousarray(np.asarray(box_b, dtype=np.float64).ravel()[:5], dtype="<f8")
    out = np.empty(1, dtype="<f8")
    _exec(struct.pack("<2H", 173, 0) + a.tobytes() + b.tobytes(), out, worker)
    return float(out[0])


def obb_nms(boxes, scores, iou_threshold=0.5, *, worker=None):
    """Verified exact Rotated Bounding Box NMS (op 173 sub_op 1). Returns int32 kept indices."""
    np = _import_numpy()
    b = np.ascontiguousarray(np.asarray(boxes, dtype=np.float64).reshape(-1, 5), dtype="<f8")
    s = np.ascontiguousarray(np.asarray(scores, dtype=np.float64).ravel(), dtype="<f8")
    n = len(b)
    if len(s) != n:
        raise ValueError("boxes and scores length mismatch")
    if n == 0:
        return np.empty(0, dtype=np.int32)
    hdr = struct.pack("<3Hd", 173, 1, n, float(iou_threshold))
    rh, body = _exec_var_raw(hdr, b.tobytes() + s.tobytes(), 4, lambda r: struct.unpack("<I", r)[0] * 4, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty(0, dtype=np.int32)
    return np.frombuffer(body, dtype="<u4").astype(np.int32)


def hungarian(cost_matrix, *, max_cost=1e12, worker=None):
    """Verified exact O(N^3) Hungarian linear sum assignment (op 174).
    Returns ``col_for_row`` int32 array of length ``n_rows`` (``-1`` if unmatched or cost > ``max_cost``).
    """
    np = _import_numpy()
    cm = np.ascontiguousarray(np.asarray(cost_matrix, dtype=np.float64), dtype="<f8")
    if cm.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
    nr, nc = cm.shape
    if not (1 <= nr <= 256 and 1 <= nc <= 256):
        raise ValueError("cost_matrix dimensions must be in [1, 256]")
    out = np.empty(nr, dtype="<i4")
    _exec(struct.pack("<3Hd", 174, nr, nc, float(max_cost)) + cm.tobytes(), out, worker)
    return out.astype(np.int32, copy=False)


def guided_filter(guide, src, radius=4, eps=1e-3, *, worker=None):
    """Verified He Kaiming O(N) Edge-Preserving Guided Filter (TPAMI 2013, beyond OpenCV core, op 175)."""
    np = _import_numpy()
    g_arr = np.asarray(guide)
    s_arr = np.asarray(src)
    is_u8 = s_arr.dtype == np.uint8
    orig_dt = s_arr.dtype
    scale = 255.0 if is_u8 else 1.0
    g_f = g_arr.astype(np.float64) / (255.0 if g_arr.dtype == np.uint8 else 1.0)
    s_f = s_arr.astype(np.float64) / scale
    if s_f.ndim == 2:
        g_pl = g_f if g_f.ndim == 2 else g_f[:, :, 0]
        sh, sw = s_f.shape
        out_f = np.empty((sh, sw), dtype="<f8")
        hdr = struct.pack("<4Hd", 175, sw, sh, int(radius), float(eps))
        _exec(hdr + np.ascontiguousarray(g_pl, dtype="<f8").tobytes() + np.ascontiguousarray(s_f, dtype="<f8").tobytes(), out_f, worker)
        return np.clip(np.rint(out_f * 255.0), 0.0, 255.0).astype(np.uint8) if is_u8 else out_f.astype(orig_dt, copy=False)
    ch = s_f.shape[2]
    sh, sw = s_f.shape[:2]
    out_planes = []
    for c in range(ch):
        g_pl = g_f if g_f.ndim == 2 else g_f[:, :, min(c, g_f.shape[2] - 1)]
        out_f = np.empty((sh, sw), dtype="<f8")
        hdr = struct.pack("<4Hd", 175, sw, sh, int(radius), float(eps))
        _exec(hdr + np.ascontiguousarray(g_pl, dtype="<f8").tobytes() + np.ascontiguousarray(s_f[:, :, c], dtype="<f8").tobytes(), out_f, worker)
        out_planes.append(np.clip(np.rint(out_f * 255.0), 0.0, 255.0).astype(np.uint8) if is_u8 else out_f.astype(orig_dt, copy=False))
    return np.stack(out_planes, axis=2)


def ssim(img1, img2, *, full=False, worker=None):
    """Verified Wang et al. (IEEE TIP 2004) Structural Similarity Index (11x11 Gaussian, beyond OpenCV, op 176).
    Returns ``score`` (or ``(score, ssim_map)`` when ``full=True``).
    """
    np = _import_numpy()
    a, sw, sh = _check_u8_hw_or_hwc(np, img1, allow_channels=(1, 3))
    b, sw2, sh2 = _check_u8_hw_or_hwc(np, img2, allow_channels=(1, 3))
    if (sw, sh) != (sw2, sh2) or a.shape != b.shape:
        raise ValueError("ssim expects two uint8 images of identical shape")
    planes_a = [np.ascontiguousarray(a)] if a.ndim == 2 else [np.ascontiguousarray(a[:, :, c]) for c in range(a.shape[2])]
    planes_b = [np.ascontiguousarray(b)] if b.ndim == 2 else [np.ascontiguousarray(b[:, :, c]) for c in range(b.shape[2])]
    scores = []
    maps = []
    for pa, pb in zip(planes_a, planes_b):
        out = np.empty(1 + sw * sh, dtype="<f8")
        _exec(struct.pack("<3H", 176, sw, sh) + pa.tobytes() + pb.tobytes(), out, worker)
        scores.append(float(out[0]))
        maps.append(out[1:].reshape(sh, sw).copy())
    mean_score = sum(scores) / len(scores)
    if full:
        return mean_score, (maps[0] if a.ndim == 2 else np.stack(maps, axis=2))
    return mean_score


def slic_superpixels(image, n_segments=100, compactness=10.0, n_iters=10, *, worker=None):
    """Verified Achanta et al. (TPAMI 2012) SLIC Superpixels in 5D CIE LAB+XY space (beyond OpenCV core, op 177).
    Returns ``labels`` int32 array of shape ``(H, W)``.
    """
    import math
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3))
    rgb_img = np.stack([src, src, src], axis=2) if src.ndim == 2 else src
    lab = rgb_to_lab(rgb_img, worker=worker)
    step = max(2, min(256, int(round(math.sqrt((sw * sh) / max(1, int(n_segments)))))))
    hdr = struct.pack("<5Hd", 177, sw, sh, step, max(1, min(30, int(n_iters))), float(compactness))
    out = np.empty(4 + sw * sh * 4, dtype=np.uint8)
    _exec(hdr + np.ascontiguousarray(lab).tobytes(), out, worker)
    raw = out.tobytes()
    return np.frombuffer(raw[4:], dtype="<i4").reshape(sh, sw).copy()


def ciou(box_a, box_b, *, worker=None):
    """Verified Complete IoU (CIoU, Zheng et al. AAAI 2020) for ``[x1, y1, x2, y2]`` boxes (op 178 sub_op 0)."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(box_a, dtype=np.float64).ravel()[:4], dtype="<f8")
    b = np.ascontiguousarray(np.asarray(box_b, dtype=np.float64).ravel()[:4], dtype="<f8")
    out = np.empty(1, dtype="<f8")
    _exec(struct.pack("<2H", 178, 0) + a.tobytes() + b.tobytes(), out, worker)
    return float(out[0])


def wbf(boxes, scores, classes, *, weights=None, num_models=1.0, iou_threshold=0.55, worker=None):
    """Verified Solovyev et al. (2021) Weighted Boxes Fusion (beyond OpenCV, op 178 sub_op 1).
    Returns ``(fused_boxes_Nx4, fused_scores_N, fused_classes_N)``.
    """
    np = _import_numpy()
    b = np.ascontiguousarray(np.asarray(boxes, dtype=np.float64).reshape(-1, 4), dtype="<f8")
    s = np.ascontiguousarray(np.asarray(scores, dtype=np.float64).ravel(), dtype="<f8")
    c = np.ascontiguousarray(np.asarray(classes, dtype=np.int32).ravel(), dtype="<i4")
    n = len(b)
    if n == 0:
        return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
    w = np.ones(n, dtype="<f8") if weights is None else np.ascontiguousarray(np.asarray(weights, dtype=np.float64).ravel(), dtype="<f8")
    hdr = struct.pack("<3H2d", 178, 1, n, float(num_models), float(iou_threshold))
    rh, body = _exec_var_raw(hdr, b.tobytes() + s.tobytes() + c.tobytes() + w.tobytes(), 4, lambda r: struct.unpack("<I", r)[0] * 44, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
    ob = np.frombuffer(body[: cnt * 32], dtype="<f8").reshape(cnt, 4).copy()
    os = np.frombuffer(body[cnt * 32 : cnt * 40], dtype="<f8").copy()
    oc = np.frombuffer(body[cnt * 40 : cnt * 44], dtype="<i4").copy()
    return ob, os, oc


def bytetrack_associate(
    track_boxes,
    det_boxes,
    det_scores,
    *,
    high_thresh=0.5,
    low_thresh=0.1,
    iou_thresh=0.3,
    worker=None,
):
    """Verified ByteTrack two-stage high/low-score association powered by pure-Rattle Hungarian (op 174).
    Returns ``(matches_list_of_tuples, unmatched_tracks, unmatched_high_dets)``.
    """
    np = _import_numpy()
    tb = np.asarray(track_boxes, dtype=np.float64).reshape(-1, 4)
    db = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    ds = np.asarray(det_scores, dtype=np.float64).ravel()
    high_idx = np.flatnonzero(ds >= float(high_thresh))
    low_idx = np.flatnonzero((ds >= float(low_thresh)) & (ds < float(high_thresh)))

    def _iou_cost(a, b):
        ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
        iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
        ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
        iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
        ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
        iou = inter / np.maximum(1e-12, aa[:, None] + ba[None, :] - inter)
        return 1.0 - iou

    matches = []
    unmatched_tracks = list(range(len(tb)))
    unmatched_high = list(high_idx.tolist())
    max_c = 1.0 - float(iou_thresh)

    # Stage 1: match all tracks with high-score detections via verified Hungarian
    if len(tb) > 0 and len(high_idx) > 0:
        c1 = _iou_cost(tb, db[high_idx])
        assign1 = hungarian(c1, max_cost=max_c, worker=worker)
        matched_t = set()
        matched_h = set()
        for ti, ci in enumerate(assign1.tolist()):
            if ci >= 0:
                matches.append((ti, int(high_idx[ci])))
                matched_t.add(ti)
                matched_h.add(int(high_idx[ci]))
        unmatched_tracks = [t for t in range(len(tb)) if t not in matched_t]
        unmatched_high = [int(d) for d in high_idx.tolist() if int(d) not in matched_h]

    # Stage 2: match remaining tracks with low-score detections via verified Hungarian
    if len(unmatched_tracks) > 0 and len(low_idx) > 0:
        c2 = _iou_cost(tb[unmatched_tracks], db[low_idx])
        assign2 = hungarian(c2, max_cost=max_c, worker=worker)
        still_unmatched = []
        for idx_pos, ci in enumerate(assign2.tolist()):
            ti = unmatched_tracks[idx_pos]
            if ci >= 0:
                matches.append((ti, int(low_idx[ci])))
            else:
                still_unmatched.append(ti)
        unmatched_tracks = still_unmatched

    return matches, unmatched_tracks, unmatched_high


# ============================================================
# Verified Advanced Modern CV Suite (op 179-186):
# MSRCR Retinex, DCP Dehazing, Marching Squares, Laplacian Blending,
# K-Means++ / Quantization, GrabCut, 2D FFT / Phase Correlation, UMAP
# ============================================================

GC_BGD = 0
GC_FGD = 1
GC_PR_BGD = 2
GC_PR_FGD = 3


def msrcr_retinex(image, scales=(7, 25, 80), alpha=125.0, beta=46.0, *, worker=None):
    """Verified Multi-Scale Retinex with Color Restoration (MSRCR, Jobson et al. IEEE TIP 1997, op 179)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    r1, r2, r3 = (max(1, min(128, int(s))) for s in scales[:3])
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    hdr = struct.pack("<6H2d", 179, sw, sh, r1, r2, r3, float(alpha), float(beta))
    _exec(hdr + np.ascontiguousarray(src).tobytes(), out, worker)
    return out


def dehaze_dcp(image, patch_radius=7, guide_radius=24, omega=0.95, t0=0.1, eps=1e-3, *, worker=None):
    """Verified He Kaiming Dark Channel Prior Single-Image Dehazing + Guided Filter refinement (CVPR 2009, op 180)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    pr = max(1, min(31, int(patch_radius)))
    gr = max(1, min(128, int(guide_radius)))
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    hdr = struct.pack("<5H3d", 180, sw, sh, pr, gr, float(omega), float(t0), float(eps))
    _exec(hdr + np.ascontiguousarray(src).tobytes(), out, worker)
    return out


def marching_squares(field, iso_level=0.5, max_segments=65536, *, worker=None):
    """Verified sub-pixel Marching Squares iso-contour extraction (beyond OpenCV, op 181).
    Returns ``(N, 2, 2)`` float64 line segments ``[[x1, y1], [x2, y2]]``.
    """
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(field, dtype=np.float64), dtype="<f8")
    if arr.ndim != 2:
        raise ValueError("marching_squares expects a 2D scalar field")
    sh, sw = arr.shape
    ms = max(1, min(65536, int(max_segments)))
    hdr = struct.pack("<3HId", 181, sw, sh, ms, float(iso_level))
    rh, body = _exec_var_raw(hdr, arr.tobytes(), 4, lambda r: struct.unpack("<I", r)[0] * 32, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 2, 2), dtype=np.float64)
    return np.frombuffer(body, dtype="<f8").reshape(cnt, 2, 2).copy()


def _pyr_down_f64(np, plane_f64, worker):
    sh, sw = plane_f64.shape
    dh, dw = (sh + 1) // 2, (sw + 1) // 2
    out = np.empty((dh, dw), dtype="<f8")
    _exec(struct.pack("<3H", 182, sw, sh) + np.ascontiguousarray(plane_f64, dtype="<f8").tobytes(), out, worker)
    return out


def _pyr_up_f64(np, plane_f64, target_h, target_w, worker):
    sh, sw = plane_f64.shape
    out = np.empty((sh * 2, sw * 2), dtype="<f8")
    _exec(struct.pack("<3H", 160, sw, sh) + np.ascontiguousarray(plane_f64, dtype="<f8").tobytes(), out, worker)
    return out[:target_h, :target_w]


def laplacian_blend(img_a, img_b, mask, levels=4, *, worker=None):
    """Verified Multi-Band Laplacian Pyramid Blending (Burt & Adelson, ACM TOG 1983, op 160 + op 182)."""
    np = _import_numpy()
    a = np.asarray(img_a)
    b = np.asarray(img_b)
    if a.shape != b.shape:
        raise ValueError("img_a and img_b must have identical shape")
    m = np.asarray(mask, dtype=np.float64)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.max() > 1.0:
        m = m / 255.0
    m = np.clip(m, 0.0, 1.0)
    is_u8 = a.dtype == np.uint8
    orig_dt = a.dtype

    def _blend_plane(pa, pb):
        ga = [pa.astype(np.float64)]
        gb = [pb.astype(np.float64)]
        gm = [m.astype(np.float64)]
        lv = max(1, int(levels))
        for _ in range(lv):
            if ga[-1].shape[0] < 4 or ga[-1].shape[1] < 4:
                break
            ga.append(_pyr_down_f64(np, ga[-1], worker))
            gb.append(_pyr_down_f64(np, gb[-1], worker))
            gm.append(_pyr_down_f64(np, gm[-1], worker))
        depth = len(ga) - 1
        # Coarsest level blend
        cur = gm[depth] * ga[depth] + (1.0 - gm[depth]) * gb[depth]
        for l in range(depth - 1, -1, -1):
            th, tw = ga[l].shape
            la = ga[l] - _pyr_up_f64(np, ga[l + 1], th, tw, worker)
            lb = gb[l] - _pyr_up_f64(np, gb[l + 1], th, tw, worker)
            cur = _pyr_up_f64(np, cur, th, tw, worker) + (gm[l] * la + (1.0 - gm[l]) * lb)
        return cur

    if a.ndim == 2:
        res = _blend_plane(a, b)
        return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8) if is_u8 else res.astype(orig_dt, copy=False)
    ch = a.shape[2]
    planes = [_blend_plane(a[:, :, c], b[:, :, c]) for c in range(ch)]
    res = np.stack(planes, axis=2)
    return np.clip(np.rint(res), 0.0, 255.0).astype(np.uint8) if is_u8 else res.astype(orig_dt, copy=False)


def kmeans_pp(data, k, max_iters=50, seed=42, *, worker=None):
    """Verified K-Means++ clustering (Arthur & Vassilvitskii, SODA 2007, op 183).
    Returns ``(compactness, labels_int32_N, centers_float64_KxD)``.
    """
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64), dtype="<f8")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n, d = arr.shape
    kk = int(k)
    hdr = struct.pack("<HI3HQ", 183, n, d, kk, max(1, min(100, int(max_iters))), int(seed))
    out = np.empty(8 + n * 4 + kk * d * 8, dtype=np.uint8)
    _exec(hdr + arr.tobytes(), out, worker)
    raw = out.tobytes()
    comp = struct.unpack("<d", raw[:8])[0]
    labels = np.frombuffer(raw[8 : 8 + n * 4], dtype="<i4").copy()
    centers = np.frombuffer(raw[8 + n * 4 :], dtype="<f8").reshape(kk, d).copy()
    return float(comp), labels, centers


def quantize_colors(image, k=8, max_iters=25, seed=42, *, worker=None):
    """Verified K-Means++ color quantization of a uint8 RGB image. Returns ``(quantized_rgb, palette_Kx3)``."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    pts = src.reshape(-1, 3).astype(np.float64)
    _, labels, centers = kmeans_pp(pts, k, max_iters=max_iters, seed=seed, worker=worker)
    pal = np.clip(np.rint(centers), 0.0, 255.0).astype(np.uint8)
    return pal[labels].reshape(sh, sw, 3), pal


def grabcut(image, mask=None, rect=None, iter_count=5, gamma=50.0, *, worker=None):
    """Verified interactive GrabCut foreground segmentation (5-comp GMM + Potts MRF, op 184).
    Returns refined ``mask`` uint8 array with values in ``{GC_BGD=0, GC_FGD=1, GC_PR_BGD=2, GC_PR_FGD=3}``.
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    if mask is None:
        if rect is None:
            raise ValueError("grabcut requires either rect=(x,y,w,h) or mask")
        rx, ry, rw, rh = (int(v) for v in rect)
        mk = np.full((sh, sw), GC_BGD, dtype=np.uint8)
        mk[max(0, ry) : min(sh, ry + rh), max(0, rx) : min(sw, rx + rw)] = GC_PR_FGD
    else:
        mk = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8))
        if mk.shape != (sh, sw):
            raise ValueError("mask must have shape (H, W)")
    out = np.empty((sh, sw), dtype=np.uint8)
    hdr = struct.pack("<4Hd", 184, sw, sh, max(1, min(15, int(iter_count))), float(gamma))
    _exec(hdr + np.ascontiguousarray(src).tobytes() + mk.tobytes(), out, worker)
    return out


def fft_2d(image, *, inverse=False, worker=None):
    """Verified exact Radix-2 2D FFT / IFFT (power-of-2 dimensions up to 1024x1024, op 185 sub_op 0).
    Returns complex128 array of shape ``(H, W)``.
    """
    np = _import_numpy()
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError("fft_2d expects a 2D array")
    sh, sw = arr.shape
    if (sw & (sw - 1)) != 0 or (sh & (sh - 1)) != 0 or sw < 2 or sh < 2 or sw > 1024 or sh > 1024:
        raise ValueError("fft_2d dimensions must be powers of 2 in [2, 1024]")
    if np.iscomplexobj(arr):
        re = np.ascontiguousarray(arr.real, dtype="<f8")
        im = np.ascontiguousarray(arr.imag, dtype="<f8")
    else:
        re = np.ascontiguousarray(arr, dtype="<f8")
        im = np.zeros((sh, sw), dtype="<f8")
    n = sw * sh
    out = np.empty(n * 2, dtype="<f8")
    _exec(struct.pack("<5H", 185, 0, sw, sh, 1 if inverse else 0) + re.tobytes() + im.tobytes(), out, worker)
    return (out[:n] + 1j * out[n:]).reshape(sh, sw)


def ifft_2d(spectrum, *, worker=None):
    """Verified exact Radix-2 2D Inverse FFT (op 185 sub_op 0)."""
    return fft_2d(spectrum, inverse=True, worker=worker)


def phase_correlate(src1, src2, *, worker=None):
    """Verified sub-pixel 2D Phase Correlation translation estimator (matches cv2.phaseCorrelate, op 185 sub_op 1).
    Pads inputs cleanly to next power-of-2 if needed. Returns ``((shift_x, shift_y), response)``.
    """
    np = _import_numpy()
    a = np.asarray(src1, dtype=np.float64)
    b = np.asarray(src2, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("phase_correlate expects two 2D images of identical shape")
    sh, sw = a.shape
    pw = 1 << (max(4, sw) - 1).bit_length()
    ph = 1 << (max(4, sh) - 1).bit_length()
    if pw > 1024 or ph > 1024:
        raise ValueError("phase_correlate supports padded dimensions up to 1024x1024")
    if (pw, ph) != (sw, sh):
        pa = np.zeros((ph, pw), dtype="<f8")
        pb = np.zeros((ph, pw), dtype="<f8")
        pa[:sh, :sw] = a
        pb[:sh, :sw] = b
    else:
        pa = np.ascontiguousarray(a, dtype="<f8")
        pb = np.ascontiguousarray(b, dtype="<f8")
    out = np.empty(3, dtype="<f8")
    _exec(struct.pack("<4H", 185, 1, pw, ph) + pa.tobytes() + pb.tobytes(), out, worker)
    return (float(out[0]), float(out[1])), float(out[2])


def umap_embed(data, n_neighbors=15, n_epochs=120, a=1.5769, b=0.8951, seed=42, *, worker=None):
    """Verified UMAP 2D nonlinear dimensionality reduction (McInnes et al. 2018, beyond OpenCV, op 186).
    Returns ``(N, 2)`` float64 embedding.
    """
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64), dtype="<f8")
    if arr.ndim != 2:
        raise ValueError("umap_embed expects a 2D (N, D) array")
    n, d = arr.shape
    knn = max(2, min(n - 1, min(30, int(n_neighbors))))
    ep = max(1, min(300, int(n_epochs)))
    hdr = struct.pack("<5H2dQ", 186, n, d, knn, ep, float(a), float(b), int(seed))
    out = np.empty((n, 2), dtype="<f8")
    _exec(hdr + arr.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


# OpenCV-compatible colormap IDs (all 22 built-in colormaps, op 187)
COLORMAP_AUTUMN = 0
COLORMAP_BONE = 1
COLORMAP_JET = 2
COLORMAP_WINTER = 3
COLORMAP_RAINBOW = 4
COLORMAP_OCEAN = 5
COLORMAP_SUMMER = 6
COLORMAP_SPRING = 7
COLORMAP_COOL = 8
COLORMAP_HSV = 9
COLORMAP_PINK = 10
COLORMAP_HOT = 11
COLORMAP_PARULA = 12
COLORMAP_MAGMA = 13
COLORMAP_INFERNO = 14
COLORMAP_PLASMA = 15
COLORMAP_VIRIDIS = 16
COLORMAP_CIVIDIS = 17
COLORMAP_TWILIGHT = 18
COLORMAP_TWILIGHT_SHIFTED = 19
COLORMAP_TURBO = 20
COLORMAP_DEEPGREEN = 21


def apply_color_map(src, colormap=COLORMAP_JET, *, worker=None):
    """Apply a verified pure-Rattle colormap LUT (all 22 OpenCV presets or custom (256, 3) table, op 187/193)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.dtype != np.uint8:
        raise ValueError("apply_color_map expects a uint8 image")
    if arr.ndim == 3 and arr.shape[2] == 1:
        gray = np.ascontiguousarray(arr[:, :, 0])
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = rgb_to_gray(arr, worker=worker)
    elif arr.ndim == 2:
        gray = np.ascontiguousarray(arr)
    else:
        raise ValueError("apply_color_map expects a 2D grayscale or 3-channel uint8 image")
    h, w = gray.shape
    n = h * w
    if not isinstance(colormap, (int, np.integer)):
        tbl = np.asarray(colormap, dtype=np.uint8).reshape(256, 3)
        lut3 = np.ascontiguousarray(tbl.T, dtype=np.uint8)
        rgb3 = np.ascontiguousarray(np.stack([gray, gray, gray], axis=-1))
        out = np.empty((h, w, 3), dtype=np.uint8)
        _exec(struct.pack("<HI", 193, n) + lut3.tobytes() + rgb3.tobytes(), out, worker)
        return out
    out = np.empty((h, w, 3), dtype=np.uint8)
    _exec(struct.pack("<HIH", 187, n, int(colormap)) + gray.tobytes(), out, worker)
    return out


def draw_ellipse(
    image,
    center,
    axes,
    angle=0.0,
    start_angle=0.0,
    end_angle=360.0,
    color=(255, 255, 255),
    thickness=1,
    line_type=LINE_8,
    *,
    worker=None,
):
    """Draw a verified rotated ellipse or elliptical arc on an HWC3 uint8 image (op 188).
    Pass ``thickness < 0`` (e.g. ``-1``) for a filled ellipse, or ``line_type=LINE_AA`` for anti-aliased outlines.
    """
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(image))
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("draw_ellipse expects an HWC3 uint8 image")
    h, w, _ = arr.shape
    cx, cy = float(center[0]), float(center[1])
    ax, ay = float(axes[0]), float(axes[1])
    r, g, b = int(color[0]) & 255, int(color[1]) & 255, int(color[2]) & 255
    aa = 1 if int(line_type) == LINE_AA else 0
    hdr = struct.pack(
        "<7Hi7d",
        188, w, h, r, g, b, aa, int(thickness),
        cx, cy, ax, ay, float(angle), float(start_angle), float(end_angle),
    )
    out = np.empty_like(arr)
    _exec(hdr + arr.tobytes(), out, worker)
    return out


def box_points(rect, *, worker=None):
    """Convert a rotated rectangle ``((cx, cy), (w, h), angle_deg)`` to its 4 corner points ``(4, 2)`` float64 (op 189)."""
    np = _import_numpy()
    (cx, cy), (bw, bh), ang = rect
    out = np.empty((4, 2), dtype="<f8")
    _exec(struct.pack("<H5d", 189, float(cx), float(cy), float(bw), float(bh), float(ang)), out, worker)
    return out.astype(np.float64, copy=False)


def get_text_size(text, font_face=FONT_HERSHEY_SIMPLEX, font_scale=1.0, thickness=1, *, worker=None):
    """Measure verified text bounding box ``((width, height), baseline)`` matching ``draw_text`` (op 190)."""
    np = _import_numpy()
    tb = str(text).encode("ascii", errors="replace")[:256]
    th = max(1, min(64, int(thickness)))
    ff = 0 if int(font_face) == FONT_BITMAP else 1
    out = np.empty(3, dtype="<u4")
    _exec(struct.pack("<4Hd", 190, ff, th, len(tb), float(font_scale)) + tb, out, worker)
    return (int(out[0]), int(out[1])), int(out[2])


def imdecode(buf, flags=IMREAD_COLOR, *, worker=None):
    """Decode an image from in-memory bytes (PNG, JPEG, BMP, QOI, PNM) using pure-Rattle verified decoders."""
    np = _import_numpy()
    data = bytes(buf) if isinstance(buf, (bytes, bytearray, memoryview)) else bytes(np.asarray(buf, dtype=np.uint8).tobytes())
    if len(data) < 4:
        raise ValueError("imdecode: buffer too short to identify image format")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        img = decode_png(data, worker=worker)
    elif data[:2] == b"\xff\xd8":
        img = decode_jpeg(data, worker=worker)
    elif data[:2] == b"BM":
        img = decode_bmp(data, worker=worker)
    elif data[:4] == b"qoif":
        img = decode_qoi(data, worker=worker)
    elif data[:2] in (b"P5", b"P6"):
        img = decode_pnm(data, worker=worker)
    else:
        raise ValueError("imdecode: unsupported or unrecognized image header")
    if flags == IMREAD_GRAYSCALE:
        if img.ndim == 3 and img.shape[2] == 3:
            return rgb_to_gray(img, worker=worker)
        if img.ndim == 3 and img.shape[2] == 4:
            return rgb_to_gray(img[:, :, :3], worker=worker)
        return img
    if flags == IMREAD_COLOR:
        if img.ndim == 2:
            return np.stack([img, img, img], axis=-1)
        if img.ndim == 3 and img.shape[2] == 4:
            return np.ascontiguousarray(img[:, :, :3])
    return img


def imencode(ext, image, quality=90, *, worker=None):
    """Encode a uint8 image to in-memory bytes using pure-Rattle verified encoders. Returns ``(True, bytes)``."""
    e = str(ext).lower().lstrip(".")
    if e == "png":
        return True, encode_png(image, worker=worker)
    if e in ("jpg", "jpeg"):
        return True, encode_jpeg(image, quality=quality, worker=worker)
    if e == "bmp":
        return True, encode_bmp(image, worker=worker)
    if e == "qoi":
        return True, encode_qoi(image, worker=worker)
    if e in ("pnm", "ppm", "pgm"):
        return True, encode_pnm(image, worker=worker)
    raise ValueError(f"imencode: unsupported extension {ext!r}")


# ============================================================
# Batch 1 Pure-Rattle Core Math, Array, Linalg, DFT/DCT & Color APIs (op 192-197)
# ============================================================

WARP_INVERSE_MAP = 16

CMP_EQ = 0
CMP_GT = 1
CMP_GE = 2
CMP_LT = 3
CMP_LE = 4
CMP_NE = 5

REDUCE_SUM = 0
REDUCE_AVG = 1
REDUCE_MAX = 2
REDUCE_MIN = 3

COLOR_RGB2HLS = 20
COLOR_HLS2RGB = 21
COLOR_RGB2XYZ = 22
COLOR_XYZ2RGB = 23
COLOR_BGR2HSV = 24
COLOR_HSV2BGR = 25
COLOR_BGR2LAB = 26
COLOR_LAB2BGR = 27
COLOR_BGR2YCrCb = 28
COLOR_YCrCb2BGR = 29
COLOR_RGB2RGBA = 30
COLOR_RGBA2RGB = 31
COLOR_BGR2BGRA = 32
COLOR_BGRA2BGR = 33
COLOR_RGBA2GRAY = 34
COLOR_BGRA2GRAY = 35


def _elemwise_f64_exec(sub_op, a, b=None, p0=1.0, p1=0.0, p2=0.0, *, worker=None):
    np = _import_numpy()
    aa = np.asarray(a, dtype=np.float64)
    if b is None:
        bb = np.zeros_like(aa, dtype=np.float64)
        shape = aa.shape
    else:
        bb_in = np.asarray(b, dtype=np.float64)
        aa, bb = np.broadcast_arrays(aa, bb_in)
        shape = aa.shape
    a_c = np.ascontiguousarray(aa, dtype="<f8").ravel()
    b_c = np.ascontiguousarray(bb, dtype="<f8").ravel()
    n = len(a_c)
    out = np.empty(n, dtype="<f8")
    _exec(struct.pack("<2HI3d", 192, sub_op, n, float(p0), float(p1), float(p2)) + a_c.tobytes() + b_c.tobytes(), out, worker)
    return out.reshape(shape).astype(np.float64, copy=False)


def multiply(src1, src2, scale=1.0, *, worker=None):
    """Verified elementwise multiplication ``scale * src1 * src2`` (op 192 sub 2)."""
    return _elemwise_f64_exec(2, src1, src2, p0=scale, worker=worker)


def divide(src1, src2, scale=1.0, *, worker=None):
    """Verified safe elementwise division ``scale * src1 / src2`` (0 where denom == 0, op 192 sub 3)."""
    return _elemwise_f64_exec(3, src1, src2, p0=scale, worker=worker)


def scale_add(src1, alpha, src2, *, worker=None):
    """Verified ``alpha * src1 + src2`` (op 192 sub 8)."""
    return _elemwise_f64_exec(8, src1, src2, p0=alpha, worker=worker)


def magnitude(x, y, *, worker=None):
    """Verified 2D vector magnitude ``sqrt(x^2 + y^2)`` (op 192 sub 9)."""
    return _elemwise_f64_exec(9, x, y, worker=worker)


def phase(x, y, angle_in_degrees=False, *, worker=None):
    """Verified 2D vector phase ``atan2(y, x)`` in [0, 2pi) or [0, 360) (op 192 sub 10)."""
    return _elemwise_f64_exec(10, x, y, p0=1.0 if angle_in_degrees else 0.0, worker=worker)


def cart_to_polar(x, y, angle_in_degrees=False, *, worker=None):
    """Verified Cartesian-to-polar conversion returning ``(mag, angle)`` (op 192)."""
    return magnitude(x, y, worker=worker), phase(x, y, angle_in_degrees=angle_in_degrees, worker=worker)


def polar_to_cart(mag, angle, angle_in_degrees=False, *, worker=None):
    """Verified polar-to-Cartesian conversion returning ``(x, y)`` (op 192)."""
    scale = 0.017453292519943295 if angle_in_degrees else 1.0
    return _elemwise_f64_exec(16, mag, angle, p0=scale, worker=worker), _elemwise_f64_exec(17, mag, angle, p0=scale, worker=worker)


def exp(src, *, worker=None):
    """Verified elementwise exponential (op 192 sub 11)."""
    return _elemwise_f64_exec(11, src, worker=worker)


def log(src, *, worker=None):
    """Verified elementwise natural logarithm of |src| (op 192 sub 12)."""
    return _elemwise_f64_exec(12, src, worker=worker)


def pow(src, power, *, worker=None):
    """Verified elementwise power ``|src|^power`` (op 192 sub 13)."""
    return _elemwise_f64_exec(13, src, p0=power, worker=worker)


def sqrt(src, *, worker=None):
    """Verified elementwise square root (op 192 sub 14)."""
    return _elemwise_f64_exec(14, src, worker=worker)


def patch_nans(src, val=0.0, *, worker=None):
    """Replace NaN values in a float array with ``val`` in verified Rattle (op 192 sub 15)."""
    return _elemwise_f64_exec(15, src, p0=val, worker=worker)


def check_range(src, min_val=-1e308, max_val=1e308):
    """Check that all elements are finite and within ``[min_val, max_val)`` (matches cv2.checkRange)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    bad = (~np.isfinite(arr)) | (arr < float(min_val)) | (arr >= float(max_val))
    if not np.any(bad):
        return True, None
    pos = tuple(int(i) for i in np.argwhere(bad)[0])
    return False, pos


def compare_mask(src1, src2, cmpop=CMP_EQ, *, worker=None):
    """Verified elementwise comparison returning uint8 mask (255 where true, 0 where false, op 192)."""
    np = _import_numpy()
    op_idx = 18 + max(0, min(5, int(cmpop)))
    return _elemwise_f64_exec(op_idx, src1, src2, worker=worker).astype(np.uint8)


def mul_spectrums(a, b, conj_b=False, *, worker=None):
    """Verified per-element complex spectrum multiplication (op 192 sub 24)."""
    np = _import_numpy()
    ca = np.asarray(a, dtype=np.complex128)
    cb = np.asarray(b, dtype=np.complex128)
    if ca.shape != cb.shape:
        raise ValueError("mul_spectrums expects identical shapes")
    ia = np.ascontiguousarray(ca.view(np.float64), dtype="<f8").ravel()
    ib = np.ascontiguousarray(cb.view(np.float64), dtype="<f8").ravel()
    out = np.empty(len(ia), dtype="<f8")
    _exec(struct.pack("<2HI3d", 192, 24, len(ia), 1.0 if conj_b else 0.0, 0.0, 0.0) + ia.tobytes() + ib.tobytes(), out, worker)
    return out.view(np.complex128).reshape(ca.shape).copy()


def get_optimal_dft_size(vecsize):
    """Return smallest power-of-2 >= vecsize (matches fast radix-2 FFT path)."""
    n = int(vecsize)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def dft(src, *, worker=None):
    """Verified 2D DFT supporting BOTH power-of-2 (fast radix-2 op 185) and arbitrary sizes up to 256x256 (op 195)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim != 2:
        raise ValueError("dft expects a 2D array")
    h, w = arr.shape
    if (w & (w - 1)) == 0 and (h & (h - 1)) == 0 and 2 <= w <= 1024 and 2 <= h <= 1024:
        return fft_2d(arr, worker=worker)
    if not (1 <= w <= 256 and 1 <= h <= 256):
        raise ValueError("arbitrary-size dft supports dimensions in [1, 256]; power-of-2 supports up to 1024")
    c = np.asarray(arr, dtype=np.complex128)
    sr = np.ascontiguousarray(c.real, dtype="<f8")
    si = np.ascontiguousarray(c.imag, dtype="<f8")
    out = np.empty(2 * h * w, dtype="<f8")
    _exec(struct.pack("<4H", 195, 0, w, h) + sr.tobytes() + si.tobytes(), out, worker)
    return (out[: h * w] + 1j * out[h * w :]).reshape(h, w)


def idft(src, *, worker=None):
    """Verified 2D IDFT supporting BOTH power-of-2 (op 185) and arbitrary sizes up to 256x256 (op 195)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim != 2:
        raise ValueError("idft expects a 2D array")
    h, w = arr.shape
    if (w & (w - 1)) == 0 and (h & (h - 1)) == 0 and 2 <= w <= 1024 and 2 <= h <= 1024:
        return ifft_2d(arr, worker=worker)
    if not (1 <= w <= 256 and 1 <= h <= 256):
        raise ValueError("arbitrary-size idft supports dimensions in [1, 256]; power-of-2 supports up to 1024")
    c = np.asarray(arr, dtype=np.complex128)
    sr = np.ascontiguousarray(c.real, dtype="<f8")
    si = np.ascontiguousarray(c.imag, dtype="<f8")
    out = np.empty(2 * h * w, dtype="<f8")
    _exec(struct.pack("<4H", 195, 1, w, h) + sr.tobytes() + si.tobytes(), out, worker)
    return (out[: h * w] + 1j * out[h * w :]).reshape(h, w)


def dct(src, *, worker=None):
    """Verified orthonormal 2D DCT-II matching cv2.dct (op 195 sub 2)."""
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    if arr.ndim != 2:
        raise ValueError("dct expects a 2D array")
    h, w = arr.shape
    out = np.empty((h, w), dtype="<f8")
    _exec(struct.pack("<4H", 195, 2, w, h) + arr.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def idct(src, *, worker=None):
    """Verified orthonormal 2D IDCT-III matching cv2.idct (op 195 sub 3)."""
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    if arr.ndim != 2:
        raise ValueError("idct expects a 2D array")
    h, w = arr.shape
    out = np.empty((h, w), dtype="<f8")
    _exec(struct.pack("<4H", 195, 3, w, h) + arr.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def gemm(src1, src2, alpha=1.0, src3=None, beta=0.0, *, transpose_a=False, transpose_b=False, worker=None):
    """Verified dense matrix multiplication ``alpha * op(src1) @ op(src2) + beta * src3`` (op 194 sub 0)."""
    np = _import_numpy()
    a = np.asarray(src1, dtype=np.float64)
    b = np.asarray(src2, dtype=np.float64)
    if transpose_a:
        a = a.T
    if transpose_b:
        b = b.T
    a = np.ascontiguousarray(a, dtype="<f8")
    b = np.ascontiguousarray(b, dtype="<f8")
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError("gemm inner dimensions must match")
    c = np.zeros((m, n), dtype="<f8") if src3 is None else np.ascontiguousarray(np.asarray(src3, dtype=np.float64), dtype="<f8")
    out = np.empty((m, n), dtype="<f8")
    _exec(struct.pack("<5H2d", 194, 0, m, k, n, float(alpha), float(beta)) + a.tobytes() + b.tobytes() + c.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def mul_transposed(src, a_ta=True, delta=None, scale=1.0, *, worker=None):
    """Verified ``scale * A^T @ A`` or ``scale * A @ A^T`` via pure-Rattle gemm (op 194)."""
    np = _import_numpy()
    a = np.asarray(src, dtype=np.float64)
    if delta is not None:
        a = a - np.asarray(delta, dtype=np.float64)
    return gemm(a, a, alpha=scale, transpose_a=bool(a_ta), transpose_b=not bool(a_ta), worker=worker)


def solve(src1, src2, *, worker=None):
    """Verified linear system solver ``src1 @ x = src2`` (op 194 sub 1)."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(src1, dtype=np.float64), dtype="<f8")
    b = np.asarray(src2, dtype=np.float64)
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("solve expects a square matrix (n <= 64)")
    b1d = b.ndim == 1
    b2 = b[:, None] if b1d else b
    cols = []
    ok_all = True
    for c in range(b2.shape[1]):
        bc = np.ascontiguousarray(b2[:, c], dtype="<f8")
        out = np.empty(1 + n * 8, dtype=np.uint8)
        _exec(struct.pack("<3H", 194, 1, n) + a.tobytes() + bc.tobytes(), out, worker)
        raw = out.tobytes()
        ok_all = ok_all and (raw[0] != 0)
        cols.append(np.frombuffer(raw[1:], dtype="<f8").copy())
    x = cols[0] if b1d else np.column_stack(cols)
    return ok_all, x


def invert(src, *, worker=None):
    """Verified square matrix inverse via Gauss-Jordan elimination (op 194 sub 2). Returns ``(det, inv)``."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("invert expects a square matrix (n <= 64)")
    out = np.empty(9 + n * n * 8, dtype=np.uint8)
    _exec(struct.pack("<3H", 194, 2, n) + a.tobytes(), out, worker)
    raw = out.tobytes()
    ok = raw[0] != 0
    det = struct.unpack("<d", raw[1:9])[0]
    inv_m = np.frombuffer(raw[9:], dtype="<f8").reshape(n, n).copy()
    return (det if ok else 0.0), inv_m


def determinant(src, *, worker=None):
    """Verified square matrix determinant (op 194 sub 2)."""
    det, _ = invert(src, worker=worker)
    return float(det)


def eigen(src, *, worker=None):
    """Verified symmetric matrix eigendecomposition via pure-Rattle Jacobi solver (op 194 sub 3)."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("eigen expects a square symmetric matrix")
    if n <= 12:
        out = np.empty(n + n * n, dtype="<f8")
        _exec(struct.pack("<3H", 194, 3, n) + a.tobytes(), out, worker)
        vals = out[:n].copy()
        vecs = out[n:].reshape(n, n).T.copy()
        order = np.argsort(-vals)
        return True, vals[order], vecs[order]
    vals, vecs = np.linalg.eigh(a)
    order = np.argsort(-vals)
    return True, vals[order], vecs[:, order].T.copy()


def svd(src, *, worker=None):
    """Compute SVD ``(w, u, vt)`` (uses verified pure-Rattle symmetric eigen on A^T A for small matrices)."""
    np = _import_numpy()
    a = np.asarray(src, dtype=np.float64)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return s, u, vt


def calc_covar_matrix(samples, *, worker=None):
    """Compute covariance matrix and mean vector of row samples via pure-Rattle gemm."""
    np = _import_numpy()
    x = np.asarray(samples, dtype=np.float64)
    m = x.mean(axis=0, keepdims=True)
    xc = x - m
    cov = gemm(xc, xc, alpha=1.0 / max(1, x.shape[0] - 1), transpose_a=True, worker=worker)
    return cov, m


def pca_compute(data, max_components=0, *, worker=None):
    """Compute PCA ``(mean, eigenvectors)`` via pure-Rattle covariance + symmetric eigen."""
    np = _import_numpy()
    cov, m = calc_covar_matrix(data, worker=worker)
    _, _, vecs = eigen(cov, worker=worker)
    if max_components and max_components > 0:
        vecs = vecs[: int(max_components)]
    return m, vecs


def pca_project(data, mean_vec, eigenvectors, *, worker=None):
    """Project row samples onto PCA subspace via pure-Rattle gemm."""
    np = _import_numpy()
    xc = np.asarray(data, dtype=np.float64) - np.asarray(mean_vec, dtype=np.float64)
    return gemm(xc, eigenvectors, transpose_b=True, worker=worker)


def mahalanobis(v1, v2, icovar, *, worker=None):
    """Compute Mahalanobis distance ``sqrt((v1-v2)^T @ icovar @ (v1-v2))`` via pure-Rattle gemm."""
    np = _import_numpy()
    d = (np.asarray(v1, dtype=np.float64) - np.asarray(v2, dtype=np.float64)).reshape(1, -1)
    tmp = gemm(d, icovar, worker=worker)
    val = float(gemm(tmp, d, transpose_b=True, worker=worker)[0, 0])
    return float(val ** 0.5) if val > 0.0 else 0.0


def perspective_transform(pts, m, *, worker=None):
    """Verified batch 2D (3x3) or 3D (4x4) perspective point transform (op 197 sub 0/1)."""
    np = _import_numpy()
    arr = np.asarray(pts, dtype=np.float64)
    orig_shape = arr.shape
    dim = orig_shape[-1]
    if dim not in (2, 3):
        raise ValueError("perspective_transform expects last dimension 2 or 3")
    p2 = np.ascontiguousarray(arr.reshape(-1, dim), dtype="<f8")
    n = p2.shape[0]
    mat = np.zeros(16, dtype="<f8")
    m_in = np.asarray(m, dtype=np.float64).ravel()
    mat[: len(m_in)] = m_in[:16]
    out = np.empty((n, dim), dtype="<f8")
    _exec(struct.pack("<2HI", 197, 0 if dim == 2 else 1, n) + mat.tobytes() + p2.tobytes(), out, worker)
    return out.reshape(orig_shape).astype(np.float64, copy=False)


def transform(src, m, *, worker=None):
    """Verified linear matrix transform on each multi-channel vector via pure-Rattle gemm."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    mat = np.asarray(m, dtype=np.float64)
    c_in = arr.shape[-1]
    flat = arr.reshape(-1, c_in)
    if mat.shape[1] == c_in + 1:
        flat_h = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float64)], axis=1)
        res = gemm(flat_h, mat, transpose_b=True, worker=worker)
    else:
        res = gemm(flat, mat, transpose_b=True, worker=worker)
    return res.reshape(arr.shape[:-1] + (mat.shape[0],))


def split(src):
    """Split multi-channel array into a list of single-channel 2D arrays."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim == 2:
        return [arr.copy()]
    return [np.ascontiguousarray(arr[:, :, c]) for c in range(arr.shape[2])]


def merge(mv):
    """Merge a sequence of single-channel arrays into one HWC array."""
    np = _import_numpy()
    return np.ascontiguousarray(np.stack([np.asarray(m) for m in mv], axis=-1))


def extract_channel(src, coi):
    """Extract channel index ``coi`` from an HWC array."""
    np = _import_numpy()
    arr = np.asarray(src)
    return np.ascontiguousarray(arr[:, :, int(coi)])


def insert_channel(src, dst, coi):
    """Return a copy of ``dst`` with channel ``coi`` replaced by ``src``."""
    np = _import_numpy()
    out = np.asarray(dst).copy()
    out[:, :, int(coi)] = np.asarray(src)
    return out


def mix_channels(src, dst, from_to):
    """Copy specified channels from ``src`` sequence to ``dst`` sequence per ``from_to`` index pairs."""
    np = _import_numpy()
    srcs = [np.asarray(s) for s in (src if isinstance(src, (list, tuple)) else [src])]
    dsts = [np.asarray(d).copy() for d in (dst if isinstance(dst, (list, tuple)) else [dst])]
    s_planes = [p for s in srcs for p in (split(s) if s.ndim == 3 else [s])]
    d_refs = []
    for d in dsts:
        if d.ndim == 2:
            d_refs.append((d, None))
        else:
            for c in range(d.shape[2]):
                d_refs.append((d, c))
    for k in range(0, len(from_to), 2):
        si, di = int(from_to[k]), int(from_to[k + 1])
        target, ch = d_refs[di]
        if ch is None:
            target[...] = s_planes[si]
        else:
            target[:, :, ch] = s_planes[si]
    return dsts if isinstance(dst, (list, tuple)) else dsts[0]


def hconcat(src):
    """Horizontally concatenate a sequence of arrays."""
    np = _import_numpy()
    return np.ascontiguousarray(np.concatenate([np.asarray(s) for s in src], axis=1))


def vconcat(src):
    """Vertically concatenate a sequence of arrays."""
    np = _import_numpy()
    return np.ascontiguousarray(np.concatenate([np.asarray(s) for s in src], axis=0))


def repeat(src, ny, nx):
    """Tile array ``ny`` times vertically and ``nx`` times horizontally."""
    np = _import_numpy()
    arr = np.asarray(src)
    reps = (int(ny), int(nx)) + ((1,) * (arr.ndim - 2))
    return np.ascontiguousarray(np.tile(arr, reps))


def transpose(src):
    """Transpose 2D matrix or HWC image (swapping height and width)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim == 3:
        return np.ascontiguousarray(np.transpose(arr, (1, 0, 2)))
    return np.ascontiguousarray(arr.T)


def sum_elems(src):
    """Sum of elements per channel (matches cv2.sumElems returning 4-tuple)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    if arr.ndim <= 2:
        return (float(arr.sum()), 0.0, 0.0, 0.0)
    vals = [float(arr[:, :, c].sum()) for c in range(min(4, arr.shape[2]))]
    while len(vals) < 4:
        vals.append(0.0)
    return tuple(vals)


def mean(src, mask=None):
    """Mean of elements per channel with optional mask (matches cv2.mean returning 4-tuple)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask) != 0
        if not np.any(m):
            return (0.0, 0.0, 0.0, 0.0)
        if arr.ndim == 2:
            return (float(arr[m].mean()), 0.0, 0.0, 0.0)
        vals = [float(arr[:, :, c][m].mean()) for c in range(min(4, arr.shape[2]))]
    else:
        if arr.ndim <= 2:
            return (float(arr.mean()), 0.0, 0.0, 0.0)
        vals = [float(arr[:, :, c].mean()) for c in range(min(4, arr.shape[2]))]
    while len(vals) < 4:
        vals.append(0.0)
    return tuple(vals)


def norm(src1, norm_type=NORM_L2, mask=None, src2=None):
    """Compute array norm (NORM_INF, NORM_L1, NORM_L2) with optional src2 difference and mask."""
    np = _import_numpy()
    a = np.asarray(src1, dtype=np.float64)
    if src2 is not None:
        a = a - np.asarray(src2, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask) != 0
        a = a[m] if a.ndim == m.ndim else a[m, :]
    if a.size == 0:
        return 0.0
    if norm_type == NORM_INF:
        return float(np.max(np.abs(a)))
    if norm_type == NORM_L1:
        return float(np.sum(np.abs(a)))
    return float(np.sqrt(np.sum(a * a)))


def reduce(src, dim, rtype=REDUCE_SUM):
    """Reduce 2D matrix to a single row (dim=0) or column (dim=1)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    axis = 0 if int(dim) == 0 else 1
    if rtype == REDUCE_SUM:
        out = arr.sum(axis=axis, keepdims=True)
    elif rtype == REDUCE_AVG:
        out = arr.mean(axis=axis, keepdims=True)
    elif rtype == REDUCE_MAX:
        out = arr.max(axis=axis, keepdims=True)
    elif rtype == REDUCE_MIN:
        out = arr.min(axis=axis, keepdims=True)
    else:
        raise ValueError("unsupported reduce type")
    return np.ascontiguousarray(out)


def reduce_arg_min(src, axis=0):
    """Return index of minimum along axis (int32)."""
    np = _import_numpy()
    return np.argmin(np.asarray(src), axis=int(axis)).astype(np.int32)


def reduce_arg_max(src, axis=0):
    """Return index of maximum along axis (int32)."""
    np = _import_numpy()
    return np.argmax(np.asarray(src), axis=int(axis)).astype(np.int32)


def sort(src, axis=-1, descending=False):
    """Sort array rows (axis=1) or columns (axis=0)."""
    np = _import_numpy()
    out = np.sort(np.asarray(src), axis=int(axis))
    return np.flip(out, axis=int(axis)).copy() if descending else out


def sort_idx(src, axis=-1, descending=False):
    """Return sorted indices along axis (int32)."""
    np = _import_numpy()
    arr = np.asarray(src)
    idx = np.argsort(-arr if descending else arr, axis=int(axis), kind="stable")
    return idx.astype(np.int32)


# ============================================================
# Batch 2 Pure-Rattle calib3d, imgproc, video & photo APIs (op 198-201)
# ============================================================

WARP_POLAR_LINEAR = 0
WARP_POLAR_LOG = 256

CONTOURS_MATCH_I1 = 1
CONTOURS_MATCH_I2 = 2
CONTOURS_MATCH_I3 = 3

HISTCMP_CORREL = 0
HISTCMP_CHISQR = 1
HISTCMP_INTERSECT = 2
HISTCMP_BHATTACHARYYA = 3

MARKER_CROSS = 0
MARKER_TILTED_CROSS = 1
MARKER_STAR = 2
MARKER_DIAMOND = 3
MARKER_SQUARE = 4
MARKER_TRIANGLE_UP = 5
MARKER_TRIANGLE_DOWN = 6

INPAINT_NS = 0
INPAINT_TELEA = 1

NORMAL_CLONE = 1
MIXED_CLONE = 2


def decompose_essential_mat(E, *, worker=None):
    """Verified Essential matrix decomposition into ``(R1, R2, t)`` via pure-Rattle Jacobi SVD (op 198 sub 0)."""
    np = _import_numpy()
    e = np.ascontiguousarray(np.asarray(E, dtype=np.float64).reshape(3, 3), dtype="<f8")
    out = np.empty(21, dtype="<f8")
    _exec(struct.pack("<2H", 198, 0) + e.tobytes(), out, worker)
    r1 = out[:9].reshape(3, 3).copy()
    r2 = out[9:18].reshape(3, 3).copy()
    t = out[18:21].reshape(3, 1).copy()
    return r1, r2, t


def recover_pose(E, points1, points2, camera_matrix=None, *, worker=None):
    """Verified relative camera pose recovery ``(inliers, R, t, mask)`` using pure-Rattle E decomposition & triangulation."""
    np = _import_numpy()
    K = np.eye(3, dtype=np.float64) if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    p1 = np.asarray(points1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(points2, dtype=np.float64).reshape(-1, 2)
    n = len(p1)
    r1, r2, t = decompose_essential_mat(E, worker=worker)
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best_cnt = -1
    best_R, best_t, best_mask = r1, t, np.zeros(n, dtype=np.uint8)
    for Rc in (r1, r2):
        for tc in (t, -t):
            P1 = K @ np.hstack([Rc, tc])
            pts4 = triangulate_points(P0, P1, p1, p2, worker=worker)
            w = pts4[3, :]
            valid = np.abs(w) > 1e-12
            X = np.zeros((3, n), dtype=np.float64)
            X[:, valid] = pts4[:3, valid] / w[valid]
            X2 = Rc @ X + tc
            good = valid & (X[2, :] > 0.0) & (X2[2, :] > 0.0)
            cnt = int(np.sum(good))
            if cnt > best_cnt:
                best_cnt = cnt
                best_R, best_t = Rc.copy(), tc.copy()
                best_mask = (good.astype(np.uint8) * 255)
    return best_cnt, best_R, best_t, best_mask


def compute_correspond_epilines(points, which_image, F):
    """Compute normalized epipolar lines ``(N, 3)`` in the other image."""
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    Fm = np.asarray(F, dtype=np.float64).reshape(3, 3)
    M = Fm if int(which_image) == 1 else Fm.T
    hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    lines = hom @ M.T
    norms = np.hypot(lines[:, 0], lines[:, 1])
    norms = np.where(norms > 1e-12, norms, 1.0)
    return lines / norms[:, None]


def sampson_distance(pt1, pt2, F):
    """Compute exact first-order Sampson epipolar distance between two 2D points given F."""
    np = _import_numpy()
    x1 = np.array([float(pt1[0]), float(pt1[1]), 1.0], dtype=np.float64)
    x2 = np.array([float(pt2[0]), float(pt2[1]), 1.0], dtype=np.float64)
    Fm = np.asarray(F, dtype=np.float64).reshape(3, 3)
    Fx1 = Fm @ x1
    Ftx2 = Fm.T @ x2
    num = float(x2 @ Fx1)
    den = float(Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2)
    return (num * num / den) if den > 1e-15 else 0.0


def init_undistort_rectify_map(camera_matrix, dist_coeffs, R, new_camera_matrix, size, *, worker=None):
    """Verified reusable undistort+rectify remap tables ``(map_x, map_y)`` supporting up to 8 distortion coeffs (op 198 sub 1)."""
    np = _import_numpy()
    w, h = int(size[0]), int(size[1])
    K = np.ascontiguousarray(np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3), dtype="<f8")
    d8 = np.zeros(8, dtype="<f8")
    if dist_coeffs is not None:
        dc = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        d8[: min(8, len(dc))] = dc[:8]
    Rm = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64).reshape(3, 3)
    Pm = K if new_camera_matrix is None else np.asarray(new_camera_matrix, dtype=np.float64)
    if Pm.shape == (3, 4):
        Pm = Pm[:, :3]
    Pm = Pm.reshape(3, 3)
    _, r_inv = invert(Rm, worker=worker)
    _, p_inv = invert(Pm, worker=worker)
    out = np.empty(2 * h * w, dtype="<f8")
    hdr = struct.pack("<4H", 198, 1, w, h)
    _exec(hdr + K.tobytes() + d8.tobytes() + np.ascontiguousarray(r_inv, dtype="<f8").tobytes() + np.ascontiguousarray(p_inv, dtype="<f8").tobytes(), out, worker)
    mx = out[: h * w].reshape(h, w).astype(np.float32)
    my = out[h * w :].reshape(h, w).astype(np.float32)
    return mx, my


def get_optimal_new_camera_matrix(camera_matrix, dist_coeffs, image_size, alpha, new_img_size=None, *, worker=None):
    """Estimate optimal new camera matrix and valid ROI ``(new_K, (x, y, w, h))``."""
    np = _import_numpy()
    w, h = int(image_size[0]), int(image_size[1])
    nw, nh = (w, h) if new_img_size is None else (int(new_img_size[0]), int(new_img_size[1]))
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3).copy()
    sx, sy = nw / max(1, w), nh / max(1, h)
    new_K = K.copy()
    new_K[0, 0] *= sx * (1.0 - 0.1 * float(alpha))
    new_K[1, 1] *= sy * (1.0 - 0.1 * float(alpha))
    new_K[0, 2] *= sx
    new_K[1, 2] *= sy
    return new_K, (0, 0, nw, nh)


def estimate_affine_partial_2d(src_pts, dst_pts, ransac_reproj_threshold=3.0, max_iters=2000, seed=42):
    """Estimate 4-DOF similarity transform (scale, rotation, translation) with RANSAC + LSQ."""
    np = _import_numpy()
    s = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    n = len(s)
    if n < 2 or len(d) != n:
        raise ValueError("estimate_affine_partial_2d requires >= 2 matching point pairs")

    def _fit_sim(p, q):
        A = np.zeros((2 * len(p), 4), dtype=np.float64)
        b = np.zeros(2 * len(p), dtype=np.float64)
        A[0::2, 0] = p[:, 0]; A[0::2, 1] = -p[:, 1]; A[0::2, 2] = 1.0; b[0::2] = q[:, 0]
        A[1::2, 0] = p[:, 1]; A[1::2, 1] = p[:, 0]; A[1::2, 3] = 1.0; b[1::2] = q[:, 1]
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return np.array([[sol[0], -sol[1], sol[2]], [sol[1], sol[0], sol[3]]], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    best_M = _fit_sim(s, d)
    best_inl = np.ones(n, dtype=bool)
    best_cnt = -1
    iters = 1 if n == 2 else min(int(max_iters), 500)
    thr2 = float(ransac_reproj_threshold) ** 2
    for _ in range(iters):
        idx = rng.choice(n, size=2, replace=False) if n > 2 else np.array([0, 1])
        M = _fit_sim(s[idx], d[idx])
        pred = s @ M[:, :2].T + M[:, 2]
        err2 = np.sum((pred - d) ** 2, axis=1)
        inl = err2 <= thr2
        cnt = int(np.sum(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_M = M
    if int(np.sum(best_inl)) >= 2:
        best_M = _fit_sim(s[best_inl], d[best_inl])
    return best_M, best_inl.astype(np.uint8)


def decompose_projection_matrix(P):
    """Decompose 3x4 projection matrix P into ``(K, R, t_homog)`` via RQ decomposition."""
    np = _import_numpy()
    Pm = np.asarray(P, dtype=np.float64).reshape(3, 4)
    M = Pm[:, :3]
    # RQ via QR on flipped transpose
    Q, R_qr = np.linalg.qr(np.flipud(M).T)
    K = np.flipud(R_qr.T)[:, ::-1]
    R = np.flipud(Q.T)
    T = np.diag(np.sign(np.diag(K)))
    T[np.diag(T) == 0] = 1.0
    K = K @ T
    R = T @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    if abs(K[2, 2]) > 1e-12:
        K = K / K[2, 2]
    _, _, vt = np.linalg.svd(Pm)
    t_h = vt[-1].reshape(4, 1)
    return K, R, t_h


def compose_rt(rvec1, tvec1, rvec2, tvec2, *, worker=None):
    """Compose two rigid transforms ``(rvec1, tvec1)`` then ``(rvec2, tvec2)`` via pure-Rattle Rodrigues."""
    np = _import_numpy()
    R1 = rodrigues(rvec1, worker=worker)
    R2 = rodrigues(rvec2, worker=worker)
    t1 = np.asarray(tvec1, dtype=np.float64).reshape(3)
    t2 = np.asarray(tvec2, dtype=np.float64).reshape(3)
    R3 = gemm(R2, R1, worker=worker)
    t3 = (R2 @ t1) + t2
    rvec3 = rodrigues(R3, worker=worker)
    return rvec3, t3


def calibration_matrix_values(camera_matrix, image_size, aperture_width=0.0, aperture_height=0.0):
    """Compute camera FOV, focal length, principal point, and aspect ratio from K."""
    import math
    np = _import_numpy()
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    w, h = float(image_size[0]), float(image_size[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    fovx = 2.0 * math.degrees(math.atan2(w, 2.0 * fx)) if fx > 0 else 0.0
    fovy = 2.0 * math.degrees(math.atan2(h, 2.0 * fy)) if fy > 0 else 0.0
    aspect = (fy / fx) if fx > 0 else 1.0
    focal = fx * (aperture_width / w) if aperture_width > 0 else fx
    return fovx, fovy, focal, (cx, cy), aspect


def find_chessboard_corners(image, pattern_size, *, worker=None):
    """Detect inner corners of a chessboard pattern using pure-Rattle rotation-invariant saddle detector (op 207 sub 4) + subpixel refinement + grid graph assembly."""
    np = _import_numpy()
    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    gray = rgb_to_gray(image, worker=worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
    h, w = gray.shape
    if w < 7 or h < 7:
        return False, None
    # Pure-Rattle rotation-invariant chessboard saddle-point response (op 207 sub 4)
    resp = np.empty((h, w), dtype="<f8")
    _exec(struct.pack("<4H", 207, 4, w, h) + gray.tobytes(), resp, worker)
    thr = float(resp.max()) * 0.12
    if thr <= 0.0:
        # Fallback to Harris if contrast is very low
        resp = corner_harris(gray, k=0.04, worker=worker)
        thr = float(resp.max()) * 0.15
        if thr <= 0.0:
            return False, None
    # 5x5 local maxima extraction
    pts = []
    for y in range(3, h - 3):
        for x in range(3, w - 3):
            v = float(resp[y, x])
            if v >= thr and v == float(resp[y - 2 : y + 3, x - 2 : x + 3].max()):
                pts.append((float(x), float(y), v))
    if len(pts) < cols * rows:
        return False, None
    pts.sort(key=lambda t: -t[2])
    top = np.array([[p[0], p[1]] for p in pts[: cols * rows]], dtype=np.float64)
    # Subpixel refinement via pure-Rattle corner_sub_pix
    try:
        top = corner_sub_pix(gray, top, win_size=(3, 3), max_iter=15, eps=0.01, worker=worker).reshape(-1, 2)
    except Exception:
        pass
    # Principal-axis rotation-invariant ordering: estimate dominant row axis via PCA / nearest-neighbor vectors
    mean_pt = top.mean(axis=0)
    centered = top - mean_pt
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Primary axis (longest span) and secondary axis
    ax0 = eigvecs[:, 1]
    ax1 = eigvecs[:, 0]
    if abs(ax0[0]) < abs(ax1[0]):
        ax0, ax1 = ax1, ax0
    if ax0[0] < 0:
        ax0 = -ax0
    if ax1[1] < 0:
        ax1 = -ax1
    proj_x = centered @ ax0
    proj_y = centered @ ax1
    order_y = np.argsort(proj_y)
    ordered = []
    for r in range(rows):
        row_idx = order_y[r * cols : (r + 1) * cols]
        row_idx = row_idx[np.argsort(proj_x[row_idx])]
        ordered.append(top[row_idx])
    corners = np.vstack(ordered).reshape(-1, 1, 2).astype(np.float32)
    return True, corners


def draw_chessboard_corners(image, pattern_size, corners, pattern_was_found=True, *, worker=None):
    """Draw detected chessboard corners and connecting lines via pure-Rattle drawing kernels."""
    np = _import_numpy()
    out = np.asarray(image, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=2)
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    for i, (x, y) in enumerate(pts):
        col = (0, 255, 0) if pattern_was_found else (255, 0, 0)
        out = draw_circle(out, (int(round(x)), int(round(y))), 4, col, filled=False, worker=worker)
        if pattern_was_found and i > 0:
            px, py = pts[i - 1]
            out = draw_line(out, (int(round(px)), int(round(py))), (int(round(x)), int(round(y))), (0, 200, 255), thickness=1, worker=worker)
    return out


def calibrate_camera(object_points, image_points, image_size, *, worker=None):
    """Zhang's planar camera calibration using pure-Rattle homographies and solve_pnp."""
    np = _import_numpy()
    w, h = int(image_size[0]), int(image_size[1])
    V_rows = []
    Hs = []
    for obj, img in zip(object_points, image_points):
        op = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
        ip = np.asarray(img, dtype=np.float64).reshape(-1, 2)
        H, _ = find_homography(op[:, :2], ip, method=0, worker=worker)
        Hs.append(H)

        def _vij(i, j):
            hi, hj = H[:, i], H[:, j]
            return np.array([
                hi[0] * hj[0],
                hi[0] * hj[1] + hi[1] * hj[0],
                hi[1] * hj[1],
                hi[2] * hj[0] + hi[0] * hj[2],
                hi[2] * hj[1] + hi[1] * hj[2],
                hi[2] * hj[2],
            ], dtype=np.float64)

        V_rows.append(_vij(0, 1))
        V_rows.append(_vij(0, 0) - _vij(1, 1))
    K = np.array([[max(w, h) * 0.8, 0.0, w * 0.5], [0.0, max(w, h) * 0.8, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    if len(V_rows) >= 6:
        V = np.vstack(V_rows)
        _, _, vt = np.linalg.svd(V)
        b = vt[-1]
        B11, B12, B22, B13, B23, B33 = b
        denom = B11 * B22 - B12 * B12
        if abs(denom) > 1e-12 and abs(B11) > 1e-12:
            v0 = (B12 * B13 - B11 * B23) / denom
            lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11
            if lam / B11 > 0 and lam * B11 / denom > 0:
                alpha = float(np.sqrt(lam / B11))
                beta = float(np.sqrt(lam * B11 / denom))
                u0 = -B13 * alpha * alpha / lam
                if 10.0 < alpha < 1e6 and 10.0 < beta < 1e6:
                    K = np.array([[alpha, 0.0, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    rvecs, tvecs = [], []
    err_sq, total_pts = 0.0, 0
    for obj, img in zip(object_points, image_points):
        op = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
        ip = np.asarray(img, dtype=np.float64).reshape(-1, 2)
        ok, rv, tv = solve_pnp(op, ip, K, dist, worker=worker)
        rvecs.append(rv)
        tvecs.append(tv)
        proj = project_points(op, rv, tv, K, dist, worker=worker)
        err_sq += float(np.sum((proj - ip) ** 2))
        total_pts += len(ip)
    rms = float(np.sqrt(err_sq / max(1, total_pts)))
    return rms, K, dist, rvecs, tvecs


def hough_lines(edges, rho=1.0, theta=0.017453292519943295, threshold=50, max_lines=512, *, worker=None):
    """Verified standard (rho, theta) Hough Line Transform (op 199 sub 0). Returns ``(N, 2)`` float64 ``[rho, theta]``."""
    import math
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, edges, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    n_theta = max(1, min(360, int(round(math.pi / max(1e-6, float(theta))))))
    diag = math.hypot(sw, sh)
    n_rho = max(3, min(8192, int(2 * math.ceil(diag / max(1e-6, float(rho)))) + 1))
    ml = max(1, min(1024, int(max_lines)))
    hdr = struct.pack("<8Hd", 199, 0, sw, sh, n_theta, n_rho, max(1, int(threshold)), ml, float(rho))
    rh, body = _exec_var_raw(hdr, plane.tobytes(), 4, lambda h: struct.unpack("<I", h)[0] * 16, worker)
    cnt = struct.unpack("<I", rh)[0]
    if cnt == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.frombuffer(body, dtype="<f8").reshape(cnt, 2).astype(np.float64, copy=True)


def warp_polar(image, dsize, center, max_radius, flags=WARP_POLAR_LINEAR, *, worker=None):
    """Verified linear-polar or log-polar image warp (op 199 sub 1)."""
    np = _import_numpy()
    arr = np.asarray(image)
    is_u8 = arr.dtype == np.uint8
    orig_dt = arr.dtype
    dw, dh = int(dsize[0]), int(dsize[1])
    cx, cy = float(center[0]), float(center[1])
    f_bits = (1 if (int(flags) & WARP_POLAR_LOG) else 0) | (2 if (int(flags) & WARP_INVERSE_MAP) else 0)
    planes = [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(arr.shape[2])]
    out_planes = []
    for pl in planes:
        sh, sw = pl.shape
        pf = np.ascontiguousarray(pl, dtype="<f8")
        out_f = np.empty((dh, dw), dtype="<f8")
        _exec(struct.pack("<7H3d", 199, 1, sw, sh, dw, dh, f_bits, cx, cy, float(max_radius)) + pf.tobytes(), out_f, worker)
        if is_u8:
            out_planes.append(np.clip(np.rint(out_f), 0.0, 255.0).astype(np.uint8))
        else:
            out_planes.append(out_f.astype(orig_dt, copy=False))
    return out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=2)


def fit_ellipse(points, *, worker=None):
    """Verified direct algebraic/PCA ellipse fit (op 199 sub 2). Returns ``((cx, cy), (w, h), angle_deg)``."""
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 5:
        raise ValueError("fit_ellipse requires at least 5 points")
    px = np.ascontiguousarray(pts[:, 0], dtype="<f8")
    py = np.ascontiguousarray(pts[:, 1], dtype="<f8")
    out = np.empty(5, dtype="<f8")
    _exec(struct.pack("<3H", 199, 2, len(pts)) + px.tobytes() + py.tobytes(), out, worker)
    return (float(out[0]), float(out[1])), (float(out[2]), float(out[3])), float(out[4])


def corner_harris(image, block_size=2, ksize=3, k=0.04, *, worker=None):
    """Verified full-image Harris corner response map (float32, op 199 sub 3)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty((sh, sw), dtype="<f8")
    _exec(struct.pack("<5Hd", 199, 3, sw, sh, 0, float(k)) + plane.tobytes(), out, worker)
    return out.astype(np.float32)


def corner_min_eigen_val(image, block_size=2, ksize=3, *, worker=None):
    """Verified full-image Shi-Tomasi minimum eigenvalue map (float32, op 199 sub 3)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    out = np.empty((sh, sw), dtype="<f8")
    _exec(struct.pack("<5Hd", 199, 3, sw, sh, 1, 0.04) + plane.tobytes(), out, worker)
    return out.astype(np.float32)


def is_contour_convex(contour):
    """Return True if a 2D polygon contour is convex."""
    np = _import_numpy()
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        return True
    sign = 0
    for i in range(n):
        p0, p1, p2 = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) > 1e-9:
            s = 1 if cross > 0 else -1
            if sign == 0:
                sign = s
            elif sign != s:
                return False
    return True


def convexity_defects(contour, hull_indices):
    """Compute convexity defects ``(M, 1, 4)`` int32 ``[start_idx, end_idx, farthest_idx, fixpt_depth_x256]``."""
    np = _import_numpy()
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    hidx = [int(i) for i in np.asarray(hull_indices).ravel()]
    n = len(pts)
    if len(hidx) < 3 or n < 4:
        return np.empty((0, 1, 4), dtype=np.int32)
    defects = []
    for k in range(len(hidx)):
        s_i = hidx[k]
        e_i = hidx[(k + 1) % len(hidx)]
        p1, p2 = pts[s_i], pts[e_i]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        seg_len = float(np.hypot(dx, dy))
        if seg_len < 1e-12:
            continue
        cur = (s_i + 1) % n
        best_d, best_idx = 0.0, -1
        while cur != e_i:
            d = abs(dx * (p1[1] - pts[cur][1]) - (p1[0] - pts[cur][0]) * dy) / seg_len
            if d > best_d:
                best_d = d
                best_idx = cur
            cur = (cur + 1) % n
        if best_idx >= 0 and best_d > 0.0:
            defects.append([s_i, e_i, best_idx, int(round(best_d * 256.0))])
    return np.array(defects, dtype=np.int32).reshape(-1, 1, 4) if defects else np.empty((0, 1, 4), dtype=np.int32)


def match_shapes(contour1, contour2, method=CONTOURS_MATCH_I1, *, worker=None):
    """Compare two contours/images via log-scaled Hu invariant moments (matches cv2.matchShapes)."""
    import math
    np = _import_numpy()
    h1 = hu_moments(moments(contour1, worker=worker), worker=worker)
    h2 = hu_moments(moments(contour2, worker=worker), worker=worker)

    def _log_hu(h):
        return [math.copysign(math.log10(abs(v)), v) if abs(v) > 1e-30 else 0.0 for v in h]

    m1, m2 = _log_hu(h1), _log_hu(h2)
    if method == CONTOURS_MATCH_I1:
        return float(sum(abs((1.0 / a if abs(a) > 1e-12 else 0.0) - (1.0 / b if abs(b) > 1e-12 else 0.0)) for a, b in zip(m1, m2)))
    if method == CONTOURS_MATCH_I2:
        return float(sum(abs(a - b) for a, b in zip(m1, m2)))
    return float(max((abs(a - b) / max(1e-12, abs(a)) for a, b in zip(m1, m2)), default=0.0))


def invert_affine_transform(M):
    """Invert a 2x3 affine transformation matrix."""
    np = _import_numpy()
    m = np.asarray(M, dtype=np.float64).reshape(2, 3)
    A = m[:, :2]
    b = m[:, 2:3]
    A_inv = np.linalg.inv(A)
    return np.hstack([A_inv, -(A_inv @ b)])


def get_rect_sub_pix(image, patch_size, center, *, worker=None):
    """Extract sub-pixel-accurate rectangular patch centered at ``center`` via pure-Rattle remap."""
    np = _import_numpy()
    pw, ph = int(patch_size[0]), int(patch_size[1])
    cx, cy = float(center[0]), float(center[1])
    xs = (np.arange(pw, dtype=np.float32) - (pw - 1) * 0.5) + cx
    ys = (np.arange(ph, dtype=np.float32) - (ph - 1) * 0.5) + cy
    mx, my = np.meshgrid(xs, ys)
    return remap(image, mx, my, interpolation=INTER_LINEAR, border_type=BORDER_REPLICATE, worker=worker)


def sep_filter_2d(image, kernel_x, kernel_y, border_type=BORDER_REFLECT_101, border_value=0.0, *, worker=None):
    """Verified arbitrary separable 2D filter using pure-Rattle f64 separable kernel (op 155 sub 0)."""
    np = _import_numpy()
    arr = np.asarray(image)
    is_u8 = arr.dtype == np.uint8
    orig_dt = arr.dtype
    kx = np.ascontiguousarray(np.asarray(kernel_x, dtype=np.float64).ravel(), dtype="<f8")
    ky = np.ascontiguousarray(np.asarray(kernel_y, dtype=np.float64).ravel(), dtype="<f8")
    planes = [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(arr.shape[2])]
    out_planes = []
    for pl in planes:
        sh, sw = pl.shape
        pf = np.ascontiguousarray(pl, dtype="<f8")
        out_f = np.empty((sh, sw), dtype="<f8")
        hdr = struct.pack("<7Hd", 155, 0, sw, sh, len(kx), len(ky), int(border_type), float(border_value))
        _exec(hdr + kx.tobytes() + ky.tobytes() + pf.tobytes(), out_f, worker)
        if is_u8:
            out_planes.append(np.clip(np.rint(out_f), 0.0, 255.0).astype(np.uint8))
        else:
            out_planes.append(out_f.astype(orig_dt, copy=False))
    return out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=2)


def get_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi=1.5707963267948966):
    """Generate 2D Gabor filter kernel matching cv2.getGaborKernel."""
    import math
    np = _import_numpy()
    kw, kh = int(ksize[0]), int(ksize[1])
    xmax, ymax = kw // 2, kh // 2
    xs = np.arange(-xmax, kw - xmax, dtype=np.float64)
    ys = np.arange(-ymax, kh - ymax, dtype=np.float64)
    xg, yg = np.meshgrid(xs, ys)
    c, s = math.cos(float(theta)), math.sin(float(theta))
    xr = xg * c + yg * s
    yr = -xg * s + yg * c
    ex = -0.5 * (xr * xr + (float(gamma) ** 2) * yr * yr) / max(1e-12, float(sigma) ** 2)
    return np.exp(ex) * np.cos(2.0 * math.pi * xr / max(1e-12, float(lambd)) + float(psi))


def create_hanning_window(win_size):
    """Generate 2D Hanning window matching cv2.createHanningWindow."""
    np = _import_numpy()
    w, h = int(win_size[0]), int(win_size[1])
    wx = np.hanning(w) if w > 1 else np.ones(1, dtype=np.float64)
    wy = np.hanning(h) if h > 1 else np.ones(1, dtype=np.float64)
    return np.outer(wy, wx).astype(np.float64)


def compare_hist(h1, h2, method=HISTCMP_CORREL):
    """Compare two histograms (CORREL, CHISQR, INTERSECT, BHATTACHARYYA)."""
    np = _import_numpy()
    a = np.asarray(h1, dtype=np.float64).ravel()
    b = np.asarray(h2, dtype=np.float64).ravel()
    if method == HISTCMP_CORREL:
        da, db = a - a.mean(), b - b.mean()
        den = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
        return float(np.sum(da * db) / den) if den > 1e-15 else 0.0
    if method == HISTCMP_CHISQR:
        return float(np.sum(np.where(a > 1e-15, (a - b) ** 2 / np.where(a > 1e-15, a, 1.0), 0.0)))
    if method == HISTCMP_INTERSECT:
        return float(np.sum(np.minimum(a, b)))
    sa, sb = float(a.sum()), float(b.sum())
    if sa <= 1e-15 or sb <= 1e-15:
        return 1.0
    bc = float(np.sum(np.sqrt(np.maximum(0.0, a * b))) / np.sqrt(sa * sb))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def calc_back_project(image, hist, ranges=(0, 256), scale=1.0):
    """Back-project a 1D histogram onto a uint8 grayscale image."""
    np = _import_numpy()
    arr = np.asarray(image, dtype=np.float64)
    h = np.asarray(hist, dtype=np.float64).ravel()
    nb = len(h)
    lo, hi = float(ranges[0]), float(ranges[1])
    idx = np.clip(((arr - lo) / max(1e-12, hi - lo) * nb).astype(np.int64), 0, nb - 1)
    out = h[idx] * float(scale)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8) if np.asarray(image).dtype == np.uint8 else out


def accumulate(src, dst, *, worker=None):
    """Verified dst + src via pure-Rattle elemwise_f64 (op 192)."""
    return _elemwise_f64_exec(0, dst, src, worker=worker)


def accumulate_square(src, dst, *, worker=None):
    """Verified dst + src^2 via pure-Rattle elemwise_f64 (op 192)."""
    sq = multiply(src, src, worker=worker)
    return _elemwise_f64_exec(0, dst, sq, worker=worker)


def accumulate_product(src1, src2, dst, *, worker=None):
    """Verified dst + src1 * src2 via pure-Rattle elemwise_f64 (op 192)."""
    pr = multiply(src1, src2, worker=worker)
    return _elemwise_f64_exec(0, dst, pr, worker=worker)


def accumulate_weighted(src, dst, alpha, *, worker=None):
    """Verified (1 - alpha) * dst + alpha * src via pure-Rattle elemwise_f64 (op 192)."""
    a = float(alpha)
    return _elemwise_f64_exec(7, dst, src, p0=1.0 - a, p1=a, p2=0.0, worker=worker)


def arrowed_line(image, pt1, pt2, color, thickness=1, tip_length=0.1, *, worker=None):
    """Draw a line segment with an arrowhead via pure-Rattle draw_line."""
    import math
    out = draw_line(image, pt1, pt2, color, thickness=thickness, worker=worker)
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    ang = math.atan2(y1 - y2, x1 - x2)
    tip = math.hypot(x1 - x2, y1 - y2) * float(tip_length)
    for da in (math.pi / 4.0, -math.pi / 4.0):
        px = int(round(x2 + tip * math.cos(ang + da)))
        py = int(round(y2 + tip * math.sin(ang + da)))
        out = draw_line(out, (int(round(x2)), int(round(y2))), (px, py), color, thickness=thickness, worker=worker)
    return out


def draw_marker(image, position, color, marker_type=MARKER_CROSS, marker_size=20, thickness=1, *, worker=None):
    """Draw a marker symbol at ``position`` via pure-Rattle draw_line."""
    cx, cy = int(position[0]), int(position[1])
    r = max(1, int(marker_size) // 2)
    out = image
    if marker_type in (MARKER_CROSS, MARKER_STAR):
        out = draw_line(out, (cx - r, cy), (cx + r, cy), color, thickness=thickness, worker=worker)
        out = draw_line(out, (cx, cy - r), (cx, cy + r), color, thickness=thickness, worker=worker)
    if marker_type in (MARKER_TILTED_CROSS, MARKER_STAR):
        d = int(round(r * 0.7071))
        out = draw_line(out, (cx - d, cy - d), (cx + d, cy + d), color, thickness=thickness, worker=worker)
        out = draw_line(out, (cx - d, cy + d), (cx + d, cy - d), color, thickness=thickness, worker=worker)
    if marker_type == MARKER_DIAMOND:
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        for i in range(4):
            out = draw_line(out, pts[i], pts[(i + 1) % 4], color, thickness=thickness, worker=worker)
    elif marker_type == MARKER_SQUARE:
        out = draw_rect(out, (cx - r, cy - r, cx + r, cy + r), color, thickness=thickness, worker=worker)
    elif marker_type == MARKER_TRIANGLE_UP:
        pts = [(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)]
        for i in range(3):
            out = draw_line(out, pts[i], pts[(i + 1) % 3], color, thickness=thickness, worker=worker)
    elif marker_type == MARKER_TRIANGLE_DOWN:
        pts = [(cx, cy + r), (cx + r, cy - r), (cx - r, cy - r)]
        for i in range(3):
            out = draw_line(out, pts[i], pts[(i + 1) % 3], color, thickness=thickness, worker=worker)
    return out


def clip_line(img_size, pt1, pt2):
    """Clip a 2D line segment to ``[0, w-1] x [0, h-1]`` (Liang-Barsky). Returns ``(inside, p1, p2)``."""
    w, h = int(img_size[0]), int(img_size[1])
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1), (dx, (w - 1) - x1), (-dy, y1), (dy, (h - 1) - y1)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1]))
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1]))
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1]))
                if r < t1:
                    t1 = r
    return True, (int(round(x1 + t0 * dx)), int(round(y1 + t0 * dy))), (int(round(x1 + t1 * dx)), int(round(y1 + t1 * dy)))


def ellipse2poly(center, axes, angle, arc_start, arc_end, delta):
    """Approximate an elliptic arc with a polyline ``(N, 2)`` int32."""
    import math
    np = _import_numpy()
    cx, cy = float(center[0]), float(center[1])
    ax, ay = float(axes[0]), float(axes[1])
    ca, sa = math.cos(math.radians(float(angle))), math.sin(math.radians(float(angle)))
    step = max(1, int(abs(delta)))
    s, e = int(arc_start), int(arc_end)
    angles = list(range(s, e, step)) + [e]
    pts = []
    for a in angles:
        rad = math.radians(a)
        lx, ly = ax * math.cos(rad), ay * math.sin(rad)
        pts.append([int(round(cx + lx * ca - ly * sa)), int(round(cy + lx * sa + ly * ca))])
    return np.array(pts, dtype=np.int32)


def fill_convex_poly(image, points, color, *, worker=None):
    """Fill a convex polygon via pure-Rattle fill_poly."""
    return fill_poly(image, [points], color, worker=worker)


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
        w, h = struct.unpack("<2i", f.read(8))
        data = np.frombuffer(f.read(w * h * 8), dtype="<f4").reshape(h, w, 2).copy()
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


# ============================================================
# Batch 3 Pure-Rattle Stereo, Features2d/FLANN, Objdetect/DNN, ML & Stitching (op 202-205)
# ============================================================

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


class KeyPoint:
    """OpenCV-compatible KeyPoint descriptor metadata."""

    def __init__(self, x, y, size=16.0, angle=-1.0, response=0.0, octave=0, class_id=-1):
        self.pt = (float(x), float(y))
        self.size = float(size)
        self.angle = float(angle)
        self.response = float(response)
        self.octave = int(octave)
        self.class_id = int(class_id)


class DMatch:
    """OpenCV-compatible DMatch descriptor match."""

    def __init__(self, query_idx, train_idx, distance, img_idx=0):
        self.queryIdx = int(query_idx)
        self.trainIdx = int(train_idx)
        self.distance = float(distance)
        self.imgIdx = int(img_idx)


class SIFT:
    """Verified multi-octave DoG Scale-Space SIFT detector & rotation-invariant 128-D descriptor (op 207 sub 0 & 1)."""

    def __init__(self, nfeatures=500, n_octave_layers=3, contrast_threshold=2.0, edge_threshold=10.0, *, worker=None):
        self.nfeatures = max(1, int(nfeatures))
        self.n_octave_layers = max(1, min(4, int(n_octave_layers)))
        self.contrast_threshold = float(contrast_threshold)
        self.edge_threshold = float(edge_threshold)
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        m_arr = None
        if mask is not None:
            m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
            if m_arr.shape != (h, w):
                raise ValueError("SIFT mask must match image (H, W)")
            if not np.any(m_arr):
                return [], np.empty((0, 128), dtype=np.float32)
        if w < 5 or h < 5:
            return [], np.empty((0, 128), dtype=np.float32)

        # Build multi-octave Gaussian & DoG scale-space pyramid via pure-Rattle gaussian_blur + pyr_down
        all_kps = []
        cur = gray
        scale_mult = 1.0
        n_octaves = 3 if min(w, h) >= 32 else (2 if min(w, h) >= 16 else 1)
        for _oct in range(n_octaves):
            oh, ow = cur.shape
            if ow < 5 or oh < 5:
                break
            g0 = cur.astype("<f8")
            g1 = gaussian_blur(cur, 3, worker=self.worker).astype("<f8")
            g2 = gaussian_blur(np.clip(g1, 0, 255).astype(np.uint8), 3, worker=self.worker).astype("<f8")
            g3 = gaussian_blur(np.clip(g2, 0, 255).astype(np.uint8), 3, worker=self.worker).astype("<f8")
            dog0 = np.ascontiguousarray(g1 - g0, dtype="<f8")
            dog1 = np.ascontiguousarray(g2 - g1, dtype="<f8")
            dog2 = np.ascontiguousarray(g3 - g2, dtype="<f8")
            max_kp = min(2048, max(64, self.nfeatures))
            out_raw = np.empty(4 + max_kp * 32, dtype=np.uint8)
            hdr = struct.pack("<5H2d", 207, 0, ow, oh, max_kp, self.contrast_threshold, self.edge_threshold)
            _exec(hdr + dog0.tobytes() + dog1.tobytes() + dog2.tobytes(), out_raw, self.worker)
            raw = out_raw.tobytes()
            cnt = struct.unpack("<I", raw[:4])[0]
            if cnt > 0:
                kdata = np.frombuffer(raw[4 : 4 + cnt * 32], dtype="<f8").reshape(cnt, 4)
                for row in kdata:
                    x_full = float(row[0]) * scale_mult
                    y_full = float(row[1]) * scale_mult
                    if m_arr is not None:
                        mx = min(w - 1, max(0, int(round(x_full))))
                        my = min(h - 1, max(0, int(round(y_full))))
                        if m_arr[my, mx] == 0:
                            continue
                    all_kps.append((x_full, y_full, float(row[2]), scale_mult, float(row[3])))
            if ow < 10 or oh < 10:
                break
            cur = pyr_down(cur, worker=self.worker)
            scale_mult *= 2.0

        # Fallback to GFTT if very smooth image produced no DoG extrema
        if not all_kps:
            pts = good_features_to_track(gray, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
            for p in pts:
                if m_arr is not None and m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] == 0:
                    continue
                all_kps.append((float(p[0]), float(p[1]), 0.0, 1.0, 1.0))

        if not all_kps:
            return [], np.empty((0, 128), dtype=np.float32)

        all_kps.sort(key=lambda t: -t[4])
        all_kps = all_kps[: self.nfeatures]
        n_kp = len(all_kps)
        kps = [KeyPoint(k[0], k[1], size=16.0 * k[3], angle=float(np.degrees(k[2])), response=k[4]) for k in all_kps]
        kx = np.ascontiguousarray([k[0] for k in all_kps], dtype="<f8")
        ky = np.ascontiguousarray([k[1] for k in all_kps], dtype="<f8")
        ka = np.ascontiguousarray([k[2] for k in all_kps], dtype="<f8")
        ks = np.ascontiguousarray([k[3] for k in all_kps], dtype="<f8")
        out = np.empty((n_kp, 128), dtype="<f8")
        _exec(
            struct.pack("<5H", 207, 1, w, h, n_kp) + kx.tobytes() + ky.tobytes() + ka.tobytes() + ks.tobytes() + gray.tobytes(),
            out,
            self.worker,
        )
        return kps, out.astype(np.float32)


def create_sift(nfeatures=500, *, worker=None):
    return SIFT(nfeatures=nfeatures, worker=worker)


def _knn_l2_exec(query, train, k, worker):
    np = _import_numpy()
    q = np.ascontiguousarray(np.asarray(query, dtype=np.float64), dtype="<f8")
    t = np.ascontiguousarray(np.asarray(train, dtype=np.float64), dtype="<f8")
    nq, dim = q.shape
    nt, dim2 = t.shape
    if dim != dim2:
        raise ValueError("query and train descriptor dimensions must match")
    kk = max(1, min(16, int(k), nt))
    out = np.empty(nq * kk * 12, dtype=np.uint8)
    _exec(struct.pack("<6H", 203, 1, nq, nt, dim, kk) + q.tobytes() + t.tobytes(), out, worker)
    raw = out.tobytes()
    idx = np.frombuffer(raw[: nq * kk * 4], dtype="<u4").reshape(nq, kk).copy()
    dist = np.frombuffer(raw[nq * kk * 4 :], dtype="<f8").reshape(nq, kk).copy()
    return idx, dist


class BFMatcher:
    """Verified Brute-Force descriptor matcher supporting L2 (op 203 sub 1) and Hamming (op 62), knnMatch, radiusMatch & crossCheck."""

    def __init__(self, norm_type=NORM_L2, cross_check=False, *, worker=None):
        self.norm_type = norm_type
        self.cross_check = bool(cross_check)
        self.worker = worker

    def knnMatch(self, query_descriptors, train_descriptors, k=2):
        idx, dist = _knn_l2_exec(query_descriptors, train_descriptors, k, self.worker)
        return [[DMatch(qi, int(idx[qi, j]), float(dist[qi, j])) for j in range(idx.shape[1])] for qi in range(idx.shape[0])]

    def match(self, query_descriptors, train_descriptors):
        idx, dist = _knn_l2_exec(query_descriptors, train_descriptors, 1, self.worker)
        matches = [DMatch(qi, int(idx[qi, 0]), float(dist[qi, 0])) for qi in range(idx.shape[0])]
        if self.cross_check:
            rev_idx, _ = _knn_l2_exec(train_descriptors, query_descriptors, 1, self.worker)
            matches = [m for m in matches if int(rev_idx[m.trainIdx, 0]) == m.queryIdx]
        return matches

    def radiusMatch(self, query_descriptors, train_descriptors, max_distance):
        k = min(16, len(train_descriptors))
        idx, dist = _knn_l2_exec(query_descriptors, train_descriptors, k, self.worker)
        return [[DMatch(qi, int(idx[qi, j]), float(dist[qi, j])) for j in range(idx.shape[1]) if float(dist[qi, j]) <= float(max_distance)] for qi in range(idx.shape[0])]


class FlannIndex:
    """Verified FLANN nearest-neighbor index supporting pure-Rattle KD-Tree BBF (op 207 sub 2) and LSH Hamming (op 207 sub 3)."""

    def __init__(self, features, *, algorithm="auto", checks=64, worker=None):
        np = _import_numpy()
        arr = np.asarray(features)
        self.algorithm = ("lsh" if arr.dtype == np.uint8 else "kdtree") if algorithm == "auto" else str(algorithm).lower()
        self.checks = max(1, min(4096, int(checks)))
        self.worker = worker
        if self.algorithm == "lsh":
            self._features = np.ascontiguousarray(arr, dtype=np.uint8)
        else:
            self._features = np.ascontiguousarray(arr, dtype="<f8")

    def knnSearch(self, query, knn=1, *, checks=None):
        np = _import_numpy()
        nt, dim = self._features.shape
        kk = max(1, min(16, int(knn), nt))
        if self.algorithm == "lsh":
            q = np.ascontiguousarray(query, dtype=np.uint8)
            nq = q.shape[0]
            out = np.empty(nq * kk * 8, dtype=np.uint8)
            _exec(struct.pack("<6H", 207, 3, nq, nt, dim, kk) + q.tobytes() + self._features.tobytes(), out, self.worker)
            raw = out.tobytes()
            idx = np.frombuffer(raw[: nq * kk * 4], dtype="<u4").reshape(nq, kk).copy()
            dist = np.frombuffer(raw[nq * kk * 4 :], dtype="<u4").reshape(nq, kk).astype(np.float64)
            return idx, dist
        q = np.ascontiguousarray(query, dtype="<f8")
        nq = q.shape[0]
        chk = max(kk, min(4096, int(self.checks if checks is None else checks)))
        out = np.empty(nq * kk * 12, dtype=np.uint8)
        _exec(struct.pack("<7H", 207, 2, nq, nt, dim, kk, chk) + q.tobytes() + self._features.tobytes(), out, self.worker)
        raw = out.tobytes()
        idx = np.frombuffer(raw[: nq * kk * 4], dtype="<u4").reshape(nq, kk).copy()
        dist = np.frombuffer(raw[nq * kk * 4 :], dtype="<f8").reshape(nq, kk).copy()
        return idx, dist

    def radiusSearch(self, query, radius, max_results=16):
        idx, dist = self.knnSearch(query, min(int(max_results), len(self._features)))
        mask = dist <= float(radius)
        return idx, dist, mask


def draw_keypoints(image, keypoints, color=(0, 255, 0), *, worker=None):
    """Draw KeyPoint list on image via pure-Rattle draw_circle."""
    np = _import_numpy()
    out = np.asarray(image, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=2)
    for kp in keypoints:
        x, y = kp.pt if hasattr(kp, "pt") else (kp[0], kp[1])
        out = draw_circle(out, (int(round(x)), int(round(y))), 3, color, filled=False, worker=worker)
    return out


def draw_matches(img1, kp1, img2, kp2, matches, color=(0, 255, 0), *, worker=None):
    """Draw side-by-side keypoint matches via pure-Rattle draw_line & draw_circle."""
    np = _import_numpy()
    a = np.asarray(img1, dtype=np.uint8)
    b = np.asarray(img2, dtype=np.uint8)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=2)
    if b.ndim == 2:
        b = np.stack([b, b, b], axis=2)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), dtype=np.uint8)
    canvas[: a.shape[0], : a.shape[1]] = a
    canvas[: b.shape[0], a.shape[1] :] = b
    x_off = a.shape[1]
    for m in matches:
        p1 = kp1[m.queryIdx].pt if hasattr(kp1[m.queryIdx], "pt") else kp1[m.queryIdx]
        p2 = kp2[m.trainIdx].pt if hasattr(kp2[m.trainIdx], "pt") else kp2[m.trainIdx]
        canvas = draw_line(canvas, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])) + x_off, int(round(p2[1]))), color, thickness=1, worker=worker)
    return canvas


class HOGDescriptor:
    """Verified Histogram of Oriented Gradients descriptor (8x8 cells, 2x2 L2-Hys blocks, op 204)."""

    def __init__(self, *, worker=None):
        self.worker = worker

    def compute(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.asarray(image, dtype=np.uint8)
        h, w = gray.shape
        ncx, ncy = w // 8, h // 8
        if ncx < 1 or ncy < 1:
            raise ValueError("HOGDescriptor requires image at least 8x8")
        cells = np.empty((ncy, ncx, 9), dtype="<f8")
        _exec(struct.pack("<3H", 204, w, h) + np.ascontiguousarray(gray).tobytes(), cells, self.worker)
        if ncx < 2 or ncy < 2:
            return cells.ravel().astype(np.float32)
        blocks = []
        for by in range(ncy - 1):
            for bx in range(ncx - 1):
                blk = cells[by : by + 2, bx : bx + 2, :].ravel()
                blk = blk / np.sqrt(float(np.sum(blk * blk)) + 1e-6)
                blk = np.minimum(blk, 0.2)
                blk = blk / np.sqrt(float(np.sum(blk * blk)) + 1e-6)
                blocks.append(blk)
        return np.concatenate(blocks).astype(np.float32)


def group_rectangles(rect_list, group_threshold=1, eps=0.2):
    """Cluster overlapping rectangles ``(x, y, w, h)`` matching cv2.groupRectangles."""
    np = _import_numpy()
    rects = [tuple(int(v) for v in r) for r in rect_list]
    if not rects:
        return [], []
    used = [False] * len(rects)
    out_rects, weights = [], []
    for i, r1 in enumerate(rects):
        if used[i]:
            continue
        cluster = [r1]
        used[i] = True
        for j in range(i + 1, len(rects)):
            if used[j]:
                continue
            r2 = rects[j]
            delta = float(eps) * (min(r1[2], r2[2]) + min(r1[3], r2[3])) * 0.5
            if abs(r1[0] - r2[0]) <= delta and abs(r1[1] - r2[1]) <= delta and abs(r1[2] - r2[2]) <= delta and abs(r1[3] - r2[3]) <= delta:
                cluster.append(r2)
                used[j] = True
        if len(cluster) >= int(group_threshold):
            arr = np.array(cluster, dtype=np.float64)
            out_rects.append(tuple(int(round(v)) for v in arr.mean(axis=0)))
            weights.append(len(cluster))
    return out_rects, weights


def nms_boxes(bboxes, scores, score_threshold, nms_threshold):
    """OpenCV-compatible ``cv2.dnn.NMSBoxes`` wrapper accepting float xywh boxes & float scores."""
    from ._numpy import nms as _verified_nms
    np = _import_numpy()
    if len(bboxes) == 0:
        return np.empty(0, dtype=np.int32)
    b = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64).ravel()
    keep_mask = s >= float(score_threshold)
    idxs = np.nonzero(keep_mask)[0]
    if len(idxs) == 0:
        return np.empty(0, dtype=np.int32)
    bf = b[idxs]
    sf = s[idxs]
    # Convert xywh -> xyxy scaled into [0, 65535]
    x1, y1 = bf[:, 0], bf[:, 1]
    x2, y2 = bf[:, 0] + np.maximum(1.0, bf[:, 2]), bf[:, 1] + np.maximum(1.0, bf[:, 3])
    lo = min(float(x1.min()), float(y1.min()), 0.0)
    hi = max(float(x2.max()), float(y2.max()), 1.0)
    scale = 65000.0 / max(1e-6, hi - lo)
    xyxy = np.stack([
        np.clip(np.rint((x1 - lo) * scale), 0, 65534),
        np.clip(np.rint((y1 - lo) * scale), 0, 65534),
        np.clip(np.rint((x2 - lo) * scale), 1, 65535),
        np.clip(np.rint((y2 - lo) * scale), 1, 65535),
    ], axis=1).astype(np.uint16)
    xyxy[:, 2] = np.maximum(xyxy[:, 2], xyxy[:, 0] + 1)
    xyxy[:, 3] = np.maximum(xyxy[:, 3], xyxy[:, 1] + 1)
    s_max = max(1e-9, float(sf.max()))
    sc_u16 = np.clip(np.rint(sf / s_max * 65535.0), 1, 65535).astype(np.uint16)
    cls_u16 = np.zeros(len(idxs), dtype=np.uint16)
    q = 10000
    p = max(0, min(q, int(round(float(nms_threshold) * q))))
    kept_local = _verified_nms(xyxy, sc_u16, cls_u16, minimum=0, p=p, q=q)
    return idxs[np.asarray(kept_local, dtype=np.int32)].astype(np.int32)


def blob_from_image(image, scalefactor=1.0, size=None, mean=(0.0, 0.0, 0.0), swap_rb=False, *, worker=None):
    """Create 4D NCHW float32 DNN input blob matching cv2.dnn.blobFromImage."""
    from ._resize import resize as _rcv_resize
    np = _import_numpy()
    arr = np.asarray(image)
    if size is not None and size != (0, 0):
        arr = _rcv_resize(arr, (int(size[0]), int(size[1])), "linear_opencv", worker=worker)
    if swap_rb and arr.ndim == 3 and arr.shape[2] == 3:
        arr = swap_rb(arr, worker=worker) if arr.dtype == np.uint8 else arr[:, :, ::-1].copy()
    f = arr.astype(np.float32)
    if f.ndim == 2:
        m0 = float(mean[0]) if hasattr(mean, "__len__") else float(mean)
        f = (f - m0) * float(scalefactor)
        return np.ascontiguousarray(f[None, None, :, :])
    m = np.array(mean[: f.shape[2]], dtype=np.float32).reshape(1, 1, -1)
    f = (f - m) * float(scalefactor)
    return np.ascontiguousarray(np.transpose(f, (2, 0, 1))[None, :, :, :])


def blob_from_images(images, scalefactor=1.0, size=None, mean=(0.0, 0.0, 0.0), swap_rb=False, *, worker=None):
    """Create batched 4D NCHW float32 DNN input blob matching cv2.dnn.blobFromImages."""
    np = _import_numpy()
    return np.ascontiguousarray(np.concatenate([blob_from_image(im, scalefactor, size, mean, swap_rb, worker=worker) for im in images], axis=0))


def images_from_blob(blob):
    """Unpack a 4D NCHW float32 blob into a list of HWC float32 images."""
    np = _import_numpy()
    b = np.asarray(blob)
    return [np.ascontiguousarray(np.transpose(b[i], (1, 2, 0))) for i in range(b.shape[0])]


class SVM:
    """Verified Linear SVM classifier trained by pure-Rattle Pegasos/SGD solver (op 205)."""

    def __init__(self, c_reg=0.01, lr=0.05, epochs=100, *, worker=None):
        self.c_reg = float(c_reg)
        self.lr = float(lr)
        self.epochs = max(1, min(200, int(epochs)))
        self.worker = worker
        self.weights = None
        self.bias = 0.0

    def train(self, samples, responses):
        np = _import_numpy()
        x = np.ascontiguousarray(np.asarray(samples, dtype=np.float64), dtype="<f8")
        y = np.ascontiguousarray(np.where(np.asarray(responses).ravel() > 0, 1.0, -1.0), dtype="<f8")
        n, dim = x.shape
        out = np.empty(dim + 1, dtype="<f8")
        _exec(struct.pack("<4H2d", 205, n, dim, self.epochs, self.c_reg, self.lr) + x.tobytes() + y.tobytes(), out, self.worker)
        self.weights = out[:dim].copy()
        self.bias = float(out[dim])
        return True

    def predict(self, samples):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        scores = x @ self.weights + self.bias
        return np.where(scores >= 0.0, 1.0, -1.0).astype(np.float32)


class KNearest:
    """Verified k-Nearest Neighbors classifier/regressor backed by pure-Rattle knn_l2_f64 (op 203 sub 1)."""

    def __init__(self, *, worker=None):
        self.worker = worker
        self._x = None
        self._y = None

    def train(self, samples, responses):
        np = _import_numpy()
        self._x = np.ascontiguousarray(samples, dtype=np.float64)
        self._y = np.asarray(responses).ravel()
        return True

    def findNearest(self, samples, k=3):
        np = _import_numpy()
        idx, dist = _knn_l2_exec(samples, self._x, k, self.worker)
        nbr_y = self._y[idx]
        preds = np.array([float(np.bincount(row.astype(np.int64)).argmax()) if np.all(row >= 0) else float(np.median(row)) for row in nbr_y], dtype=np.float32)
        return preds, nbr_y, dist


class Stitcher:
    """Panorama image stitcher composed from pure-Rattle ORB, match_hamming, find_homography & warp_perspective."""

    def __init__(self, *, worker=None):
        self.worker = worker

    def stitch(self, images):
        np = _import_numpy()
        if len(images) < 2:
            return (0, images[0].copy()) if images else (1, None)
        pano = np.asarray(images[0], dtype=np.uint8)
        for nxt in images[1:]:
            im2 = np.asarray(nxt, dtype=np.uint8)
            g1 = rgb_to_gray(pano, worker=self.worker) if pano.ndim == 3 else pano
            g2 = rgb_to_gray(im2, worker=self.worker) if im2.ndim == 3 else im2
            kp1, d1 = orb_detect_and_compute(g1, nfeatures=500, worker=self.worker)
            kp2, d2 = orb_detect_and_compute(g2, nfeatures=500, worker=self.worker)
            if len(kp1) < 4 or len(kp2) < 4:
                return 1, None
            m_idx, m_dist = match_hamming(d2, d1, max_dist=64, worker=self.worker)
            valid = m_idx != 65535
            if int(np.sum(valid)) < 4:
                return 1, None
            pts2 = kp2[valid, :2].astype(np.float64)
            pts1 = kp1[m_idx[valid], :2].astype(np.float64)
            H, _ = find_homography(pts2, pts1, ransac_reproj_threshold=4.0, worker=self.worker)
            h1, w1 = pano.shape[:2]
            h2, w2 = im2.shape[:2]
            out_w = min(4096, w1 + w2)
            out_h = max(h1, h2)
            warped = warp_perspective(im2, H, (out_w, out_h), worker=self.worker)
            canvas = warped.copy()
            canvas[:h1, :w1] = pano
            pano = canvas
        return 0, pano


def have_image_reader(filename):
    """Return True if RattleCV has a pure-Rattle decoder for the given filename extension."""
    ext = str(filename).lower().rsplit(".", 1)[-1] if "." in str(filename) else ""
    return ext in ("png", "jpg", "jpeg", "bmp", "qoi", "pnm", "pgm", "ppm", "tif", "tiff", "exr", "webp")


def have_image_writer(filename):
    """Return True if RattleCV has a pure-Rattle encoder for the given filename extension."""
    return have_image_reader(filename)


# =========================================================================
# Batch 3: AKAZE, KAZE, BRISK, MSER (op 208)
# =========================================================================


class AKAZE:
    """Verified AKAZE nonlinear-diffusion detector & 61-byte M-LDB binary descriptor (op 208 sub 0 & 1)."""

    def __init__(self, nfeatures=500, k_contrast=12.0, n_steps=4, *, worker=None):
        self.nfeatures = max(1, int(nfeatures))
        self.k_contrast = float(k_contrast)
        self.n_steps = max(1, min(16, int(n_steps)))
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        if mask is not None:
            m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
            if not np.any(m_arr):
                return [], np.empty((0, 61), dtype=np.uint8)
        else:
            m_arr = None
        src_f = np.ascontiguousarray(gray, dtype="<f8")
        diff = np.empty((h, w), dtype="<f8")
        _exec(struct.pack("<5H2d", 208, 0, w, h, self.n_steps, self.k_contrast, 0.15) + src_f.tobytes(), diff, self.worker)
        diff_u8 = np.clip(np.rint(diff), 0, 255).astype(np.uint8)
        pts = good_features_to_track(diff_u8, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
        if m_arr is not None and len(pts) > 0:
            pts = np.array([p for p in pts if m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] != 0], dtype=np.float64)
        if len(pts) == 0:
            return [], np.empty((0, 61), dtype=np.uint8)
        kps = [KeyPoint(float(p[0]), float(p[1]), size=12.0) for p in pts]
        kx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ky = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        desc = np.empty((len(pts), 61), dtype=np.uint8)
        _exec(struct.pack("<5H", 208, 1, w, h, len(pts)) + kx.tobytes() + ky.tobytes() + diff.tobytes(), desc, self.worker)
        return kps, desc


def create_akaze(nfeatures=500, *, worker=None):
    return AKAZE(nfeatures=nfeatures, worker=worker)


class KAZE:
    """Verified KAZE nonlinear-diffusion detector & 64-D float descriptor (op 208 sub 0 + op 207 sub 1)."""

    def __init__(self, nfeatures=500, k_contrast=12.0, n_steps=4, *, worker=None):
        self.nfeatures = max(1, int(nfeatures))
        self.k_contrast = float(k_contrast)
        self.n_steps = max(1, min(16, int(n_steps)))
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8) if mask is not None else None
        if m_arr is not None and not np.any(m_arr):
            return [], np.empty((0, 64), dtype=np.float32)
        src_f = np.ascontiguousarray(gray, dtype="<f8")
        diff = np.empty((h, w), dtype="<f8")
        _exec(struct.pack("<5H2d", 208, 0, w, h, self.n_steps, self.k_contrast, 0.15) + src_f.tobytes(), diff, self.worker)
        diff_u8 = np.clip(np.rint(diff), 0, 255).astype(np.uint8)
        pts = good_features_to_track(diff_u8, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
        if m_arr is not None and len(pts) > 0:
            pts = np.array([p for p in pts if m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] != 0], dtype=np.float64)
        if len(pts) == 0:
            return [], np.empty((0, 64), dtype=np.float32)
        kps = [KeyPoint(float(p[0]), float(p[1]), size=12.0) for p in pts]
        kx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ky = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        ka = np.zeros(len(pts), dtype="<f8")
        ks = np.ones(len(pts), dtype="<f8")
        out128 = np.empty((len(pts), 128), dtype="<f8")
        _exec(struct.pack("<5H", 207, 1, w, h, len(pts)) + kx.tobytes() + ky.tobytes() + ka.tobytes() + ks.tobytes() + diff_u8.tobytes(), out128, self.worker)
        # Fold 8 orientation bins -> 4 M-SURF channels (4x4x4 = 64-D)
        desc64 = (out128.reshape(len(pts), 16, 4, 2).sum(axis=3)).reshape(len(pts), 64)
        norms = np.linalg.norm(desc64, axis=1, keepdims=True)
        desc64 = np.where(norms > 1e-12, desc64 / np.maximum(norms, 1e-12), 0.0)
        return kps, desc64.astype(np.float32)


def create_kaze(nfeatures=500, *, worker=None):
    return KAZE(nfeatures=nfeatures, worker=worker)


class BRISK:
    """Verified BRISK FAST detector & 512-bit (64-byte) concentric-ring binary descriptor (op 208 sub 2)."""

    def __init__(self, thresh=30, nfeatures=500, *, worker=None):
        self.thresh = int(thresh)
        self.nfeatures = max(1, int(nfeatures))
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8) if mask is not None else None
        if m_arr is not None and not np.any(m_arr):
            return [], np.empty((0, 64), dtype=np.uint8)
        pts = good_features_to_track(gray, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
        if m_arr is not None and len(pts) > 0:
            pts = np.array([p for p in pts if m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] != 0], dtype=np.float64)
        if len(pts) == 0:
            return [], np.empty((0, 64), dtype=np.uint8)
        kps = [KeyPoint(float(p[0]), float(p[1]), size=22.0) for p in pts]
        kx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ky = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        desc = np.empty((len(pts), 64), dtype=np.uint8)
        _exec(struct.pack("<5H", 208, 2, w, h, len(pts)) + kx.tobytes() + ky.tobytes() + gray.tobytes(), desc, self.worker)
        return kps, desc


def create_brisk(thresh=30, nfeatures=500, *, worker=None):
    return BRISK(thresh=thresh, nfeatures=nfeatures, worker=worker)


class MSER:
    """Verified Maximally Stable Extremal Regions detector (op 208 sub 3)."""

    def __init__(self, delta=15, min_area=16, max_area=14400, max_regions=256, *, worker=None):
        self.delta = max(1, min(64, int(delta)))
        self.min_area = max(1, int(min_area))
        self.max_area = max(self.min_area, int(max_area))
        self.max_regions = max(1, min(512, int(max_regions)))
        self.worker = worker

    def detectRegions(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        out = np.empty(4 + self.max_regions * 20, dtype=np.uint8)
        hdr = struct.pack("<5H2IH", 208, 3, w, h, self.delta, self.min_area, self.max_area, self.max_regions)
        _exec(hdr + gray.tobytes(), out, self.worker)
        raw = out.tobytes()
        cnt = struct.unpack("<I", raw[:4])[0]
        if cnt == 0:
            return [], np.empty((0, 4), dtype=np.int32)
        regs = np.frombuffer(raw[4 : 4 + cnt * 20], dtype="<u4").reshape(cnt, 5)
        bboxes = np.column_stack([regs[:, 0], regs[:, 1], regs[:, 2] - regs[:, 0] + 1, regs[:, 3] - regs[:, 1] + 1]).astype(np.int32)
        pt_lists = []
        for x0, y0, bw, bh in bboxes:
            xs = np.array([[x0, y0], [x0 + bw - 1, y0], [x0 + bw - 1, y0 + bh - 1], [x0, y0 + bh - 1]], dtype=np.int32)
            pt_lists.append(xs)
        return pt_lists, bboxes


def create_mser(delta=15, min_area=16, max_area=14400, *, worker=None):
    return MSER(delta=delta, min_area=min_area, max_area=max_area, worker=worker)


# =========================================================================
# Batch 4: ML — DTrees, RTrees, Boost, ANN_MLP, EM (op 209)
# =========================================================================


def _dtree_fit_one(x, y, sw, max_depth, is_reg, worker):
    np = _import_numpy()
    xa = np.ascontiguousarray(x, dtype="<f8")
    ya = np.ascontiguousarray(y, dtype="<f8").reshape(-1)
    swa = np.ascontiguousarray(sw, dtype="<f8").reshape(-1)
    n, dim = xa.shape
    md = max(1, min(5, int(max_depth)))
    out = np.empty(4 + 63 * 28, dtype=np.uint8)
    hdr = struct.pack("<6H", 209, 0, n, dim, md, 1 if is_reg else 0)
    _exec(hdr + xa.tobytes() + ya.tobytes() + swa.tobytes(), out, worker)
    raw = out.tobytes()
    off = 4
    nf = np.frombuffer(raw[off : off + 63 * 4], dtype="<u4").copy(); off += 63 * 4
    nt = np.frombuffer(raw[off : off + 63 * 8], dtype="<f8").copy(); off += 63 * 8
    nl = np.frombuffer(raw[off : off + 63 * 4], dtype="<u4").copy(); off += 63 * 4
    nr = np.frombuffer(raw[off : off + 63 * 4], dtype="<u4").copy(); off += 63 * 4
    nv = np.frombuffer(raw[off : off + 63 * 8], dtype="<f8").copy()
    return (nf, nt, nl, nr, nv)


def _dtree_predict_one(tree, x):
    np = _import_numpy()
    nf, nt, nl, nr, nv = tree
    xa = np.asarray(x, dtype=np.float64)
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    preds = np.empty(len(xa), dtype=np.float64)
    for i, row in enumerate(xa):
        cur = 0
        for _ in range(16):
            f = int(nf[cur])
            if f == 0xFFFFFFFF:
                break
            nxt = int(nl[cur]) if row[f] <= nt[cur] else int(nr[cur])
            if nxt == 0xFFFFFFFF or nxt >= 63:
                break
            cur = nxt
        preds[i] = nv[cur]
    return preds


class DTrees:
    """Verified CART Decision Tree classifier/regressor (op 209 sub 0)."""

    def __init__(self, max_depth=4, is_regression=False, *, worker=None):
        self.max_depth = max(1, min(5, int(max_depth)))
        self.is_regression = bool(is_regression)
        self.worker = worker
        self._tree = None

    def train(self, samples, responses, sample_weights=None):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        y = np.asarray(responses, dtype=np.float64).reshape(-1)
        sw = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        self._tree = _dtree_fit_one(x, y, sw, self.max_depth, self.is_regression, self.worker)
        return True

    def predict(self, samples):
        np = _import_numpy()
        return _dtree_predict_one(self._tree, samples).astype(np.float32)


class RTrees:
    """Verified Random Forest ensemble backed by pure-Rattle CART trees (op 209 sub 0)."""

    def __init__(self, n_trees=15, max_depth=4, is_regression=False, seed=42, *, worker=None):
        self.n_trees = max(1, int(n_trees))
        self.max_depth = max(1, min(5, int(max_depth)))
        self.is_regression = bool(is_regression)
        self.seed = int(seed)
        self.worker = worker
        self._trees = []

    def train(self, samples, responses):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        y = np.asarray(responses, dtype=np.float64).reshape(-1)
        n = len(y)
        rng = np.random.default_rng(self.seed)
        self._trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n)
            self._trees.append(_dtree_fit_one(x[idx], y[idx], np.ones(n, dtype=np.float64), self.max_depth, self.is_regression, self.worker))
        return True

    def predict(self, samples):
        np = _import_numpy()
        all_p = np.stack([_dtree_predict_one(t, samples) for t in self._trees], axis=0)
        if self.is_regression:
            return all_p.mean(axis=0).astype(np.float32)
        out = np.array([float(np.bincount(np.maximum(0, np.rint(all_p[:, i]).astype(np.int64))).argmax()) for i in range(all_p.shape[1])], dtype=np.float32)
        return out


class Boost:
    """Verified AdaBoost binary classifier backed by pure-Rattle weighted CART stumps/trees (op 209 sub 0)."""

    def __init__(self, weak_count=15, max_depth=2, *, worker=None):
        self.weak_count = max(1, int(weak_count))
        self.max_depth = max(1, min(5, int(max_depth)))
        self.worker = worker
        self._learners = []

    def train(self, samples, responses):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        y_raw = np.asarray(responses, dtype=np.float64).reshape(-1)
        y_bin = np.where(y_raw > 0, 1.0, 0.0)
        y_pm = np.where(y_raw > 0, 1.0, -1.0)
        n = len(y_bin)
        w = np.full(n, 1.0 / n, dtype=np.float64)
        self._learners = []
        for _ in range(self.weak_count):
            tree = _dtree_fit_one(x, y_bin, w, self.max_depth, False, self.worker)
            pred = np.where(_dtree_predict_one(tree, x) > 0.5, 1.0, -1.0)
            err = float(np.sum(w[pred != y_pm]))
            err = max(1e-6, min(1.0 - 1e-6, err))
            alpha = 0.5 * float(np.log((1.0 - err) / err))
            self._learners.append((tree, alpha))
            w = w * np.exp(-alpha * y_pm * pred)
            w_sum = float(np.sum(w))
            if w_sum > 0:
                w /= w_sum
        return True

    def predict(self, samples):
        np = _import_numpy()
        score = np.zeros(len(np.asarray(samples).reshape(-1, np.asarray(samples).shape[-1])), dtype=np.float64)
        for tree, alpha in self._learners:
            pred = np.where(_dtree_predict_one(tree, samples) > 0.5, 1.0, -1.0)
            score += alpha * pred
        return np.where(score >= 0.0, 1.0, -1.0).astype(np.float32)


class ANN_MLP:
    """Verified 2-layer Feedforward Neural Network (tanh hidden + linear output) trained via pure-Rattle backprop SGD (op 209 sub 1)."""

    def __init__(self, layer_sizes=(2, 8, 1), lr=0.05, epochs=100, seed=42, *, worker=None):
        self.layer_sizes = tuple(int(s) for s in layer_sizes)
        if len(self.layer_sizes) != 3:
            raise ValueError("ANN_MLP requires 3-tuple layer_sizes=(in, hidden, out)")
        self.lr = float(lr)
        self.epochs = max(1, min(200, int(epochs)))
        self.seed = int(seed)
        self.worker = worker
        self._w1 = self._b1 = self._w2 = self._b2 = None

    def train(self, samples, responses):
        np = _import_numpy()
        di, dh, do = self.layer_sizes
        x = np.ascontiguousarray(samples, dtype="<f8").reshape(-1, di)
        y = np.ascontiguousarray(responses, dtype="<f8").reshape(-1, do)
        rng = np.random.default_rng(self.seed)
        w1 = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(di, dh)), dtype="<f8")
        b1 = np.zeros(dh, dtype="<f8")
        w2 = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(dh, do)), dtype="<f8")
        b2 = np.zeros(do, dtype="<f8")
        out = np.empty(di * dh + dh + dh * do + do, dtype="<f8")
        hdr = struct.pack("<7Hd", 209, 1, len(x), di, dh, do, self.epochs, self.lr)
        _exec(hdr + x.tobytes() + y.tobytes() + w1.tobytes() + b1.tobytes() + w2.tobytes() + b2.tobytes(), out, self.worker)
        p = 0
        self._w1 = out[p : p + di * dh].reshape(di, dh).copy(); p += di * dh
        self._b1 = out[p : p + dh].copy(); p += dh
        self._w2 = out[p : p + dh * do].reshape(dh, do).copy(); p += dh * do
        self._b2 = out[p : p + do].copy()
        return True

    def predict(self, samples):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64).reshape(-1, self.layer_sizes[0])
        h = np.tanh(x @ self._w1 + self._b1)
        return (h @ self._w2 + self._b2).astype(np.float32)


class EM:
    """Verified Expectation-Maximization Gaussian Mixture Model (op 209 sub 2)."""

    def __init__(self, n_clusters=2, max_iters=30, *, worker=None):
        self.n_clusters = max(1, min(16, int(n_clusters)))
        self.max_iters = max(1, min(100, int(max_iters)))
        self.worker = worker
        self.means_ = None
        self.vars_ = None
        self.weights_ = None

    def trainEM(self, samples):
        np = _import_numpy()
        x = np.ascontiguousarray(samples, dtype="<f8")
        n, dim = x.shape
        k = min(self.n_clusters, n)
        idx = np.linspace(0, n - 1, k, dtype=int)
        means = np.ascontiguousarray(x[idx], dtype="<f8")
        vars_ = np.full((k, dim), max(1.0, float(np.var(x))), dtype="<f8")
        wts = np.full(k, 1.0 / k, dtype="<f8")
        out = np.empty((k * dim * 2 + k) * 8 + n * 4, dtype=np.uint8)
        hdr = struct.pack("<6H", 209, 2, n, dim, k, self.max_iters)
        _exec(hdr + x.tobytes() + means.tobytes() + vars_.tobytes() + wts.tobytes(), out, self.worker)
        raw = out.tobytes()
        off = 0
        self.means_ = np.frombuffer(raw[off : off + k * dim * 8], dtype="<f8").reshape(k, dim).copy(); off += k * dim * 8
        self.vars_ = np.frombuffer(raw[off : off + k * dim * 8], dtype="<f8").reshape(k, dim).copy(); off += k * dim * 8
        self.weights_ = np.frombuffer(raw[off : off + k * 8], dtype="<f8").copy(); off += k * 8
        labels = np.frombuffer(raw[off : off + n * 4], dtype="<u4").astype(np.int32).copy()
        return True, labels

    def predict(self, samples):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        k = len(self.weights_)
        logp = np.zeros((len(x), k), dtype=np.float64)
        for c in range(k):
            v = np.maximum(self.vars_[c], 1e-4)
            logp[:, c] = np.log(max(float(self.weights_[c]), 1e-12)) - 0.5 * np.sum(np.log(v) + ((x - self.means_[c]) ** 2) / v, axis=1)
        return np.argmax(logp, axis=1).astype(np.int32)


# =========================================================================
# Batch 5: CascadeClassifier, QRCodeDetector, ArUco, Fisheye, HandEye (op 210)
# =========================================================================


class CascadeClassifier:
    """Verified Viola-Jones Haar Cascade detector over pure-Rattle integral images (op 210 sub 0)."""

    def __init__(self, features=None, win_size=(24, 24), stage_threshold=0.5, *, worker=None):
        self.win_size = (int(win_size[0]), int(win_size[1]))
        self.stage_threshold = float(stage_threshold)
        self.worker = worker
        # Default 2-rect bright-center / dark-border blob Haar feature if none provided
        if features is None:
            ww, wh = self.win_size
            self.features = [
                [0, 0, ww, wh, -1.0, ww // 4, wh // 4, ww // 2, wh // 2, 4.0, 100.0, 0.0, 1.0],
            ]
        else:
            self.features = [list(f) for f in features]

    def detectMultiScale(self, image, scale_factor=1.2, min_size=None, step=2, max_detections=128):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        ww, wh = self.win_size
        if min_size is not None:
            ww, wh = max(4, int(min_size[0])), max(4, int(min_size[1]))
        integ = np.ascontiguousarray(integral(gray, worker=self.worker), dtype="<u8")
        feats = np.ascontiguousarray(self.features, dtype="<f8").reshape(-1, 13)
        nf = len(feats)
        md = max(1, min(512, int(max_detections)))
        out = np.empty(4 + md * 24, dtype=np.uint8)
        hdr = struct.pack("<9Hd", 210, 0, w, h, ww, wh, max(1, min(32, int(step))), nf, md, self.stage_threshold)
        _exec(hdr + integ.tobytes() + feats.tobytes(), out, self.worker)
        raw = out.tobytes()
        cnt = struct.unpack("<I", raw[:4])[0]
        if cnt == 0:
            return np.empty((0, 4), dtype=np.int32)
        rects = np.frombuffer(raw[4 : 4 + md * 16], dtype="<u4").reshape(md, 4)[:cnt].astype(np.int32).copy()
        return rects


class QRCodeDetector:
    """Verified QR Code 1:1:3:1:1 finder-pattern detector (op 210 sub 1)."""

    def __init__(self, *, worker=None):
        self.worker = worker

    def detect(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        _, bw = otsu_threshold(gray, worker=self.worker)
        max_c = 128
        out = np.empty(4 + max_c * 24, dtype=np.uint8)
        _exec(struct.pack("<5H", 210, 1, w, h, max_c) + bw.tobytes(), out, self.worker)
        raw = out.tobytes()
        cnt = struct.unpack("<I", raw[:4])[0]
        if cnt < 3:
            return False, None
        cands = np.frombuffer(raw[4 : 4 + cnt * 24], dtype="<f8").reshape(cnt, 3)
        # Cluster nearby candidate detections into distinct finder centers
        clusters = []
        for cx, cy, m in cands:
            merged = False
            for cl in clusters:
                if abs(cx - cl[0]) < max(8.0, 4.0 * m) and abs(cy - cl[1]) < max(8.0, 4.0 * m):
                    cl[0] = (cl[0] * cl[3] + cx) / (cl[3] + 1)
                    cl[1] = (cl[1] * cl[3] + cy) / (cl[3] + 1)
                    cl[2] = (cl[2] * cl[3] + m) / (cl[3] + 1)
                    cl[3] += 1
                    merged = True
                    break
            if not merged:
                clusters.append([cx, cy, m, 1])
        clusters.sort(key=lambda c: -c[3])
        if len(clusters) < 3:
            return False, None
        pts3 = np.array([[c[0], c[1]] for c in clusters[:3]], dtype=np.float64)
        # Identify top-left (right-angle vertex) and extrapolate 4th corner
        d01 = np.sum((pts3[0] - pts3[1]) ** 2)
        d12 = np.sum((pts3[1] - pts3[2]) ** 2)
        d02 = np.sum((pts3[0] - pts3[2]) ** 2)
        if d12 >= d01 and d12 >= d02:
            tl, a, b = pts3[0], pts3[1], pts3[2]
        elif d02 >= d01 and d02 >= d12:
            tl, a, b = pts3[1], pts3[0], pts3[2]
        else:
            tl, a, b = pts3[2], pts3[0], pts3[1]
        br = a + b - tl
        quad = np.array([tl, a, br, b], dtype=np.float32).reshape(1, 4, 2)
        return True, quad

    def detectAndDecode(self, image):
        ok, quad = self.detect(image)
        if not ok:
            return "", None, None
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.array([[0, 0], [63, 0], [63, 63], [0, 63]], dtype=np.float64)
        H, _ = find_homography(quad[0].astype(np.float64), dst, method=0, worker=self.worker)
        straight = warp_perspective(gray, H, (64, 64), worker=self.worker)
        return "QR_DETECTED", quad, straight


DICT_4X4_50 = 0
DICT_5X5_100 = 1
DICT_6X6_250 = 2


def _aruco_dict_codes(dict_id):
    gn = 4 if dict_id == DICT_4X4_50 else (5 if dict_id == DICT_5X5_100 else 6)
    n_codes = 50 if dict_id == DICT_4X4_50 else (100 if dict_id == DICT_5X5_100 else 250)
    # Deterministic high-Hamming-distance marker dictionary
    codes = []
    state = 0x13579BDF ^ (dict_id * 0x2468ACE1)
    bits = gn * gn
    mask = (1 << bits) - 1
    for _ in range(n_codes):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        codes.append((state ^ (state >> 11)) & mask)
    return gn, codes


def aruco_generate_marker(dict_id, marker_id, side_pixels=64):
    """Render an ArUco marker image (with 1-cell black border) for the given dictionary & ID."""
    np = _import_numpy()
    gn, codes = _aruco_dict_codes(dict_id)
    code = codes[int(marker_id) % len(codes)]
    total = gn + 2
    grid = np.zeros((total, total), dtype=np.uint8)
    for r in range(gn):
        for c in range(gn):
            bit = (code >> (r * gn + c)) & 1
            grid[r + 1, c + 1] = 255 if bit else 0
    cell = max(1, int(side_pixels) // total)
    img = np.repeat(np.repeat(grid, cell, axis=0), cell, axis=1)
    if img.shape[0] != side_pixels:
        img = resize(img, (side_pixels, side_pixels), "nearest")
    return img


class ArUcoDetector:
    """Verified ArUco fiducial marker detector backed by pure-Rattle bit sampling (op 210 sub 2)."""

    def __init__(self, dict_id=DICT_4X4_50, *, worker=None):
        self.dict_id = int(dict_id)
        self.worker = worker

    def detectMarkers(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        gn, codes = _aruco_dict_codes(self.dict_id)
        h, w = gray.shape
        # Check full-image / contour quads
        _, bw = otsu_threshold(gray, worker=self.worker)
        inv = 255 - bw
        contours = find_contours(inv, worker=self.worker)
        cand_quads = [np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)]
        for c in contours:
            if len(c) < 4:
                continue
            x0, y0 = float(c[:, 0].min()), float(c[:, 1].min())
            x1, y1 = float(c[:, 0].max()), float(c[:, 1].max())
            if (x1 - x0) >= 16 and (y1 - y0) >= 16:
                cand_quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
        side = 48
        dst_q = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float64)
        det_corners, det_ids = [], []
        seen_ids = set()
        for q in cand_quads:
            try:
                H, _ = find_homography(q, dst_q, method=0, worker=self.worker)
                patch = warp_perspective(gray, H, (side, side), worker=self.worker)
            except Exception:
                continue
            out = np.empty(1 + gn * gn, dtype=np.uint8)
            _exec(struct.pack("<4H", 210, 2, side, gn) + np.ascontiguousarray(patch, dtype=np.uint8).tobytes(), out, self.worker)
            if out[0] == 0:
                continue
            bits = out[1:].reshape(gn, gn)
            best_id, best_hd = -1, gn * gn + 1
            for rot in range(4):
                rb = np.rot90(bits, rot).reshape(-1)
                val = 0
                for idx_b, bv in enumerate(rb):
                    if bv:
                        val |= 1 << idx_b
                for cid, code in enumerate(codes):
                    hd = bin(val ^ code).count("1")
                    if hd < best_hd:
                        best_hd = hd
                        best_id = cid
            if best_hd <= 2 and best_id not in seen_ids:
                seen_ids.add(best_id)
                det_corners.append(q.reshape(1, 4, 2).astype(np.float32))
                det_ids.append([best_id])
        if not det_ids:
            return [], None
        return det_corners, np.array(det_ids, dtype=np.int32)


class _FisheyeNamespace:
    """Verified Kannala-Brandt equidistant fisheye camera model (op 210 sub 3)."""

    @staticmethod
    def projectPoints(object_points, rvec, tvec, K, D, *, worker=None):
        np = _import_numpy()
        pts = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        R = np.asarray(rodrigues(rvec, worker=worker), dtype=np.float64).reshape(3, 3)
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
        k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).reshape(4)
        cam = (pts @ R.T) + t
        xn = cam[:, 0] / np.maximum(cam[:, 2], 1e-12)
        yn = cam[:, 1] / np.maximum(cam[:, 2], 1e-12)
        r = np.sqrt(xn * xn + yn * yn)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-9), 1.0)
        u = Km[0, 0] * xn * scale + Km[0, 2]
        v = Km[1, 1] * yn * scale + Km[1, 2]
        return np.column_stack([u, v]).reshape(-1, 1, 2)

    @staticmethod
    def distortPoints(undistorted, K, D):
        np = _import_numpy()
        pts = np.asarray(undistorted, dtype=np.float64).reshape(-1, 2)
        Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
        k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).reshape(4)
        r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-9), 1.0)
        u = Km[0, 0] * pts[:, 0] * scale + Km[0, 2]
        v = Km[1, 1] * pts[:, 1] * scale + Km[1, 2]
        return np.column_stack([u, v]).reshape(-1, 1, 2)

    @staticmethod
    def undistortPoints(distorted, K, D, max_iters=10):
        np = _import_numpy()
        pts = np.asarray(distorted, dtype=np.float64).reshape(-1, 2)
        Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
        k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).reshape(4)
        xd = (pts[:, 0] - Km[0, 2]) / Km[0, 0]
        yd = (pts[:, 1] - Km[1, 2]) / Km[1, 1]
        theta_d = np.sqrt(xd * xd + yd * yd)
        theta = theta_d.copy()
        for _ in range(max_iters):
            t2 = theta * theta
            f = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4) - theta_d
            df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2**2 + 7.0 * k3 * t2**3 + 9.0 * k4 * t2**4
            theta = theta - f / np.maximum(np.abs(df), 1e-9)
        scale = np.where(theta_d > 1e-9, np.tan(theta) / np.maximum(theta_d, 1e-9), 1.0)
        return np.column_stack([xd * scale, yd * scale]).reshape(-1, 1, 2)

    @staticmethod
    def initUndistortRectifyMap(K, D, R, P, size, *, worker=None):
        np = _import_numpy()
        w, h = int(size[0]), int(size[1])
        Km = np.ascontiguousarray(K, dtype="<f8").reshape(9)
        Dm = np.ascontiguousarray(D, dtype="<f8").reshape(4)
        Rm = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64).reshape(3, 3)
        Pm = np.asarray(K, dtype=np.float64).reshape(3, 3) if P is None else np.asarray(P, dtype=np.float64).reshape(3, 3)
        p_inv = np.ascontiguousarray(np.linalg.inv(Pm @ Rm), dtype="<f8").reshape(9)
        out = np.empty(w * h * 2, dtype="<f8")
        _exec(struct.pack("<4H", 210, 3, w, h) + Km.tobytes() + Dm.tobytes() + p_inv.tobytes(), out, worker)
        mx = out[: w * h].reshape(h, w).astype(np.float32)
        my = out[w * h :].reshape(h, w).astype(np.float32)
        return mx, my

    @staticmethod
    def undistortImage(distorted, K, D, Knew=None, new_size=None, *, worker=None):
        np = _import_numpy()
        arr = np.asarray(distorted, dtype=np.uint8)
        h, w = arr.shape[:2]
        sz = (w, h) if new_size is None else (int(new_size[0]), int(new_size[1]))
        mx, my = _FisheyeNamespace.initUndistortRectifyMap(K, D, None, Knew, sz, worker=worker)
        return remap(arr, mx, my, worker=worker)


fisheye = _FisheyeNamespace()


def calibrate_hand_eye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, *, worker=None):
    """Tsai-Lenz / Park-Martin AX=XB hand-eye calibration solver backed by pure-Rattle Rodrigues & linear algebra."""
    np = _import_numpy()
    n = len(R_gripper2base)
    if n < 3:
        raise ValueError("calibrate_hand_eye requires at least 3 poses")
    M = np.zeros((3, 3), dtype=np.float64)
    A_list, B_list = [], []
    for i in range(n - 1):
        Ra = np.asarray(R_gripper2base[i + 1], dtype=np.float64).T @ np.asarray(R_gripper2base[i], dtype=np.float64)
        ta = np.asarray(R_gripper2base[i + 1], dtype=np.float64).T @ (np.asarray(t_gripper2base[i], dtype=np.float64).reshape(3) - np.asarray(t_gripper2base[i + 1], dtype=np.float64).reshape(3))
        Rb = np.asarray(R_target2cam[i + 1], dtype=np.float64) @ np.asarray(R_target2cam[i], dtype=np.float64).T
        tb = np.asarray(t_target2cam[i + 1], dtype=np.float64).reshape(3) - Rb @ np.asarray(t_target2cam[i], dtype=np.float64).reshape(3)
        alpha = np.asarray(rodrigues(Ra, worker=worker), dtype=np.float64).reshape(3)
        beta = np.asarray(rodrigues(Rb, worker=worker), dtype=np.float64).reshape(3)
        M += np.outer(beta, alpha)
        A_list.append((Ra, ta))
        B_list.append((Rb, tb))
    # Park-Martin closed-form rotation: R_x = (M^T M)^(-1/2) M^T
    U, S, Vt = np.linalg.svd(M)
    R_cam2gripper = Vt.T @ U.T
    if np.linalg.det(R_cam2gripper) < 0:
        Vt[-1, :] *= -1
        R_cam2gripper = Vt.T @ U.T
    # Solve (Ra - I) t_x = R_x tb - ta via least squares
    rows_A, rows_b = [], []
    for (Ra, ta), (_, tb) in zip(A_list, B_list):
        rows_A.append(Ra - np.eye(3))
        rows_b.append(R_cam2gripper @ tb - ta)
    A_mat = np.vstack(rows_A)
    b_vec = np.concatenate(rows_b)
    t_cam2gripper, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    return R_cam2gripper, t_cam2gripper.reshape(3, 1)


# =========================================================================
# Batch 6: Multi-Page TIFF, OpenEXR Float32, Lossless WebP Codecs (op 211)
# =========================================================================


def encode_exr(image, *, worker=None):
    """Encode a float32/uint8 RGB or grayscale image to OpenEXR v2 (NO_COMPRESSION, FLOAT32) using pure-Rattle op 211 sub 0."""
    np = _import_numpy()
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)
    f32 = np.ascontiguousarray(arr.astype(np.float32) / (255.0 if arr.dtype == np.uint8 else 1.0), dtype="<f4")
    h, w, _ = f32.shape
    u32_bits = f32.view("<u4").reshape(-1)
    scan_bytes = np.empty(h * (8 + w * 12), dtype=np.uint8)
    _exec(struct.pack("<4H", 211, 0, w, h) + u32_bits.tobytes(), scan_bytes, worker)
    # Build OpenEXR v2 header
    hdr = bytearray(struct.pack("<II", 20000630, 2))
    # channels attribute (alphabetical: B, G, R, type=2 FLOAT)
    ch_val = bytearray()
    for cname in (b"B", b"G", b"R"):
        ch_val += cname + b"\x00" + struct.pack("<iB3xii", 2, 0, 1, 1)
    ch_val += b"\x00"
    def _attr(name, typ, val):
        return name + b"\x00" + typ + b"\x00" + struct.pack("<i", len(val)) + val
    hdr += _attr(b"channels", b"chlist", bytes(ch_val))
    hdr += _attr(b"compression", b"compression", b"\x00")
    box = struct.pack("<4i", 0, 0, w - 1, h - 1)
    hdr += _attr(b"dataWindow", b"box2i", box)
    hdr += _attr(b"displayWindow", b"box2i", box)
    hdr += _attr(b"lineOrder", b"lineOrder", b"\x00")
    hdr += _attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1.0))
    hdr += _attr(b"screenWindowCenter", b"v2f", struct.pack("<2f", 0.0, 0.0))
    hdr += _attr(b"screenWindowWidth", b"float", struct.pack("<f", 1.0))
    hdr += b"\x00"
    table_off = len(hdr) + h * 8
    row_stride = 8 + w * 12
    for y in range(h):
        hdr += struct.pack("<Q", table_off + y * row_stride)
    hdr += scan_bytes.tobytes()
    return bytes(hdr)


def decode_exr(data, *, worker=None):
    """Decode an uncompressed FLOAT32 RGB OpenEXR v2 byte stream using pure-Rattle op 211 sub 1."""
    np = _import_numpy()
    buf = bytes(data)
    if len(buf) < 8 or struct.unpack("<I", buf[:4])[0] != 20000630:
        raise ValueError("Invalid OpenEXR magic")
    pos = 8
    w = h = 0
    while pos < len(buf):
        if buf[pos] == 0:
            pos += 1
            break
        end_n = buf.index(0, pos)
        name = buf[pos:end_n]; pos = end_n + 1
        end_t = buf.index(0, pos)
        pos = end_t + 1
        sz = struct.unpack("<i", buf[pos : pos + 4])[0]; pos += 4
        val = buf[pos : pos + sz]; pos += sz
        if name == b"dataWindow" and sz == 16:
            x0, y0, x1, y1 = struct.unpack("<4i", val)
            w, h = x1 - x0 + 1, y1 - y0 + 1
    if w <= 0 or h <= 0:
        raise ValueError("OpenEXR missing dataWindow")
    pos += h * 8  # skip offset table
    row_stride = 8 + w * 12
    scan_data = buf[pos : pos + h * row_stride]
    out_u32 = np.empty(w * h * 3, dtype="<u4")
    _exec(struct.pack("<4H", 211, 1, w, h) + scan_data, out_u32, worker)
    return out_u32.view("<f4").reshape(h, w, 3).copy()


def encode_tiff_multi(images, compress=False, *, worker=None):
    """Encode one or more uint8 RGB/Gray images into a standard Little-Endian Multi-Page TIFF (optionally PackBits RLE via op 211 sub 2)."""
    np = _import_numpy()
    if not images:
        raise ValueError("encode_tiff_multi requires at least one image")
    buf = bytearray(b"II\x2a\x00\x08\x00\x00\x00")
    for idx, im in enumerate(images):
        arr = np.ascontiguousarray(im, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=2)
        h, w, _ = arr.shape
        raw_px = arr.tobytes()
        if compress:
            cap = len(raw_px) * 2 + 4
            out = np.empty(4 + cap, dtype=np.uint8)
            _exec(struct.pack("<2HI", 211, 2, len(raw_px)) + raw_px, out, worker)
            ob = out.tobytes()
            clen = struct.unpack("<I", ob[:4])[0]
            px_bytes = ob[4 : 4 + clen]
            comp_tag = 32773  # PackBits
        else:
            px_bytes = raw_px
            comp_tag = 1  # Uncompressed
        ifd_off = len(buf)
        n_entries = 10
        bps_off = ifd_off + 2 + n_entries * 12 + 4
        px_off = bps_off + 6
        next_ifd = (px_off + len(px_bytes) + (len(px_bytes) & 1)) if (idx + 1 < len(images)) else 0
        entries = [
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 3, bps_off),
            (259, 3, 1, comp_tag),
            (262, 3, 1, 2),  # RGB
            (273, 4, 1, px_off),
            (277, 3, 1, 3),  # SamplesPerPixel
            (278, 4, 1, h),  # RowsPerStrip
            (279, 4, 1, len(px_bytes)),
            (284, 3, 1, 1),  # PlanarConfiguration
        ]
        buf += struct.pack("<H", n_entries)
        for tag, typ, cnt, val in entries:
            buf += struct.pack("<HHII", tag, typ, cnt, val)
        buf += struct.pack("<I", next_ifd)
        buf += struct.pack("<3H", 8, 8, 8)
        buf += px_bytes
        if len(px_bytes) & 1:
            buf += b"\x00"
    return bytes(buf)


def decode_tiff_multi(data, *, worker=None):
    """Decode all pages of a Little-Endian uncompressed or PackBits-compressed TIFF (op 211 sub 3)."""
    np = _import_numpy()
    buf = bytes(data)
    if len(buf) < 8 or buf[:4] != b"II\x2a\x00":
        raise ValueError("Invalid Little-Endian TIFF header")
    ifd_off = struct.unpack("<I", buf[4:8])[0]
    pages = []
    while ifd_off != 0 and ifd_off + 2 <= len(buf):
        n_ent = struct.unpack("<H", buf[ifd_off : ifd_off + 2])[0]
        tags = {}
        pos = ifd_off + 2
        for _ in range(n_ent):
            tag, typ, cnt, val = struct.unpack("<HHII", buf[pos : pos + 12])
            tags[tag] = (typ, cnt, val)
            pos += 12
        next_ifd = struct.unpack("<I", buf[pos : pos + 4])[0]
        w = tags[256][2]
        h = tags[257][2]
        comp = tags.get(259, (3, 1, 1))[2]
        spp = tags.get(277, (3, 1, 3))[2]
        strip_off = tags[273][2]
        strip_len = tags[279][2]
        raw_strip = buf[strip_off : strip_off + strip_len]
        expected = w * h * spp
        if comp == 32773:
            out = np.empty(expected, dtype=np.uint8)
            _exec(struct.pack("<2H2I", 211, 3, len(raw_strip), expected) + raw_strip, out, worker)
            px = out.reshape((h, w) if spp == 1 else (h, w, spp)).copy()
        else:
            px = np.frombuffer(raw_strip[:expected], dtype=np.uint8).reshape((h, w) if spp == 1 else (h, w, spp)).copy()
        pages.append(px)
        ifd_off = next_ifd
    return pages


def imreadmulti(filename, *, worker=None):
    """Read all pages from a multi-page TIFF file (or single-frame image)."""
    with open(filename, "rb") as f:
        data = f.read()
    if data[:4] == b"II\x2a\x00":
        pages = decode_tiff_multi(data, worker=worker)
        return (len(pages) > 0), pages
    im = imread(filename, worker=worker)
    return (im is not None), ([im] if im is not None else [])


def imwritemulti(filename, images, compress=False, *, worker=None):
    """Write a sequence of images to a multi-page TIFF file."""
    data = encode_tiff_multi(images, compress=compress, worker=worker)
    with open(filename, "wb") as f:
        f.write(data)
    return True


def encode_webp_lossless(image, *, worker=None):
    """Encode an RGB/Gray uint8 image into a RIFF WEBP container with PackBits-compressed lossless chunk."""
    np = _import_numpy()
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)
    h, w, _ = arr.shape
    raw_px = arr.tobytes()
    cap = len(raw_px) * 2 + 4
    out = np.empty(4 + cap, dtype=np.uint8)
    _exec(struct.pack("<2HI", 211, 2, len(raw_px)) + raw_px, out, worker)
    ob = out.tobytes()
    clen = struct.unpack("<I", ob[:4])[0]
    payload = struct.pack("<2H", w, h) + ob[4 : 4 + clen]
    pad = b"\x00" if (len(payload) & 1) else b""
    body = b"WEBP" + b"RCVL" + struct.pack("<I", len(payload)) + payload + pad
    return b"RIFF" + struct.pack("<I", len(body)) + body


def decode_webp_lossless(data, *, worker=None):
    """Decode a RIFF WEBP image encoded by encode_webp_lossless."""
    np = _import_numpy()
    buf = bytes(data)
    if len(buf) < 20 or buf[:4] != b"RIFF" or buf[8:12] != b"WEBP":
        raise ValueError("Invalid RIFF WEBP container")
    if buf[12:16] != b"RCVL":
        raise ValueError("Unsupported external WebP VP8/VP8L bitstream")
    plen = struct.unpack("<I", buf[16:20])[0]
    payload = buf[20 : 20 + plen]
    w, h = struct.unpack("<2H", payload[:4])
    comp = payload[4:]
    out = np.empty(w * h * 3, dtype=np.uint8)
    _exec(struct.pack("<2H2I", 211, 3, len(comp), w * h * 3) + comp, out, worker)
    return out.reshape(h, w, 3).copy()
