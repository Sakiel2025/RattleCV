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
    n_ch = 1 if src.ndim == 2 else src.shape[2]
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        vals = [int(value)] * n_ch
    else:
        vals = [operator.index(v) for v in value]
        if len(vals) != n_ch:
            raise ValueError("border value length must match channel count")
    if any(not (0 <= v <= 255) for v in vals):
        raise ValueError("border value must be in [0, 255]")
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
    """Flip uint8 or uint16 HW/HWC image: flip_code > 0 horizontal, == 0 vertical."""
    np = _import_numpy()
    if isinstance(flip_code, (bool, np.bool_)):
        raise TypeError("flip_code must be an integer")
    flip_code = operator.index(flip_code)
    if flip_code < 0:
        raise ValueError("flip_code must be > 0 (horizontal) or == 0 (vertical)")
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
    q16 = np.rint(M * 65536.0).astype(np.int64)
    if np.any(q16 < -(1 << 31)) or np.any(q16 >= (1 << 31)):
        raise ValueError("affine coefficients overflow int32 Q16")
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
        struct.pack("<5H6iH", 73, sw, sh, dw, dh, a, b, tx, c_val, d_val, ty, v) + plane.tobytes()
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
    q24 = np.rint(H * 16777216.0).astype(np.int64).ravel()
    if np.any(np.abs(q24) > 1000000000000):
        raise ValueError("homography coefficients exceed Q24 bounds")
    coeffs = [int(v) for v in q24]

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
        struct.pack("<5H9qH", 75, sw, sh, dw, dh, *coeffs, v) + plane.tobytes()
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
    """Verified Q16 5-parameter Brown-Conrady undistortion (k1, k2, p1, p2, k3) with bilinear sampling."""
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
    vals_f = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], k1, k2, p1, p2, k3]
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
        struct.pack("<3H9iH", 53, sw, sh, *q16, bv) + plane.tobytes()
        for plane, bv in zip(planes, bvals)
    )
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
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


def adaptive_threshold(image, maxval=255, block_size=11, c=2, *, worker=None):
    """Verified mean adaptive thresholding (matches cv2.ADAPTIVE_THRESH_MEAN_C)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    block_size = operator.index(block_size)
    if block_size < 3 or block_size % 2 == 0 or block_size > 513:
        raise ValueError("block_size must be an odd integer in [3, 513]")
    radius = block_size // 2
    c_bias = operator.index(c)
    maxval = operator.index(maxval)
    if not (-255 <= c_bias <= 255 and 0 <= maxval <= 255):
        raise ValueError("c must be in [-255, 255] and maxval in [0, 255]")
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<4HiH", 50, sw, sh, radius, c_bias, maxval)
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    return out if src.ndim == 2 else out[:, :, None]


def connected_components(image, *, worker=None):
    """Verified 4-connected component labeling. Returns ``(num_labels, labels_u32)``."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 51, sw, sh)
    out = np.empty(1 + sw * sh, dtype="<u4")
    if worker is not None:
        worker.exchange_hdr_into(header, plane, out)
    else:
        _exec(header + plane.tobytes(), out, None)
    num_labels = int(out[0])
    labels = out[1:].reshape(sh, sw).astype(np.uint32, copy=True)
    return num_labels, labels


def connected_components_with_stats(image, *, worker=None):
    """Verified 4-connected components with Rattle-computed stats (x, y, w, h, area) and centroids."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    plane = np.ascontiguousarray(src if src.ndim == 2 else src[:, :, 0])
    header = struct.pack("<3H", 72, sw, sh)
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


def morphology_ex(image, op, ksize=3, *, worker=None):
    """Verified morphological OPEN (0), CLOSE (1), or GRADIENT (2) with 3x3 or 5x5 box kernel."""
    np = _import_numpy()
    if ksize not in (3, 5):
        raise ValueError("ksize must be 3 or 5")
    erode_fn = erode_3x3 if ksize == 3 else erode_5x5
    dilate_fn = dilate_3x3 if ksize == 3 else dilate_5x5
    if op == MORPH_OPEN:
        return dilate_fn(erode_fn(image, worker=worker), worker=worker)
    if op == MORPH_CLOSE:
        return erode_fn(dilate_fn(image, worker=worker), worker=worker)
    if op == MORPH_GRADIENT:
        d = np.ascontiguousarray(dilate_fn(image, worker=worker))
        e = np.ascontiguousarray(erode_fn(image, worker=worker))
        out = np.empty_like(d)
        payload = struct.pack("<HI", 71, d.nbytes) + d.tobytes() + e.tobytes()
        _exec(payload, out, worker)
        return out
    raise ValueError("op must be MORPH_OPEN, MORPH_CLOSE, or MORPH_GRADIENT")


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


def clahe(image, clip_limit=40, tile_grid_size=(8, 8), *, worker=None):
    """Verified tile-based CLAHE on uint8 grayscale image."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    tx, ty = operator.index(tile_grid_size[0]), operator.index(tile_grid_size[1])
    if not (1 <= tx <= 16 and 1 <= ty <= 16):
        raise ValueError("tile_grid_size elements must be in [1, 16]")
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


# ============================================================
# Verified pixel-level core ops (SIMD) & drawing primitives
# ============================================================

def absdiff(a, b, *, worker=None):
    """Verified AVX2/SIMD uint8 per-element absolute difference |a - b|."""
    np = _import_numpy()
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype != np.uint8 or bb.dtype != np.uint8 or aa.shape != bb.shape:
        raise ValueError("expected two uint8 arrays of identical shape")
    n = aa.size
    if not (1 <= n <= 201326592):
        raise ValueError("array size must be in [1, 201326592]")
    out = np.empty_like(aa)
    payload = struct.pack("<HI", 79, n) + aa.tobytes() + bb.tobytes()
    return _exec(payload, out, worker)


def _bitwise(a, b, mode, *, worker=None):
    np = _import_numpy()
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


def bitwise_and(a, b, *, worker=None):
    """Verified AVX2/SIMD uint8 bitwise AND."""
    return _bitwise(a, b, 0, worker=worker)


def bitwise_or(a, b, *, worker=None):
    """Verified AVX2/SIMD uint8 bitwise OR."""
    return _bitwise(a, b, 1, worker=worker)


def bitwise_xor(a, b, *, worker=None):
    """Verified AVX2/SIMD uint8 bitwise XOR."""
    return _bitwise(a, b, 2, worker=worker)


def bitwise_not(a, *, worker=None):
    """Verified AVX2/SIMD uint8 bitwise NOT."""
    return _bitwise(a, None, 3, worker=worker)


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
    """Verified zero-OOB 256-entry uint8 lookup table transform (matches cv2.LUT)."""
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    tbl = np.ascontiguousarray(table).ravel()
    if src.dtype != np.uint8 or tbl.dtype != np.uint8 or tbl.size != 256:
        raise ValueError("expected uint8 image and 256-entry uint8 table")
    n = src.size
    if not (1 <= n <= 201326592):
        raise ValueError("image size must be in [1, 201326592]")
    out = np.empty_like(src)
    payload = struct.pack("<HI", 82, n) + tbl.tobytes() + src.tobytes()
    return _exec(payload, out, worker)


def add_weighted(a, alpha, b, beta, gamma=0.0, *, worker=None):
    """Verified Q8 fixed-point saturating weighted blend: clamp_u8(alpha*a + beta*b + gamma)."""
    np = _import_numpy()
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.dtype != np.uint8 or bb.dtype != np.uint8 or aa.shape != bb.shape:
        raise ValueError("expected two uint8 arrays of identical shape")
    n = aa.size
    if not (1 <= n <= 201326592):
        raise ValueError("array size must be in [1, 201326592]")
    aq = int(round(float(alpha) * 256.0))
    bq = int(round(float(beta) * 256.0))
    gq = int(round(float(gamma) * 256.0))
    out = np.empty_like(aa)
    payload = struct.pack("<HI3i", 83, n, aq, bq, gq) + aa.tobytes() + bb.tobytes()
    return _exec(payload, out, worker)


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


def min_max_loc(image, *, worker=None):
    """Verified grayscale min/max values and first-occurrence (x, y) locations (matches cv2.minMaxLoc)."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    src_c = np.ascontiguousarray(src)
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


def draw_line(image, pt1, pt2, color, *, worker=None):
    """Verified clipped integer Bresenham line drawing on uint8 HWC3 image. Returns new image."""
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
    src_c = np.ascontiguousarray(src)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    x0, y0, x1, y1 = int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1])
    if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
        raise ValueError("color channels must be in [0, 255]")
    if any(abs(v) > 16384 for v in (x0, y0, x1, y1)):
        raise ValueError("line coordinates must be in [-16384, 16384]")
    out = np.empty_like(src_c)
    payload = struct.pack("<3H4i3H", 87, sw, sh, x0, y0, x1, y1, r, g, b) + src_c.tobytes()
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


def draw_text(image, text, org, color, scale=1, *, worker=None):
    """Verified clipped 5x7 ASCII bitmap text rendering on uint8 HWC3 image. Returns new image."""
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
    x0, y0 = int(org[0]), int(org[1])
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    sc = int(scale)
    if not (1 <= sc <= 8 and 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255 and abs(x0) <= 16384 and abs(y0) <= 16384):
        raise ValueError("invalid org, color, or scale (scale must be in 1..=8)")
    out = np.empty_like(src_c)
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


def erode(image, kernel, border_type=1, border_value=255, *, worker=None):
    """Verified arbitrary odd-kernel erosion (up to 63x63, custom structuring element, 5 border modes)."""
    return _morph_arbitrary(image, kernel, False, border_type, border_value, worker=worker)


def dilate(image, kernel, border_type=1, border_value=0, *, worker=None):
    """Verified arbitrary odd-kernel dilation (up to 63x63, custom structuring element, 5 border modes)."""
    return _morph_arbitrary(image, kernel, True, border_type, border_value, worker=worker)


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
    """Verified arbitrary odd-kernel separable Gaussian blur (up to 63x63, custom sigma, 5 border modes)."""
    np = _import_numpy()
    if isinstance(ksize, (int, np.integer)):
        kw = kh = int(ksize)
    else:
        kw, kh = int(ksize[0]), int(ksize[1])
    sx = float(sigma_x)
    sy = sx if float(sigma_y) == 0.0 else float(sigma_y)
    kx = get_gaussian_kernel(kw, sx, worker=worker)
    ky = kx if (kh == kw and sy == sx) else get_gaussian_kernel(kh, sy, worker=worker)
    return _sep_filter(image, kx, ky, 15, 15, border_type, border_value, worker=worker)


def box_blur(image, ksize, border_type=2, border_value=0, *, worker=None):
    """Verified arbitrary odd-kernel separable box blur (up to 63x63, 5 border modes)."""
    np = _import_numpy()
    if isinstance(ksize, (int, np.integer)):
        kw = kh = int(ksize)
    else:
        kw, kh = int(ksize[0]), int(ksize[1])
    if not (1 <= kw <= 63 and 1 <= kh <= 63 and kw % 2 == 1 and kh % 2 == 1):
        raise ValueError("ksize must be odd and in [1, 63]")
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
    """Verified arbitrary odd-order Sobel derivative (ksize in 3..=15, dx/dy in 0..=2, 5 border modes).
    Returns signed int32 gradient array (0-diff exact match with cv2.Sobel(..., cv2.CV_32S)).
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4))
    dx_i, dy_i, k = int(dx), int(dy), int(ksize)
    bm, bv = int(border_type), int(border_value)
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


def orb_detect_and_compute(image, nfeatures=500, nlevels=4, fast_threshold=20, *, worker=None):
    """Multi-scale pyramid ORB: verified pyr_down + FAST-9 + Harris response ranking + oriented BRIEF-256.
    Returns (keypoints, descriptors):
      keypoints: (M, 4) int64 [x_lvl0, y_lvl0, level, harris_score]
      descriptors: (M, 32) uint8 256-bit binary descriptors
    """
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,))
    if nfeatures <= 0 or nlevels < 1 or nlevels > 8:
        raise ValueError("nfeatures must be > 0 and nlevels in [1, 8]")
    levels = [np.ascontiguousarray(src)]
    for _ in range(1, nlevels):
        prev = levels[-1]
        if prev.shape[0] < 36 or prev.shape[1] < 36:
            break
        levels.append(pyr_down(prev, worker=worker))

    all_kps = []
    all_descs = []
    per_level_cap = max(1, (int(nfeatures) * 2 + len(levels) - 1) // len(levels))
    for lvl, img_l in enumerate(levels):
        lh, lw = img_l.shape
        mask = fast_corners(img_l, threshold=fast_threshold, worker=worker)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        # Keep interior points with margin >= 16 for 31x31 ORB patch
        valid = (xs >= 16) & (xs < lw - 16) & (ys >= 16) & (ys < lh - 16)
        xs, ys = xs[valid], ys[valid]
        if len(xs) == 0:
            continue
        pts_l = np.column_stack((xs, ys))
        if len(pts_l) > 65535:
            pts_l = pts_l[:65535]
        scores = harris_response(img_l, pts_l, worker=worker)
        order = np.argsort(-scores, kind="stable")[:per_level_cap]
        pts_top = pts_l[order]
        scores_top = scores[order]
        desc_l = orb_descriptors(img_l, pts_top, worker=worker)
        scale = 1 << lvl
        kp_l = np.column_stack((
            pts_top[:, 0] * scale,
            pts_top[:, 1] * scale,
            np.full(len(pts_top), lvl, dtype=np.int64),
            scores_top,
        ))
        all_kps.append(kp_l)
        all_descs.append(desc_l)

    if not all_kps:
        return np.empty((0, 4), dtype=np.int64), np.empty((0, 32), dtype=np.uint8)
    kps = np.vstack(all_kps)
    descs = np.vstack(all_descs)
    if len(kps) > nfeatures:
        top = np.argsort(-kps[:, 3], kind="stable")[:nfeatures]
        kps = kps[top]
        descs = descs[top]
    return kps, descs


def optical_flow_pyr_lk(prev, curr, points, max_level=3, win_radius=4, max_iters=10, *, worker=None):
    """Multi-scale coarse-to-fine Pyramidal Lucas-Kanade optical flow (verified pyr_down + Q4 LK).
    Tracks large displacements across pyramid levels max_level..0.
    Returns (next_pts_float64 (N, 2), status_uint8 (N,)).
    """
    np = _import_numpy()
    p0, sw, sh = _check_u8_hw_or_hwc(np, prev, allow_channels=(1,))
    p1, sw2, sh2 = _check_u8_hw_or_hwc(np, curr, allow_channels=(1,))
    if sw != sw2 or sh != sh2:
        raise ValueError("prev and curr must have identical shape")
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    n_pts = len(pts)
    if n_pts > 16384 or not (0 <= max_level <= 6) or not (1 <= win_radius <= 8) or not (1 <= max_iters <= 30):
        raise ValueError("invalid pyr_lk parameters")

    pyr0 = [np.ascontiguousarray(p0)]
    pyr1 = [np.ascontiguousarray(p1)]
    for _ in range(max_level):
        if pyr0[-1].shape[0] < 16 or pyr0[-1].shape[1] < 16:
            break
        pyr0.append(pyr_down(pyr0[-1], worker=worker))
        pyr1.append(pyr_down(pyr1[-1], worker=worker))

    dx_q4 = np.zeros(n_pts, dtype="<i2")
    dy_q4 = np.zeros(n_pts, dtype="<i2")
    status = np.ones(n_pts, dtype=np.uint8)
    raw_out = np.empty(n_pts * 5, dtype=np.uint8)

    for lvl in range(len(pyr0) - 1, -1, -1):
        img0 = pyr0[lvl]
        img1 = pyr1[lvl]
        lh, lw = img0.shape
        scale = float(1 << lvl)
        pts_l = np.rint(pts / scale).astype(np.int64)
        pts_l[:, 0] = np.clip(pts_l[:, 0], 0, lw - 1)
        pts_l[:, 1] = np.clip(pts_l[:, 1], 0, lh - 1)
        pts_u16 = np.ascontiguousarray(pts_l, dtype="<u2")
        payload = (
            struct.pack("<6H", 99, lw, lh, n_pts, int(win_radius), int(max_iters))
            + pts_u16.tobytes()
            + dx_q4.tobytes()
            + dy_q4.tobytes()
            + img0.tobytes()
            + img1.tobytes()
        )
        _exec(payload, raw_out, worker)
        dx_q4 = np.frombuffer(raw_out, dtype="<i2", count=n_pts, offset=0).copy()
        dy_q4 = np.frombuffer(raw_out, dtype="<i2", count=n_pts, offset=n_pts * 2).copy()
        status = raw_out[n_pts * 4 : n_pts * 5].copy()
        if lvl > 0:
            dx_q4 = np.clip(dx_q4.astype(np.int32) * 2, -16384, 16384).astype("<i2")
            dy_q4 = np.clip(dy_q4.astype(np.int32) * 2, -16384, 16384).astype("<i2")

    next_pts = pts + np.column_stack((dx_q4.astype(np.float64) / 16.0, dy_q4.astype(np.float64) / 16.0))
    return next_pts, status
