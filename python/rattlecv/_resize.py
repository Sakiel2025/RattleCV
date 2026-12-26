"""Whole-image resize through the Rattle vision kernels."""
import operator
import struct

from ._extra import _run

_INTERP_OPS = {
    "nearest": 7,
    "bilinear": 8,
    "bilinear_center": 20,
    "linear_opencv": 20,
    "area": 21,
    "cubic": 33,
    "bicubic": 33,
}


def resize(image, dsize, interpolation="bilinear", *, fx=0.0, fy=0.0, worker=None):
    """Resize an HW or HWC array to (width, height) or by (fx, fy), preserving dtype and channels.

    Each dimension must be 1..8192 and channels must be 1, 3 or 4.
    Supports uint8, uint16, float32, and float64 with "nearest", "bilinear",
    "bilinear_center" / "linear_opencv", "cubic" / "bicubic", and "area" (uint8).
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("resize requires rattlecv[numpy]") from exc

    # Normalize OpenCV integer interpolation flags if passed
    if isinstance(interpolation, (int, np.integer)) and not isinstance(interpolation, (bool, np.bool_)):
        _int_to_str = {0: "nearest", 1: "linear_opencv", 2: "cubic", 3: "area"}
        interpolation = _int_to_str.get(int(interpolation), interpolation)

    src = np.asarray(image)
    if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] not in (1, 3, 4)):
        raise ValueError("expected HW or HWC with 1, 3 or 4 channels")
    sh, sw = src.shape[:2]
    if dsize is None or (len(dsize) == 2 and dsize[0] == 0 and dsize[1] == 0):
        if fx <= 0 or fy <= 0:
            raise ValueError("when dsize is None or (0, 0), fx and fy must be > 0")
        dw = max(1, int(round(sw * float(fx))))
        dh = max(1, int(round(sh * float(fy))))
    else:
        dw, dh = dsize
        if any(isinstance(x, (bool, np.bool_)) for x in (dw, dh)):
            raise TypeError("dimensions must be integers")
        dw, dh = operator.index(dw), operator.index(dh)
    if not all(1 <= x <= 8192 for x in (sw, sh, dw, dh)):
        raise ValueError("source and destination dimensions must be in [1, 8192]")

    if src.dtype == np.uint16:
        if interpolation == "nearest":
            header = struct.pack("<6H", 60, 0, sw, sh, dw, dh)
            planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
            payload = b"".join(header + np.ascontiguousarray(p, dtype="<u2").tobytes() for p in planes)
            out_planes = np.empty((len(planes), dh, dw), dtype="<u2")
            if worker is not None:
                worker.exchange_into(payload, out_planes)
            else:
                raw = _run(payload)
                if len(raw) != out_planes.nbytes:
                    raise RuntimeError("incorrect cvextra u16 resize response size")
                out_planes.view(dtype="u1").ravel()[:] = memoryview(raw).cast("B")
            res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
            return res.astype(np.uint16, copy=False)
        interp_map = {"bilinear": 1, "bilinear_center": 1, "linear_opencv": 1, "cubic": 2, "bicubic": 2}
        if interpolation not in interp_map:
            raise ValueError("uint16 resize supports 'nearest', 'bilinear', 'linear_opencv', 'cubic'")
        im = interp_map[interpolation]
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        hdr = struct.pack("<7H", 155, 1, sw, sh, dw, dh, im)
        payload = b"".join(hdr + np.ascontiguousarray(p, dtype="<f8").tobytes() for p in planes)
        out_planes = np.empty((len(planes), dh, dw), dtype="<f8")
        if worker is not None:
            worker.exchange_into(payload, out_planes)
        else:
            raw = _run(payload)
            if len(raw) != out_planes.nbytes:
                raise RuntimeError("incorrect cvextra u16 bilinear resize response size")
            out_planes.view(dtype="u1").ravel()[:] = memoryview(raw).cast("B")
        res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return np.clip(np.rint(res), 0, 65535).astype(np.uint16)
    if src.dtype in (np.float32, np.float64):
        interp_map = {"nearest": 0, "bilinear": 1, "bilinear_center": 1, "linear_opencv": 1, "cubic": 2, "bicubic": 2}
        if interpolation not in interp_map:
            raise ValueError("float resize supports 'nearest', 'bilinear', 'linear_opencv', 'cubic'")
        im = interp_map[interpolation]
        orig_dtype = src.dtype
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        hdr = struct.pack("<7H", 155, 1, sw, sh, dw, dh, im)
        payload = b"".join(hdr + np.ascontiguousarray(p, dtype="<f8").tobytes() for p in planes)
        out_planes = np.empty((len(planes), dh, dw), dtype="<f8")
        if worker is not None:
            worker.exchange_into(payload, out_planes)
        else:
            raw = _run(payload)
            if len(raw) != out_planes.nbytes:
                raise RuntimeError("incorrect cvextra float resize response size")
            out_planes.view(dtype="u1").ravel()[:] = memoryview(raw).cast("B")
        res = out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
        return res.astype(orig_dtype, copy=False)
    if src.dtype != np.uint8:
        raise TypeError("expected uint8, uint16, float32, or float64 image")
    op = _INTERP_OPS.get(interpolation)
    if op is None:
        raise ValueError("interpolation must be 'nearest', 'bilinear', 'bilinear_center', 'linear_opencv', 'area', or 'cubic'")
    if op == 21 and (dw > sw or dh > sh):
        raise ValueError("area interpolation requires dw <= sw and dh <= sh")

    # Fast zero-copy native HWC3 path (LUT-accelerated, no Python channel split/merge)
    if worker is not None and src.ndim == 3 and src.shape[2] == 3 and interpolation in ("nearest", "bilinear_center", "linear_opencv"):
        hwc_op = 18 if interpolation == "nearest" else 19
        src_c = np.ascontiguousarray(src)
        out = np.empty((dh, dw, 3), dtype=np.uint8)
        if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
            worker.exchange_shm_into(hwc_op, struct.pack("<4H", sw, sh, dw, dh), src_c, out)
            return out
        header = struct.pack("<5H", hwc_op, sw, sh, dw, dh)
        worker.exchange_hdr_into(header, src_c, out)
        return out

    # Fast zero-copy native HWC4 nearest path (LUT-accelerated, no Python channel split/merge)
    if worker is not None and src.ndim == 3 and src.shape[2] == 4 and interpolation == "nearest":
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<5H", 40, sw, sh, dw, dh)
        out = np.empty((dh, dw, 4), dtype=np.uint8)
        worker.exchange_hdr_into(header, src_c, out)
        return out

    # Fast zero-copy grayscale path
    if worker is not None and src.ndim == 2:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<5H", op, sw, sh, dw, dh)
        out = np.empty((dh, dw), dtype=np.uint8)
        worker.exchange_hdr_into(header, src_c, out)
        return out

    header = struct.pack("<5H", op, sw, sh, dw, dh)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_bytes = len(planes) * dw * dh
    if worker is not None:
        out_planes = np.empty((len(planes), dh, dw), dtype=np.uint8)
        worker.exchange_into(payload, out_planes)
        return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
    raw = _run(payload)
    if len(raw) != out_bytes:
        raise RuntimeError("incorrect cvextra resize response size")
    out = np.frombuffer(raw, dtype=np.uint8).reshape(len(planes), dh, dw)
    return (out[0] if src.ndim == 2 else np.moveaxis(out, 0, 2)).copy(order="C")
