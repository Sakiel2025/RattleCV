"""Whole-image uint8 resize through the Rattle vision kernels."""
import operator
import struct

from ._extra import _run


def resize(image, dsize, interpolation="bilinear"):
    """Resize a uint8 HW or HWC array to (width, height), preserving channels.

    Each dimension must be 1..4096 and channels must be 1, 3 or 4.
    Nearest uses floor(dst * source_size / dest_size). Bilinear uses the
    same origin with Q8 fractions rounded down and clamped edge neighbors.
    This differs from OpenCV's half-pixel INTER_LINEAR convention.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("resize requires rattlecv[numpy]") from exc

    src = np.asarray(image)
    if src.dtype != np.uint8:
        raise TypeError("expected uint8 image")
    if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] not in (1, 3, 4)):
        raise ValueError("expected HW or HWC with 1, 3 or 4 channels")
    sh, sw = src.shape[:2]
    dw, dh = dsize
    if any(isinstance(x, (bool, np.bool_)) for x in (dw, dh)):
        raise TypeError("dimensions must be integers")
    dw, dh = operator.index(dw), operator.index(dh)
    if not all(1 <= x <= 4096 for x in (sw, sh, dw, dh)):
        raise ValueError("source and destination dimensions must be in [1, 4096]")
    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("interpolation must be 'nearest' or 'bilinear'")
    op = 7 if interpolation == "nearest" else 8
    header = struct.pack("<5H", op, sw, sh, dw, dh)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    # One process per image, including all color planes.
    raw = _run(b"".join(header + plane.tobytes() for plane in planes))
    if len(raw) != len(planes) * dw * dh:
        raise RuntimeError("incorrect cvextra resize response size")
    out = np.frombuffer(raw, dtype=np.uint8).reshape(len(planes), dh, dw)
    return (out[0] if src.ndim == 2 else np.moveaxis(out, 0, 2)).copy(order="C")
