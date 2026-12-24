"""Coordinate-only adaptive precision NMS backed by verified Rattle kernels (op 77 / op 78).

Rows are [x1, y1, x2, y2, class_id, score] in float64.
All sorting, score thresholding, u16 interval classification, and exact binary64
rational IoU refinement execute inside the formally verified Rattle `metrics` crate.
"""
from __future__ import annotations

import struct
import numpy as np

from rattlecv._extra import _run


def bounds(a, b):
    """Return verified u16 interval bounds (inter_lo, inter_hi, union_lo, union_hi)."""
    payload = struct.pack(
        "<9H",
        78,
        int(a[0]), int(a[1]), int(a[2]), int(a[3]),
        int(b[0]), int(b[1]), int(b[2]), int(b[3]),
    )
    out = _run(payload)
    if len(out) != 32:
        raise RuntimeError("incorrect cvextra response size for op 78")
    return struct.unpack("<4Q", out)


def detect(rows, scale=32, p=3, q=10, mode="adaptive", minimum=0):
    """Return original indices, [same-class comparisons, exact refinements]."""
    x = np.asarray(rows, dtype=np.float64)
    if x.size == 0:
        x = x.reshape(0, 6)
    if (
        x.ndim != 2
        or x.shape[1] != 6
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x[:, 2:4] <= x[:, :2]).any()
        or (x[:, 5] > 1).any()
        or (x[:, 4] > 65535).any()
        or (x[:, 4] % 1 != 0).any()
    ):
        raise ValueError("invalid xyxy, class or score")
    if not (
        type(scale) is int
        and 1 <= scale <= 65536
        and scale & (scale - 1) == 0
        and type(p) is type(q) is int
        and 0 <= p <= q <= 65535
        and q
        and 0 <= minimum <= 1
    ):
        raise ValueError("invalid scale or threshold")
    m = ("float64", "grid", "adaptive").index(mode)
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
    if n > 65535:
        raise ValueError("at most 65535 detections supported")

    grid_f = np.rint(x[:, :4] * scale)
    if (grid_f > 65535).any():
        raise ValueError("grid outside u16")

    raw_bits = np.ascontiguousarray(x[:, :4], dtype="<f8").view("<u8")
    grid_u16 = np.ascontiguousarray(grid_f, dtype="<u2")
    classes_u16 = np.ascontiguousarray(x[:, 4], dtype="<u2")
    scores_u16 = np.ascontiguousarray(np.rint(x[:, 5] * 65535), dtype="<u2")
    min_q = int(round(minimum * 65535))

    payload = (
        struct.pack("<6H", 77, n, min_q, p, q, m)
        + raw_bits.tobytes()
        + grid_u16.tobytes()
        + classes_u16.tobytes()
        + scores_u16.tobytes()
    )
    out = _run(payload)
    if len(out) < 20:
        raise RuntimeError("incorrect cvextra response header for op 77")
    kept, comps, refines = struct.unpack_from("<IQQ", out, 0)
    if len(out) != 20 + kept * 2:
        raise RuntimeError("incorrect cvextra response payload for op 77")
    ids = np.frombuffer(out, dtype="<u2", count=kept, offset=20).astype(np.int64)
    stats = np.array([comps, refines], dtype=np.int64)
    return ids, stats
