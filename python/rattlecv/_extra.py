"""Python interface to the verified RattleCV extra kernels (GIoU, DIoU, Soft-NMS, Adaptive, Tracker, Bilinear)."""

from __future__ import annotations

import operator
import os
import struct
import subprocess
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[2]


def _cmd() -> List[str]:
    custom = os.environ.get("RATTLECV_EXTRA_BIN")
    if custom:
        return [custom]
    bundled = Path(__file__).resolve().parent / "_bin" / "cvextra"
    if os.name != "nt" and bundled.is_file():
        return [str(bundled)]
    if os.name == "nt":
        distro = os.environ.get("RATTLECV_WSL", "Ubuntu-24.04")
        drive = ROOT.drive.rstrip(":").lower()
        rest = ROOT.as_posix().split(":", 1)[1]
        wsl_bin = f"/mnt/{drive}{rest}/bazel-bin/extra_cli/cvextra"
        return ["wsl", "-d", distro, "--", wsl_bin]
    return [str(ROOT / "bazel-bin" / "extra_cli" / "cvextra")]


def _run(payload: bytes) -> bytes:
    proc = subprocess.run(_cmd(), input=payload + struct.pack("<H", 0), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"cvextra failed with exit code {proc.returncode}: {proc.stderr.decode(errors='replace')}")
    return proc.stdout


def _record(values, width):
    fields = tuple(values)
    if len(fields) != width:
        raise ValueError(f"expected {width} fields per record")
    fields = tuple(map(operator.index, fields))
    if not all(0 <= value <= 65535 for value in fields):
        raise ValueError("expected unsigned 16-bit fields")
    if fields[0] >= fields[2] or fields[1] >= fields[3]:
        raise ValueError("empty or reversed rectangle")
    return fields


def _fraction(p, q, multiplier):
    p, q = operator.index(p), operator.index(q)
    if not (1 <= q <= 65535 and 0 <= p <= multiplier * q):
        raise ValueError(f"expected 1 <= q <= 65535 and 0 <= p <= {multiplier} * q")
    return p, q


def _reply(payload, size):
    raw = _run(payload)
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != size:
        raise RuntimeError("invalid cvextra reply length or type")
    return raw


def _shifted_above(op, a, b, p, q):
    a, b = _record(a, 4), _record(b, 4)
    p, q = _fraction(p, q, 2)
    payload = struct.pack("<H4H4HIH", op, *a, *b, p, q)
    code = _reply(payload, 1)[0]
    if code > 1:
        raise RuntimeError("invalid cvextra boolean")
    return code == 1


def giou_above(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], p: int, q: int) -> bool:
    return _shifted_above(1, a, b, p, q)


def diou_above(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], p: int, q: int) -> bool:
    return _shifted_above(2, a, b, p, q)


def soft_nms_score(
    kept: Tuple[int, int, int, int, int, int],
    cand: Tuple[int, int, int, int, int, int],
    p: int,
    q: int,
) -> int:
    kept, cand = _record(kept, 6), _record(cand, 6)
    p, q = _fraction(p, q, 1)
    payload = struct.pack("<H6H6HHH", 3, *kept, *cand, p, q)
    return struct.unpack("<H", _reply(payload, 2))[0]


def adaptive_classify(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], p: int, q: int) -> str:
    a, b = _record(a, 4), _record(b, 4)
    p, q = _fraction(p, q, 1)
    payload = struct.pack("<H4H4HHH", 4, *a, *b, p, q)
    code = _reply(payload, 1)[0]
    if code > 2:
        raise RuntimeError("invalid cvextra classification")
    return {0: "keep", 1: "suppress", 2: "refine"}[code]


def associate_greedy(
    prev: Iterable[Tuple[int, int, int, int, int, int]],
    curr: Iterable[Tuple[int, int, int, int, int, int]],
    p: int,
    q: int,
) -> List[int]:
    prev_list = list(prev)
    curr_list = list(curr)
    parts = [struct.pack("<5H", 5, len(prev_list), len(curr_list), p, q)]
    for row in prev_list:
        parts.append(struct.pack("<6H", *row))
    for row in curr_list:
        parts.append(struct.pack("<6H", *row))
    out = _run(b"".join(parts))
    return list(struct.unpack(f"<{len(curr_list)}H", out)) if curr_list else []


def bilinear_q8(p00: int, p01: int, p10: int, p11: int, fx: int, fy: int) -> int:
    pixels = tuple(map(operator.index, (p00, p01, p10, p11)))
    fx, fy = operator.index(fx), operator.index(fy)
    if not all(0 <= x <= 255 for x in pixels) or not (0 <= fx <= 256 and 0 <= fy <= 256):
        raise ValueError("expected u8 pixels and Q8 weights in [0, 256]")
    payload = struct.pack("<7H", 6, *pixels, fx, fy)
    return _reply(payload, 1)[0]
