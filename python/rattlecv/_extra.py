"""Python interface to the verified RattleCV extra kernels (GIoU, DIoU, Soft-NMS, Adaptive, Tracker, Bilinear)."""

from __future__ import annotations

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


def giou_above(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], p: int, q: int) -> bool:
    payload = struct.pack("<H4H4HHHH", 1, *a, *b, p & 0xFFFF, (p >> 16) & 0xFFFF, q)
    return _run(payload)[0] == 1


def diou_above(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], p: int, q: int) -> bool:
    payload = struct.pack("<H4H4HHHH", 2, *a, *b, p & 0xFFFF, (p >> 16) & 0xFFFF, q)
    return _run(payload)[0] == 1


def soft_nms_score(
    kept: Tuple[int, int, int, int, int, int],
    cand: Tuple[int, int, int, int, int, int],
    p: int,
    q: int,
) -> int:
    payload = struct.pack("<H6H6HHH", 3, *kept, *cand, p, q)
    return struct.unpack("<H", _run(payload))[0]


def adaptive_classify(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], p: int, q: int) -> str:
    payload = struct.pack("<H4H4HHH", 4, *a, *b, p, q)
    code = _run(payload)[0]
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
    payload = struct.pack("<7H", 6, p00, p01, p10, p11, fx, fy)
    return _run(payload)[0]
