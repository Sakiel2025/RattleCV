"""Batch interface to the verified Rattle executable. Standard library only."""
import operator
import os
from pathlib import Path
import struct
import subprocess
from typing import NamedTuple


class Frame(NamedTuple):
    rows: list  # (x1, y1, x2, y2, class_id, score) in u16 units
    minimum: int = 0
    p: int = 1
    q: int = 2


def command():
    binary = os.environ.get("RATTLECV_BIN")
    if binary is None:
        bundled = Path(__file__).resolve().parent / "_bin" / "cvpipe"
        if os.name != "nt" and bundled.is_file():
            binary = str(bundled)
        else:
            root = Path(__file__).resolve().parents[2]
            if os.name == "nt":
                binary = "/mnt/" + root.drive[0].lower() + root.as_posix()[2:] + "/bazel-bin/cli/cvpipe"
            else:
                binary = str(root / "bazel-bin/cli/cvpipe")
    if os.name == "nt":
        return ["wsl.exe", "-d", os.environ.get("RATTLECV_WSL", "Ubuntu-24.04"), "--exec", binary]
    return [binary]


def _word(x):
    x = operator.index(x)
    if not 0 <= x <= 65535:
        raise ValueError("expected an unsigned 16-bit integer")
    return x


def _threshold(p, q):
    p, q = _word(p), _word(q)
    if not q or p > q:
        raise ValueError("threshold must satisfy 0 <= p <= q and q > 0")
    return p, q


def encode(frames):
    buf = bytearray(struct.pack("<H", _word(len(frames))))
    for rows, minimum, p, q in frames:
        p, q = _threshold(p, q)
        buf.extend(struct.pack("<4H", _word(len(rows)), _word(minimum), p, q))
        for row in rows:
            x1, y1, x2, y2, label, score = map(_word, row)
            if x1 >= x2 or y1 >= y2:
                raise ValueError("empty or reversed rectangle")
            buf.extend(struct.pack("<6H", x1, y1, x2, y2, label, score))
    return bytes(buf)


def _run_packet(packet, timeout=120):
    proc = subprocess.run(command(), input=packet, capture_output=True, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"cvpipe returned {proc.returncode}: {proc.stderr[:300]!r}")
    return proc.stdout


def run_batch(frames, timeout=120):
    """Return original indices per frame, sorted by score with stable ties."""
    frames = list(frames)
    if len(frames) > 65535:
        return [out for start in range(0, len(frames), 65535)
                for out in run_batch(frames[start:start+65535], timeout)]
    output = _run_packet(encode(frames), timeout)
    result, one = [], []
    for (i,) in struct.iter_unpack("<H", output):
        if i == 65535:
            result.append(one)
            one = []
        elif len(result) >= len(frames) or i >= len(frames[len(result)].rows):
            raise RuntimeError("invalid output index")
        else:
            one.append(i)
    if one or len(result) != len(frames):
        raise RuntimeError("incorrect frame count")
    return result


def detect(rows, minimum=0, p=1, q=2):
    return run_batch([Frame(list(rows), minimum, p, q)])[0]
