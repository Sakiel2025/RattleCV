#!/usr/bin/env bash
set -euo pipefail

[ "$(uname -sm)" = "Linux x86_64" ] || {
    echo "x86-run requires x86-64 Linux." >&2
    exit 1
}

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"

if [[ -z ${X86_MODEL_ROOT:-} ]]; then
    root=$(cd "${RATTLE_ROOT:?Set X86_MODEL_ROOT or RATTLE_ROOT}" && pwd)
    X86_MODEL_ROOT=$(cd "$root/../x86-model" && pwd)
fi

runner="${X86_RUN_BIN:-$X86_MODEL_ROOT/x86-run/.lake/build/bin/x86-run}"
if [[ ! -x "$runner" ]]; then
    (cd "$X86_MODEL_ROOT/x86-run" && lake build)
fi
[[ -x "$runner" ]] || {
    echo "Expected executable x86-run at $runner" >&2
    exit 1
}

cvpipe="${RATTLECV_BIN:-$repo/bazel-bin/cli/cvpipe}"
cvextra="${RATTLECV_EXTRA_BIN:-$repo/bazel-bin/extra_cli/cvextra}"
[[ -x "$cvpipe" && -x "$cvextra" ]] || {
    echo "Build //cli:cvpipe and //extra_cli:cvextra before running x86-model verification." >&2
    exit 1
}

export LC_ALL=C

python3 - "$runner" "$cvpipe" "$cvextra" <<'PY'
import struct
import subprocess
import sys

runner, cvpipe, cvextra = sys.argv[1:4]


def encode_frames(frames):
    buf = bytearray(struct.pack("<H", len(frames)))
    for rows, minimum, p, q in frames:
        buf.extend(struct.pack("<4H", len(rows), minimum, p, q))
        for row in rows:
            buf.extend(struct.pack("<6H", *row))
    return bytes(buf)


def decode_frames(raw, expected_count):
    out, cur = [], []
    for (idx,) in struct.iter_unpack("<H", raw):
        if idx == 65535:
            out.append(cur)
            cur = []
        else:
            cur.append(idx)
    assert not cur and len(out) == expected_count, (out, cur)
    return out


def run_and_compare(label, binary, payload, timeout=300):
    native = subprocess.run([binary], input=payload, capture_output=True, timeout=60)
    assert native.returncode == 0, f"{label} native failed ({native.returncode}): {native.stderr!r}"
    model = subprocess.run([runner, binary], input=payload, capture_output=True, timeout=timeout)
    assert model.returncode == 0, f"{label} x86-run failed ({model.returncode}): {model.stderr!r}"
    assert model.stdout == native.stdout, (
        f"{label} x86-run output differs from native: {model.stdout!r} != {native.stdout!r}"
    )
    return model.stdout


# 1. Verify cvpipe (ranking + filtering + class-aware NMS) on x86-model.
rows = [(0, 0, 4, 4, 1, 3), (2, 0, 6, 4, 1, 3), (0, 0, 4, 4, 2, 5), (0, 0, 4, 4, 1, 2)]
near_boundary = [
    (17842, 9670, 18849, 12301, 0, 23847),
    (17850, 9687, 18846, 12292, 0, 19410),
]
frames = [
    (rows, 3, 1, 3),
    (rows, 3, 1, 4),
    ([], 0, 1, 2),
    (near_boundary, 0, 34161, 34883),
]
expected = [[2, 0, 1], [2, 0], [], [0]]
cvpipe_out = run_and_compare("cvpipe", cvpipe, encode_frames(frames))
decoded = decode_frames(cvpipe_out, len(frames))
assert decoded == expected, f"cvpipe unexpected decoded output: {decoded} != {expected}"
print("x86-model passed: cvpipe matched native and exact outputs on 4 frames.")

# 2. Verify cvextra (GIoU, DIoU, Soft-NMS, Adaptive) on x86-model.
extra_payload = (
    struct.pack("<H4H4HHHH", 1, 0, 0, 4, 4, 2, 0, 6, 4, 1, 0, 4)
    + struct.pack("<H4H4HHHH", 2, 0, 0, 4, 4, 2, 0, 6, 4, 1, 0, 4)
    + struct.pack("<H6H6HHH", 3, 0, 0, 4, 4, 1, 90, 2, 0, 6, 4, 1, 80, 1, 4)
    + struct.pack("<H4H4HHH", 4, 0, 0, 10, 10, 0, 0, 10, 10, 1, 2)
    + struct.pack("<H", 0)
)
run_and_compare("cvextra", cvextra, extra_payload)
print("x86-model passed: cvextra matched native output on GIoU/DIoU/Soft-NMS/Adaptive.")
PY
