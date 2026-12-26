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

# 2. Verify cvextra (GIoU, DIoU, Soft-NMS, Adaptive + v0.4 op 33-42 vision/geometry ops) on x86-model.
extra_payload = (
    struct.pack("<H4H4HHHH", 1, 0, 0, 4, 4, 2, 0, 6, 4, 1, 0, 4)
    + struct.pack("<H4H4HHHH", 2, 0, 0, 4, 4, 2, 0, 6, 4, 1, 0, 4)
    + struct.pack("<H6H6HHH", 3, 0, 0, 4, 4, 1, 90, 2, 0, 6, 4, 1, 80, 1, 4)
    + struct.pack("<H4H4HHH", 4, 0, 0, 10, 10, 0, 0, 10, 10, 1, 2)
    + struct.pack("<5H", 33, 2, 2, 2, 2) + bytes([123, 123, 123, 123])
    + struct.pack("<3H", 34, 1, 1) + bytes([255, 0, 0])
    + struct.pack("<3H", 35, 2, 2) + bytes([10, 10, 200, 200])
    + struct.pack("<3H", 36, 2, 2) + bytes([10, 10, 200, 200])
    + struct.pack("<5H", 37, 3, 3, 50, 150) + bytes([0, 0, 255, 0, 0, 255, 0, 0, 255])
    + struct.pack("<3H6iH", 38, 3, 3, 65536, 65536, 65536, 65536, 0, 0, 0) + bytes([0, 50, 100, 20, 70, 120, 40, 90, 140])
    + struct.pack("<9H", 39, 2, 2, 3, 1, 1, 0, 1, 2) + bytes([10, 20, 99, 30, 40, 99])
    + struct.pack("<5H", 40, 1, 1, 1, 1) + bytes([11, 22, 33, 44])
    + struct.pack("<5H2H", 41, 2, 1, 1000, 65535, 500, 2000)
    + struct.pack("<H8I2H", 42, 100000, 100000, 100100, 100100, 100050, 100000, 100150, 100100, 1, 4)
    + struct.pack("<13H", 43, 2, 2, 4, 4, 2, 2, 1, 1, 114, 114, 114, 1) + bytes([10, 20, 30] * 4)
    + struct.pack("<10H", 44, 1, 1, 1, 0, 1, 0, 5, 6, 7) + bytes([1, 2, 3])
    + struct.pack("<4H", 45, 2, 1, 0) + bytes([1, 2, 3, 4, 5, 6])
    + struct.pack("<4H", 46, 2, 1, 1) + bytes([1, 2, 3, 4, 5, 6])
    + struct.pack("<4H", 47, 2, 2, 0) + bytes([10, 20, 30] * 4)
    + struct.pack("<3H", 48, 3, 3) + bytes([1, 2, 3, 4, 5, 6, 7, 8, 9])
    + struct.pack("<3H", 49, 2, 2) + bytes([1, 2, 3, 4])
    + struct.pack("<4HiH", 50, 3, 3, 1, 0, 255) + bytes([0, 0, 0, 0, 255, 0, 0, 0, 0])
    + struct.pack("<3H", 51, 3, 1) + bytes([255, 0, 255])
    + struct.pack("<4H", 52, 2, 2, 0) + bytes([10, 20, 30, 40])
    + struct.pack("<3H9iH", 53, 2, 2, 65536, 65536, 65536, 65536, 0, 0, 0, 0, 0, 0) + bytes([10, 20, 30, 40])
    + struct.pack("<2H9i2i", 54, 1, 65536, 65536, 65536, 65536, 0, 0, 0, 0, 0, 65536, 65536)
    + struct.pack("<3H", 55, 1, 1) + bytes([0, 255, 255])
    + struct.pack("<3H", 56, 2, 2) + bytes([128, 128, 128, 128, 128, 128])
    + struct.pack("<5HI", 57, 2, 2, 1, 1, 40) + bytes([10, 20, 30, 40])
    + struct.pack("<4H", 58, 3, 3, 20) + bytes([0] * 9)
    + struct.pack("<5H", 59, 2, 2, 2, 0) + bytes([10, 20, 30, 40])
    + struct.pack("<6H2H", 60, 0, 2, 1, 1, 1, 1000, 2000)
    # v0.6 op 61-70: ORB/BRIEF, Hamming matcher, BM/LK optical flow, PNM/BMP/QOI codecs
    + struct.pack("<5H2H", 61, 4, 4, 1, 1, 2, 2) + bytes(range(16))
    + struct.pack("<6H", 62, 1, 1, 64, 1, 1) + bytes(32) + bytes(32)
    + struct.pack("<6H2H", 63, 4, 4, 1, 1, 1, 2, 2) + bytes(range(16)) + bytes(range(16))
    + struct.pack("<6H2H", 64, 4, 4, 1, 1, 2, 2, 2) + bytes(range(16)) + bytes(range(16))
    + struct.pack("<4H", 65, 2, 1, 1) + bytes([10, 20])
    + struct.pack("<HI", 66, 13) + b"P5\n2 1\n255\n\x0a\x14"
    + struct.pack("<3H", 67, 1, 1) + bytes([10, 20, 30])
    + struct.pack("<HI", 68, 58) + (
        b"BM" + struct.pack("<IHHI", 58, 0, 0, 54)
        + struct.pack("<IIIHHIIIIII", 40, 1, 1, 1, 24, 0, 4, 2835, 2835, 0, 0)
        + bytes([30, 20, 10, 0])
    )
    + struct.pack("<4H", 69, 1, 1, 3) + bytes([10, 20, 30])
    + struct.pack("<HI", 70, 26) + (
        b"qoif" + struct.pack(">IIBB", 1, 1, 3, 0) + bytes([254, 10, 20, 30, 0, 0, 0, 0, 0, 0, 0, 1])
    )
    # op 71-74: SIMD saturating_sub, connected_components_with_stats, Rattle affine inv+warp, letterbox_geometry
    + struct.pack("<HI", 71, 4) + bytes([100, 50, 20, 10]) + bytes([40, 60, 20, 5])
    + struct.pack("<3H", 72, 3, 2) + bytes([0, 255, 255, 0, 0, 255])
    + struct.pack("<5H6iH", 73, 2, 2, 2, 2, 65536, 0, 0, 0, 65536, 0, 0) + bytes([10, 20, 30, 40])
    + struct.pack("<5H", 74, 1920, 1080, 640, 640)
    + struct.pack("<5H9qH", 75, 2, 2, 2, 2, 16777216, 0, 0, 0, 16777216, 0, 0, 0, 16777216, 0) + bytes([10, 20, 30, 40])
    + struct.pack("<9H", 76, 2, 2, 4, 4, 114, 114, 114, 1) + bytes([10, 20, 30] * 4)
    # op 77-78: verified FP64 adaptive NMS + u16 interval bounds
    + struct.pack("<6H", 77, 2, 0, 1, 2, 2)
    + struct.pack("<8Q", 0, 0, 0x3FF0000000000000, 0x3FF0000000000000, 0, 0, 0x3FE0000000000001, 0x3FF0000000000000)
    + struct.pack("<8H2H2H", 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 65535, 65535)
    + struct.pack("<9H", 78, 0, 0, 10, 10, 0, 0, 10, 10)
    # op 79-88: verified pixel-level core SIMD ops & drawing primitives
    + struct.pack("<HI", 79, 4) + bytes([10, 50, 100, 200]) + bytes([30, 50, 40, 250])
    + struct.pack("<HIH", 80, 4, 0) + bytes([0xF0, 0x0F, 0xAA, 0x55]) + bytes([0xCC, 0xCC, 0xFF, 0x0F])
    + struct.pack("<HI7H", 81, 2, 3, 0, 40, 80, 100, 60, 100) + bytes([10, 50, 90, 200, 50, 90])
    + struct.pack("<HI", 82, 4) + bytes(range(255, -1, -1)) + bytes([0, 10, 100, 255])
    + struct.pack("<HI3i", 83, 4, 128, 128, 0) + bytes([0, 100, 200, 255]) + bytes([100, 100, 100, 255])
    + struct.pack("<HI", 84, 4) + bytes([0, 1, 0, 255])
    + struct.pack("<3H", 85, 2, 2) + bytes([20, 5, 99, 10])
    + struct.pack("<3H4i4H", 86, 4, 4, 1, 1, 2, 2, 10, 20, 30, 0) + bytes(48)
    + struct.pack("<3H4i3H", 87, 4, 4, 0, 0, 3, 3, 1, 2, 3) + bytes(48)
    + struct.pack("<3H2i5H", 88, 4, 4, 2, 2, 1, 7, 8, 9, 1) + bytes(48)
    # op 91-95: arbitrary odd-kernel morph, separable filter, histogram median, structuring elem, gaussian kernel
    + struct.pack("<8H", 91, 4, 4, 3, 3, 1, 2, 0) + bytes([0, 1, 0, 1, 1, 1, 0, 1, 0]) + bytes(range(16))
    + struct.pack("<9H3i3i", 92, 4, 4, 3, 3, 15, 15, 2, 0, 8192, 16384, 8192, 8192, 16384, 8192) + bytes([100] * 16)
    + struct.pack("<4H", 93, 4, 4, 3) + bytes([50] * 16)
    + struct.pack("<4H", 94, 1, 3, 3)
    + struct.pack("<HHI", 95, 5, 0)
    + struct.pack("<8H", 96, 4, 4, 1, 0, 5, 2, 0) + bytes([50] * 16)
    # op 97-102: pyr_down_2x, harris_response, optical_flow_lk_init, draw_text_5x7, render_term_halfblock_ansi, diff_stats_and_heatmap_rgb
    + struct.pack("<3H", 97, 4, 4) + bytes([120] * 16)
    + struct.pack("<4H2H", 98, 4, 4, 1, 2, 2) + bytes([50] * 16)
    + struct.pack("<6H2Hhh", 99, 4, 4, 1, 1, 2, 2, 2, 0, 0) + bytes(range(16)) + bytes(range(16))
    + struct.pack("<3H2i5H", 100, 8, 8, 0, 0, 15, 118, 110, 1, 1) + b"H" + bytes(3 * 8 * 8)
    + struct.pack("<3H", 101, 2, 2) + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30])
    + struct.pack("<5H", 102, 2, 2, 1, 8) + bytes([10] * 12) + bytes([10, 10, 10, 20, 10, 10, 10, 10, 10, 10, 10, 10])
    # op 103-123: core SIMD/stats, imgproc staples, contours/hull/polygon/DT, RANSAC affine & homography
    + struct.pack("<HI", 103, 4) + bytes([200, 10, 50, 255]) + bytes([100, 20, 40, 10])
    + struct.pack("<HIH", 104, 4, 0) + bytes([200, 10, 50, 255]) + bytes([100, 20, 40, 10])
    + struct.pack("<HI", 105, 4) + bytes([10, 20, 30, 40])
    + struct.pack("<HIii4i", 106, 4, 256, 0, -10, 0, 50, 300)
    + struct.pack("<HIHH", 107, 4, 0, 255) + bytes([10, 20, 30, 50])
    + struct.pack("<3HI", 108, 2, 2, 4) + bytes([0, 255, 0, 1])
    + struct.pack("<5H", 109, 3, 3, 2, 0) + bytes([50] * 9)
    + struct.pack("<6H", 110, 3, 3, 1, 2, 0) + bytes([50] * 9)
    + struct.pack("<7H", 111, 2, 2, 2, 2, 1, 0) + bytes([10, 20, 30, 40]) + struct.pack("<4i4i", 0, 16, 0, 16, 0, 0, 16, 16)
    + struct.pack("<4H", 112, 3, 3, 1) + bytes([100] * 9) + struct.pack("<9i", *([1000] * 9)) + struct.pack("<256i", *([1000] * 256))
    + struct.pack("<6H", 113, 3, 3, 2, 2, 0) + bytes([50] * 9) + bytes([50] * 4)
    + struct.pack("<3H", 114, 4, 4) + bytes([0] * 16)
    + struct.pack("<3H2I", 115, 4, 4, 4, 32) + bytes([0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    + struct.pack("<HI5i5i", 116, 5, 0, 10, 10, 0, 5, 0, 0, 10, 10, 5)
    + struct.pack("<HIH4i4i", 117, 4, 1, 0, 10, 10, 0, 0, 0, 10, 10)
    + struct.pack("<HIii4i4i", 118, 4, 5, 5, 0, 10, 10, 0, 0, 0, 10, 10)
    + struct.pack("<HIQH5i5i", 119, 5, 1, 1, 0, 5, 10, 10, 0, 0, 0, 0, 10, 10)
    + struct.pack("<6HI4i4i", 120, 4, 4, 255, 0, 0, 4, 0, 3, 3, 0, 0, 0, 3, 3) + bytes(3 * 4 * 4)
    + struct.pack("<3H", 121, 3, 3) + bytes([0, 0, 0, 0, 1, 0, 0, 0, 0])
    + struct.pack("<H2IdQ", 122, 3, 0, 1.0, 42) + struct.pack("<12d", 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 5.0, 15.0, 5.0, 2.0, 2.0, 12.0)
    + struct.pack("<H2IdQ", 123, 4, 0, 1.0, 42) + struct.pack("<16d", 0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 10.0, 10.0, 1.0, 11.0, 11.0, 1.0, 2.0, 2.0, 12.0, 12.0)
    # op 124-142: Suzuki-Abe contours, 24 moments+Hu, Felzenszwalb L2 DT, f64 point-in-polygon, 6-mode template match,
    # thick lines, 3D RGB bilateral, pure-Rattle GFTT, 8-connected CC, 5-mode+Otsu/Triangle threshold, Gaussian adaptive threshold,
    # Canny ap=5/L2, Hit-or-Miss, f64 normalize, multi-ksize Laplacian, INTER_CUBIC warp, newCameraMatrix undistort, PNG encode/decode
    + struct.pack("<5H2I", 124, 5, 5, 3, 1, 8, 64) + bytes([0]*6 + [1,1,1,0,0,1,0,1,0,0,1,1,1,0] + [0]*5)
    + struct.pack("<4H", 125, 0, 2, 2) + bytes([10, 20, 30, 40])
    + struct.pack("<4H", 126, 3, 3, 1) + bytes([0, 0, 0, 0, 1, 0, 0, 0, 0])
    + struct.pack("<HIH2d4d4d", 127, 4, 1, 5.0, 5.0, 0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 10.0, 10.0)
    + struct.pack("<6H", 128, 3, 3, 2, 2, 5) + bytes([10, 20, 30, 40, 50, 60, 70, 80, 90]) + bytes([10, 20, 40, 50])
    + struct.pack("<3H4i4H", 129, 4, 4, 0, 0, 3, 3, 10, 20, 30, 2) + bytes(3 * 4 * 4)
    + struct.pack("<6H", 130, 3, 3, 1, 2, 0) + bytes([100] * 27) + struct.pack("<9i", *([1000]*9)) + struct.pack("<442i", *([1000]*442))
    + struct.pack("<7H2dQ", 131, 4, 4, 3, 0, 0, 8, 0.04, 0.01, 4) + bytes([0]*16) + bytes([0]*16)
    + struct.pack("<4H", 132, 3, 3, 0) + bytes([1, 0, 0, 0, 1, 0, 0, 0, 1])
    + struct.pack("<HI4H", 133, 4, 100, 255, 1, 0) + bytes([50, 100, 150, 200])
    + struct.pack("<7Hi", 134, 4, 4, 3, 255, 1, 0, 2) + bytes([100] * 16)
    + struct.pack("<5H2I", 135, 5, 5, 5, 1, 20, 60) + bytes([50] * 25)
    + struct.pack("<5H", 136, 3, 3, 3, 3) + struct.pack("<9b", 0, -1, 0, -1, 1, -1, 0, -1, 0) + bytes([0,0,0,0,255,0,0,0,0])
    + struct.pack("<HI2H2d", 137, 4, 2, 0, 1.0, 0.0) + struct.pack("<4d", 3.0, 4.0, 0.0, 0.0) + bytes([0]*4)
    + struct.pack("<6H", 138, 3, 3, 3, 2, 0) + bytes([50] * 9)
    + struct.pack("<8H9d", 139, 2, 2, 2, 2, 2, 1, 0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) + bytes([10, 20, 30, 40])
    + struct.pack("<8H13d", 140, 2, 2, 2, 2, 1, 0, 0, 10.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 1.0, 1.0) + bytes([10, 20, 30, 40])
    + struct.pack("<4H", 141, 2, 2, 3) + bytes([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
    + struct.pack("<HI", 142, 4) + b"BAD!"
    # op 143-158: ORB quadtree+cont-angle, f64 PyrLK, f64 remap, LMEDS, LINE_AA, Hershey font, RGB+mask TM, Voronoi DT, JPEG codec, f64 suite, masked core
    + struct.pack("<4HI", 143, 8, 8, 20, 16) + bytes([0]*64)
    + struct.pack("<HI3H4H4H4i", 144, 4, 16, 16, 4, 2, 12, 2, 12, 2, 2, 12, 12, 10, 20, 30, 40)
    + struct.pack("<4H2H", 145, 8, 8, 1, 4, 4) + bytes([100]*64)
    + struct.pack("<6Hd4d", 146, 8, 8, 1, 2, 5, 1e-4, 4.0, 4.0, 0.0, 0.0) + bytes([50]*64) + bytes([50]*64)
    + struct.pack("<8H", 147, 2, 2, 2, 2, 1, 1, 0) + bytes([10, 20, 30, 40]) + struct.pack("<8d", 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0)
    + struct.pack("<H2IQ", 148, 4, 1, 42) + struct.pack("<16d", 0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 10.0, 10.0, 1.0, 11.0, 11.0, 1.0, 2.0, 2.0, 12.0, 12.0)
    + struct.pack("<7H4d", 149, 4, 4, 255, 0, 0, 2, 0.0, 0.0, 3.0, 3.0) + bytes(48)
    + struct.pack("<9H3d", 150, 8, 8, 255, 255, 255, 1, 1, 1, 1.0, 7.0, 0.25) + b"A" + bytes(3 * 64)
    + struct.pack("<8H", 151, 3, 3, 3, 2, 2, 5, 1) + bytes([50]*27) + bytes([50]*12) + bytes([1, 1, 1, 1])
    + struct.pack("<3H", 152, 3, 3) + bytes([0, 0, 0, 0, 1, 0, 0, 0, 0])
    + struct.pack("<5H", 153, 8, 8, 1, 80) + bytes([128]*64)
    + struct.pack("<HI", 154, 4) + b"BAD!"
    + struct.pack("<2HIH2d4d", 155, 4, 4, 0, 0.5, 1.0, 0.1, 0.6, 0.4, 0.9)
    + struct.pack("<HI2H", 156, 4, 1, 0) + bytes([10, 20, 30, 40]) + bytes([5, 5, 5, 5]) + bytes([1, 0, 1, 0])
    + struct.pack("<3H", 157, 2, 2) + bytes([10, 20, 30, 40]) + bytes([1, 0, 1, 0])
    + struct.pack("<HI", 158, 4) + bytes([10, 20, 10, 40]) + bytes([1, 0, 1, 0])
    # op 159-178: filter2d, pyrUp, LAB/YCrCb, minAreaRect, minEnclosingCircle, fitLine, Hough, watershed, floodFill, subPix,
    # Rodrigues/projectPoints, solvePnP, F/E, triangulate, OBB-IoU/NMS, Hungarian, GuidedFilter, SSIM, SLIC, CIoU/WBF
    + struct.pack("<6Hd4d1d", 159, 2, 2, 1, 1, 2, 0.0, 1.0, 2.0, 3.0, 4.0, 2.0)
    + struct.pack("<3H4d", 160, 2, 2, 10.0, 20.0, 30.0, 40.0)
    + struct.pack("<HIH", 161, 2, 2) + bytes([255, 0, 0, 0, 255, 0])
    + struct.pack("<2H8d", 162, 4, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0, 2.0, 2.0)
    + struct.pack("<2H6d", 163, 3, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0)
    + struct.pack("<3H6d", 164, 3, 0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0)
    + struct.pack("<7HI2d", 165, 4, 4, 18, 8, 1, 4, 2, 1.0, 2.0) + bytes([0]*16)
    + struct.pack("<6HI2d", 166, 6, 6, 2, 3, 4, 3, 2.0, 50.0) + bytes([0]*36)
    + struct.pack("<3H", 167, 4, 4) + bytes([100]*48) + struct.pack("<16i", *([0]*5 + [1, 0, 0, 0, 0, 2] + [0]*5))
    + struct.pack("<10H", 168, 0, 3, 3, 1, 1, 99, 0, 0, 0) + bytes([5]*9)
    + struct.pack("<2H3d", 169, 0, 0.0, 0.0, 0.0)
    + struct.pack("<2H10d", 173, 0, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, 0.0, 4.0, 2.0, 0.0)
    + struct.pack("<3Hd4d", 174, 2, 2, 100.0, 1.0, 5.0, 5.0, 1.0)
    + struct.pack("<4Hd8d", 175, 2, 2, 1, 0.01, 0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4)
    + struct.pack("<3H", 176, 4, 4) + bytes([100]*16) + bytes([100]*16)
    + struct.pack("<5Hd", 177, 4, 4, 2, 2, 10.0) + bytes([128]*48)
    + struct.pack("<2H8d", 178, 0, 0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0)
    # op 179-186: MSRCR Retinex, DCP Dehazing, Marching Squares, pyrDown f64, K-Means++, GrabCut, 2D FFT/PhaseCorr, UMAP
    + struct.pack("<6H2d", 179, 4, 4, 1, 2, 3, 125.0, 46.0) + bytes([100]*48)
    + struct.pack("<5H3d", 180, 4, 4, 1, 2, 0.95, 0.1, 1e-3) + bytes([150]*48)
    + struct.pack("<3HId", 181, 3, 3, 16, 0.5) + struct.pack("<9d", 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    + struct.pack("<3H16d", 182, 4, 4, *([10.0]*16))
    + struct.pack("<HI3HQ8d", 183, 4, 2, 2, 10, 42, 0.0, 0.0, 0.1, 0.1, 10.0, 10.0, 10.1, 10.1)
    + struct.pack("<4Hd", 184, 4, 4, 2, 50.0) + bytes([20]*24 + [230]*24) + bytes([0]*8 + [3]*8)
    + struct.pack("<5H8d", 185, 0, 2, 2, 0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0)
    + struct.pack("<5H2dQ12d", 186, 6, 2, 2, 5, 1.5769, 0.8951, 42, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 5.0, 5.0, 5.1, 5.0, 5.0, 5.1)
    # op 187-190: apply_color_map, draw_ellipse, box_points, measure_text_size
    + struct.pack("<HIH", 187, 4, 2) + bytes([0, 85, 170, 255])
    + struct.pack("<7Hi7d", 188, 8, 8, 255, 128, 0, 1, 1, 4.0, 4.0, 3.0, 2.0, 30.0, 0.0, 360.0) + bytes(3 * 64)
    + struct.pack("<H5d", 189, 10.0, 20.0, 8.0, 4.0, 45.0)
    + struct.pack("<4Hd", 190, 1, 1, 5, 1.0) + b"Hello"
    # op 191-197: copy_make_border_ext, elemwise_f64, lut_u8_3ch, linalg, dft_any/dct_2d, cvt_color_ext, persp_pts/fit_line_3d
    + struct.pack("<9H", 191, 2, 2, 1, 1, 1, 1, 2, 0) + bytes([10, 20, 30, 40])
    + struct.pack("<2HI3d", 192, 2, 2, 1.0, 0.0, 0.0) + struct.pack("<4d", 2.0, 3.0, 4.0, 5.0)
    + struct.pack("<HI", 193, 2) + bytes(list(range(256)) * 3) + bytes([10, 20, 30, 40, 50, 60])
    + struct.pack("<5H2d", 194, 0, 2, 2, 2, 1.0, 0.0) + struct.pack("<12d", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0, 0.0, 0.0)
    + struct.pack("<4H", 195, 2, 3, 3) + struct.pack("<9d", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    + struct.pack("<HIH", 196, 2, 0) + bytes([255, 0, 0, 0, 255, 0])
    + struct.pack("<4H", 197, 2, 3, 0) + struct.pack("<9d", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0)
    # op 198-201: decompose_essential_mat, harris_map, meanshift, inpaint_telea
    + struct.pack("<2H9d", 198, 0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
    + struct.pack("<5Hd", 199, 3, 4, 4, 0, 0.04) + bytes([50] * 16)
    + struct.pack("<9H16d", 200, 1, 4, 4, 0, 0, 2, 2, 5, *([1.0] * 16))
    + struct.pack("<5H", 201, 0, 4, 4, 1) + bytes([100] * 16) + bytes([0] * 5 + [255] + [0] * 10)
    # op 202-206: stereo_bm, knn_l2, hog_cells, svm_linear_train, stereo_sgbm
    + struct.pack("<5H", 202, 4, 4, 2, 1) + bytes([50] * 16) + bytes([50] * 16)
    + struct.pack("<6H", 203, 1, 1, 2, 2, 1) + struct.pack("<6d", 0.0, 0.0, 0.1, 0.1, 5.0, 5.0)
    + struct.pack("<3H", 204, 8, 8) + bytes(range(64))
    + struct.pack("<4H2d", 205, 2, 2, 5, 0.01, 0.1) + struct.pack("<6d", 1.0, 1.0, -1.0, -1.0, 1.0, -1.0)
    + struct.pack("<4H2I", 206, 4, 4, 2, 32, 128) + bytes([50] * 16) + bytes([50] * 16)
    # op 207-211: flann_lsh, kaze_diffuse, dtree_train, fisheye_undistort_remap, packbits_encode
    + struct.pack("<6H", 207, 3, 1, 2, 4, 1) + bytes([1, 2, 3, 4]) + bytes([1, 2, 3, 4, 9, 8, 7, 6])
    + struct.pack("<5H2d9d", 208, 0, 3, 3, 1, 1.0, 0.1, *([10.0] * 9))
    + struct.pack("<6H6d", 209, 0, 2, 1, 1, 0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0)
    + struct.pack("<4H9d4d9d", 210, 3, 2, 2, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    + struct.pack("<2HI", 211, 2, 4) + bytes([1, 1, 1, 2])
    + struct.pack("<H", 0)
)
extra_out = run_and_compare("cvextra", cvextra, extra_payload)
assert len(extra_out) >= 12, "unexpected tail length"
print("x86-model passed: cvextra matched native output on GIoU/DIoU/Soft-NMS/Adaptive and op 33-88, 91-211.")
PY
