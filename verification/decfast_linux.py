"""Independent scalar differential fixtures for decode_pnm, decode_bmp and fast_corners."""
import struct
import numpy as np
import rattlecv as cv


_FAST9_RING = [
    (0, -3), (1, -3), (2, -2), (3, -1),
    (3, 0), (3, 1), (2, 2), (1, 3),
    (0, 3), (-1, 3), (-2, 2), (-3, 1),
    (-3, 0), (-3, -1), (-2, -2), (-1, -3),
]


def _ref_fast9(img, threshold):
    arr = np.asarray(img, dtype=np.uint8)
    plane = arr if arr.ndim == 2 else arr[:, :, 0]
    h, w = plane.shape
    out = np.zeros((h, w), dtype=np.uint8)
    t = int(threshold)
    for y in range(3, h - 3):
        for x in range(3, w - 3):
            c = int(plane[y, x])
            hi = c + t
            lo = c - t
            ring = [int(plane[y + dy, x + dx]) for dx, dy in _FAST9_RING]
            bright = [v > hi for v in ring]
            dark = [v < lo for v in ring]
            hit = any(all(bright[(s + k) % 16] for k in range(9)) for s in range(16)) or any(
                all(dark[(s + k) % 16] for k in range(9)) for s in range(16)
            )
            if hit:
                out[y, x] = 255
    return out if arr.ndim == 2 else out[:, :, None]


def _make_topdown_bmp(rgb):
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    row_stride = ((w * 3 + 3) // 4) * 4
    pixel_bytes = row_stride * h
    hdr = bytearray(54)
    hdr[0:2] = b"BM"
    struct.pack_into("<I", hdr, 2, 54 + pixel_bytes)
    struct.pack_into("<I", hdr, 10, 54)
    struct.pack_into("<I", hdr, 14, 40)
    struct.pack_into("<i", hdr, 18, w)
    struct.pack_into("<i", hdr, 22, -h)  # negative height => top-down DIB
    hdr[26] = 1
    hdr[28] = 24
    struct.pack_into("<I", hdr, 34, pixel_bytes)
    body = bytearray(pixel_bytes)
    for y in range(h):
        drow = y * row_stride
        for x in range(w):
            body[drow + x * 3] = int(arr[y, x, 2])
            body[drow + x * 3 + 1] = int(arr[y, x, 1])
            body[drow + x * 3 + 2] = int(arr[y, x, 0])
    return bytes(hdr) + bytes(body)


def run():
    count = 0

    # 1. decode_bmp (op 68): non-aligned round-trip, aligned round-trip, top-down DIB, malformed
    rgb32 = ((np.arange(18).reshape(2, 3, 3) * 13) % 256).astype(np.uint8)
    assert np.array_equal(cv.decode_bmp(cv.encode_bmp(rgb32)), rgb32)
    count += 1

    rgb43 = ((np.arange(36).reshape(3, 4, 3) * 7) % 256).astype(np.uint8)
    assert np.array_equal(cv.decode_bmp(cv.encode_bmp(rgb43)), rgb43)
    count += 1

    assert np.array_equal(cv.decode_bmp(_make_topdown_bmp(rgb32)), rgb32)
    count += 1

    try:
        cv.decode_bmp(b"NOPE")
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for malformed BMP")

    # 2. decode_pnm (op 66): P5 round-trip, P6 round-trip, comment+whitespace header, malformed
    g53 = ((np.arange(15).reshape(3, 5) * 17) % 256).astype(np.uint8)
    assert np.array_equal(cv.decode_pnm(cv.encode_pnm(g53)), g53)
    count += 1

    assert np.array_equal(cv.decode_pnm(cv.encode_pnm(rgb43)), rgb43)
    count += 1

    raw6 = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    p5_comment = b"P5\n# header comment\n3\t2\r\n255\n" + raw6.tobytes()
    assert np.array_equal(cv.decode_pnm(p5_comment), raw6)
    count += 1

    try:
        cv.decode_pnm(b"P3\n2 2\n255\n0 0 0 0")
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for malformed PNM")

    # 3. fast_corners (op 58): bright corner, dark corner, 8-pixel non-corner + HWC1, invalid threshold
    bright = np.full((7, 7), 50, dtype=np.uint8)
    for k in range(9):
        dx, dy = _FAST9_RING[k]
        bright[3 + dy, 3 + dx] = 120
    got_b = cv.fast_corners(bright, threshold=30)
    assert np.array_equal(got_b, _ref_fast9(bright, 30)) and got_b[3, 3] == 255
    count += 1

    dark = np.full((7, 7), 200, dtype=np.uint8)
    for k in range(11, 20):
        dx, dy = _FAST9_RING[k % 16]
        dark[3 + dy, 3 + dx] = 100
    got_d = cv.fast_corners(dark, threshold=30)
    assert np.array_equal(got_d, _ref_fast9(dark, 30)) and got_d[3, 3] == 255
    count += 1

    arc8 = np.full((7, 7), 50, dtype=np.uint8)
    for k in range(8):
        dx, dy = _FAST9_RING[k]
        arc8[3 + dy, 3 + dx] = 120
    got_8 = cv.fast_corners(arc8, threshold=30)
    assert np.array_equal(got_8, _ref_fast9(arc8, 30)) and got_8[3, 3] == 0
    assert np.array_equal(cv.fast_corners(bright[:, :, None], threshold=30), _ref_fast9(bright[:, :, None], 30))
    count += 1

    try:
        cv.fast_corners(bright, threshold=256)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for threshold=256")

    print("DECFAST_LINUX", count)


if __name__ == "__main__":
    run()
