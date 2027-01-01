"""Independent scalar differential fixtures for encode_pnm, encode_bmp and draw_rect."""
import struct
import numpy as np
import rattlecv as cv


def _ref_encode_pnm(img):
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        ch = 1
    else:
        h, w, ch = arr.shape
    magic = b"P5" if ch == 1 else b"P6"
    hdr = f"{magic.decode()}\n{w} {h}\n255\n".encode("ascii")
    return hdr + np.ascontiguousarray(arr).tobytes()


def _ref_encode_bmp(img):
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    row_bytes = w * 3
    row_stride = ((row_bytes + 3) // 4) * 4
    pixel_bytes = row_stride * h
    file_size = 54 + pixel_bytes
    hdr = bytearray(54)
    hdr[0:2] = b"BM"
    struct.pack_into("<I", hdr, 2, file_size)
    struct.pack_into("<I", hdr, 10, 54)
    struct.pack_into("<I", hdr, 14, 40)
    struct.pack_into("<I", hdr, 18, w)
    struct.pack_into("<I", hdr, 22, h)
    hdr[26] = 1
    hdr[28] = 24
    struct.pack_into("<I", hdr, 34, pixel_bytes)
    struct.pack_into("<I", hdr, 38, 2835)
    struct.pack_into("<I", hdr, 42, 2835)
    body = bytearray(pixel_bytes)
    for y in range(h):
        src_y = h - 1 - y
        drow = y * row_stride
        for x in range(w):
            r, g, b = int(arr[src_y, x, 0]), int(arr[src_y, x, 1]), int(arr[src_y, x, 2])
            body[drow + x * 3] = b
            body[drow + x * 3 + 1] = g
            body[drow + x * 3 + 2] = r
    return bytes(hdr) + bytes(body)


def _clamp_16384(v):
    return 16384 if v > 16384 else (-16384 if v < -16384 else v)


def _ref_draw_rect(img, pt1, pt2, color, thickness=1):
    out = np.array(img, dtype=np.uint8, copy=True)
    h, w, _ = out.shape
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    lx, rx = min(x1, x2), max(x1, x2)
    ty, by = min(y1, y2), max(y1, y2)
    t = 0 if int(thickness) <= 0 else int(thickness)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    if rx < 0 or by < 0:
        return out
    lx2 = _clamp_16384(lx + t - 1)
    rx1 = _clamp_16384(rx - t + 1)
    for py in range(h):
        if not (ty <= py <= by):
            continue
        for px in range(w):
            if t == 0:
                hit = lx <= px <= rx
            elif (py - ty < t) or (by - py < t):
                hit = lx <= px <= rx
            else:
                hit = (min(lx, lx2) <= px <= max(lx, lx2)) or (min(rx1, rx) <= px <= max(rx1, rx))
            if hit:
                out[py, px] = (r, g, b)
    return out


def run():
    count = 0

    # 1. encode_pnm (op 65): P5 grayscale, P6 RGB, HWC1, invalid channels
    g53 = np.arange(15, dtype=np.uint8).reshape(3, 5) * 17
    assert cv.encode_pnm(g53) == _ref_encode_pnm(g53)
    count += 1

    rgb43 = ((np.arange(36).reshape(3, 4, 3) * 7) % 256).astype(np.uint8)
    assert cv.encode_pnm(rgb43) == _ref_encode_pnm(rgb43)
    count += 1

    assert cv.encode_pnm(g53[:, :, None]) == _ref_encode_pnm(g53)
    count += 1

    try:
        cv.encode_pnm(np.zeros((2, 2, 4), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for 4ch PNM")

    # 2. encode_bmp (op 67): non-aligned width=3, aligned width=4, 1x1, invalid grayscale
    rgb32 = ((np.arange(18).reshape(2, 3, 3) * 13) % 256).astype(np.uint8)
    assert cv.encode_bmp(rgb32) == _ref_encode_bmp(rgb32)
    count += 1

    assert cv.encode_bmp(rgb43) == _ref_encode_bmp(rgb43)
    count += 1

    rgb11 = np.array([[[12, 34, 56]]], dtype=np.uint8)
    assert cv.encode_bmp(rgb11) == _ref_encode_bmp(rgb11)
    count += 1

    try:
        cv.encode_bmp(np.zeros((2, 2, 4), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for 4ch BMP")

    # 3. draw_rect (op 86): filled, outlined + reversed, clipped, offscreen negative rx < 0, invalid args
    canvas = ((np.arange(90).reshape(5, 6, 3) * 3) % 256).astype(np.uint8)
    got_fill = cv.draw_rect(canvas, (1, 1), (4, 3), (200, 100, 50), thickness=-1)
    assert np.array_equal(got_fill, _ref_draw_rect(canvas, (1, 1), (4, 3), (200, 100, 50), thickness=-1))
    count += 1

    got_out1 = cv.draw_rect(canvas, (5, 4), (1, 1), (10, 220, 30), thickness=1)
    assert np.array_equal(got_out1, _ref_draw_rect(canvas, (5, 4), (1, 1), (10, 220, 30), thickness=1))
    got_out2 = cv.draw_rect(canvas, (5, 4), (0, 0), (99, 88, 77), thickness=2)
    assert np.array_equal(got_out2, _ref_draw_rect(canvas, (5, 4), (0, 0), (99, 88, 77), thickness=2))
    count += 1

    got_clip = cv.draw_rect(canvas, (-2, -1), (7, 6), (255, 0, 128), thickness=2)
    assert np.array_equal(got_clip, _ref_draw_rect(canvas, (-2, -1), (7, 6), (255, 0, 128), thickness=2))
    count += 1

    got_neg = cv.draw_rect(canvas, (-5, -5), (-1, -1), (255, 255, 255), thickness=3)
    assert np.array_equal(got_neg, canvas)
    count += 1

    try:
        cv.draw_rect(canvas, (0, 0), (2, 2), (256, 0, 0), thickness=1)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for invalid color")

    print("CODECRECT_LINUX", count)


if __name__ == "__main__":
    run()
