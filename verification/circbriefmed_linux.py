"""Independent scalar differential fixtures for draw_circle, brief_descriptors and median_blur."""
import numpy as np
import rattlecv as cv


def _ref_draw_circle(img, center, radius, color, filled=False):
    out = np.array(img, dtype=np.uint8, copy=True)
    h, w, _ = out.shape
    cx, cy = int(center[0]), int(center[1])
    rad = int(radius)
    col = (int(color[0]), int(color[1]), int(color[2]))

    def put_px(px, py):
        if 0 <= px < w and 0 <= py < h:
            out[py, px] = col

    def put_hl(x0, x1, py):
        if 0 <= py < h:
            lo, hi = min(x0, x1), max(x0, x1)
            for px in range(max(0, lo), min(w - 1, hi) + 1):
                out[py, px] = col

    x, y, d = rad, 0, 1 - rad
    for _ in range(rad + 1):
        if x < y:
            break
        if filled:
            put_hl(cx - x, cx + x, cy + y)
            put_hl(cx - x, cx + x, cy - y)
            put_hl(cx - y, cx + y, cy + x)
            put_hl(cx - y, cx + y, cy - x)
        else:
            for dx, dy in ((x, y), (-x, y), (x, -y), (-x, -y), (y, x), (-y, x), (y, -x), (-y, -x)):
                put_px(cx + dx, cy + dy)
        y += 1
        if d < 0:
            d += 2 * y + 1
        else:
            x -= 1
            d += 2 * (y - x) + 1
    return out


_COS_Q8 = [256, 237, 181, 98, 0, -98, -181, -237, -256, -237, -181, -98, 0, 98, 181, 237]
_SIN_Q8 = [0, 98, 181, 237, 256, 237, 181, 98, 0, -98, -181, -237, -256, -237, -181, -98]


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _trunc_div(a, b):
    return int(a / b)


def _ref_brief(img, kpts, oriented=False):
    arr = np.asarray(img, dtype=np.uint8)
    plane = arr if arr.ndim == 2 else arr[:, :, 0]
    h, w = plane.shape
    out = np.zeros((len(kpts), 32), dtype=np.uint8)

    def sample(x, y):
        return int(plane[_clamp(y, 0, h - 1), _clamp(x, 0, w - 1)])

    for k, (rx, ry) in enumerate(kpts):
        cx = min(int(rx), w - 1)
        cy = min(int(ry), h - 1)
        if oriented:
            m10, m01 = 0, 0
            for dy in range(-7, 8):
                for dx in range(-7, 8):
                    if dx * dx + dy * dy <= 49:
                        v = sample(cx + dx, cy + dy)
                        m10 += _clamp(dx * v, -2000, 2000)
                        m01 += _clamp(dy * v, -2000, 2000)
            if m10 == 0 and m01 == 0:
                b_idx = 0
            else:
                ax, ay = abs(m10), abs(m01)
                if ay * 256 < ax * 51:
                    qb = 0
                elif ay * 256 < ax * 171:
                    qb = 1
                elif ay * 256 < ax * 383:
                    qb = 2
                elif ay * 256 < ax * 1287:
                    qb = 3
                else:
                    qb = 4
                if m10 >= 0 and m01 >= 0:
                    b_idx = qb
                elif m10 < 0 and m01 >= 0:
                    b_idx = 8 - qb
                elif m10 < 0 and m01 < 0:
                    b_idx = 8 + qb
                else:
                    b_idx = 0 if qb == 0 else 16 - qb
        else:
            b_idx = 0
        c_q8, s_q8 = _COS_Q8[b_idx], _SIN_Q8[b_idx]
        for byte_i in range(32):
            acc = 0
            for b in range(8):
                bit = byte_i * 8 + b
                x1 = ((bit * 7 + 3) % 15) - 7
                y1 = ((bit * 11 + 5) % 15) - 7
                x2 = ((bit * 13 + 11 + (bit // 15)) % 15) - 7
                y2 = ((bit * 4 + 2 + (bit // 15)) % 15) - 7
                if oriented:
                    rx1 = _clamp(_trunc_div(_clamp(x1 * c_q8, -2048, 2048) - _clamp(y1 * s_q8, -2048, 2048), 256), -16, 16)
                    ry1 = _clamp(_trunc_div(_clamp(x1 * s_q8, -2048, 2048) + _clamp(y1 * c_q8, -2048, 2048), 256), -16, 16)
                    rx2 = _clamp(_trunc_div(_clamp(x2 * c_q8, -2048, 2048) - _clamp(y2 * s_q8, -2048, 2048), 256), -16, 16)
                    ry2 = _clamp(_trunc_div(_clamp(x2 * s_q8, -2048, 2048) + _clamp(y2 * c_q8, -2048, 2048), 256), -16, 16)
                else:
                    rx1, ry1, rx2, ry2 = x1, y1, x2, y2
                if sample(cx + rx1, cy + ry1) < sample(cx + rx2, cy + ry2):
                    acc |= 1 << b
            out[k, byte_i] = acc
    return out


def _ref_median_blur(img, ksize):
    arr = np.asarray(img, dtype=np.uint8)
    rad = ksize // 2
    if arr.ndim == 2:
        h, w = arr.shape
        out = np.empty((h, w), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                vals = [
                    int(arr[_clamp(y + dy, 0, h - 1), _clamp(x + dx, 0, w - 1)])
                    for dy in range(-rad, rad + 1)
                    for dx in range(-rad, rad + 1)
                ]
                vals.sort()
                out[y, x] = vals[(ksize * ksize) // 2]
        return out
    return np.stack([_ref_median_blur(arr[:, :, c], ksize) for c in range(arr.shape[2])], axis=2)


def run():
    count = 0

    # 1. draw_circle (op 88): outlined, filled, clipped, invalid radius
    canvas = ((np.arange(14 * 14 * 3).reshape(14, 14, 3) * 5) % 256).astype(np.uint8)
    assert np.array_equal(cv.draw_circle(canvas, (7, 7), 4, (250, 120, 30), filled=False),
                          _ref_draw_circle(canvas, (7, 7), 4, (250, 120, 30), filled=False))
    count += 1

    assert np.array_equal(cv.draw_circle(canvas, (6, 6), 3, (10, 200, 90), filled=True),
                          _ref_draw_circle(canvas, (6, 6), 3, (10, 200, 90), filled=True))
    count += 1

    assert np.array_equal(cv.draw_circle(canvas, (-1, 13), 5, (255, 0, 255), filled=True),
                          _ref_draw_circle(canvas, (-1, 13), 5, (255, 0, 255), filled=True))
    count += 1

    try:
        cv.draw_circle(canvas, (5, 5), -1, (255, 255, 255))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for negative radius")

    # 2. brief_descriptors (op 61): unoriented, oriented, empty keypoints, invalid shape
    gray = ((np.arange(20 * 22).reshape(20, 22) * 19 + 7) % 256).astype(np.uint8)
    kpts = np.array([[10, 10], [2, 3], [19, 18]], dtype=np.int32)
    assert np.array_equal(cv.brief_descriptors(gray, kpts, oriented=False), _ref_brief(gray, kpts, oriented=False))
    count += 1

    assert np.array_equal(cv.brief_descriptors(gray, kpts, oriented=True), _ref_brief(gray, kpts, oriented=True))
    count += 1

    empty_d = cv.brief_descriptors(gray, np.empty((0, 2), dtype=np.int32))
    assert empty_d.shape == (0, 32) and empty_d.dtype == np.uint8
    count += 1

    try:
        cv.brief_descriptors(gray, np.zeros((3, 3), dtype=np.int32))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for non-(N,2) keypoints")

    # 3. median_blur (op 93 + median_blur_3x3): ksize=3 gray, ksize=5 gray, ksize=5 RGB, even ksize
    g87 = ((np.arange(56).reshape(7, 8) * 37 + 11) % 256).astype(np.uint8)
    assert np.array_equal(cv.median_blur(g87, 3), _ref_median_blur(g87, 3))
    count += 1

    assert np.array_equal(cv.median_blur(g87, 5), _ref_median_blur(g87, 5))
    count += 1

    rgb67 = ((np.arange(6 * 7 * 3).reshape(6, 7, 3) * 29 + 3) % 256).astype(np.uint8)
    assert np.array_equal(cv.median_blur(rgb67, 5), _ref_median_blur(rgb67, 5))
    count += 1

    try:
        cv.median_blur(g87, 4)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for even ksize")

    print("CIRCBRIEFMED_LINUX", count)


if __name__ == "__main__":
    run()
