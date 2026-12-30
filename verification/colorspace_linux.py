"""Independent scalar differential fixtures for rgb_to_hsv, hsv_to_rgb and nv12_to_rgb."""
import numpy as np
import rattlecv as cv


def _trunc_div(a, b):
    q = abs(a) // b
    return -q if a < 0 else q


def _ref_rgb_to_hsv(rgb):
    h, w, _ = rgb.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            r, g, b = int(rgb[y, x, 0]), int(rgb[y, x, 1]), int(rgb[y, x, 2])
            vmax = max(r, g, b)
            vmin = min(r, g, b)
            delta = vmax - vmin
            s = 0 if vmax == 0 else min((255 * delta + vmax // 2) // vmax, 255)
            if delta == 0:
                hv = 0
            else:
                if vmax == r:
                    hr = _trunc_div(30 * (g - b), delta)
                elif vmax == g:
                    hr = 60 + _trunc_div(30 * (b - r), delta)
                else:
                    hr = 120 + _trunc_div(30 * (r - g), delta)
                hw = hr + 180 if hr < 0 else (hr - 180 if hr >= 180 else hr)
                hv = 0 if hw < 0 else (179 if hw > 179 else hw)
            out[y, x] = (hv, s, vmax)
    return out


def _ref_hsv_to_rgb(hsv):
    h, w, _ = hsv.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            hv, s, v = int(hsv[y, x, 0]), int(hsv[y, x, 1]), int(hsv[y, x, 2])
            if s == 0:
                out[y, x] = (v, v, v)
                continue
            hm = hv % 180
            reg = hm // 30
            rem = hm % 30
            p = min((v * (255 - s) + 127) // 255, 255)
            q = min((v * (7650 - s * rem) + 3825) // 7650, 255)
            t = min((v * (7650 - s * (30 - rem)) + 3825) // 7650, 255)
            table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
            out[y, x] = table[reg]
    return out


def _ref_nv12_to_rgb(y_plane, uv_plane):
    h, w = y_plane.shape
    uv = uv_plane.ravel()
    out = np.empty((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            yv = int(y_plane[y, x])
            u_idx = (y // 2) * w + (x // 2) * 2
            u = int(uv[u_idx]) - 128
            v = int(uv[u_idx + 1]) - 128
            c = (yv - 16) * 298 if yv > 16 else 0
            r = min(max(_trunc_div(c + 409 * v + 128, 256), 0), 255)
            g = min(max(_trunc_div(c - 100 * u - 208 * v + 128, 256), 0), 255)
            b = min(max(_trunc_div(c + 516 * u + 128, 256), 0), 255)
            out[y, x] = (r, g, b)
    return out


def run():
    count = 0
    rgb = np.array([
        [[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0]],
        [[0, 0, 255], [255, 255, 0], [0, 255, 255], [255, 0, 255]],
        [[128, 64, 32], [32, 128, 64], [64, 32, 128], [200, 100, 150]],
    ], dtype=np.uint8)

    hsv = np.array([
        [[0, 0, 120], [0, 255, 255], [15, 200, 220], [30, 255, 255]],
        [[45, 180, 200], [60, 255, 255], [75, 150, 190], [90, 255, 255]],
        [[105, 120, 210], [120, 255, 255], [150, 255, 255], [175, 200, 240]],
    ], dtype=np.uint8)

    y_plane = np.array([
        [16, 80, 140, 235],
        [40, 100, 160, 210],
        [0, 128, 200, 255],
        [60, 110, 180, 220],
    ], dtype=np.uint8)
    uv_plane = np.array([
        [128, 128, 60, 200],
        [200, 60, 100, 180],
    ], dtype=np.uint8)

    # 1. rgb_to_hsv (op 34)
    want_r2h = _ref_rgb_to_hsv(rgb)
    assert np.array_equal(cv.rgb_to_hsv(rgb), want_r2h)
    count += 1
    try:
        cv.rgb_to_hsv(y_plane)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for 2D rgb_to_hsv")

    # 2. hsv_to_rgb (op 55)
    want_h2r = _ref_hsv_to_rgb(hsv)
    assert np.array_equal(cv.hsv_to_rgb(hsv), want_h2r)
    count += 1
    try:
        cv.hsv_to_rgb(np.zeros((2, 2, 4), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for 4ch hsv_to_rgb")

    # 3. nv12_to_rgb (op 56)
    want_nv = _ref_nv12_to_rgb(y_plane, uv_plane)
    assert np.array_equal(cv.nv12_to_rgb(y_plane, uv_plane), want_nv)
    count += 1
    try:
        cv.nv12_to_rgb(np.zeros((3, 4), dtype=np.uint8), uv_plane)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for odd height nv12")
    try:
        cv.nv12_to_rgb(y_plane, np.zeros((1, 4), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for bad UV size nv12")

    with cv.ExtraWorker() as ew:
        assert np.array_equal(cv.rgb_to_hsv(rgb, worker=ew), want_r2h)
        count += 1
        assert np.array_equal(cv.hsv_to_rgb(hsv, worker=ew), want_h2r)
        count += 1
        assert np.array_equal(cv.nv12_to_rgb(y_plane, uv_plane, worker=ew), want_nv)
        count += 1

    print("COLORSPACE_LINUX", count)


if __name__ == "__main__":
    run()
