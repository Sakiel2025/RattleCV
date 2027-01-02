"""Independent scalar differential fixtures for undistort_points, optical_flow_bm and sobel."""
import numpy as np
import rattlecv as cv


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _trunc_div(a, b):
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _ref_undistort_points(points, K, D):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).ravel()
    k1 = float(D[0]) if D.size >= 1 else 0.0
    k2 = float(D[1]) if D.size >= 2 else 0.0
    p1 = float(D[2]) if D.size >= 3 else 0.0
    p2 = float(D[3]) if D.size >= 4 else 0.0
    k3 = float(D[4]) if D.size >= 5 else 0.0
    fx, fy, cx, cy, k1q, k2q, p1q, p2q, k3q = [
        int(round(v * 65536.0)) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2], k1, k2, p1, p2, k3)
    ]
    pts_q16 = np.rint(pts * 65536.0).astype(np.int32)
    out = np.empty((len(pts_q16), 2), dtype=np.int32)
    for idx, (px_q16, py_q16) in enumerate(pts_q16):
        px, py = int(px_q16), int(py_q16)
        x0 = _clamp(_trunc_div((px - cx) * 65536, fx), -1048576, 1048576)
        y0 = _clamp(_trunc_div((py - cy) * 65536, fy), -1048576, 1048576)
        x, y = x0, y0
        for _ in range(5):
            xc = _clamp(x, -1048576, 1048576)
            yc = _clamp(y, -1048576, 1048576)
            x2 = _clamp(_trunc_div(xc * xc, 65536), 0, 33554432)
            y2 = _clamp(_trunc_div(yc * yc, 65536), 0, 33554432)
            xy = _clamp(_trunc_div(xc * yc, 65536), -33554432, 33554432)
            r2 = _clamp(x2 + y2, 0, 33554432)
            r4 = _clamp(_trunc_div(r2 * r2, 65536), 0, 1000000000000)
            r6 = _clamp(_trunc_div(r4 * r2, 65536), 0, 1000000000000)
            ic = _clamp(
                65536 + _trunc_div(k1q * r2, 65536) + _trunc_div(k2q * r4, 65536) + _trunc_div(k3q * r6, 65536),
                1024, 1000000000,
            )
            dx = _trunc_div(2 * p1q * xy, 65536) + _trunc_div(p2q * (r2 + 2 * x2), 65536)
            dy = _trunc_div(p1q * (r2 + 2 * y2), 65536) + _trunc_div(2 * p2q * xy, 65536)
            nx = _clamp(x0 - dx, -1000000000, 1000000000)
            ny = _clamp(y0 - dy, -1000000000, 1000000000)
            x = _clamp(_trunc_div(nx * 65536, ic), -1048576, 1048576)
            y = _clamp(_trunc_div(ny * 65536, ic), -1048576, 1048576)
        ux = _clamp(_trunc_div(_clamp(x, -1048576, 1048576) * fx, 65536) + cx, -2147483648, 2147483647)
        uy = _clamp(_trunc_div(_clamp(y, -1048576, 1048576) * fy, 65536) + cy, -2147483648, 2147483647)
        out[idx] = (ux, uy)
    return out.astype(np.float64) / 65536.0


def _ref_optical_flow_bm(prev, curr, points, win_radius=3, max_disp=8):
    p = np.asarray(prev, dtype=np.uint8)
    c = np.asarray(curr, dtype=np.uint8)
    h, w = p.shape
    pts = np.asarray(points, dtype=np.uint16)
    dx_out = np.zeros(len(pts), dtype=np.int16)
    dy_out = np.zeros(len(pts), dtype=np.int16)
    sad_out = np.zeros(len(pts), dtype=np.uint32)
    for k, (rx, ry) in enumerate(pts):
        px = min(int(rx), w - 1)
        py = min(int(ry), h - 1)
        best_sad, best_dx, best_dy = 4294967295, 0, 0
        for sdy in range(-max_disp, max_disp + 1):
            for sdx in range(-max_disp, max_disp + 1):
                sad = 0
                for wy in range(-win_radius, win_radius + 1):
                    for wx in range(-win_radius, win_radius + 1):
                        pv = int(p[_clamp(py + wy, 0, h - 1), _clamp(px + wx, 0, w - 1)])
                        cv_v = int(c[_clamp(py + wy + sdy, 0, h - 1), _clamp(px + wx + sdx, 0, w - 1)])
                        sad += abs(pv - cv_v)
                if sad < best_sad:
                    best_sad, best_dx, best_dy = sad, sdx, sdy
        dx_out[k], dy_out[k], sad_out[k] = best_dx, best_dy, best_sad
    return dx_out, dy_out, sad_out


def _ref_border_idx(coord, length, mode):
    if 0 <= coord < length:
        return coord
    if mode == 0:
        return None
    if mode == 1:
        return 0 if coord < 0 else length - 1
    if length == 1:
        return 0
    if mode == 4:
        return coord % length
    if mode == 3:
        per = 2 * length
        r = coord % per
        return r if r < length else per - 1 - r
    per = 2 * (length - 1)
    r = coord % per
    return r if r < length else per - r


def _ref_sobel_1d(ksize, order):
    k = [0] * ksize
    k[0] = 1
    smooth_steps = max(0, (ksize - 1) - order)
    for step in range(ksize - 1):
        is_smooth = step < smooth_steps
        for j in range(step + 1, 0, -1):
            k[j] = (k[j - 1] + k[j]) if is_smooth else (k[j - 1] - k[j])
        if not is_smooth:
            k[0] = -k[0]
    return k


def _ref_sobel(img, dx=1, dy=0, ksize=3, border_type=2, border_value=0):
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 3:
        return np.stack([_ref_sobel(arr[:, :, c], dx, dy, ksize, border_type, border_value) for c in range(arr.shape[2])], axis=2)
    h, w = arr.shape
    kx = _ref_sobel_1d(ksize, dx)
    ky = _ref_sobel_1d(ksize, dy)
    rad = ksize // 2
    tmp = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            acc = 0
            for j in range(ksize):
                sx = _ref_border_idx(x + j - rad, w, border_type)
                pv = int(arr[y, sx]) if sx is not None else int(border_value)
                acc += pv * kx[j]
            tmp[y, x] = _clamp(acc, -200000000, 200000000)
    dst = np.zeros((h, w), dtype=np.int32)
    for y in range(h):
        for x in range(w):
            acc = 0
            for i in range(ksize):
                sy = _ref_border_idx(y + i - rad, h, border_type)
                tv = int(tmp[sy, x]) if sy is not None else int(border_value)
                acc += tv * ky[i]
            dst[y, x] = _clamp(acc, -2147483647, 2147483647)
    return dst


def run():
    count = 0

    # 1. undistort_points (op 54): zero distortion identity, 5-param radial+tangential, empty, bad K
    K = np.array([[500.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = np.array([[320.0, 240.0], [400.5, 180.25], [150.0, 350.0]], dtype=np.float64)
    assert np.array_equal(cv.undistort_points(pts, K, [0.0, 0.0, 0.0, 0.0, 0.0]),
                          _ref_undistort_points(pts, K, [0.0, 0.0, 0.0, 0.0, 0.0]))
    count += 1

    D = [-0.22, 0.08, 0.004, -0.003, 0.01]
    assert np.array_equal(cv.undistort_points(pts, K, D), _ref_undistort_points(pts, K, D))
    count += 1

    empty_u = cv.undistort_points(np.empty((0, 2), dtype=np.float64), K, D)
    assert empty_u.shape == (0, 2) and empty_u.dtype == np.float64
    count += 1

    try:
        cv.undistort_points(pts, np.eye(2), D)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for non-(3,3) camera_matrix")

    # 2. optical_flow_bm (op 63): shifted patch exact displacement, general textured pair, empty, bad radius
    prev = np.zeros((16, 16), dtype=np.uint8)
    prev[6:10, 6:10] = 200
    curr = np.zeros((16, 16), dtype=np.uint8)
    curr[8:12, 9:13] = 200
    dx, dy, sad = cv.optical_flow_bm(prev, curr, [[8, 8]], win_radius=2, max_disp=4)
    rdx, rdy, rsad = _ref_optical_flow_bm(prev, curr, [[8, 8]], win_radius=2, max_disp=4)
    assert np.array_equal(dx, rdx) and np.array_equal(dy, rdy) and np.array_equal(sad, rsad)
    assert int(dx[0]) == 3 and int(dy[0]) == 2 and int(sad[0]) == 0
    count += 1

    tex1 = ((np.arange(14 * 16).reshape(14, 16) * 29 + 13) % 256).astype(np.uint8)
    tex2 = np.roll(tex1, shift=(-1, 2), axis=(0, 1))
    bpts = np.array([[5, 5], [10, 9], [1, 1]], dtype=np.uint16)
    dx2, dy2, sad2 = cv.optical_flow_bm(tex1, tex2, bpts, win_radius=2, max_disp=3)
    rdx2, rdy2, rsad2 = _ref_optical_flow_bm(tex1, tex2, bpts, win_radius=2, max_disp=3)
    assert np.array_equal(dx2, rdx2) and np.array_equal(dy2, rdy2) and np.array_equal(sad2, rsad2)
    count += 1

    edx, edy, esad = cv.optical_flow_bm(tex1, tex2, np.empty((0, 2), dtype=np.uint16))
    assert edx.shape == (0,) and edy.shape == (0,) and esad.shape == (0,)
    count += 1

    try:
        cv.optical_flow_bm(tex1, tex2, bpts, win_radius=9, max_disp=2)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for win_radius > 8")

    # 3. sobel (op 96): ksize=3 dx=1/dy=0 REFLECT_101, ksize=5 dx=1/dy=1 CONSTANT, RGB ksize=7, invalid even ksize
    g79 = ((np.arange(63).reshape(7, 9) * 41 + 5) % 256).astype(np.uint8)
    assert np.array_equal(cv.sobel(g79, dx=1, dy=0, ksize=3, border_type=2),
                          _ref_sobel(g79, dx=1, dy=0, ksize=3, border_type=2))
    count += 1

    assert np.array_equal(cv.sobel(g79, dx=1, dy=1, ksize=5, border_type=0, border_value=17),
                          _ref_sobel(g79, dx=1, dy=1, ksize=5, border_type=0, border_value=17))
    count += 1

    rgb67 = ((np.arange(6 * 7 * 3).reshape(6, 7, 3) * 19 + 7) % 256).astype(np.uint8)
    assert np.array_equal(cv.sobel(rgb67, dx=0, dy=2, ksize=7, border_type=1),
                          _ref_sobel(rgb67, dx=0, dy=2, ksize=7, border_type=1))
    count += 1

    try:
        cv.sobel(g79, dx=1, dy=0, ksize=4)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for even ksize")

    print("UNDISTFLOWSOBEL_LINUX", count)


if __name__ == "__main__":
    run()
