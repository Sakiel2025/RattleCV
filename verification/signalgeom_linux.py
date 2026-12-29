"""Independent scalar fixtures for signal windows, contour geometry, ArUco markers and rectangle grouping."""
import math
import numpy as np
import rattlecv as cv


def run():
    count = 0

    def check(got, want, tol=2e-14):
        nonlocal count
        np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
        count += 1

    # 1. create_hanning_window: singleton, 1D-degenerate, and general 2D symmetry/boundary
    for w, h in [(1, 1), (1, 5), (4, 1), (5, 3), (6, 4)]:
        got = cv.create_hanning_window((w, h))
        assert got.dtype == np.float64 and got.shape == (max(1, h), max(1, w))
        wx = [1.0] if w <= 1 else [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (w - 1)) for i in range(w)]
        wy = [1.0] if h <= 1 else [0.5 - 0.5 * math.cos(2.0 * math.pi * j / (h - 1)) for j in range(h)]
        want = [[wy[j] * wx[i] for i in range(w)] for j in range(h)]
        check(got, want)

    # 2. get_gabor_kernel: odd, even, rotated, and degenerate sigma/lambd guards
    for ksize, sigma, theta, lambd, gamma, psi in [
        ((5, 5), 2.0, 0.0, 4.0, 0.5, math.pi / 2),
        ((6, 4), 1.5, math.pi / 4, 3.0, 0.8, 0.25),
        ((3, 3), 0.0, math.pi / 3, 0.0, 1.0, 0.0),
    ]:
        got = cv.get_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi)
        kw, kh = ksize
        assert got.dtype == np.float64 and got.shape == (kh, kw)
        xmax, ymax = kw // 2, kh // 2
        c, s = math.cos(theta), math.sin(theta)
        sig2 = max(1e-12, sigma * sigma)
        lam = max(1e-12, lambd)
        want = []
        for j in range(kh):
            y = float(j - ymax)
            row = []
            for i in range(kw):
                x = float(i - xmax)
                xr = x * c + y * s
                yr = -x * s + y * c
                val = math.exp(-0.5 * (xr * xr + gamma * gamma * yr * yr) / sig2) * math.cos(2.0 * math.pi * xr / lam + psi)
                row.append(val)
            want.append(row)
        check(got, want, tol=1e-12)

    # 3. ellipse2poly: unrotated, rotated, delta=0 clamp, endpoint inclusion
    for center, axes, angle, a0, a1, delta in [
        ((10, 20), (5, 3), 0, 0, 180, 45),
        ((0, 0), (10, 4), 90, 0, 90, 35),
        ((5, -5), (8, 6), 30, 10, 10, 0),
    ]:
        got = cv.ellipse2poly(center, axes, angle, a0, a1, delta)
        assert got.dtype == np.int32 and got.ndim == 2 and got.shape[1] == 2
        step = max(1, abs(delta))
        angs = list(range(a0, a1, step)) + [a1]
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        want = []
        for a in angs:
            r = math.radians(a)
            lx, ly = axes[0] * math.cos(r), axes[1] * math.sin(r)
            want.append([int(round(center[0] + lx * ca - ly * sa)), int(round(center[1] + lx * sa + ly * ca))])
        check(got, want, tol=0.0)

    # 4. is_contour_convex: <3 pts, CCW square, CW square, collinear-edge square, concave arrow
    for poly, want in [
        ([], True),
        ([[0, 0], [5, 5]], True),
        ([[0, 0], [10, 0], [10, 10], [0, 10]], True),
        ([[0, 0], [0, 10], [10, 10], [10, 0]], True),
        ([[0, 0], [5, 0], [10, 0], [10, 10], [0, 10]], True),
        ([[0, 0], [10, 0], [5, 2], [10, 10], [0, 10]], False),
    ]:
        got = cv.is_contour_convex(np.array(poly, dtype=np.float64).reshape(-1, 2))
        assert got is want
        count += 1

    # 5. convexity_defects: degenerate (<3 hull / <4 pts), convex (no defects), concave notch
    empty1 = cv.convexity_defects(np.array([[0, 0], [1, 0], [1, 1]]), [0, 1, 2])
    assert empty1.shape == (0, 1, 4) and empty1.dtype == np.int32
    count += 1
    empty2 = cv.convexity_defects(np.array([[0, 0], [10, 0], [10, 10], [0, 10]]), [0, 1])
    assert empty2.shape == (0, 1, 4) and empty2.dtype == np.int32
    count += 1
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64)
    no_def = cv.convexity_defects(square, [0, 1, 2, 3])
    assert no_def.shape == (0, 1, 4) and no_def.dtype == np.int32
    count += 1
    notch = np.array([[0, 0], [5, 3], [10, 0], [10, 10], [0, 10]], dtype=np.float64)
    got_def = cv.convexity_defects(notch, [0, 2, 3, 4])
    assert got_def.dtype == np.int32 and got_def.shape == (1, 1, 4)
    check(got_def, [[[0, 2, 1, int(round(3.0 * 256.0))]]], tol=0.0)

    # 6. aruco_generate_marker: exact multiple, non-multiple, ID wrap, error on small side
    for did, mid, side in [(cv.DICT_4X4_50, 0, 12), (cv.DICT_5X5_100, 3, 14),
                           (cv.DICT_5X5_100, 103, 17), (cv.DICT_6X6_250, 7, 16)]:
        got = cv.aruco_generate_marker(did, mid, side)
        assert got.dtype == np.uint8 and got.shape == (side, side) and got.flags.c_contiguous
        # 1-cell border must be all black (0)
        assert np.all(got[0, :] == 0) and np.all(got[-1, :] == 0)
        assert np.all(got[:, 0] == 0) and np.all(got[:, -1] == 0)
        count += 1
    # Wrap equivalence: marker_id 103 == marker_id 3 for DICT_5X5_100
    check(cv.aruco_generate_marker(cv.DICT_5X5_100, 103, 17),
          cv.aruco_generate_marker(cv.DICT_5X5_100, 3, 17), tol=0.0)
    try:
        cv.aruco_generate_marker(cv.DICT_4X4_50, 0, 5)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for small side_pixels")

    # 7. group_rectangles: empty, threshold filter, exact cluster mean & weight
    assert cv.group_rectangles([]) == ([], [])
    count += 1
    rects = [(10, 20, 40, 40), (12, 22, 40, 40), (100, 100, 30, 30)]
    g1, w1 = cv.group_rectangles(rects, group_threshold=1, eps=0.2)
    assert g1 == [(11, 21, 40, 40), (100, 100, 30, 30)] and w1 == [2, 1]
    count += 1
    g2, w2 = cv.group_rectangles(rects, group_threshold=2, eps=0.2)
    assert g2 == [(11, 21, 40, 40)] and w2 == [2]
    count += 1
    g3, w3 = cv.group_rectangles(rects, group_threshold=3, eps=0.2)
    assert g3 == [] and w3 == []
    count += 1

    print("SIGNALGEOM_LINUX", count)


if __name__ == "__main__":
    run()
