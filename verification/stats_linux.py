"""Scalar and finite rational fixtures independent of the vectorized routes."""
import math
import numpy as np
import rattlecv as cv


def run():
    count = 0

    def check(got, want):
        nonlocal count
        np.testing.assert_allclose(got, want, rtol=2e-14, atol=2e-14)
        count += 1

    for c in (0, 1, 3, 5):
        a = np.arange(12*max(1, c), dtype=np.int16).reshape(3, 4, max(1, c))[:, ::-1]
        if not c:
            a = a[:, :, 0]
        planes = [a] if not c else [a[:, :, i] for i in range(min(c, 4))]
        pad = [0.]*(4-len(planes))
        check(cv.sum_elems(a), [sum(p.flat) for p in planes]+pad)
        for m in (None, np.zeros((3, 4)), np.arange(12).reshape(3, 4) % 3):
            coords = [(i, j) for i, j in np.ndindex(3, 4) if m is None or m[i, j]]
            check(cv.mean(a, m), [sum(p[i, j] for i, j in coords)/max(1, len(coords)) for p in planes]+pad)
            for other in (None, 1.5):
                values = [abs(float(v)-(other or 0)) for i, j in coords for v in np.atleast_1d(a[i, j])]
                for mode, want in [(cv.NORM_INF, max(values, default=0)), (cv.NORM_L1, sum(values)),
                                   (cv.NORM_L2, math.sqrt(sum(v*v for v in values)))]:
                    check(cv.norm(a, mode, m, other), want)
    mat = np.arange(-6, 6).reshape(3, 4)[:, ::-1]
    for axis in (0, 1, -1):
        lines = mat.T if axis == 0 else mat
        for mode, op in [(cv.REDUCE_SUM, sum), (cv.REDUCE_MIN, min), (cv.REDUCE_MAX, max),
                         (cv.REDUCE_AVG, lambda x: sum(x)/len(x))]:
            want = np.array([op(v) for v in lines], np.float64)
            got = cv.reduce(mat, axis, mode)
            if got.dtype != np.float64 or not got.flags.c_contiguous:
                raise AssertionError("reduce storage")
            check(got, want[None, :] if axis == 0 else want[:, None])
    for a, b in [([1., 2., 3.], [3., 2., 1.]), ([0., 0.], [1., 1.]),
                 ([1., 4.], [1., 4.]), ([0., 1.], [1., 0.])]:
        s, t, n = sum(a), sum(b), len(a)
        cross = sum(x*y for x, y in zip(a, b))*n-s*t
        den = math.sqrt((n*sum(x*x for x in a)-s*s)*(n*sum(y*y for y in b)-t*t))
        check(cv.compute_ecc(a, b), cross/den if den else 0.)
        check(cv.compare_hist(a, b, cv.HISTCMP_CORREL), cross/den if den else 0.)
        check(cv.compare_hist(a, b, cv.HISTCMP_INTERSECT), sum(min(x, y) for x, y in zip(a, b)))
        check(cv.compare_hist(a, b, cv.HISTCMP_CHISQR), sum((x-y)**2/x for x, y in zip(a, b) if x))
        bc = sum(math.sqrt(x*y) for x, y in zip(a, b))
        check(cv.compare_hist(a, b, cv.HISTCMP_BHATTACHARYYA), math.sqrt(max(0., 1.-bc/math.sqrt(s*t))) if s*t else 1.)
    for dtype in (np.uint8, np.int32, np.float32):
        a = np.array([0, 1, 2, 3, 4, 5, 255], dtype=dtype)
        got = cv.calc_back_project(a, [-1, 5, 599], (1, 4), 0.5)
        want = [0, 0, 2, 255, 255, 255, 255] if dtype == np.uint8 else [-.5, -.5, 2.5, 299.5, 299.5, 299.5, 299.5]
        if got.dtype != (np.uint8 if dtype == np.uint8 else np.float64):
            raise AssertionError("back projection dtype")
        check(got, want)
    print("STATS_LINUX", count)
