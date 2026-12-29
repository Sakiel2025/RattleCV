"""Accumulation: cross-axis broadcasting, separate rounding, aliasing and empty shapes."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    with np.errstate(all="ignore"), cv.ExtraWorker() as worker:
        for w in (None, worker):
            x = np.array([0., -0., np.inf, -np.inf, np.nan, 1e-320, 1e308, 1.+2**-27])
            for a, b, d in [(x[::-1, None], x, np.array([-1., 0.])[:, None, None]),
                            (x, x, x), (np.array(1.+2**-27), np.array(1.-2**-27), np.array(-1.)),
                            (np.empty((0, 1)), np.ones(3), np.ones((1, 3))),
                            (np.arange(9000, dtype=np.uint16)[::-1], np.float32(0.25), np.array([2], np.int32))]:
                u, v, dst = [np.array(t, dtype=np.float64, copy=True) for t in (a, b, d)]
                cases = [(cv.accumulate(a, d, worker=w), dst+u),
                         (cv.accumulate_square(a, d, worker=w), dst+u*u),
                         (cv.accumulate_product(a, b, d, worker=w), dst+u*v)]
                for t in (-0.5, 0., 0.1, 1., np.inf):
                    cases.append((cv.accumulate_weighted(a, d, t, worker=w), ((1.-t)*dst+t*u)+0.))
                for got, want in cases:
                    if got.dtype != np.float64 or got.shape != np.shape(want) or np.shares_memory(got, d):
                        raise AssertionError("shape, dtype or alias")
                    np.testing.assert_array_equal(got, want)
                    valid = ~np.isnan(want)
                    np.testing.assert_array_equal(np.signbit(got[valid]), np.signbit(np.asarray(want)[valid]))
                    count += 1
                np.testing.assert_array_equal(d, dst)
            for a, b, d in [(2, 3, 1), (1, 2, 3)]:
                try:
                    cv.accumulate_product(np.ones(a), np.ones(b), np.ones(d), worker=w)
                except ValueError:
                    count += 1
                else:
                    raise AssertionError("incompatible shapes")
    print("ACCUM_LINUX", count)
