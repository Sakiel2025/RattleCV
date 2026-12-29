"""Linux binary64 route witnesses with independent broadcasting and boundary inputs."""
import numpy as np
import rattlecv as cv


def equal(got, expected):
    expected = np.asarray(expected)
    if got.dtype != expected.dtype or got.shape != expected.shape:
        raise AssertionError((got.shape, expected.shape, got.dtype, expected.dtype))
    np.testing.assert_array_equal(got, expected)
    if got.dtype.kind == "f":
        keep = ~np.isnan(expected)
        np.testing.assert_array_equal(np.signbit(got[keep]), np.signbit(expected[keep]))


def run():
    count = 0
    cutoff = 1e-300
    edge = np.nextafter(cutoff, np.inf)
    x = np.array([0., -0., 1., -2., np.inf, -np.inf, np.nan, 1e308, 1e-320])
    y = np.array([-edge, -cutoff, -0., 0., cutoff, edge, 1., -2., np.nan, np.inf])
    with np.errstate(all="ignore"), cv.ExtraWorker() as worker:
        for w in (None, worker):
            for a, b in [(x[::-1, None], y), (np.array(2.), np.array(-0.)),
                         (np.arange(8200, dtype=np.float32)[::-1], np.array(0.75)),
                         (np.empty((0, 3)), np.ones((1, 3)))]:
                u, v = a.astype(np.float64), b.astype(np.float64)
                for got, expect in [
                    (cv.multiply(a, b, scale=-2.5, worker=w), -2.5*(u*v)),
                    (cv.divide(a, b, scale=-2.5, worker=w), np.where(np.abs(v)>cutoff, (-2.5*u)/v, 0.)),
                    (cv.magnitude(a, b, worker=w), np.sqrt(u*u+v*v)),
                    (cv.scale_add(a, -2.5, b, worker=w), (-2.5*u)+v),
                    (cv.sqrt(a, worker=w), np.where(u>0, np.sqrt(u), 0.)),
                    (cv.patch_nans(a, -3.5, worker=w), np.where(np.isnan(u), -3.5, u)),
                ]:
                    equal(got, expect)
                    count += 1
                for mode, rel in enumerate([np.equal, np.greater, np.greater_equal, np.less, np.less_equal, np.not_equal]):
                    equal(cv.compare_mask(a, b, mode, worker=w), np.asarray(rel(u, v)*255, dtype=np.uint8))
                    count += 1
            for mode in (-10, 99):
                expected = np.equal(x, 0) if mode < 0 else np.not_equal(x, 0)
                equal(cv.compare_mask(x, 0, mode, worker=w), expected.astype(np.uint8)*255)
                count += 1
    if count != 100:
        raise AssertionError(count)
    print(f"FLOAT_LINUX {count}", flush=True)


if __name__ == "__main__":
    run()
