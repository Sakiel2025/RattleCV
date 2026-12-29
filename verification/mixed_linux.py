"""Mixed arithmetic witnesses using integer or independently rounded array oracles."""
import numpy as np
import rattlecv as cv


def run():
    count = 0

    def check(result, expected):
        nonlocal count
        if result.dtype != expected.dtype or result.shape != expected.shape:
            raise AssertionError((result.shape, result.dtype, expected.shape, expected.dtype))
        np.testing.assert_array_equal(result, expected)
        if expected.dtype.kind == "f":
            valid = ~np.isnan(expected)
            np.testing.assert_array_equal(np.signbit(result[valid]), np.signbit(expected[valid]))
        count += 1

    def byte(x):
        return np.clip(x, 0, 255).astype(np.uint8)

    with np.errstate(all="ignore"), cv.ExtraWorker() as worker:
        for w in (None, worker):
            a, b = np.indices((256, 256), dtype=np.uint8)
            for x, y in [(a, b), (a[:3, :33, None].repeat(4, 2), b[:3, :33, None].repeat(4, 2)),
                         (a[::-1, :1], b[:1, ::-1]), (a.astype(np.float32), b.astype(np.int32)),
                         (np.array([np.nan, -0., 0., -np.inf, np.inf])[::-1, None], np.array([0., -0., np.nan])),
                         (a.astype(np.float32), b), (a[:3], 1.25)]:
                u, v = (np.ascontiguousarray(t).astype(np.float64) for t in (x, y))
                fast = x.dtype == np.uint8 and np.asarray(y).dtype == np.uint8
                for fn, val in [(cv.add, u+v), (cv.subtract, u-v), (cv.absdiff, np.abs(u-v)),
                                (cv.pixel_min, np.where(u < v, u, v)), (cv.pixel_max, np.where(v < u, u, v))]:
                    expected = byte(val) if fast else val.astype(np.float32 if x.dtype == np.float32 else np.float64)
                    check(fn(x, y, worker=w), expected)
                    if fast and x.shape == y.shape:
                        for shape in (x.shape, x.shape[:2]) if x.ndim == 3 else (x.shape,):
                            mask = (np.arange(np.prod(shape)) % 3).astype(np.uint8).reshape(shape)
                            keep = mask if mask.ndim == x.ndim else mask[..., None]
                            check(fn(x, y, mask=mask, worker=w), np.where(keep, expected, np.uint8(0)))
                for p, q, r in [(0.5, -0.5, 0.), (257/512, -259/512, 511/512), (2., 0., -1.)]:
                    if fast and x.shape == y.shape:
                        i, j, k = [int(np.rint(t*256)) for t in (p, q, r)]
                        expected = byte((u*i+v*j+k+128)//256)
                    else:
                        narrow = x.dtype == np.float32 and np.asarray(y).dtype in (np.uint8, np.float32)
                        expected = (u*p+v*q+r).astype(np.float32 if narrow else np.float64)
                    check(cv.add_weighted(x, p, y, q, r, worker=w), expected)
            z = np.array([-2**31, -511, -1, 0, 1, 511, 2**31-1], np.int32)[::-1]
            for p, q in [(0.5, 0.), (-259/512, 257/512), (-2**23, -2**23)]:
                vals = [min(255, (abs(int(t)*round(p*256)+round(q*256))+128)//256) for t in z]
                check(cv.convert_scale_abs(z, p, q, worker=w), np.array(vals, np.uint8))
    print("MIXED_LINUX", count)
