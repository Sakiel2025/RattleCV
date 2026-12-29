"""Reference records use Python scalar ordering, not fixed-width negation."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
                  np.int64, np.uint64, np.bool_, np.float32, np.float64):
        lo, hi = ((False, True) if dtype == np.bool_ else (-np.inf, np.inf) if dtype in
                  (np.float32, np.float64) else (np.iinfo(dtype).min, np.iinfo(dtype).max))
        a = np.array([[lo, hi, hi, 1], [hi, lo, 0, lo], [0, 0, 1, 1]], dtype=dtype)[:, ::-1]
        for axis in (0, -1):
            rows = a.T.tolist() if axis == 0 else a.tolist()
            for reverse in (False, True):
                expected = np.array([sorted(range(len(row)), key=row.__getitem__, reverse=reverse)
                                     for row in rows], dtype=np.int32)
                idx = cv.sort_idx(a, axis, reverse)
                if idx.dtype != np.int32:
                    raise AssertionError("index dtype")
                np.testing.assert_array_equal(idx, expected.T if axis == 0 else expected)
                np.testing.assert_array_equal(cv.sort(a, axis, reverse), np.take_along_axis(a, idx, axis))
                count += 2
            for fn, pick in [(cv.reduce_arg_min, min), (cv.reduce_arg_max, max)]:
                got = fn(a, axis)
                if got.dtype != np.int32:
                    raise AssertionError("reduction dtype")
                np.testing.assert_array_equal(got, [row.index(pick(row)) for row in rows])
                count += 1
    for a in (np.array([-1., 0., 1.]), np.empty((0, 3)), np.array(np.nan),
              np.array([[np.inf, 1.], [np.nan, -2.]])[:, ::-1], np.array([0., -0.])):
        bad = next((i for i in np.ndindex(a.shape) if not (-1 <= float(a[i]) < 1)), None)
        if cv.check_range(a, -1, 1) != (bad is None, bad):
            raise AssertionError("range witness")
        count += 1
    for fn in (cv.reduce_arg_min, cv.reduce_arg_max):
        try:
            fn(np.zeros((0, 2)))
        except ValueError:
            count += 1
        else:
            raise AssertionError("empty reduction")
    np.testing.assert_array_equal(cv.sort_idx([np.nan, 0., np.nan, 1.], descending=True), [0, 2, 3, 1])
    np.testing.assert_array_equal(cv.sort([np.nan, 0., np.nan, 1.], descending=True), [np.nan, np.nan, 1., 0.])
    print("ORDER_LINUX", count+2)
