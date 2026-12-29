"""Coordinate oracles on strided, singleton and empty image dimensions."""
import numpy as np
import rattlecv as cv


def run():
    count = 0

    def check(got, want):
        nonlocal count
        if got.shape != want.shape or got.dtype != want.dtype or not got.flags.c_contiguous:
            raise AssertionError((got.shape, want.shape, got.dtype, want.dtype))
        np.testing.assert_array_equal(got, want)
        count += 1

    for h, w, c in [(2, 3, 4), (3, 1, 1), (0, 4, 2), (4, 0, 3)]:
        x = np.arange(h*w*c, dtype=np.int16).reshape(h, w, c)[::-1, ::-1]
        original = x.copy()
        planes = cv.split(x)
        if len(planes) != c:
            raise AssertionError("channel count")
        check(cv.merge(planes), x)
        for i, plane in enumerate(planes):
            check(plane, x[:, :, i])
            check(cv.extract_channel(x, i-c), plane)
        gray = cv.split(x[:, :, 0])[0]
        check(gray, x[:, :, 0])
        if np.shares_memory(gray, x):
            raise AssertionError("gray copy")
        for a in (x, gray):
            check(cv.transpose(a), a.swapaxes(0, 1))
            check(cv.hconcat([a[:, :1], a[:, 1:]]), a)
            check(cv.vconcat([a[:1], a[1:]]), a)
            for ny, nx in [(0, 2), (2, 3)]:
                want = np.empty((h*ny, w*nx)+a.shape[2:], dtype=a.dtype)
                for i, j in np.ndindex(want.shape[:2]):
                    want[i, j] = a[i % h, j % w]
                check(cv.repeat(a, ny, nx), want)
        expected = x.copy()
        expected[:, :, -1] = 7
        check(cv.insert_channel(7, x, -1), expected)
        mixed = cv.mix_channels([x, gray], (x, gray), [0, -1, -1, 0, c-1, 0])
        expected = x.copy()
        expected[:, :, 0] = x[:, :, -1]
        check(mixed[0], expected)
        check(mixed[1], gray)
        check(cv.mix_channels(x, x, [c-1, 0]), expected)
        if any(np.shares_memory(y, x) for y in mixed):
            raise AssertionError("destination alias")
        np.testing.assert_array_equal(x, original)
    for f, error in [(lambda: cv.merge([]), ValueError),
                     (lambda: cv.split(np.zeros(3)), IndexError),
                     (lambda: cv.mix_channels(gray, gray, [0]), IndexError),
                     (lambda: cv.extract_channel(x, c), IndexError),
                     (lambda: cv.insert_channel(gray, x, c), IndexError),
                     (lambda: cv.repeat(np.ones((2, 2)), -1, 2), ValueError),
                     (lambda: cv.hconcat([np.ones((1, 2)), np.ones((2, 1))]), ValueError),
                     (lambda: cv.vconcat([np.ones((1, 2)), np.ones((2, 1))]), ValueError)]:
        try:
            f()
        except error:
            count += 1
        else:
            raise AssertionError("missing rejection")
    print("LAYOUT_LINUX", count)
