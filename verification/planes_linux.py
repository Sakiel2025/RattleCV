"""Linux image plane witnesses with distinct endpoints and strided input."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    with cv.ExtraWorker() as plain, cv.ExtraWorker(shm_bytes=65536) as shared:
        for dtype in (np.uint8, np.uint16):
            top = np.iinfo(dtype).max
            for h, w in ((1, 1), (1, 33), (31, 1), (17, 32), (257, 259)):
                for suffix in ((), (1,), (3,), (4,)):
                    shape = (h, w)+suffix
                    src = np.arange(np.prod(shape), dtype=dtype).reshape(shape)[:, ::-1]
                    src[0, 0] = top
                    ch = suffix[0] if suffix else 1
                    x, y = w//3, h//3
                    for worker in (None, plain, shared):
                        def check(actual, expected):
                            if actual.dtype != dtype or np.shares_memory(actual, src):
                                raise AssertionError((dtype, shape))
                            np.testing.assert_array_equal(actual, expected)
                        for code, turns in enumerate((-1, 2, 1)):
                            check(cv.rotate(src, code, worker=worker), np.rot90(src, turns))
                            count += 1
                        for code, axes in ((1, 1), (0, 0), (-2, (0, 1))):
                            check(cv.flip(src, code, worker=worker), np.flip(src, axes))
                            count += 1
                        for t in (0, 1, top//2, top):
                            check(cv.threshold_binary(src, t, top-1, worker=worker),
                                  np.where(src > t, top-1, 0))
                            count += 1
                        for stride in (None, w*ch):
                            check(cv.crop_roi(src, x, y, w-x, h-y, stride=stride, worker=worker), src[y:, x:])
                            count += 1
    if count != 1440:
        raise AssertionError(count)
    print(f"PLANES_LINUX {count}", flush=True)


if __name__ == "__main__":
    run()
