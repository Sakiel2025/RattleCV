"""Differential witnesses using every possible uint8 sample."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    table = np.array([[(x*mult+offset)%256 for x in range(256)]
                      for mult, offset in ((1, 2), (3, 7), (5, 11))], dtype=np.uint8)
    with cv.ExtraWorker() as worker:
        for route in (None, worker):
            for rows in (0, 1, 89, 257):
                image = np.arange(rows*256*3, dtype=np.uint8).reshape(rows, 256, 3)[:, ::-1]
                expected = np.stack([table[c][image[:, :, c]] for c in range(3)], axis=2)
                for lut in (table, table.T, table.T.copy()):
                    np.testing.assert_array_equal(cv.lut(image, lut, worker=route), expected)
                    count += 1
                if not rows:
                    continue
                for src in (image, image[:, :, 1], image[:, :, 2:3]):
                    np.testing.assert_array_equal(cv.lut(src, table[0], worker=route), table[0][src])
                    count += 1
                    for low, high in ((0, 255), (128, 128), (254, 1), (1, 254)):
                        if src is image:
                            lo, hi = (low, 3, 12), (high, 127, 241)
                            mask = ((src >= lo) & (src <= hi)).all(axis=2)
                        else:
                            lo, hi = low, high
                            a = src.reshape(rows, 256)
                            mask = (a >= lo) & (a <= hi)
                        actual = cv.in_range(src, lo, hi, worker=route)
                        np.testing.assert_array_equal(actual, mask.astype(np.uint8)*255)
                        count += 1
    if count != 114:
        raise AssertionError(count)
    print(f"LOOKUP_LINUX {count}", flush=True)


if __name__ == "__main__":
    run()
