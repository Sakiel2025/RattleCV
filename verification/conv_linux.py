"""Reference correlation over mathematical integers with zero output border."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    kernels = [np.full((3, 3), k, np.int16) for k in (-32768, 32767)]
    kernels.extend(np.eye(9, dtype=np.int16).reshape(9, 3, 3))
    kernels.append(np.array([[31, -5, 12], [211, -33, 1], [-2, 45, 257]], np.int16).T)
    with cv.ExtraWorker() as worker:
        for h, w in ((3, 3), (5, 11), (257, 259)):
            a = np.arange(h*w, dtype=np.uint8).reshape(h, w)[::-1, ::-1]
            a[:3, :3] = 255
            windows = np.lib.stride_tricks.sliding_window_view(a, (3, 3))
            for k in kernels:
                expected = np.zeros((h, w), np.int64)
                expected[1:-1, 1:-1] = np.einsum("ijab,ab->ij", windows, k, dtype=np.int64)
                for image in (a, a[:, :, None]):
                    for route in (None, worker):
                        out = cv.conv3x3_i32(image, k, worker=route)
                        np.testing.assert_array_equal(out, expected.reshape(image.shape))
                        if out.dtype != np.int32:
                            raise AssertionError(out.dtype)
                        count += 1
        for bad, k in ((a[:2], kernels[0]), (a, np.zeros(8, np.int16))):
            try:
                cv.conv3x3_i32(bad, k, worker=worker)
            except ValueError:
                count += 1
            else:
                raise AssertionError("invalid convolution accepted")
    if count != 146:
        raise AssertionError(count)
    print(f"CONV_LINUX {count}", flush=True)


if __name__ == "__main__":
    run()
