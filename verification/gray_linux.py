"""Differential witnesses for rgb_to_gray on the three shipped transports."""
import numpy as np
import rattlecv as cv


def expected(image):
    src = np.ascontiguousarray(image)
    planes = [src[:, :, c].astype(np.uint32) for c in range(3)]
    return ((77*planes[0] + 150*planes[1] + 29*planes[2] + 128) >> 8).astype(np.uint8)


def run():
    count = 0
    with cv.ExtraWorker() as plain, cv.ExtraWorker(shm_bytes=1 << 16) as shared:
        # Route selection: the standard worker never has a shared region, the
        # other one admits 64x64 and 1x257 images but not 89x256 or 300x300.
        assert not plain.can_use_shm(3, 1)
        assert shared.can_use_shm(64*64*3, 64*64) and shared.can_use_shm(257*3, 257)
        assert not shared.can_use_shm(89*256*3, 89*256) and not shared.can_use_shm(300*300*3, 300*300)
        for route in (None, plain, shared):
            for shape in ((1, 1, 3), (1, 257, 3), (64, 64, 3), (89, 256, 3)):
                base = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
                views = (base, base[:, ::-1], base[::-1, ::-1, ::-1],
                         np.broadcast_to(base[:, :1, :], shape), base.transpose(1, 0, 2)[:, :, ::-1])
                for image in views:
                    out = cv.rgb_to_gray(image, worker=route)
                    np.testing.assert_array_equal(out, expected(image))
                    assert out.shape == image.shape[:2] and out.dtype == np.uint8
                    assert not np.shares_memory(out, image)
                    count += 1
            # Every byte value occurs in each channel position.
            lattice = np.arange(256*256*3, dtype=np.uint8).reshape(256, 256, 3)
            np.testing.assert_array_equal(cv.rgb_to_gray(lattice, worker=route), expected(lattice))
            count += 1
            large = (np.arange(300*300*3, dtype=np.uint32)*7 % 256).astype(np.uint8).reshape(300, 300, 3)
            np.testing.assert_array_equal(cv.rgb_to_gray(large, worker=route), expected(large))
            count += 1
            for bad in (np.zeros((2, 2), np.uint8), np.zeros((2, 2, 4), np.uint8), np.zeros((2, 2, 1), np.uint8),
                        np.zeros((2, 2, 3), np.uint16), np.zeros((0, 3, 3), np.uint8), np.zeros((8193, 1, 3), np.uint8)):
                try:
                    cv.rgb_to_gray(bad, worker=route)
                except ValueError:
                    count += 1
                else:
                    raise AssertionError("accepted invalid image")
    if count != 84:
        raise AssertionError(count)
    print(f"GRAY_LINUX {count}", flush=True)


if __name__ == "__main__":
    run()
