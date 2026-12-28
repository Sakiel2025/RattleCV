"""Differential witnesses for the four public planar neighbourhood operators."""
import numpy as np
import rattlecv as cv

OPS = {"box_blur_3x3": "box", "sobel_mag_3x3": "sobel", "erode_3x3": "min", "dilate_3x3": "max"}


def plane_reference(kind, plane):
    h, w = plane.shape
    q = np.pad(plane, 1, mode="edge").astype(np.int32)
    win = lambda dy, dx: q[dy:dy+h, dx:dx+w]
    if kind == "box":
        out = plane.copy()
        total = win(0, 0) + win(0, 1) + win(0, 2) + win(1, 0) + win(1, 1) + win(1, 2) + win(2, 0) + win(2, 1) + win(2, 2)
        out[1:-1, 1:-1] = (total // 9)[1:-1, 1:-1]
        return out
    if kind == "sobel":
        gx = np.abs((win(0, 2) + 2*win(1, 2) + win(2, 2)) - (win(0, 0) + 2*win(1, 0) + win(2, 0)))
        gy = np.abs((win(2, 0) + 2*win(2, 1) + win(2, 2)) - (win(0, 0) + 2*win(0, 1) + win(0, 2)))
        return np.minimum(gx + gy, 255).astype(np.uint8)
    reduce = np.minimum.reduce if kind == "min" else np.maximum.reduce
    return reduce([win(dy, dx) for dy in range(3) for dx in range(3)]).astype(np.uint8)


def reference(kind, image):
    src = np.ascontiguousarray(image)
    if src.ndim == 2:
        return plane_reference(kind, src)
    planes = [plane_reference(kind, src[:, :, c]) for c in range(src.shape[2])]
    return np.ascontiguousarray(np.moveaxis(np.stack(planes), 0, 2))


def run():
    count = 0
    rng = np.random.default_rng(20261228)
    with cv.ExtraWorker() as plain, cv.ExtraWorker(shm_bytes=1 << 16) as shared:
        assert not plain.can_use_shm(4, 4) and shared.can_use_shm(33*32, 33*32)
        for route in (None, plain, shared):
            for shape in ((1, 1), (1, 5), (5, 1), (3, 3), (4, 7), (33, 32), (1, 1, 3), (1, 5, 4), (3, 3, 1), (33, 32, 3)):
                base = rng.integers(0, 256, size=shape, dtype=np.uint8)
                for image in (base, base[::-1], base[..., ::-1]):
                    for name, kind in OPS.items():
                        if kind == "box" and (shape[0] < 3 or shape[1] < 3):
                            continue
                        out = getattr(cv, name)(image, worker=route)
                        np.testing.assert_array_equal(out, reference(kind, image))
                        assert out.shape == image.shape and out.dtype == np.uint8
                        assert not np.shares_memory(out, image)
                        count += 1
            for name in OPS:
                bad = [np.zeros((2, 2, 2), np.uint8), np.zeros((2, 2), np.uint16)]
                if name == "box_blur_3x3":
                    bad += [np.zeros((2, 2), np.uint8), np.zeros((1, 5), np.uint8)]
                for image in bad:
                    try:
                        getattr(cv, name)(image, worker=route)
                    except (ValueError, TypeError):
                        count += 1
                    else:
                        raise AssertionError("accepted invalid image "+name)
    print(f"PLANAR_LINUX {count}", flush=True)
    return count


if __name__ == "__main__":
    run()
