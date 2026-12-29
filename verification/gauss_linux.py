"""Independent integer Gaussian checks for each boundary and transport."""
import numpy as np
import rattlecv as cv


def run():
    rng = np.random.default_rng(931)
    count = 0
    with cv.ExtraWorker() as regular, cv.ExtraWorker(shm_bytes=65536) as shared:
        if not shared.can_use_shm(1024, 1024) or shared.can_use_shm(100000, 100000):
            raise AssertionError("expected both shared and fallback paths")
        for h, w in [(1, 1), (1, 7), (8, 1), (2, 2), (33, 35), (257, 391)]:
            for suffix in [(), (1,), (3,), (4,)]:
                a = rng.integers(256, size=(h, w)+suffix, dtype=np.uint8)[:, ::-1]
                for border, mode in [(cv.BORDER_CONSTANT, "constant"), (cv.BORDER_REPLICATE, "edge"),
                                     (cv.BORDER_REFLECT_101, "reflect")]:
                    pads = [(1, 1), (1, 1)] + [(0, 0)]*len(suffix)
                    kw = {"constant_values": 173} if mode == "constant" else {}
                    p = np.pad(a.astype(np.int32), pads, mode=mode, **kw)
                    horizontal = p[:, :-2] + 2*p[:, 1:-1] + p[:, 2:]
                    expected = (horizontal[:-2] + 2*horizontal[1:-1] + horizontal[2:] + 8)//16
                    for worker in (None, regular, shared):
                        result = cv.gaussian_blur_3x3(a, border_type=border, border_value=173, worker=worker)
                        np.testing.assert_array_equal(result, expected)
                        if result.dtype != np.uint8:
                            raise AssertionError(result.dtype)
                        count += 1
    if count != 216:
        raise AssertionError(count)
    print(f"GAUSS_LINUX {count}", flush=True)


if __name__ == "__main__":
    run()
