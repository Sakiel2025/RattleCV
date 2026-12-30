"""Runtime lifecycle, SHM guard, and strip-equivalence checks for Worker, ExtraWorker, and ExtraWorkerPool."""
import numpy as np
import rattlecv as cv


def run():
    count = 0

    # 1. Worker: context manager lifecycle + detect + closed-worker RuntimeError
    w = cv.Worker()
    with w:
        frame = cv.Frame(minimum=0, p=1, q=2, rows=[(10, 10, 50, 50, 0, 90), (12, 12, 52, 52, 0, 70)])
        kept = w.detect(frame)
        assert kept == [0]
    count += 1
    try:
        w.detect(frame)
    except RuntimeError:
        count += 1
    else:
        raise AssertionError("expected RuntimeError on closed Worker")

    # 2. ExtraWorker: shm_bytes > 1 GiB raises ValueError
    try:
        cv.ExtraWorker(shm_bytes=1073741825)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on shm_bytes > 1 GiB")

    # 3. ExtraWorker: shm_bytes=0 and shm_bytes=65536 lifecycle + closed guard
    ew0 = cv.ExtraWorker(shm_bytes=0)
    with ew0:
        assert ew0.has_shm is False and ew0.can_use_shm(100, 100) is False
    try:
        ew0.exchange(b"\x00\x00", 1)
    except RuntimeError:
        count += 1
    else:
        raise AssertionError("expected RuntimeError on closed ExtraWorker")

    with cv.ExtraWorker(shm_bytes=65536) as ew_shm:
        assert ew_shm.has_shm is True and ew_shm.can_use_shm(1024, 1024) is True
        assert ew_shm.can_use_shm(60000, 60000) is False
    count += 1

    # 4. ExtraWorkerPool: num_workers < 1 raises ValueError
    try:
        cv.ExtraWorkerPool(num_workers=0, shm_bytes=0)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on num_workers < 1")

    # 5. ExtraWorkerPool: map order preservation + strip-parallel equivalence with single-worker reference
    img_rgb = ((np.arange(32 * 24 * 3, dtype=np.uint32).reshape(32, 24, 3) * 37) % 256).astype(np.uint8)
    img_gray = ((np.arange(32 * 24, dtype=np.uint32).reshape(32, 24) * 29) % 256).astype(np.uint8)
    with cv.ExtraWorkerPool(num_workers=2, shm_bytes=0) as pool:
        mapped = pool.map(lambda x, wk: x * 2, [3, 1, 4, 1, 5])
        assert mapped == [6, 2, 8, 2, 10]
        count += 1

        ref_gray = cv.rgb_to_gray(img_rgb, worker=pool.workers[0])
        par_gray = pool.rgb_to_gray(img_rgb)
        assert np.array_equal(par_gray, ref_gray)

        ref_blur = cv.gaussian_blur_3x3(img_gray, worker=pool.workers[0])
        par_blur = pool.gaussian_blur_3x3(img_gray)
        assert np.array_equal(par_blur, ref_blur)

        ref_thr = cv.threshold_binary(img_gray, 128, worker=pool.workers[0])
        par_thr = pool.threshold_binary(img_gray, 128)
        assert np.array_equal(par_thr, ref_thr)
        count += 1

    print("WORKERCLASSES_LINUX", count)


if __name__ == "__main__":
    run()
