"""Independent scalar differential fixtures for median_blur_3x3, find_non_zero and equalize_hist."""
import numpy as np
import rattlecv as cv


def _ref_median3(src):
    h, w = src.shape
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            vals = []
            for dy in (-1, 0, 1):
                sy = min(max(y + dy, 0), h - 1)
                for dx in (-1, 0, 1):
                    sx = min(max(x + dx, 0), w - 1)
                    vals.append(int(src[sy, sx]))
            vals.sort()
            out[y, x] = vals[4]
    return out


def _ref_find_non_zero(src, max_pts=262144):
    h, w = src.shape
    pts = []
    for y in range(h):
        for x in range(w):
            if src[y, x] != 0 and len(pts) < max_pts:
                pts.append([x, y])
    if not pts:
        return np.empty((0, 2), dtype=np.int32)
    return np.array(pts, dtype=np.int32)


def _ref_equalize_hist(src):
    flat = src.ravel()
    n = int(flat.size)
    hist = [0] * 256
    for v in flat:
        hist[int(v)] += 1
    first_nz = next((k for k in range(256) if hist[k] > 0), 256)
    lut = [0] * 256
    if first_nz < 256:
        cdf_min = hist[first_nz]
        if n <= cdf_min:
            lut = list(range(256))
        else:
            den = n - cdf_min
            cdf = 0
            for j in range(256):
                cdf += hist[j]
                if cdf > cdf_min:
                    lut[j] = min(((cdf - cdf_min) * 255 + den // 2) // den, 255)
                else:
                    lut[j] = 0
    return np.array([lut[int(v)] for v in flat], dtype=np.uint8).reshape(src.shape)


def run():
    count = 0
    img = np.array([
        [0, 80, 0, 200, 5],
        [90, 0, 240, 60, 0],
        [30, 175, 0, 12, 250],
        [0, 55, 95, 0, 35],
    ], dtype=np.uint8)
    rgb = np.stack([img, (255 - img), (img // 2)], axis=2)
    one = np.array([[77]], dtype=np.uint8)
    zeros = np.zeros((3, 4), dtype=np.uint8)
    const = np.full((3, 4), 128, dtype=np.uint8)

    # 1. median_blur_3x3 (op 48): 2D, HWC3, 1x1, ExtraWorker
    want_med = _ref_median3(img)
    assert np.array_equal(cv.median_blur_3x3(img), want_med)
    count += 1
    want_med_rgb = np.stack([_ref_median3(rgb[:, :, c]) for c in range(3)], axis=2)
    assert np.array_equal(cv.median_blur_3x3(rgb), want_med_rgb)
    count += 1
    assert np.array_equal(cv.median_blur_3x3(one), one)
    count += 1

    # 2. find_non_zero (op 108): full, all-zeros, max_pts truncation, ExtraWorker
    want_nz = _ref_find_non_zero(img)
    got_nz = cv.find_non_zero(img)
    assert got_nz.dtype == np.int32 and np.array_equal(got_nz, want_nz)
    count += 1
    got_z = cv.find_non_zero(zeros)
    assert got_z.dtype == np.int32 and got_z.shape == (0, 2)
    count += 1
    got_cap = cv.find_non_zero(img, max_pts=3)
    assert got_cap.dtype == np.int32 and np.array_equal(got_cap, _ref_find_non_zero(img, max_pts=3))
    count += 1

    # 3. equalize_hist (op 36): general, constant-image, 1x1, ExtraWorker
    want_eq = _ref_equalize_hist(img)
    assert np.array_equal(cv.equalize_hist(img), want_eq)
    count += 1
    assert np.array_equal(cv.equalize_hist(const), _ref_equalize_hist(const))
    count += 1
    assert np.array_equal(cv.equalize_hist(one), _ref_equalize_hist(one))
    count += 1

    with cv.ExtraWorker() as ew:
        assert np.array_equal(cv.median_blur_3x3(img, worker=ew), want_med)
        count += 1
        got_nz_w = cv.find_non_zero(img[:, :, None], worker=ew)
        assert got_nz_w.dtype == np.int32 and np.array_equal(got_nz_w, want_nz)
        count += 1
        got_eq_w = cv.equalize_hist(img[:, :, None], worker=ew)
        assert got_eq_w.shape == (4, 5, 1) and np.array_equal(got_eq_w[:, :, 0], want_eq)
        count += 1

    print("MEDNZHIST_LINUX", count)


if __name__ == "__main__":
    run()
