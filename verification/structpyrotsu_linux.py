"""Independent scalar differential fixtures for get_structuring_element, pyr_down and otsu_threshold."""
import numpy as np
import rattlecv as cv


def _ref_structuring_element(shape, kw, kh):
    cx, cy = kw // 2, kh // 2
    rx2, ry2 = cx * cx, cy * cy
    out = np.zeros((kh, kw), dtype=np.uint8)
    for y in range(kh):
        dy = abs(y - cy)
        dy2 = dy * dy
        for x in range(kw):
            if shape == 0:
                v = 1
            elif shape == 1:
                v = 1 if (x == cx or y == cy) else 0
            else:
                dx = abs(x - cx)
                dx2 = dx * dx
                if rx2 == 0 and ry2 == 0:
                    v = 1
                elif rx2 == 0:
                    v = 1 if dy <= cy else 0
                elif ry2 == 0:
                    v = 1 if dx <= cx else 0
                else:
                    v = 1 if (dx2 * ry2 + dy2 * rx2 <= rx2 * ry2) else 0
            out[y, x] = v
    return out


def _reflect101(c, n):
    if n <= 1:
        return 0
    while c < 0 or c >= n:
        if c < 0:
            c = -c
        if c >= n:
            c = 2 * n - 2 - c
    return c


def _ref_pyr_down_2d(src):
    sh, sw = src.shape
    dw, dh = (sw + 1) // 2, (sh + 1) // 2
    w = (1, 4, 6, 4, 1)
    out = np.empty((dh, dw), dtype=np.uint8)
    for dy in range(dh):
        for dx in range(dw):
            acc = 0
            for ky in range(-2, 3):
                sy = _reflect101(dy * 2 + ky, sh)
                row_acc = 0
                for kx in range(-2, 3):
                    sx = _reflect101(dx * 2 + kx, sw)
                    row_acc += w[kx + 2] * int(src[sy, sx])
                acc += w[ky + 2] * row_acc
            out[dy, dx] = min((acc + 128) // 256, 255)
    return out


def _ref_otsu(src, maxval):
    flat = src.ravel()
    n = int(flat.size)
    hist = [0] * 256
    total_sum = 0
    for v in flat:
        iv = int(v)
        hist[iv] += 1
        total_sum += iv
    w_b = 0
    sum_b = 0
    best_score = 0
    best_t = 0
    for t in range(256):
        w_b += hist[t]
        sum_b += t * hist[t]
        if 0 < w_b < n:
            w_f = n - w_b
            diff = abs(w_b * total_sum - n * sum_b)
            score = (diff * diff) // (w_b * w_f)
            if score > best_score:
                best_score = score
                best_t = t
    binary = np.where(src > best_t, maxval, 0).astype(np.uint8)
    return best_t, binary


def run():
    count = 0

    # 1. get_structuring_element (op 94)
    for shape, ksize in [(0, (5, 3)), (1, (5, 5)), (2, (5, 3)), (2, (1, 5))]:
        want = _ref_structuring_element(shape, ksize[0], ksize[1])
        assert np.array_equal(cv.get_structuring_element(shape, ksize), want)
        count += 1
    try:
        cv.get_structuring_element(3, (3, 3))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for invalid shape")

    # 2. pyr_down (op 97)
    gray = np.array([
        [10, 20, 30, 40, 50],
        [60, 70, 80, 90, 100],
        [110, 120, 130, 140, 150],
        [160, 170, 180, 190, 200],
        [210, 220, 230, 240, 250],
    ], dtype=np.uint8)
    want_pyr2d = _ref_pyr_down_2d(gray)
    assert np.array_equal(cv.pyr_down(gray), want_pyr2d)
    count += 1

    rgb = np.stack([gray[:4, :], np.flip(gray[:4, :], axis=1), (gray[:4, :] // 2).astype(np.uint8)], axis=2)
    want_pyr3d = np.stack([_ref_pyr_down_2d(rgb[:, :, c]) for c in range(3)], axis=2)
    assert np.array_equal(cv.pyr_down(rgb), want_pyr3d)
    count += 1
    try:
        cv.pyr_down(np.zeros((1, 4), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for 1x4 pyr_down")

    # 3. otsu_threshold (op 28)
    bimodal = np.array([
        [10, 15, 20, 25, 200, 210],
        [12, 18, 22, 28, 205, 215],
        [14, 16, 24, 30, 220, 230],
        [11, 19, 21, 27, 225, 240],
    ], dtype=np.uint8)
    wt, wb = _ref_otsu(bimodal, 255)
    gt, gb = cv.otsu_threshold(bimodal)
    assert gt == wt and np.array_equal(gb, wb)
    count += 1

    wt2, wb2 = _ref_otsu(bimodal, 100)
    gt2, gb2 = cv.otsu_threshold(bimodal[:, :, None], maxval=100)
    assert gt2 == wt2 and np.array_equal(gb2, wb2[:, :, None])
    count += 1
    try:
        cv.otsu_threshold(bimodal, maxval=256)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for maxval=256")

    with cv.ExtraWorker() as ew:
        assert np.array_equal(cv.get_structuring_element(2, (5, 3), worker=ew), _ref_structuring_element(2, 5, 3))
        count += 1
        assert np.array_equal(cv.pyr_down(gray, worker=ew), want_pyr2d)
        count += 1
        gt3, gb3 = cv.otsu_threshold(bimodal, worker=ew)
        assert gt3 == wt and np.array_equal(gb3, wb)
        count += 1

    print("STRUCTPYROTSU_LINUX", count)


if __name__ == "__main__":
    run()
