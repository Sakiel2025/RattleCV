"""Independent scalar differential fixtures for erode_5x5, dilate_5x5 and scharr."""
import numpy as np
import rattlecv as cv


def _ref_border_idx(p, length, bt):
    if 0 <= p < length:
        return p
    if bt == cv.BORDER_CONSTANT:
        return -1
    if bt == cv.BORDER_REPLICATE:
        return 0 if p < 0 else length - 1
    if length == 1:
        return 0
    if bt == cv.BORDER_WRAP:
        return p % length
    if bt == cv.BORDER_REFLECT:
        period = 2 * length
        r = p % period
        return r if r < length else period - 1 - r
    period = 2 * (length - 1)
    r = p % period
    return r if r < length else period - r


def _ref_morph5(src, is_dilate):
    h, w = src.shape
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            best = 0 if is_dilate else 255
            for dy in range(-2, 3):
                sy = min(max(y + dy, 0), h - 1)
                for dx in range(-2, 3):
                    sx = min(max(x + dx, 0), w - 1)
                    v = int(src[sy, sx])
                    best = max(best, v) if is_dilate else min(best, v)
            out[y, x] = best
    return out


def _ref_scharr(src, is_dx, bt, bv):
    h, w = src.shape
    out = np.empty((h, w), dtype=np.int32)
    def samp(y, x):
        sy = _ref_border_idx(y, h, bt)
        sx = _ref_border_idx(x, w, bt)
        return bv if (sy < 0 or sx < 0) else int(src[sy, sx])
    for y in range(h):
        for x in range(w):
            tl, tc, tr = samp(y - 1, x - 1), samp(y - 1, x), samp(y - 1, x + 1)
            ml, mr = samp(y, x - 1), samp(y, x + 1)
            bl, bc, br = samp(y + 1, x - 1), samp(y + 1, x), samp(y + 1, x + 1)
            if is_dx:
                out[y, x] = (tr - tl) * 3 + (mr - ml) * 10 + (br - bl) * 3
            else:
                out[y, x] = (bl - tl) * 3 + (bc - tc) * 10 + (br - tr) * 3
    return out


def run():
    count = 0
    img = np.array([
        [10, 80, 25, 200, 5, 130],
        [90, 15, 240, 60, 110, 45],
        [30, 175, 40, 12, 250, 70],
        [220, 55, 95, 160, 35, 185],
        [65, 140, 20, 230, 85, 100],
    ], dtype=np.uint8)
    rgb = np.stack([img, (255 - img), (img // 2)], axis=2)
    one = np.array([[123]], dtype=np.uint8)

    # 1. erode_5x5 (op 52 mode 0): 2D, HWC3, ExtraWorker, 1x1
    want_er = _ref_morph5(img, False)
    assert np.array_equal(cv.erode_5x5(img), want_er)
    count += 1
    want_er_rgb = np.stack([_ref_morph5(rgb[:, :, c], False) for c in range(3)], axis=2)
    assert np.array_equal(cv.erode_5x5(rgb), want_er_rgb)
    count += 1
    assert np.array_equal(cv.erode_5x5(one), one)
    count += 1

    # 2. dilate_5x5 (op 52 mode 1): 2D, HWC3, ExtraWorker, 1x1
    want_di = _ref_morph5(img, True)
    assert np.array_equal(cv.dilate_5x5(img), want_di)
    count += 1
    want_di_rgb = np.stack([_ref_morph5(rgb[:, :, c], True) for c in range(3)], axis=2)
    assert np.array_equal(cv.dilate_5x5(rgb), want_di_rgb)
    count += 1
    assert np.array_equal(cv.dilate_5x5(one), one)
    count += 1

    with cv.ExtraWorker() as ew:
        assert np.array_equal(cv.erode_5x5(img, worker=ew), want_er)
        count += 1
        assert np.array_equal(cv.dilate_5x5(img, worker=ew), want_di)
        count += 1

        # 3. scharr (op 110): dx and dy across all 5 border modes
        for bt in (cv.BORDER_CONSTANT, cv.BORDER_REPLICATE, cv.BORDER_REFLECT, cv.BORDER_REFLECT_101, cv.BORDER_WRAP):
            got_dx = cv.scharr(img, dx=1, dy=0, border_type=bt, border_value=42)
            want_dx = _ref_scharr(img, True, bt, 42)
            assert got_dx.dtype == np.int32 and np.array_equal(got_dx, want_dx), f"dx mismatch bt={bt}"
            count += 1

            got_dy = cv.scharr(img, dx=0, dy=1, border_type=bt, border_value=42)
            want_dy = _ref_scharr(img, False, bt, 42)
            assert got_dy.dtype == np.int32 and np.array_equal(got_dy, want_dy), f"dy mismatch bt={bt}"
            count += 1

        # HWC1 over ExtraWorker
        got_w = cv.scharr(img[:, :, None], dx=1, dy=0, border_type=cv.BORDER_REFLECT_101, worker=ew)
        assert got_w.dtype == np.int32 and np.array_equal(got_w, _ref_scharr(img, True, cv.BORDER_REFLECT_101, 0))
        count += 1

        # Invalid (dx, dy) raises ValueError
        try:
            cv.scharr(img, dx=1, dy=1)
        except ValueError:
            count += 1
        else:
            raise AssertionError("expected ValueError on dx=1, dy=1")

    print("MORPHSCHARR_LINUX", count)


if __name__ == "__main__":
    run()
