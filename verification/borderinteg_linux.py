"""Independent scalar differential fixtures for copy_make_border (all 5 modes + HWC3) and integral."""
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
    # BORDER_REFLECT_101
    period = 2 * (length - 1)
    r = p % period
    return r if r < length else period - r


def _ref_copy_make_border_2d(src, top, bottom, left, right, bt, val):
    sh, sw = src.shape
    dh, dw = sh + top + bottom, sw + left + right
    out = np.empty((dh, dw), dtype=np.uint8)
    for y in range(dh):
        sy = _ref_border_idx(y - top, sh, bt)
        for x in range(dw):
            sx = _ref_border_idx(x - left, sw, bt)
            out[y, x] = val if (sy < 0 or sx < 0) else src[sy, sx]
    return out


def _ref_integral(src):
    sh, sw = src.shape
    out = np.zeros((sh + 1, sw + 1), dtype=np.uint64)
    for y in range(sh):
        rs = 0
        for x in range(sw):
            rs += int(src[y, x])
            out[y + 1, x + 1] = out[y, x + 1] + rs
    return out


def run():
    count = 0
    img = np.array([
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
    ], dtype=np.uint8)

    # 1. All 5 border modes on grayscale (ops 12 & 191)
    for bt in (cv.BORDER_CONSTANT, cv.BORDER_REPLICATE, cv.BORDER_REFLECT, cv.BORDER_REFLECT_101, cv.BORDER_WRAP):
        got = cv.copy_make_border(img, 2, 3, 1, 2, value=77, border_type=bt)
        want = _ref_copy_make_border_2d(img, 2, 3, 1, 2, bt, 77)
        assert got.dtype == np.uint8 and np.array_equal(got, want), f"mismatch bt={bt}"
        count += 1

    # 2. Native HWC3 BORDER_CONSTANT (op 44) over one-shot and ExtraWorker
    rgb = np.stack([img, (255 - img), (img // 2)], axis=2)
    want_rgb = np.stack([
        _ref_copy_make_border_2d(rgb[:, :, 0], 1, 2, 2, 1, cv.BORDER_CONSTANT, 11),
        _ref_copy_make_border_2d(rgb[:, :, 1], 1, 2, 2, 1, cv.BORDER_CONSTANT, 22),
        _ref_copy_make_border_2d(rgb[:, :, 2], 1, 2, 2, 1, cv.BORDER_CONSTANT, 33),
    ], axis=2)
    got_rgb0 = cv.copy_make_border(rgb, 1, 2, 2, 1, value=(11, 22, 33))
    assert np.array_equal(got_rgb0, want_rgb)
    count += 1

    with cv.ExtraWorker() as ew:
        got_rgb1 = cv.copy_make_border(rgb, 1, 2, 2, 1, value=(11, 22, 33), worker=ew)
        assert np.array_equal(got_rgb1, want_rgb)
        count += 1

        # 3. Invalid negative border size raises ValueError
        try:
            cv.copy_make_border(img, -1, 0, 0, 0)
        except ValueError:
            count += 1
        else:
            raise AssertionError("expected ValueError on negative border")

        # 4. integral (op 49): one-shot + ExtraWorker exact u64 match
        want_int = _ref_integral(img)
        got_int0 = cv.integral(img)
        assert got_int0.dtype == np.uint64 and np.array_equal(got_int0, want_int)
        count += 1

        got_int1 = cv.integral(img[:, :, None], worker=ew)
        assert got_int1.dtype == np.uint64 and np.array_equal(got_int1, want_int)
        count += 1

    print("BORDERINTEG_LINUX", count)


if __name__ == "__main__":
    run()
