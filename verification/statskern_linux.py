"""Independent scalar differential fixtures for min_max_loc, mean_std_dev and calc_hist (unmasked + masked)."""
import math
import numpy as np
import rattlecv as cv


def run():
    count = 0

    def check(got, want, tol=1e-12):
        nonlocal count
        np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
        count += 1

    # 1. min_max_loc: unmasked (tie-breaking first occurrence) + masked + empty mask
    img = np.array([
        [10, 5, 200, 5],
        [200, 3, 250, 250],
        [3, 12, 40, 1],
    ], dtype=np.uint8)
    mn, mx, mn_loc, mx_loc = cv.min_max_loc(img)
    assert (mn, mx, mn_loc, mx_loc) == (1, 250, (3, 2), (2, 1))
    count += 1

    mask = np.array([
        [1, 1, 1, 0],
        [0, 1, 0, 0],
        [1, 0, 1, 0],
    ], dtype=np.uint8)
    mn_m, mx_m, mn_loc_m, mx_loc_m = cv.min_max_loc(img, mask=mask)
    assert (mn_m, mx_m, mn_loc_m, mx_loc_m) == (3, 200, (1, 1), (2, 0))
    count += 1

    zmask = np.zeros_like(img)
    mn_z, mx_z, mn_loc_z, mx_loc_z = cv.min_max_loc(img, mask=zmask)
    assert (mn_z, mx_z, mn_loc_z, mx_loc_z) == (0, 0, (0, 0), (0, 0))
    count += 1

    # 2. mean_std_dev: 2D unmasked, 2D masked, 2D empty mask, 3D HWC3 unmasked & masked
    vals_all = [int(v) for v in img.flat]
    mu_all = sum(vals_all) / len(vals_all)
    std_all = math.sqrt(max(0.0, sum(v * v for v in vals_all) / len(vals_all) - mu_all * mu_all))
    m1, s1 = cv.mean_std_dev(img)
    check(m1, [mu_all])
    check(s1, [std_all])

    vals_m = [int(img[y, x]) for y in range(img.shape[0]) for x in range(img.shape[1]) if mask[y, x] != 0]
    mu_m = sum(vals_m) / len(vals_m)
    std_m = math.sqrt(max(0.0, sum(v * v for v in vals_m) / len(vals_m) - mu_m * mu_m))
    m2, s2 = cv.mean_std_dev(img, mask=mask)
    check(m2, [mu_m])
    check(s2, [std_m])

    mz, sz = cv.mean_std_dev(img, mask=zmask)
    check(mz, [0.0])
    check(sz, [0.0])

    rgb = np.stack([img, np.clip(img.astype(np.int32) * 2, 0, 255).astype(np.uint8), (255 - img)], axis=2)
    m3, s3 = cv.mean_std_dev(rgb, mask=mask)
    for c in range(3):
        vc = [int(rgb[y, x, c]) for y in range(3) for x in range(4) if mask[y, x] != 0]
        muc = sum(vc) / len(vc)
        stdc = math.sqrt(max(0.0, sum(v * v for v in vc) / len(vc) - muc * muc))
        check(m3[c], muc)
        check(s3[c], stdc)

    # 3. calc_hist: unmasked exact 256-bin counts + masked exact 256-bin counts + empty mask
    h_all = cv.calc_hist(img)
    want_all = [vals_all.count(b) for b in range(256)]
    assert h_all.dtype == np.uint32 and h_all.shape == (256,)
    check(h_all, want_all, tol=0.0)

    h_m = cv.calc_hist(img, mask=mask)
    want_m = [vals_m.count(b) for b in range(256)]
    assert h_m.dtype == np.uint32 and h_m.shape == (256,)
    check(h_m, want_m, tol=0.0)

    h_z = cv.calc_hist(img, mask=zmask)
    assert h_z.dtype == np.uint32 and int(h_z.sum()) == 0
    count += 1

    print("STATSKERN_LINUX", count)


if __name__ == "__main__":
    run()
