"""Independent scalar differential fixtures for match_hamming, harris_response and get_gaussian_kernel."""
import numpy as np
import rattlecv as cv


def _ref_match_hamming(d1, d2, max_dist=64, ratio=None):
    n1, n2 = len(d1), len(d2)
    r_num, r_den = (1, 1) if ratio is None else (int(round(float(ratio) * 1000)), 1000)
    out_idx = np.empty(n1, dtype=np.uint16)
    out_dist = np.empty(n1, dtype=np.uint16)
    for i in range(n1):
        best_idx, best_d, second_d = 65535, 257, 257
        for j in range(n2):
            d = sum(bin(int(d1[i, k]) ^ int(d2[j, k])).count("1") for k in range(32))
            if d < best_d:
                second_d = best_d
                best_d = d
                best_idx = j
            elif d < second_d:
                second_d = d
        ratio_ok = (n2 < 2 or r_num == r_den) or (best_d * r_den <= second_d * r_num)
        if n2 > 0 and best_d <= max_dist and ratio_ok:
            out_idx[i] = best_idx
            out_dist[i] = best_d
        else:
            out_idx[i] = 65535
            out_dist[i] = 256
    return out_idx, out_dist


def _ref_harris_response(img, pts):
    h, w = img.shape
    def sample(x, y):
        cx = 0 if x < 0 else (w - 1 if x >= w else x)
        cy = 0 if y < 0 else (h - 1 if y >= h else y)
        return int(img[cy, cx])
    out = np.empty(len(pts), dtype=np.int64)
    for k, (rx, ry) in enumerate(pts):
        px = min(max(int(rx), 0), w - 1)
        py = min(max(int(ry), 0), h - 1)
        sxx = syy = sxy = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                gx = sample(px + dx + 1, py + dy) - sample(px + dx - 1, py + dy)
                gy = sample(px + dx, py + dy + 1) - sample(px + dx, py + dy - 1)
                sxx += gx * gx
                syy += gy * gy
                sxy += gx * gy
        det = sxx * syy - sxy * sxy
        tr = sxx + syy
        out[k] = 25 * det - tr * tr
    return out


def _ref_exp_neg_q20(x):
    if x >= 20971520:
        return 0
    k = x // 726817
    r = x % 726817
    t2 = (r * r) // 2097152
    t3 = (t2 * r) // 3145728
    t4 = (t3 * r) // 4194304
    t5 = (t4 * r) // 5242880
    t6 = (t5 * r) // 6291456
    pos_sum = 1048576 + t2 + t4 + t6
    neg_sum = r + t3 + t5
    er = (pos_sum - neg_sum) if pos_sum > neg_sum else 0
    er_c = min(er, 1048576)
    return 0 if k >= 21 else (er_c >> k)


def _ref_gaussian_kernel(ksize, sigma=0.0):
    sig_q8_in = max(0, int(round(float(sigma) * 256.0)))
    sig_q8 = sig_q8_in if sig_q8_in > 0 else (384 * (ksize - 1) + 1280) // 10
    s_eff = max(16, min(65536, sig_q8))
    denom = 2 * s_eff * s_eff
    center = ksize // 2
    raw = [_ref_exp_neg_q20((abs(i - center) ** 2 * 68719476736) // denom) for i in range(ksize)]
    s = sum(raw)
    ss = 1 if s == 0 else s
    wq = [min((r * 32768 + ss // 2) // ss, 32768) for r in raw]
    q_sum = sum(wq)
    nv = wq[center] + (32768 - q_sum)
    if 0 <= nv <= 32768:
        wq[center] = nv
    return np.array(wq, dtype=np.int32)


def run():
    count = 0

    # 1. match_hamming (op 62)
    d1 = np.zeros((3, 32), dtype=np.uint8)
    d1[1, 0] = 0xFF
    d1[2, :4] = 0xAA
    d2 = np.zeros((3, 32), dtype=np.uint8)
    d2[0, 0] = 0x0F  # dist 4 from d1[0], dist 4 from d1[1]
    d2[1, 0] = 0xF0  # dist 4 from d1[0], dist 4 from d1[1]
    d2[2, :4] = 0xAA  # exact match for d1[2]
    wi, wd = _ref_match_hamming(d1, d2, max_dist=64, ratio=None)
    gi, gd = cv.match_hamming(d1, d2, max_dist=64, ratio=None)
    assert np.array_equal(gi, wi) and np.array_equal(gd, wd)
    count += 1

    wi_r, wd_r = _ref_match_hamming(d1, d2, max_dist=64, ratio=0.75)
    gi_r, gd_r = cv.match_hamming(d1, d2, max_dist=64, ratio=0.75)
    assert np.array_equal(gi_r, wi_r) and np.array_equal(gd_r, wd_r)
    count += 1

    gi0, gd0 = cv.match_hamming(np.zeros((0, 32), dtype=np.uint8), d2)
    assert gi0.shape == (0,) and gd0.shape == (0,)
    gi_e, gd_e = cv.match_hamming(d1, np.zeros((0, 32), dtype=np.uint8))
    assert np.array_equal(gi_e, np.full(3, 65535, dtype=np.uint16)) and np.array_equal(gd_e, np.full(3, 256, dtype=np.uint16))
    count += 1

    try:
        cv.match_hamming(np.zeros((2, 16), dtype=np.uint8), d2)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for bad descriptor width")

    # 2. harris_response (op 98)
    img = np.zeros((8, 8), dtype=np.uint8)
    img[:4, :4] = 200
    img[4:, 4:] = 220
    pts = np.array([[0, 0], [3, 3], [4, 4], [7, 7], [20, 20]], dtype=np.int64)
    want_hr = _ref_harris_response(img, pts)
    assert np.array_equal(cv.harris_response(img, pts), want_hr)
    count += 1

    assert cv.harris_response(img, np.zeros((0, 2), dtype=np.int64)).shape == (0,)
    count += 1

    try:
        cv.harris_response(img, np.zeros((2, 3), dtype=np.int64))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for bad keypoints shape")

    # 3. get_gaussian_kernel (op 95)
    for ks in (5, 7):
        want_gk = _ref_gaussian_kernel(ks, 0.0)
        got_gk = cv.get_gaussian_kernel(ks, 0.0)
        assert np.array_equal(got_gk, want_gk) and int(got_gk.sum()) == 32768
    count += 1

    want_gk9 = _ref_gaussian_kernel(9, 1.5)
    got_gk9 = cv.get_gaussian_kernel(9, 1.5)
    assert np.array_equal(got_gk9, want_gk9) and int(got_gk9.sum()) == 32768
    count += 1

    try:
        cv.get_gaussian_kernel(4)
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for even ksize")

    with cv.ExtraWorker() as ew:
        gi_w, gd_w = cv.match_hamming(d1, d2, max_dist=64, ratio=0.75, worker=ew)
        assert np.array_equal(gi_w, wi_r) and np.array_equal(gd_w, wd_r)
        count += 1
        assert np.array_equal(cv.harris_response(img, pts, worker=ew), want_hr)
        count += 1
        assert np.array_equal(cv.get_gaussian_kernel(9, 1.5, worker=ew), want_gk9)
        count += 1

    print("HAMHARRISGAUSS_LINUX", count)


if __name__ == "__main__":
    run()
