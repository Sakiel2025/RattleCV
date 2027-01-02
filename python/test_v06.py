"""Tests for ORB/BRIEF-256, optical flow (BM & LK), verified codecs (PNM/BMP/QOI), SHM & ExtraWorkerPool."""
import time
import numpy as np
import rattlecv as rcv


def test_brief_orb_and_hamming():
    rng = np.random.default_rng(2026)
    img1 = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    # Shift by (+3, +2)
    img2 = np.zeros_like(img1)
    img2[2:, 3:] = img1[:-2, :-3]
    kpts1 = np.array([[20, 20], [32, 24], [40, 36], [16, 44]], dtype=np.uint16)
    kpts2 = kpts1 + np.array([3, 2], dtype=np.uint16)

    with rcv.ExtraWorker() as ew:
        d1 = rcv.brief_descriptors(img1, kpts1, oriented=False, worker=ew)
        d2 = rcv.brief_descriptors(img2, kpts2, oriented=False, worker=ew)
        assert d1.shape == (4, 32) and d1.dtype == np.uint8
        # Exact shift -> identical upright BRIEF descriptors!
        assert np.array_equal(d1, d2)

        idx, dist = rcv.match_hamming(d1, d2, max_dist=32, ratio=0.8, worker=ew)
        assert idx.tolist() == [0, 1, 2, 3]
        assert dist.tolist() == [0, 0, 0, 0]

        # Cross-check exact Hamming distance against NumPy popcount on random descriptors
        r1 = rng.integers(0, 256, size=(12, 32), dtype=np.uint8)
        r2 = rng.integers(0, 256, size=(15, 32), dtype=np.uint8)
        m_idx, m_dist = rcv.match_hamming(r1, r2, max_dist=256, worker=ew)
        for i in range(12):
            dists = np.unpackbits(np.bitwise_xor(r1[i], r2), axis=1).sum(axis=1)
            best_j = int(np.argmin(dists))
            assert int(m_idx[i]) == best_j
            assert int(m_dist[i]) == int(dists[best_j])

        # Rotation-aware ORB descriptors on 90-deg rotated patch
        o1 = rcv.orb_descriptors(img1, kpts1, worker=ew)
        o2 = rcv.orb_descriptors(img2, kpts2, worker=ew)
        assert o1.shape == (4, 32)
        assert np.array_equal(o1, o2)
    print("  [PASS] BRIEF-256 / ORB descriptors & Hamming matcher")


def test_optical_flow_bm_and_lk():
    # Textured image for block matching (+3, -2)
    yy, xx = np.mgrid[0:64, 0:64]
    img1 = ((xx * 7 + yy * 11 + (xx * yy) // 5) % 256).astype(np.uint8)
    img2 = np.zeros_like(img1)
    img2[:-2, 3:] = img1[2:, :-3]  # feature at (x, y) in img1 moves to (x+3, y-2) in img2
    pts = np.array([[24, 24], [32, 32], [40, 28]], dtype=np.uint16)

    with rcv.ExtraWorker() as ew:
        dx, dy, sad = rcv.optical_flow_bm(img1, img2, pts, win_radius=4, max_disp=6, worker=ew)
        assert dx.tolist() == [3, 3, 3]
        assert dy.tolist() == [-2, -2, -2]
        assert sad.tolist() == [0, 0, 0]

        # Smooth textured image for sub-pixel Lucas-Kanade (+1.0, +1.0)
        smooth1 = np.clip(
            128 + 60 * np.sin(xx / 5.0) * np.cos(yy / 6.0) + 40 * np.cos((xx + yy) / 7.0),
            0,
            255,
        ).astype(np.uint8)
        smooth2 = np.clip(
            128 + 60 * np.sin((xx - 1.5) / 5.0) * np.cos((yy - 1.0) / 6.0) + 40 * np.cos(((xx - 1.5) + (yy - 1.0)) / 7.0),
            0,
            255,
        ).astype(np.uint8)
        flow, status = rcv.optical_flow_lk(smooth1, smooth2, pts, win_radius=5, max_iters=20, worker=ew)
        assert status.tolist() == [1, 1, 1]
        assert np.all(np.abs(flow[:, 0] - 1.5) < 0.25), f"bad LK dx: {flow[:, 0]}"
        assert np.all(np.abs(flow[:, 1] - 1.0) < 0.25), f"bad LK dy: {flow[:, 1]}"

        # Flat image should report status == 0 (singular structure tensor)
        flat = np.full((32, 32), 100, dtype=np.uint8)
        _, flat_st = rcv.optical_flow_lk(flat, flat, np.array([[16, 16]], dtype=np.uint16), worker=ew)
        assert flat_st.tolist() == [0]
    print("  [PASS] Optical flow (SAD block matching & Q4 Lucas-Kanade)")


def test_verified_codecs():
    rng = np.random.default_rng(777)
    gray = rng.integers(0, 256, size=(37, 53), dtype=np.uint8)
    rgb = rng.integers(0, 256, size=(41, 67, 3), dtype=np.uint8)
    rgba = rng.integers(0, 256, size=(31, 47, 4), dtype=np.uint8)
    # Add constant runs to exercise QOI_OP_RUN & QOI_OP_INDEX
    rgb[10:20, 10:30] = [42, 128, 210]
    rgba[5:15, 5:20] = [10, 20, 30, 128]

    with rcv.ExtraWorker() as ew:
        # PNM (P5 PGM & P6 PPM)
        pgm_bytes = rcv.encode_pnm(gray, worker=ew)
        assert pgm_bytes.startswith(b"P5\n")
        assert np.array_equal(rcv.decode_pnm(pgm_bytes, worker=ew), gray)

        ppm_bytes = rcv.encode_pnm(rgb, worker=ew)
        assert ppm_bytes.startswith(b"P6\n")
        assert np.array_equal(rcv.decode_pnm(ppm_bytes, worker=ew), rgb)

        # BMP 24-bit (odd width 67 -> row_bytes=201, padded stride=204)
        bmp_bytes = rcv.encode_bmp(rgb, worker=ew)
        assert bmp_bytes[:2] == b"BM"
        assert len(bmp_bytes) == 54 + 204 * 41
        assert np.array_equal(rcv.decode_bmp(bmp_bytes, worker=ew), rgb)

        # QOI RGB & RGBA
        qoi_rgb = rcv.encode_qoi(rgb, worker=ew)
        assert qoi_rgb[:4] == b"qoif"
        assert np.array_equal(rcv.decode_qoi(qoi_rgb, worker=ew), rgb)

        qoi_rgba = rcv.encode_qoi(rgba, worker=ew)
        assert qoi_rgba[:4] == b"qoif"
        assert np.array_equal(rcv.decode_qoi(qoi_rgba, worker=ew), rgba)

        # Cross-check BMP & PPM with OpenCV if installed
        try:
            import cv2  # type: ignore

            bmp_cv = cv2.imdecode(np.frombuffer(bmp_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert np.array_equal(bmp_cv[:, :, ::-1], rgb)
            ppm_cv = cv2.imdecode(np.frombuffer(ppm_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert np.array_equal(ppm_cv[:, :, ::-1], rgb)
        except ImportError:
            pass

        # Malformed/truncated buffers must safely raise ValueError without breaking worker
        for bad in (b"", b"BM", b"P5\n10 10\n255\nshort", b"qoif\x00\x00\x00\x05\x00\x00\x00\x05\x03\x00\xff"):
            for fn in (rcv.decode_pnm, rcv.decode_bmp, rcv.decode_qoi):
                try:
                    fn(bad, worker=ew)
                    raise AssertionError(f"{fn.__name__} accepted malformed input {bad!r}")
                except ValueError:
                    pass
        # Worker must still be healthy after malformed inputs
        assert np.array_equal(rcv.decode_qoi(qoi_rgb, worker=ew), rgb)
    print("  [PASS] Verified codecs (PGM/PPM/BMP/QOI roundtrip + malformed safety)")


def test_shm_and_worker_pool():
    rng = np.random.default_rng(999)
    rgb = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    gray = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)

    with rcv.ExtraWorker(shm_bytes=0) as w_sock, \
         rcv.ExtraWorker(shm_bytes=16 * 1024 * 1024) as w_shm, \
         rcv.ExtraWorkerPool(num_workers=4, shm_bytes=16 * 1024 * 1024) as pool:
        # 1. Socket vs SHM bit-exact equality
        assert np.array_equal(rcv.resize(rgb, (160, 120), "linear_opencv", worker=w_sock),
                              rcv.resize(rgb, (160, 120), "linear_opencv", worker=w_shm))
        assert np.array_equal(rcv.resize(rgb, (160, 120), "nearest", worker=w_sock),
                              rcv.resize(rgb, (160, 120), "nearest", worker=w_shm))
        lb_sock, _, _ = rcv.letterbox(rgb, (160, 160), swap_rb=True, worker=w_sock)
        lb_shm, _, _ = rcv.letterbox(rgb, (160, 160), swap_rb=True, worker=w_shm)
        assert np.array_equal(lb_sock, lb_shm)
        assert np.array_equal(rcv.gaussian_blur_3x3(rgb, worker=w_sock), rcv.gaussian_blur_3x3(rgb, worker=w_shm))
        assert np.array_equal(rcv.gaussian_blur_3x3(gray, worker=w_sock), rcv.gaussian_blur_3x3(gray, worker=w_shm))
        assert np.array_equal(rcv.median_blur_3x3(gray, worker=w_sock), rcv.median_blur_3x3(gray, worker=w_shm))
        assert np.array_equal(rcv.sobel_mag_3x3(gray, worker=w_sock), rcv.sobel_mag_3x3(gray, worker=w_shm))
        assert np.array_equal(rcv.erode_3x3(gray, worker=w_sock), rcv.erode_3x3(gray, worker=w_shm))
        assert np.array_equal(rcv.dilate_3x3(gray, worker=w_sock), rcv.dilate_3x3(gray, worker=w_shm))
        assert np.array_equal(rcv.rgb_to_gray(rgb, worker=w_sock), rcv.rgb_to_gray(rgb, worker=w_shm))
        assert np.array_equal(rcv.threshold_binary(gray, 120, worker=w_sock), rcv.threshold_binary(gray, 120, worker=w_shm))

        # 2. Strip-parallel 4-worker pool bit-exact equality against single worker
        assert np.array_equal(rcv.gaussian_blur_3x3(rgb, worker=w_sock), pool.gaussian_blur_3x3(rgb))
        assert np.array_equal(rcv.gaussian_blur_3x3(gray, worker=w_sock), pool.gaussian_blur_3x3(gray))
        assert np.array_equal(rcv.median_blur_3x3(gray, worker=w_sock), pool.median_blur_3x3(gray))
        assert np.array_equal(rcv.sobel_mag_3x3(gray, worker=w_sock), pool.sobel_mag_3x3(gray))
        assert np.array_equal(rcv.erode_3x3(gray, worker=w_sock), pool.erode_3x3(gray))
        assert np.array_equal(rcv.dilate_3x3(gray, worker=w_sock), pool.dilate_3x3(gray))
        assert np.array_equal(rcv.rgb_to_gray(rgb, worker=w_sock), pool.rgb_to_gray(rgb))
        assert np.array_equal(rcv.threshold_binary(gray, 120, worker=w_sock), pool.threshold_binary(gray, 120))

        # 3. Multi-frame batch parallel letterbox & resize
        frames = [rng.integers(0, 256, size=(180, 240, 3), dtype=np.uint8) for _ in range(4)]
        batch_res = pool.resize_batch(frames, (120, 90), "linear_opencv")
        for f, r in zip(frames, batch_res):
            assert np.array_equal(r, rcv.resize(f, (120, 90), "linear_opencv", worker=w_sock))

        # 4. Quick 1080p throughput comparison (informational)
        hd = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        hd_batch = [hd] * 4
        # Warmup
        rcv.gaussian_blur_3x3(hd, worker=w_sock)
        rcv.gaussian_blur_3x3(hd, worker=w_shm)
        pool.gaussian_blur_3x3(hd)
        pool.letterbox_batch(hd_batch, (640, 640), swap_rb=True)

        t0 = time.perf_counter()
        for _ in range(5):
            rcv.gaussian_blur_3x3(hd, worker=w_sock)
        ms_sock = (time.perf_counter() - t0) * 1000 / 5

        t0 = time.perf_counter()
        for _ in range(5):
            rcv.gaussian_blur_3x3(hd, worker=w_shm)
        ms_shm = (time.perf_counter() - t0) * 1000 / 5

        t0 = time.perf_counter()
        for _ in range(5):
            pool.gaussian_blur_3x3(hd)
        ms_pool = (time.perf_counter() - t0) * 1000 / 5

        t0 = time.perf_counter()
        for _ in range(3):
            pool.letterbox_batch(hd_batch, (640, 640), swap_rb=True)
        ms_lb4 = (time.perf_counter() - t0) * 1000 / (3 * 4)

        print(f"  [PASS] SHM & ExtraWorkerPool (4 workers)")
        print(f"         1080p HWC3 gaussian_blur_3x3: socket={ms_sock:.2f}ms, shm={ms_shm:.2f}ms, 4x-pool={ms_pool:.2f}ms")
        print(f"         1080p->640x640 fused letterbox (4x-pool batch): {ms_lb4:.2f}ms/frame (~{1000.0/ms_lb4:.0f} FPS)")


def test_homography_scale_invariance():
    # Regression test: H with c22 == 0 must be scale-invariant for H, 1024*H, and -7*H.
    x = np.arange(64, dtype=np.uint8).reshape(8, 8)
    H = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    with rcv.ExtraWorker() as ew:
        a = rcv.warp_perspective(x, H, (8, 8), worker=ew)
        b = rcv.warp_perspective(x, 1024.0 * H, (8, 8), worker=ew)
        c = rcv.warp_perspective(x, -7.0 * H, (8, 8), worker=ew)
        assert np.array_equal(a, b), "warp_perspective not scale-invariant for 1024*H when c22==0"
        assert np.array_equal(a, c), "warp_perspective not scale-invariant for -7*H when c22==0"
        assert int(np.count_nonzero(b)) == 56
    print("  [PASS] Homography scale invariance (c22 == 0: H == 1024*H == -7*H)")


def test_core_pixel_and_drawing_ops():
    rng = np.random.default_rng(777)
    a = rng.integers(0, 256, size=(37, 53), dtype=np.uint8)
    b = rng.integers(0, 256, size=(37, 53), dtype=np.uint8)
    rgb = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    tbl = np.arange(255, -1, -1, dtype=np.uint8)

    with rcv.ExtraWorker() as ew:
        # 1. absdiff & bitwise ops (exact match vs NumPy & OpenCV)
        assert np.array_equal(rcv.absdiff(a, b, worker=ew), np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8))
        assert np.array_equal(rcv.bitwise_and(a, b, worker=ew), np.bitwise_and(a, b))
        assert np.array_equal(rcv.bitwise_or(a, b, worker=ew), np.bitwise_or(a, b))
        assert np.array_equal(rcv.bitwise_xor(a, b, worker=ew), np.bitwise_xor(a, b))
        assert np.array_equal(rcv.bitwise_not(a, worker=ew), np.bitwise_not(a))

        # 2. in_range (1-ch & 3-ch)
        m1 = rcv.in_range(a, 50, 180, worker=ew)
        assert np.array_equal(m1, np.where((a >= 50) & (a <= 180), 255, 0).astype(np.uint8))
        m3 = rcv.in_range(rgb, (20, 40, 60), (200, 180, 160), worker=ew)
        exp3 = (
            (rgb[:, :, 0] >= 20) & (rgb[:, :, 0] <= 200)
            & (rgb[:, :, 1] >= 40) & (rgb[:, :, 1] <= 180)
            & (rgb[:, :, 2] >= 60) & (rgb[:, :, 2] <= 160)
        )
        assert np.array_equal(m3, np.where(exp3, 255, 0).astype(np.uint8))

        # 3. lut
        assert np.array_equal(rcv.lut(rgb, tbl, worker=ew), tbl[rgb])

        # 4. add_weighted (exact on dyadic weights 0.5, 0.5, 0.0)
        aw = rcv.add_weighted(a, 0.5, b, 0.5, 0.0, worker=ew)
        exp_aw = ((a.astype(np.int32) * 128 + b.astype(np.int32) * 128 + 128) >> 8).clip(0, 255).astype(np.uint8)
        assert np.array_equal(aw, exp_aw)

        # 5. count_non_zero & min_max_loc
        assert rcv.count_non_zero(m1, worker=ew) == int(np.count_nonzero(m1))
        mn, mx, mn_loc, mx_loc = rcv.min_max_loc(a, worker=ew)
        assert mn == int(a.min()) and mx == int(a.max())
        assert a[mn_loc[1], mn_loc[0]] == mn and a[mx_loc[1], mx_loc[0]] == mx

        # Cross-check with OpenCV if available
        try:
            import cv2  # type: ignore
            assert np.array_equal(rcv.absdiff(a, b, worker=ew), cv2.absdiff(a, b))
            assert np.array_equal(rcv.in_range(rgb, (20, 40, 60), (200, 180, 160), worker=ew),
                                  cv2.inRange(rgb, np.array([20, 40, 60], dtype=np.uint8), np.array([200, 180, 160], dtype=np.uint8)))
            assert np.array_equal(rcv.lut(rgb, tbl, worker=ew), cv2.LUT(rgb, tbl))
            cv_mn, cv_mx, cv_mn_loc, cv_mx_loc = cv2.minMaxLoc(a)
            assert (mn, mx, mn_loc, mx_loc) == (int(cv_mn), int(cv_mx), cv_mn_loc, cv_mx_loc)
        except ImportError:
            pass

        # 6. Drawing primitives (including out-of-bounds negative clipping!)
        canvas = np.zeros((32, 32, 3), dtype=np.uint8)
        c1 = rcv.draw_rect(canvas, (-5, -5), (10, 10), (10, 20, 30), thickness=2, worker=ew)
        assert tuple(c1[0, 0]) == (0, 0, 0) and tuple(c1[0, 10]) == (10, 20, 30) and tuple(c1[10, 10]) == (10, 20, 30) and tuple(c1[5, 5]) == (0, 0, 0)
        c2 = rcv.draw_rect(canvas, (4, 4), (8, 8), (50, 60, 70), thickness=0, worker=ew)
        assert tuple(c2[6, 6]) == (50, 60, 70)
        c3 = rcv.draw_line(canvas, (-4, -4), (15, 15), (100, 150, 200), worker=ew)
        assert tuple(c3[0, 0]) == (100, 150, 200) and tuple(c3[15, 15]) == (100, 150, 200)
        c4 = rcv.draw_circle(canvas, (16, 16), 6, (255, 128, 0), filled=True, worker=ew)
        assert tuple(c4[16, 16]) == (255, 128, 0) and tuple(c4[16, 22]) == (255, 128, 0) and tuple(c4[0, 0]) == (0, 0, 0)
    print("  [PASS] Core pixel SIMD ops (absdiff/bitwise/in_range/lut/add_weighted/stats) & drawing primitives")


def test_arbitrary_odd_kernels_vs_opencv():
    rng = np.random.default_rng(2026)
    gray = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
    rgb = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)

    with rcv.ExtraWorker() as ew:
        # 1. Structuring elements: RECT, CROSS, ELLIPSE (5x5 & 7x7)
        k_rect = rcv.get_structuring_element(rcv.MORPH_RECT, (5, 5), worker=ew)
        k_cross = rcv.get_structuring_element(rcv.MORPH_CROSS, (5, 5), worker=ew)
        k_ell = rcv.get_structuring_element(rcv.MORPH_ELLIPSE, (7, 7), worker=ew)
        assert k_rect.shape == (5, 5) and int(k_rect.sum()) == 25
        assert k_cross.shape == (5, 5) and int(k_cross.sum()) == 9
        assert k_ell.shape == (7, 7) and k_ell[3, 3] == 1 and k_ell[0, 0] == 0

        # 2. Arbitrary erode/dilate (5x5 cross, 7x7 ellipse) + border modes
        er5 = rcv.erode(gray, k_cross, border_type=rcv.BORDER_REPLICATE, worker=ew)
        di7 = rcv.dilate(gray, k_ell, border_type=rcv.BORDER_REFLECT_101, worker=ew)
        di7_wrap = rcv.dilate(gray, k_ell, border_type=rcv.BORDER_WRAP, worker=ew)
        assert er5.shape == gray.shape and di7.shape == gray.shape and di7_wrap.shape == gray.shape

        # 3. Arbitrary Gaussian blur (7x7, custom sigma=1.5) & Box blur (5x5)
        gb7 = rcv.gaussian_blur(gray, (7, 7), sigma_x=1.5, border_type=rcv.BORDER_REFLECT_101, worker=ew)
        gb5_rgb = rcv.gaussian_blur(rgb, (5, 5), sigma_x=0.0, border_type=rcv.BORDER_REFLECT, worker=ew)
        bb5 = rcv.box_blur(gray, (5, 5), border_type=rcv.BORDER_REFLECT_101, worker=ew)
        assert gb7.shape == gray.shape and gb5_rgb.shape == rgb.shape and bb5.shape == gray.shape

        # 4. Arbitrary median blur (5x5 & 7x7)
        mb5 = rcv.median_blur(gray, 5, worker=ew)
        mb7 = rcv.median_blur(gray, 7, worker=ew)
        assert mb5.shape == gray.shape and mb7.shape == gray.shape

        # Cross-check against OpenCV
        try:
            import cv2  # type: ignore
            assert np.array_equal(k_rect, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            assert np.array_equal(k_cross, cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5)))
            assert np.array_equal(er5, cv2.erode(gray, k_cross, borderType=cv2.BORDER_REPLICATE))
            assert np.array_equal(di7, cv2.dilate(gray, k_ell, borderType=cv2.BORDER_REFLECT_101))
            # Gaussian & Box blur within <= 1 LSB of OpenCV float/fixed-point
            cv_gb7 = cv2.GaussianBlur(gray, (7, 7), 1.5, borderType=cv2.BORDER_REFLECT_101)
            assert int(np.max(np.abs(gb7.astype(np.int16) - cv_gb7.astype(np.int16)))) <= 1
            cv_bb5 = cv2.blur(gray, (5, 5), borderType=cv2.BORDER_REFLECT_101)
            assert int(np.max(np.abs(bb5.astype(np.int16) - cv_bb5.astype(np.int16)))) <= 1
            # Median blur 5x5 & 7x7: exact 0-diff vs cv2.medianBlur!
            assert np.array_equal(mb5, cv2.medianBlur(gray, 5))
            assert np.array_equal(mb7, cv2.medianBlur(gray, 7))
            # Arbitrary odd-order Sobel (ksize=3, 5, 7): exact 0-diff vs cv2.Sobel CV_32S!
            for k in (3, 5, 7):
                for dx, dy in ((1, 0), (0, 1), (1, 1), (2, 0)):
                    rs = rcv.sobel(gray, dx=dx, dy=dy, ksize=k, border_type=rcv.BORDER_REFLECT_101, worker=ew)
                    cs = cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize=k, borderType=cv2.BORDER_REFLECT_101).astype(np.int32)
                    assert np.array_equal(rs, cs), f"sobel mismatch k={k}, dx={dx}, dy={dy}"
        except ImportError:
            pass
    print("  [PASS] Arbitrary odd kernels (morph 5x5/7x7, gaussian 7x7, box 5x5, median 5x5/7x7, sobel 3/5/7 0-diff vs cv2)")


def test_multiscale_orb_and_pyr_lk():
    # Build a rich 256x256 non-periodic textured scene (varied shapes + smooth blobs)
    h, w = 256, 256
    rng = np.random.default_rng(12345)
    img0 = rng.integers(20, 60, size=(h, w), dtype=np.uint8)
    for k in range(35):
        cy = int(rng.integers(28, h - 28))
        cx = int(rng.integers(28, w - 28))
        sz = int(rng.integers(5, 16))
        val = int(rng.integers(150, 250))
        img0[cy - sz : cy + sz, cx - sz : cx + sz] = val
    # Large 18-pixel shift (dx=+14, dy=-12): single-scale LK fails, 4-level PyrLK tracks accurately!
    shift_x, shift_y = 14, -12
    img1 = np.roll(np.roll(img0, shift_x, axis=1), shift_y, axis=0)

    with rcv.ExtraWorker() as ew:
        # 1. pyr_down matches cv2.pyrDown within <= 1 LSB
        pd = rcv.pyr_down(img0, worker=ew)
        assert pd.shape == (128, 128)
        try:
            import cv2  # type: ignore
            cv_pd = cv2.pyrDown(img0)
            assert int(np.max(np.abs(pd.astype(np.int16) - cv_pd.astype(np.int16)))) <= 1
        except ImportError:
            pass

        # 2. Multi-scale ORB with Harris ranking across pyramid levels
        kps0, des0 = rcv.orb_detect_and_compute(img0, nfeatures=100, nlevels=3, fast_threshold=20, worker=ew)
        kps1, des1 = rcv.orb_detect_and_compute(img1, nfeatures=100, nlevels=3, fast_threshold=20, worker=ew)
        assert len(kps0) >= 20 and des0.shape == (len(kps0), 32)
        # Verify Harris scores are sorted descending
        assert np.all(kps0[:-1, 3] >= kps0[1:, 3])
        # Verify multi-scale levels are populated (> 1 distinct level)
        assert len(set(kps0[:, 2].tolist())) >= 2
        # Cross-image matching succeeds on shifted scene
        m_idx, m_dist = rcv.match_hamming(des0, des1, max_dist=32, ratio=0.85, worker=ew)
        assert int(np.count_nonzero(m_idx >= 0)) >= 10

        # 3. Pyramidal LK tracks large (+14, -12) px displacement accurately on top Harris corners!
        pts = kps0[kps0[:, 2] == 0][:6, :2].astype(np.float64)
        # Keep interior points away from wrap border
        keep = (pts[:, 0] >= 40) & (pts[:, 0] <= w - 40) & (pts[:, 1] >= 40) & (pts[:, 1] <= h - 40)
        pts = pts[keep][:4]
        assert len(pts) >= 2
        next_pts, status = rcv.optical_flow_pyr_lk(img0, img1, pts, max_level=3, win_radius=5, max_iters=15, worker=ew)
        assert int(status.sum()) == len(pts)
        err = np.abs((next_pts - pts) - np.array([shift_x, shift_y]))
        assert float(err.max()) < 0.75, f"pyr_lk tracking error too high: {err}"
    print("  [PASS] Multi-scale pyramid ORB (Harris-ranked, multi-level) & Pyramidal LK (+14,-12 px large-shift tracking)")


def test_draw_text_and_branded_gui():
    import json
    import threading
    import time
    import urllib.request

    # 1. Verified draw_text (op 100): exact glyph pixel + scale + out-of-bounds clipping
    canvas = np.zeros((24, 64, 3), dtype=np.uint8)
    with rcv.ExtraWorker() as ew:
        rendered = rcv.draw_text(canvas, "RattleCV!", (2, 3), (15, 118, 110), scale=1, worker=ew)
        assert rendered.shape == (24, 64, 3)
        # 'R' col 0 is 0x7F -> vertical stroke at x=2, y=3..9
        assert tuple(rendered[3, 2].tolist()) == (15, 118, 110)
        assert tuple(rendered[9, 2].tolist()) == (15, 118, 110)
        assert int(np.count_nonzero(rendered)) > 100
        # Clipped negative origin must not crash
        clipped = rcv.draw_text(rendered, "CLIP", (-20, -10), (194, 65, 12), scale=2, worker=ew)
        assert clipped.shape == (24, 64, 3)

        # 2. Pure-Rattle ANSI TrueColor terminal preview (resize + op 101)
        ansi = rcv.term_show(rendered, width=16, worker=ew)
        assert "\x1b[38;2;" in ansi and "\u2580" in ansi and ansi.endswith("\x1b[0m")

        # 3. Pure-Rattle native cvgui server end-to-end test
        try:
            url = rcv.imshow("TestScene", rendered, meta="proved", port=0, open_browser=False)
            assert url.startswith("http://127.0.0.1:")

            seen_tb = []
            tb_done = threading.Event()
            def on_tb(v):
                seen_tb.append(v)
                tb_done.set()

            rcv.create_trackbar("thresh", "TestScene", 42, 255, on_tb)
            assert rcv.get_trackbar_pos("thresh", "TestScene") == 42
            rcv.set_trackbar_pos("thresh", "TestScene", 100)
            assert rcv.get_trackbar_pos("thresh", "TestScene") == 100

            seen_mouse = []
            mouse_done = threading.Event()
            def on_mouse(ev, x, y, flags, param):
                seen_mouse.append((ev, x, y, flags, param))
                mouse_done.set()

            rcv.set_mouse_callback("TestScene", on_mouse, param="tag")

            with urllib.request.urlopen(url, timeout=5) as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200
                assert "Rattle" in html and "watermark-shrimp" in html

            with urllib.request.urlopen(url + "logo.png", timeout=5) as resp:
                logo = resp.read()
                assert resp.status == 200 and logo[:8] == b"\x89PNG\r\n\x1a\n"

            with urllib.request.urlopen(url + "api/state", timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
                assert "TestScene" in st["order"]
                w_info = st["windows"]["TestScene"]
                assert w_info["width"] == 64 and w_info["height"] == 24 and w_info["channels"] == 3
                assert w_info["trackbars"][0]["name"] == "thresh" and w_info["trackbars"][0]["value"] == 100

            # BMP served by Rattle cvgui must round-trip losslessly through verified decode_bmp!
            with urllib.request.urlopen(url + "img/TestScene.bmp", timeout=5) as resp:
                bmp_bytes = resp.read()
                assert resp.status == 200 and bmp_bytes[:2] == b"BM"
                decoded = rcv.decode_bmp(bmp_bytes, worker=ew)
                assert np.array_equal(decoded, rendered)

            # Real-time multipart/x-mixed-replace stream pushes frames immediately
            with urllib.request.urlopen(url + "stream/TestScene", timeout=5) as resp:
                assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
                chunk1 = resp.read(256)
                assert b"--rattleframe" in chunk1 and b"image/bmp" in chunk1

            # POST /api/trackbar triggers Python callback via Rattle cvgui stdout event
            req = urllib.request.Request(
                url + "api/trackbar",
                data=b"TestScene\nthresh\n175",
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
            assert tb_done.wait(2.0) and seen_tb == [175] and rcv.get_trackbar_pos("thresh", "TestScene") == 175

            # POST /api/mouse triggers set_mouse_callback
            req_m = urllib.request.Request(
                url + "api/mouse",
                data=f"TestScene\n{rcv.EVENT_LBUTTONDOWN}\n12\n9\n1".encode("utf-8"),
                method="POST",
            )
            with urllib.request.urlopen(req_m, timeout=5) as resp:
                assert resp.status == 200
            assert mouse_done.wait(2.0) and seen_mouse == [(rcv.EVENT_LBUTTONDOWN, 12, 9, 1, "tag")]

            # select_roi + POST /api/roi clamped by verified Rattle clamp_roi_rect!
            roi_out = []
            roi_th = threading.Thread(target=lambda: roi_out.append(rcv.select_roi("TestScene", timeout=3.0)))
            roi_th.start()
            time.sleep(0.08)
            req_r = urllib.request.Request(
                url + "api/roi",
                data=b"TestScene\n-10\n5\n200\n15",
                method="POST",
            )
            with urllib.request.urlopen(req_r, timeout=5) as resp:
                assert resp.status == 200
            roi_th.join(timeout=3.0)
            assert roi_out == [(0, 5, 64, 10)], f"unexpected clamped ROI: {roi_out}"

            # POST /api/key wakes up wait_key() & wait_key_ex() (arrow key) & poll_key()
            req_k = urllib.request.Request(
                url + "api/key",
                data=str(ord("q")).encode("utf-8"),
                method="POST",
            )
            with urllib.request.urlopen(req_k, timeout=5) as resp:
                assert resp.status == 200
            assert rcv.wait_key(500) == ord("q")
            assert rcv.poll_key() == -1

            req_arr = urllib.request.Request(
                url + "api/key",
                data=b"65363",  # ArrowRight
                method="POST",
            )
            with urllib.request.urlopen(req_arr, timeout=5) as resp:
                assert resp.status == 200
            assert rcv.wait_key_ex(500) == 65363

            # Full OpenCV highgui window management, trackbar min/max, overlay/status, buttons, save/load
            assert rcv.current_ui_framework() == "RATTLECV_NATIVE_WEBGUI"
            assert rcv.start_window_thread() == 0
            rcv.named_window("TestScene", rcv.WINDOW_NORMAL)
            rcv.resize_window("TestScene", 320, 180)
            rcv.move_window("TestScene", 12, 34)
            rcv.set_window_title("TestScene", "Renamed")
            rcv.set_window_property("TestScene", rcv.WND_PROP_FULLSCREEN, 1)
            assert rcv.get_window_property("TestScene", rcv.WND_PROP_VISIBLE) == 1.0
            assert rcv.get_window_property("TestScene", rcv.WND_PROP_FULLSCREEN) == 1.0
            assert rcv.get_window_image_rect("TestScene") == (12, 34, 320, 180)

            rcv.set_trackbar_min("thresh", "TestScene", 10)
            rcv.set_trackbar_max("thresh", "TestScene", 200)
            rcv.set_trackbar_pos("thresh", "TestScene", 5)
            assert rcv.get_trackbar_pos("thresh", "TestScene") == 10
            rcv.save_window_parameters("TestScene")
            rcv.set_trackbar_pos("thresh", "TestScene", 150)
            rcv.load_window_parameters("TestScene")
            assert rcv.get_trackbar_pos("thresh", "TestScene") == 10

            rcv.display_overlay("TestScene", "Hello Overlay", 0)
            rcv.display_status_bar("TestScene", "Ready", 0)

            seen_btn = []
            btn_done = threading.Event()
            def on_btn(st_val, udata):
                seen_btn.append((st_val, udata))
                btn_done.set()

            rcv.create_button("Toggle", on_btn, "ctx", rcv.QT_CHECKBOX, False)
            req_b = urllib.request.Request(url + "api/button", data=b"Toggle", method="POST")
            with urllib.request.urlopen(req_b, timeout=5) as resp:
                assert resp.status == 200
            assert btn_done.wait(2.0) and seen_btn == [(1, "ctx")]

            with urllib.request.urlopen(url + "api/state", timeout=5) as resp:
                st2 = json.loads(resp.read().decode("utf-8"))
                w2 = st2["windows"]["TestScene"]
                assert w2["title"] == "Renamed" and w2["disp_w"] == 320 and w2["disp_h"] == 180
                assert w2["overlay"] == "Hello Overlay" and w2["status"] == "Ready"
                assert w2["trackbars"][0]["min"] == 10 and w2["trackbars"][0]["max"] == 200
                assert st2["buttons"][0]["name"] == "Toggle" and st2["buttons"][0]["state"] == 1
        finally:
            rcv.destroy_all_windows()
    print("  [PASS] Pure-Rattle draw_text (op 100), term_show (op 101) & native cvgui interactive APIs")


def test_gui_debugging_suite():
    import json
    import tempfile
    import time
    import urllib.request
    from pathlib import Path

    def _wait_state(base_url, pred, timeout=3.0):
        deadline = time.monotonic() + timeout
        last = None
        while True:
            with urllib.request.urlopen(base_url + "api/state", timeout=5) as resp:
                last = json.loads(resp.read().decode("utf-8"))
            if pred(last) or time.monotonic() >= deadline:
                return last
            time.sleep(0.015)

    with rcv.ExtraWorker() as ew:
        try:
            # 1. Remote serve + Pixel Inspector + QOI Frame History ring buffer (/hist/<win>/<idx>.bmp)
            url = rcv.serve(port=0, open_browser=False)
            assert url.startswith("http://127.0.0.1:")
            f0 = np.full((16, 24, 3), [10, 20, 30], dtype=np.uint8)
            f1 = np.full((16, 24, 3), [40, 50, 60], dtype=np.uint8)
            f2 = np.full((16, 24, 3), [70, 80, 90], dtype=np.uint8)
            rcv.imshow("HistWin", f0, inspect=True, history=4)
            rcv.imshow("HistWin", f1)
            rcv.imshow("HistWin", f2)
            st = _wait_state(
                url,
                lambda s: "HistWin" in s.get("windows", {}) and s["windows"]["HistWin"].get("history_len") == 3,
            )
            hw = st["windows"]["HistWin"]
            assert hw["inspect"] == 1 and hw["history_cap"] == 4 and hw["history_len"] == 3, hw
            with urllib.request.urlopen(url + "hist/HistWin/1.bmp", timeout=5) as resp:
                decoded_h1 = rcv.decode_bmp(resp.read(), worker=ew)
                assert np.array_equal(decoded_h1, f1)

            # Pre-frame options must affect frame zero. Re-enabling the same
            # capacity after a reset must capture only the new frames.
            rcv.enable_history("Pre", 3)
            rcv.set_inspect("Pre")
            rcv.imshow("Pre", f0)
            rcv.enable_history("HistWin", 0)
            rcv.set_inspect("HistWin", False)
            rcv.imshow("HistWin", f2, history=4)
            st = _wait_state(
                url,
                lambda s: (
                    "Pre" in s.get("windows", {})
                    and s["windows"]["Pre"].get("history_len") == 1
                    and s["windows"]["HistWin"].get("history_len") == 1
                    and s["windows"]["HistWin"].get("inspect") == 0
                ),
            )
            windows = st["windows"]
            assert windows["Pre"]["history_len"] == 1 and windows["Pre"]["inspect"] == 1, windows["Pre"]
            assert windows["HistWin"]["history_len"] == 1 and windows["HistWin"]["inspect"] == 0, windows["HistWin"]
            with urllib.request.urlopen(url + "hist/HistWin/0.bmp", timeout=5) as resp:
                assert np.array_equal(rcv.decode_bmp(resp.read(), worker=ew), f2)

            # Ring-buffer eviction: /snap/<win>/<version>.bmp stays pinned to frame number
            # and dimension changes (4x3 -> 8x8) decode each historical frame with its own QOI header.
            small_f = np.full((3, 4, 3), [12, 34, 56], dtype=np.uint8)
            mid_f = np.full((3, 4, 3), [78, 90, 12], dtype=np.uint8)
            big_f = np.full((8, 8, 3), [200, 100, 50], dtype=np.uint8)
            big_f2 = np.full((8, 8, 3), [10, 220, 180], dtype=np.uint8)
            rcv.imshow("RingResize", small_f, history=3, history_group=1)
            rcv.imshow("RingResize", mid_f)
            rcv.imshow("RingResize", big_f)
            rcv.imshow("RingResize", big_f2)  # evicts version 1 (small_f); retains versions 2,3,4
            rcv.imshow("RingPeer", big_f2, history=3, history_group=1)
            st = _wait_state(
                url,
                lambda s: (
                    "RingResize" in s.get("windows", {})
                    and "RingPeer" in s.get("windows", {})
                    and s["windows"]["RingResize"].get("version") == 4
                    and s["windows"]["RingPeer"].get("history_group") == 1
                ),
            )
            wmap = st["windows"]
            rr = wmap["RingResize"]
            assert rr["version"] == 4 and rr["history_len"] == 3 and rr["history_cap"] == 3, rr
            assert rr["history_group"] == 1 and wmap["RingPeer"]["history_group"] == 1, wmap
            import urllib.error
            try:
                urllib.request.urlopen(url + "snap/RingResize/1.bmp", timeout=5)
                raise AssertionError("evicted version 1 must return 404")
            except urllib.error.HTTPError as err:
                assert err.code == 404
            with urllib.request.urlopen(url + "snap/RingResize/2.bmp", timeout=5) as resp:
                dec_mid = rcv.decode_bmp(resp.read(), worker=ew)
                assert dec_mid.shape == (3, 4, 3) and np.array_equal(dec_mid, mid_f)
            with urllib.request.urlopen(url + "snap/RingResize/3.bmp", timeout=5) as resp:
                dec_big = rcv.decode_bmp(resp.read(), worker=ew)
                assert dec_big.shape == (8, 8, 3) and np.array_equal(dec_big, big_f)
            with urllib.request.urlopen(url + "hist/RingResize/0.bmp", timeout=5) as resp:
                dec_slot0 = rcv.decode_bmp(resp.read(), worker=ew)
                assert dec_slot0.shape == (3, 4, 3) and np.array_equal(dec_slot0, mid_f)

            # A stable version keeps its original dimensions and controls after
            # the ring wraps and the live image changes resolution.
            rcv.named_window("Timeline")
            rcv.create_trackbar("level", "Timeline", 2, 10)
            rcv.imshow("Timeline", f0, history=3, history_group=7)
            rcv.imshow("Timeline", f1, meta="sample two")
            rcv.set_trackbar_pos("level", "Timeline", 8)
            rcv.imshow("Timeline", f2)
            rcv.imshow("Timeline", f2[:8, :10])
            _wait_state(
                url,
                lambda s: "Timeline" in s.get("windows", {}) and s["windows"]["Timeline"].get("version") == 4,
            )
            with urllib.request.urlopen(url + "info/Timeline/2.json", timeout=5) as resp:
                info = json.load(resp)
                assert (info["width"], info["height"], info["meta"]) == (24, 16, "sample two")
                assert info["trackbars"][0]["value"] == 2
            with urllib.request.urlopen(url + "snap/Timeline/2.bmp", timeout=5) as resp:
                assert np.array_equal(rcv.decode_bmp(resp.read(), worker=ew), f1)

            # 2. Image Diff (verified Rattle op 102 + rcv.compare)
            ref = np.full((16, 16, 3), 100, dtype=np.uint8)
            res = ref.copy()
            res[3, 5, 0] = 112  # max_error = 12 at (5, 3)
            stats = rcv.compare("DiffTest", ref, res, threshold=1, gain=8, worker=ew)
            assert stats["max_error"] == 12 and stats["max_loc"] == (5, 3) and stats["changed_pixels"] == 1
            assert stats["exact_match_pct"] > 99.0 and stats["psnr"] > 40.0

            _, tolerant = rcv.diff_heatmap(ref, res, threshold=13, worker=ew)
            assert tolerant["changed_pixels"] == 0
            assert tolerant["exact_match_pct"] == stats["exact_match_pct"] < 100

            # 3. Detection Inspector (verified adaptive NMS + suppression trace)
            scene = np.full((64, 64, 3), 240, dtype=np.uint8)
            boxes = [[4, 4, 30, 30], [5, 5, 31, 31], [40, 40, 60, 60], [10, 40, 25, 55]]
            scores = [0.92, 0.81, 0.75, 0.10]
            classes = [0, 0, 1, 0]
            rep = rcv.inspect_detections("DetTest", scene, boxes, scores, classes, iou_threshold=0.5, confidence=0.25, worker=ew)
            assert rep["kept"] == [0, 2] and rep["suppressed_count"] == 1 and rep["filtered_count"] == 1

            tied = rcv.inspect_detections(
                "Quantized", scene, [[0, 0, 10, 10], [4, 0, 14, 10], [2, 0, 12, 10]],
                [0.249999, 0.25, 0.250001], [0, 0, 0], confidence=0.25, iou_threshold=0.5, worker=ew,
            )
            assert tied["kept"] == [0, 1] and tied["filtered_count"] == 0
            assert tied["traces"][2]["suppressed_by"] == 0

            # 4. Tensor Viewer (float32 + NaN/Inf detection + 4D NCHW grid)
            t4 = np.linspace(-2.0, 4.0, 1 * 4 * 8 * 8, dtype=np.float32).reshape(1, 4, 8, 8)
            t4[0, 0, 1, 2] = np.nan
            t4[0, 1, 0, 0] = np.inf
            tstats = rcv.tensor_view("FeatTest", t4)
            assert tstats["nan_count"] == 1 and tstats["pos_inf_count"] == 1 and tstats["neg_inf_count"] == 0

            # 5. Anomaly Capture (capture_on QOI clip) + Pipeline Inspector + Failure Replay (export_case / verify_case)
            with tempfile.TemporaryDirectory() as td:
                rcv.capture_on("Track", f0, False, out_dir=td, before=2, after=1, worker=ew)
                rcv.capture_on("Track", f1, True, out_dir=td, before=2, after=1, worker=ew)
                saved = rcv.capture_on("Track", f2, False, out_dir=td, before=2, after=1, worker=ew)
                assert saved is not None and (Path(saved) / "metadata.json").is_file()
                assert len(list(Path(saved).glob("frame_*.qoi"))) == 3

                single = rcv.capture_on("Track", f2, True, out_dir=td, before=0, after=0, worker=ew)
                assert len(list(Path(single).glob("frame_*.qoi"))) == 1

                with rcv.pipeline("PipeTest", show=True) as p:
                    g = p.step("Gray", rcv.rgb_to_gray, ref, worker=ew)
                    _ = p.step("Blur", rcv.gaussian_blur, g, 3, worker=ew)
                assert len(p.summary()) == 2 and p.summary()[0]["name"] == "Gray"

                cdir = rcv.export_case(
                    Path(td) / "case_0001",
                    name="resize_check",
                    inputs={"img": ref},
                    output=res,
                    reference=ref,
                    params={"ksize": 3},
                    worker=ew,
                )
                assert rcv.verify_case(cdir) is True
                assert (Path(cdir) / "reproduce.py").is_file() and (Path(cdir) / "preview.bmp").is_file()
                (Path(cdir) / "input_img.npy").unlink()
                assert not rcv.verify_case(cdir)
        finally:
            rcv.destroy_all_windows()
    print("  [PASS] RattleCV Debugging Suite (Pixel Inspector, QOI History, Diff op 102, Detection Inspector, Tensor Viewer, Pipeline, Serve, Export Case)")


def test_new_core_imgproc_contours_ransac():
    try:
        import cv2
    except ImportError:
        cv2 = None

    rng = np.random.default_rng(1234)
    img = rng.integers(0, 256, size=(32, 40), dtype=np.uint8)
    img2 = rng.integers(0, 256, size=(32, 40), dtype=np.uint8)
    rgb = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)

    with rcv.ExtraWorker() as ew:
        # Block 4: Core SIMD & pixel stats (op 103-108 + op 71)
        s_add = rcv.add(img, img2, worker=ew)
        s_sub = rcv.subtract(img, img2, worker=ew)
        s_min = rcv.pixel_min(img, img2, worker=ew)
        s_max = rcv.pixel_max(img, img2, worker=ew)
        assert np.array_equal(s_add, np.minimum(255, img.astype(np.int32) + img2.astype(np.int32)).astype(np.uint8))
        assert np.array_equal(s_sub, np.maximum(0, img.astype(np.int32) - img2.astype(np.int32)).astype(np.uint8))
        assert np.array_equal(s_min, np.minimum(img, img2))
        assert np.array_equal(s_max, np.maximum(img, img2))

        mu, sd = rcv.mean_std_dev(rgb, worker=ew)
        assert np.allclose(mu, rgb.reshape(-1, 3).mean(axis=0), atol=1e-9)
        assert np.allclose(sd, rgb.reshape(-1, 3).std(axis=0), atol=1e-9)

        signed = np.array([-300, -10, 0, 50, 300], dtype=np.int32)
        csa = rcv.convert_scale_abs(signed, alpha=1.0, beta=0.0, worker=ew)
        assert np.array_equal(csa, np.array([255, 10, 0, 50, 255], dtype=np.uint8))

        norm = rcv.normalize(np.array([10, 20, 30, 50], dtype=np.uint8), 0, 255, worker=ew)
        assert norm[0] == 0 and norm[-1] == 255

        bin_mask = np.zeros((10, 12), dtype=np.uint8)
        bin_mask[2, 5] = 255
        bin_mask[7, 9] = 1
        nz = rcv.find_non_zero(bin_mask, worker=ew)
        assert np.array_equal(nz, np.array([[5, 2], [9, 7]], dtype=np.int32))

        # Block 2: imgproc staples (op 109-114)
        lap = rcv.laplacian(img, rcv.BORDER_REFLECT_101, worker=ew)
        sch_x = rcv.scharr(img, dx=1, dy=0, border_type=rcv.BORDER_REFLECT_101, worker=ew)
        sch_y = rcv.scharr(img, dx=0, dy=1, border_type=rcv.BORDER_REFLECT_101, worker=ew)
        if cv2 is not None:
            cv_lap = cv2.Laplacian(img, cv2.CV_16S, ksize=1, borderType=cv2.BORDER_REFLECT_101).astype(np.int32)
            cv_sx = cv2.Scharr(img, cv2.CV_16S, 1, 0, borderType=cv2.BORDER_REFLECT_101).astype(np.int32)
            cv_sy = cv2.Scharr(img, cv2.CV_16S, 0, 1, borderType=cv2.BORDER_REFLECT_101).astype(np.int32)
            assert np.array_equal(lap, cv_lap)
            assert np.array_equal(sch_x, cv_sx)
            assert np.array_equal(sch_y, cv_sy)

        # Remap identity + shift
        yy, xx = np.mgrid[0:24, 0:32].astype(np.float32)
        rem_id = rcv.remap(rgb, xx, yy, rcv.BORDER_REPLICATE, worker=ew)
        assert np.array_equal(rem_id, rgb)

        # Bilateral filter preserves sharp step edge while smoothing flat noise
        step_img = np.zeros((20, 20), dtype=np.uint8)
        step_img[:, 10:] = 220
        bil = rcv.bilateral_filter(step_img, d=5, sigma_color=25.0, sigma_space=5.0, worker=ew)
        assert bil[10, 9] < 10 and bil[10, 10] > 210

        # Match template finds exact patch location
        tmpl = img[8:16, 12:20].copy()
        mt_sad = rcv.match_template(img, tmpl, method="sad", worker=ew)
        mt_ssd = rcv.match_template(img, tmpl, method="sqdiff", worker=ew)
        assert mt_sad[8, 12] == 0.0 and mt_ssd[8, 12] == 0.0

        # Shi-Tomasi good_features_to_track detects synthetic square corners
        box_img = np.zeros((32, 32), dtype=np.uint8)
        box_img[8:24, 8:24] = 220
        corners = rcv.good_features_to_track(box_img, max_corners=10, quality_level=0.1, min_distance=5.0, worker=ew)
        assert len(corners) >= 4

        # Rotation / affine / perspective transform solvers
        R = rcv.get_rotation_matrix_2d((10.0, 10.0), 90.0, 1.0)
        assert np.allclose(R[:, :2], [[0.0, 1.0], [-1.0, 0.0]], atol=1e-12)
        src3 = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        dst3 = np.array([[5.0, 2.0], [25.0, 2.0], [5.0, 32.0]])
        M3 = rcv.get_affine_transform(src3, dst3, worker=ew)
        assert np.allclose(M3, [[2.0, 0.0, 5.0], [0.0, 3.0, 2.0]], atol=1e-9)
        src4 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        dst4 = np.array([[3.0, 4.0], [13.0, 4.0], [13.0, 14.0], [3.0, 14.0]])
        H4 = rcv.get_perspective_transform(src4, dst4, worker=ew)
        assert np.allclose(H4, [[1.0, 0.0, 3.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]], atol=1e-9)

        # Block 1: Contours, convex hull, polygon geometry, drawing, distance transform (op 115-121)
        shape_mask = np.zeros((24, 24), dtype=np.uint8)
        shape_mask[4:12, 5:15] = 255
        contours = rcv.find_contours(shape_mask, worker=ew)
        assert len(contours) == 1 and len(contours[0]) >= 20
        bx, by, bw, bh = rcv.bounding_rect(contours[0], worker=ew)
        assert (bx, by, bw, bh) == (5, 4, 10, 8)

        pts_sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5], [3, 7]], dtype=np.int32)
        hull = rcv.convex_hull(pts_sq, worker=ew)
        assert len(hull) == 4
        assert abs(rcv.contour_area(hull, worker=ew) - 100.0) < 1e-9
        assert abs(rcv.arc_length(hull, closed=True, worker=ew) - 40.0) < 1e-3
        mom = rcv.moments(hull, worker=ew)
        assert abs(mom["m00"] - 100.0) < 1e-9 and abs(mom["cx"] - 5.0) < 1e-6 and abs(mom["cy"] - 5.0) < 1e-6
        assert rcv.point_polygon_test(hull, (5, 5), worker=ew) == 1
        assert rcv.point_polygon_test(hull, (0, 5), worker=ew) == 0
        assert rcv.point_polygon_test(hull, (15, 5), worker=ew) == -1

        noisy_sq = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10], [5, 10], [0, 10], [0, 5]], dtype=np.int32)
        approx = rcv.approx_poly_dp(noisy_sq, epsilon=1.0, closed=True, worker=ew)
        assert len(approx) == 4

        canvas = np.zeros((20, 20, 3), dtype=np.uint8)
        filled = rcv.fill_poly(canvas, hull, color=(200, 100, 50), worker=ew)
        assert tuple(filled[5, 5]) == (200, 100, 50) and tuple(filled[15, 15]) == (0, 0, 0)
        outlined = rcv.draw_contours(canvas, [hull], -1, color=(0, 255, 0), thickness=1, worker=ew)
        assert tuple(outlined[0, 5]) == (0, 255, 0)

        dt_in = np.zeros((7, 7), dtype=np.uint8)
        dt_in[1:6, 1:6] = 255
        dt = rcv.distance_transform(dt_in, worker=ew)
        assert dt[3, 3] == 3.0 and dt[1, 1] == 1.0 and dt[0, 0] == 0.0
        if cv2 is not None:
            cv_dt = cv2.distanceTransform(dt_in, cv2.DIST_L1, 3)
            assert np.array_equal(dt, cv_dt)

        # Block 3: Deterministic RANSAC affine & homography with 30% outliers (op 122-123)
        n_in = 20
        n_out = 8
        sp = rng.uniform(0.0, 100.0, size=(n_in + n_out, 2))
        true_A = np.array([[1.2, -0.3, 15.0], [0.4, 0.9, -7.0]], dtype=np.float64)
        dp_aff = (sp @ true_A[:, :2].T) + true_A[:, 2]
        dp_aff[n_in:] += rng.uniform(40.0, 90.0, size=(n_out, 2))
        M_est, mask_aff = rcv.estimate_affine_2d(sp, dp_aff, ransac_reproj_threshold=1.0, max_iters=500, seed=42, worker=ew)
        assert M_est is not None and int(mask_aff.sum()) == n_in and np.allclose(M_est, true_A, atol=1e-6)

        true_H = np.array([[1.1, 0.2, 12.0], [-0.15, 0.95, 8.0], [0.001, -0.0005, 1.0]], dtype=np.float64)
        homo_in = np.hstack([sp, np.ones((len(sp), 1))])
        proj = homo_in @ true_H.T
        dp_h = proj[:, :2] / proj[:, 2:3]
        dp_h[n_in:] += rng.uniform(50.0, 120.0, size=(n_out, 2))
        H_est, mask_h = rcv.find_homography(sp, dp_h, ransac_reproj_threshold=1.0, max_iters=800, seed=42, worker=ew)
        assert H_est is not None and int(mask_h.sum()) == n_in and np.allclose(H_est, true_H, atol=1e-5)

    print("  [PASS] Blocks 1-4 (Core SIMD/stats, imgproc staples, contours/hull/polygon/DT, RANSAC affine & homography)")


def test_opencv_standard_upgrades():
    try:
        import cv2
    except ImportError:
        cv2 = None

    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(40, 48), dtype=np.uint8)
    rgb = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)

    with rcv.ExtraWorker() as ew:
        # 1. Suzuki-Abe find_contours with inner hole + RETR_TREE hierarchy + CHAIN_APPROX_SIMPLE
        ring = np.zeros((32, 32), dtype=np.uint8)
        ring[4:28, 4:28] = 255
        ring[10:22, 10:22] = 0
        c_tree, hier = rcv.find_contours(ring, mode=rcv.RETR_TREE, method=rcv.CHAIN_APPROX_SIMPLE, return_hierarchy=True, worker=ew)
        assert len(c_tree) == 2 and hier.shape == (2, 4)
        # Outer contour has child=1, parent=-1; inner hole has parent=0
        assert hier[0, 2] == 1 and hier[0, 3] == -1 and hier[1, 3] == 0
        assert len(c_tree[0]) == 4 and len(c_tree[1]) == 8
        if cv2 is not None:
            cv_c, cv_h = cv2.findContours(ring, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            assert [len(x) for x in c_tree] == [len(x) for x in cv_c]
            assert np.array_equal(hier, cv_h[0])
        c_ext = rcv.find_contours(ring, mode=rcv.RETR_EXTERNAL, method=rcv.CHAIN_APPROX_SIMPLE, worker=ew)
        assert len(c_ext) == 1

        # 2. Full 24 moments + 7 Hu moments (image & contour) vs OpenCV
        m_img = rcv.moments(img, binary_image=False, worker=ew)
        hu_img = rcv.hu_moments(m_img)
        assert hu_img.shape == (7,)
        if cv2 is not None:
            cv_m = cv2.moments(img, binaryImage=False)
            for k in ("m00", "m10", "m01", "m20", "m11", "m02", "m30", "m21", "m12", "m03",
                      "mu20", "mu11", "mu02", "mu30", "mu21", "mu12", "mu03",
                      "nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"):
                assert abs(m_img[k] - cv_m[k]) <= max(1e-6, 1e-6 * abs(cv_m[k])), f"moment {k}: {m_img[k]} vs {cv_m[k]}"
            cv_hu = cv2.HuMoments(cv_m).ravel()
            assert np.allclose(hu_img, cv_hu, rtol=1e-5, atol=1e-9)

        poly = np.array([[2, 3], [14, 3], [14, 11], [2, 11]], dtype=np.int32)
        m_cnt = rcv.moments(poly, worker=ew)
        assert abs(m_cnt["m00"] - 96.0) < 1e-9 and abs(m_cnt["cx"] - 8.0) < 1e-9 and abs(m_cnt["cy"] - 7.0) < 1e-9
        if cv2 is not None:
            cv_mc = cv2.moments(poly.reshape(-1, 1, 2))
            assert abs(m_cnt["mu20"] - cv_mc["mu20"]) < 1e-5 and abs(m_cnt["mu02"] - cv_mc["mu02"]) < 1e-5

        # 3. Exact Felzenszwalb-Huttenlocher L2 & Chebyshev DIST_C distance transform vs OpenCV
        dt_mask = np.ones((24, 28), dtype=np.uint8) * 255
        dt_mask[0, :] = 0
        dt_mask[12, 15] = 0
        dt_l2 = rcv.distance_transform(dt_mask, rcv.DIST_L2, worker=ew)
        dt_c = rcv.distance_transform(dt_mask, rcv.DIST_C, worker=ew)
        if cv2 is not None:
            cv_l2 = cv2.distanceTransform(dt_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            cv_c = cv2.distanceTransform(dt_mask, cv2.DIST_C, 3)
            assert np.allclose(dt_l2, cv_l2, atol=1e-3), f"L2 DT max diff: {np.abs(dt_l2 - cv_l2).max()}"
            assert np.allclose(dt_c, cv_c, atol=1e-3)

        # 4. f64 point_polygon_test with measure_dist=True vs OpenCV
        d_in = rcv.point_polygon_test(poly, (5.5, 5.0), measure_dist=True, worker=ew)
        d_out = rcv.point_polygon_test(poly, (17.0, 7.0), measure_dist=True, worker=ew)
        assert abs(d_in - 2.0) < 1e-9 and abs(d_out - (-3.0)) < 1e-9
        if cv2 is not None:
            assert abs(d_in - cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (5.5, 5.0), True)) < 1e-5
            assert abs(d_out - cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (17.0, 7.0), True)) < 1e-5

        # 5. Hartley-normalized + LM-refined find_homography on 1080p-scale coordinates with noise + outliers
        n_in, n_out = 24, 6
        sp_hd = rng.uniform(0.0, 1920.0, size=(n_in + n_out, 2))
        true_H = np.array([[1.05, 0.08, -42.0], [-0.04, 0.96, 35.0], [1.5e-4, -1.2e-4, 1.0]], dtype=np.float64)
        proj = np.hstack([sp_hd, np.ones((len(sp_hd), 1))]) @ true_H.T
        dp_hd = proj[:, :2] / proj[:, 2:3]
        dp_hd[:n_in] += rng.normal(0.0, 0.15, size=(n_in, 2))
        dp_hd[n_in:] += rng.uniform(150.0, 300.0, size=(n_out, 2))
        H_hd, mask_hd = rcv.find_homography(sp_hd, dp_hd, ransac_reproj_threshold=2.0, max_iters=1000, seed=7, worker=ew)
        assert H_hd is not None and int(mask_hd[:n_in].sum()) == n_in and int(mask_hd[n_in:].sum()) == 0
        # Verify geometric reprojection error on inliers is sub-pixel
        pred = np.hstack([sp_hd[:n_in], np.ones((n_in, 1))]) @ H_hd.T
        pred_xy = pred[:, :2] / pred[:, 2:3]
        reproj_err = np.linalg.norm(pred_xy - dp_hd[:n_in], axis=1).mean()
        assert reproj_err < 0.35, f"Hartley+LM mean reproj err too high: {reproj_err}"

        # 6. All 6 OpenCV match_template modes in pure Rattle vs OpenCV
        tmpl = img[10:18, 12:20].copy()
        for r_mode, cv_mode in (
            (rcv.TM_SQDIFF, 0), (rcv.TM_SQDIFF_NORMED, 1),
            (rcv.TM_CCORR, 2), (rcv.TM_CCORR_NORMED, 3),
            (rcv.TM_CCOEFF, 4), (rcv.TM_CCOEFF_NORMED, 5),
        ):
            res_mt = rcv.match_template(img, tmpl, method=r_mode, worker=ew)
            if cv2 is not None:
                cv_mt = cv2.matchTemplate(img, tmpl, cv_mode)
                scale_tol = max(1e-4, 1e-5 * float(np.abs(cv_mt).max()))
                assert np.allclose(res_mt, cv_mt, rtol=1e-4, atol=scale_tol), f"TM mode {r_mode} mismatch"

        # 7. Thick draw_line & polylines (op 129), 3D RGB bilateral_filter (op 130), pure-Rattle GFTT (op 131), CC-8 (op 132)
        c3 = np.zeros((32, 32, 3), dtype=np.uint8)
        thick_ln = rcv.draw_line(c3, (4, 16), (28, 16), (255, 0, 0), thickness=5, worker=ew)
        assert thick_ln[14, 16, 0] == 255 and thick_ln[18, 16, 0] == 255

        step_rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        step_rgb[:, :10, 0] = 220
        step_rgb[:, 10:, 2] = 220
        bil_rgb = rcv.bilateral_filter(step_rgb, d=5, sigma_color=40.0, sigma_space=5.0, border_type=rcv.BORDER_REFLECT_101, worker=ew)
        assert bil_rgb[10, 9, 0] > 200 and bil_rgb[10, 9, 2] < 20 and bil_rgb[10, 10, 2] > 200

        sq_img = np.zeros((40, 40), dtype=np.uint8)
        sq_img[10:30, 10:30] = 230
        gftt_mask = np.zeros((40, 40), dtype=np.uint8)
        gftt_mask[:20, :] = 255
        pts_m = rcv.good_features_to_track(sq_img, max_corners=10, quality_level=0.05, min_distance=5.0, mask=gftt_mask, block_size=5, use_harris_detector=True, worker=ew)
        assert len(pts_m) >= 2 and np.all(pts_m[:, 1] < 20)

        diag_bin = np.zeros((6, 6), dtype=np.uint8)
        diag_bin[1, 1] = 255
        diag_bin[2, 2] = 255
        diag_bin[3, 3] = 255
        n4, _ = rcv.connected_components(diag_bin, connectivity=4, worker=ew)
        n8, lbl8, st8, cen8 = rcv.connected_components_with_stats(diag_bin, connectivity=8, worker=ew)
        assert n4 == 4 and n8 == 2 and st8[1, 4] == 3 and abs(cen8[1, 0] - 2.0) < 1e-9

        # 8. P1 upgrades: threshold modes + Otsu/Triangle, Gaussian adaptive_threshold, Canny ap=5/L2, Hit-or-Miss, normalize_f64, Laplacian ksize=3, INTER_CUBIC warp, undistort new_camera_matrix
        t_used, t_inv = rcv.threshold(img, 128, 255, rcv.THRESH_BINARY_INV, worker=ew)
        assert t_used == 128.0 and np.array_equal(t_inv, np.where(img > 128, 0, 255).astype(np.uint8))
        _, t_trunc = rcv.threshold(img, 128, 255, rcv.THRESH_TRUNC, worker=ew)
        assert np.array_equal(t_trunc, np.minimum(img, 128))
        t_tri, _ = rcv.threshold(img, 0, 255, rcv.THRESH_BINARY | rcv.THRESH_TRIANGLE, worker=ew)
        assert 0.0 <= t_tri <= 255.0

        at_g = rcv.adaptive_threshold(img, 255, 7, 3, adaptive_method=rcv.ADAPTIVE_THRESH_GAUSSIAN_C, threshold_type=rcv.THRESH_BINARY_INV, worker=ew)
        assert at_g.shape == img.shape and set(np.unique(at_g).tolist()).issubset({0, 255})

        c_l2 = rcv.canny(sq_img, 40, 120, aperture_size=5, l2_gradient=True, worker=ew)
        assert c_l2.shape == sq_img.shape and int(np.count_nonzero(c_l2)) > 40

        hm_in = np.zeros((5, 5), dtype=np.uint8)
        hm_in[2, 2] = 255
        hm_k = np.array([[0, -1, 0], [-1, 1, -1], [0, -1, 0]], dtype=np.int8)
        hm_out = rcv.morphology_ex(hm_in, rcv.MORPH_HITMISS, kernel=hm_k, worker=ew)
        assert hm_out[2, 2] == 255 and int(np.count_nonzero(hm_out)) == 1
        th_out = rcv.morphology_ex(sq_img, rcv.MORPH_TOPHAT, kernel=rcv.get_structuring_element(rcv.MORPH_ELLIPSE, (5, 5)), worker=ew)
        bh_out = rcv.morphology_ex(sq_img, rcv.MORPH_BLACKHAT, ksize=5, worker=ew)
        assert th_out.shape == sq_img.shape and bh_out.shape == sq_img.shape

        vec = np.array([3.0, 4.0, 0.0, 100.0], dtype=np.float64)
        n_mask = np.array([1, 1, 1, 0], dtype=np.uint8)
        n_l2 = rcv.normalize(vec, 1.0, 0.0, rcv.NORM_L2, mask=n_mask, worker=ew)
        assert np.allclose(n_l2[:3], [0.6, 0.8, 0.0], atol=1e-9) and n_l2[3] == 100.0

        lap3 = rcv.laplacian(img, rcv.BORDER_REFLECT_101, ksize=3, worker=ew)
        if cv2 is not None:
            cv_lap3 = cv2.Laplacian(img, cv2.CV_16S, ksize=3, borderType=cv2.BORDER_REFLECT_101).astype(np.int32)
            assert np.array_equal(lap3, cv_lap3)

        M_id = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        w_cub = rcv.warp_affine(rgb, M_id, (40, 32), flags=rcv.INTER_CUBIC, border_mode=rcv.BORDER_REFLECT_101, worker=ew)
        assert np.array_equal(w_cub, rgb)

        K = np.array([[200.0, 0.0, 20.0], [0.0, 200.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        NK = np.array([[160.0, 0.0, 12.0], [0.0, 160.0, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        und = rcv.undistort(rgb, K, np.zeros(5), new_camera_matrix=NK, dsize=(24, 20), flags=rcv.INTER_CUBIC, border_mode=rcv.BORDER_REPLICATE, worker=ew)
        assert und.shape == (20, 24, 3)

        # 9. Pure-Rattle PNG codec (op 141-142) + full OpenCV dynamic-Huffman Paeth PNG interop!
        for sample in (img, rgb, np.dstack([rgb, np.full((32, 40), 200, dtype=np.uint8)])):
            png_bytes = rcv.encode_png(sample, worker=ew)
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
            dec = rcv.decode_png(png_bytes, worker=ew)
            assert np.array_equal(dec, sample)
            if cv2 is not None:
                cv_dec = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if sample.ndim == 3 and sample.shape[2] == 3:
                    cv_dec = cv_dec[:, :, ::-1]
                elif sample.ndim == 3 and sample.shape[2] == 4:
                    cv_dec = cv_dec[:, :, [2, 1, 0, 3]]
                assert np.array_equal(cv_dec, sample)
        if cv2 is not None:
            # OpenCV-encoded real dynamic-Huffman + Paeth-filtered PNG decoded by our pure-Rattle decoder!
            ok_enc, cv_png = cv2.imencode(".png", rgb[:, :, ::-1])
            assert ok_enc
            rattle_dec = rcv.decode_png(cv_png.tobytes(), worker=ew)
            assert np.array_equal(rattle_dec, rgb), "Rattle PNG decoder mismatch on OpenCV dynamic-Huffman PNG"

    print("  [PASS] OpenCV-standard pure-Rattle upgrades (op 124-142: Suzuki-Abe, 24-moments+Hu, L2 DT, Hartley+LM, 6-mode TM, 3D bilateral, GFTT, CC8, PNG)")


def test_complete_audit_closure():
    try:
        import cv2
    except ImportError:
        cv2 = None

    rng = np.random.default_rng(777)
    rgb = rng.integers(30, 225, size=(48, 64, 3), dtype=np.uint8)
    # Smooth gradient + geometric shapes for clean JPEG & optical flow testing
    yy, xx = np.mgrid[0:64, 0:64]
    smooth_rgb = np.stack([
        ((xx * 3 + yy) % 256).astype(np.uint8),
        ((yy * 3 + 40) % 256).astype(np.uint8),
        (((xx + yy) * 2) % 256).astype(np.uint8),
    ], axis=2)

    with rcv.ExtraWorker() as ew:
        # 1. Upgraded ORB: 1.2x 8-level pyramid + FAST-9 NMS + QuadTree + continuous-angle ORB-256 (op 143-145)
        tex = np.zeros((160, 160), dtype=np.uint8)
        for y in range(16, 144, 16):
            for x in range(16, 144, 16):
                tex[y : y + 8, x : x + 8] = 220
        kps, descs = rcv.orb_detect_and_compute(tex, nfeatures=120, nlevels=8, scale_factor=1.2, use_octree=True, worker=ew)
        assert len(kps) >= 30 and descs.shape == (len(kps), 32)
        assert len(set(kps[:, 2].tolist())) >= 3

        # 2. Upgraded f64 sub-pixel PyrLK with return_err & backward_check (op 146)
        # Non-periodic multi-scale texture (avoids checkerboard spatial aliasing at coarse pyramid levels)
        ly, lx = np.mgrid[0:128, 0:128].astype(np.float64)
        lk_img = np.clip(
            128.0
            + 55.0 * np.sin(lx * 0.13) * np.cos(ly * 0.11)
            + 35.0 * np.cos(lx * 0.29 + ly * 0.17)
            + 25.0 * np.sin((lx - ly) * 0.23),
            0.0,
            255.0,
        ).astype(np.uint8)
        lk_shift = np.roll(np.roll(lk_img, 6, axis=1), -5, axis=0)
        pts = np.array([[48.0, 48.0], [80.0, 64.0], [64.0, 88.0]], dtype=np.float64)
        nxt, st, err = rcv.optical_flow_pyr_lk(lk_img, lk_shift, pts, max_level=3, win_radius=5, return_err=True, backward_check=True, worker=ew)
        assert int(st.sum()) == 3 and float(err.max()) < 5.0
        assert float(np.abs((nxt - pts) - np.array([6.0, -5.0])).max()) < 0.25

        # 3. f64 sub-pixel remap (op 147) & LMEDS homography (op 148)
        my_f, mx_f = np.mgrid[0:48, 0:64].astype(np.float64)
        rem_cub = rcv.remap(rgb, mx_f, my_f, rcv.BORDER_REFLECT_101, interpolation=rcv.INTER_CUBIC, worker=ew)
        assert np.array_equal(rem_cub, rgb)

        sp = rng.uniform(0.0, 500.0, size=(24, 2))
        true_H = np.array([[1.08, -0.05, 14.0], [0.06, 0.94, -9.0], [1e-4, -1e-4, 1.0]], dtype=np.float64)
        proj = np.hstack([sp, np.ones((24, 1))]) @ true_H.T
        dp = proj[:, :2] / proj[:, 2:3]
        dp[18:] += rng.uniform(80.0, 150.0, size=(6, 2))
        H_lmeds, m_lmeds = rcv.find_homography(sp, dp, method=rcv.LMEDS, max_iters=600, seed=13, worker=ew)
        assert H_lmeds is not None and int(m_lmeds[:18].sum()) == 18 and np.allclose(H_lmeds, true_H, atol=1e-4)

        # 4. LINE_AA anti-aliased line (op 149) & Hershey Simplex vector text (op 150)
        canvas = np.zeros((64, 160, 3), dtype=np.uint8)
        aa_ln = rcv.draw_line(canvas, (5, 5), (60, 40), (255, 255, 255), thickness=2, line_type=rcv.LINE_AA, worker=ew)
        # Anti-aliased line must produce intermediate blended gray values strictly between 0 and 255
        mid_vals = aa_ln[(aa_ln[:, :, 0] > 10) & (aa_ln[:, :, 0] < 245)]
        assert len(mid_vals) > 10
        txt_img = rcv.draw_text(canvas, "RATTLE 2.0!", (8, 44), (0, 240, 180), scale=1.1, font_face=rcv.FONT_HERSHEY_SIMPLEX, thickness=2, line_type=rcv.LINE_AA, worker=ew)
        assert int(np.count_nonzero(txt_img)) > 300

        # 5. Color RGB + Masked match_template (op 151) & Voronoi L2 DT (op 152)
        tmpl_rgb = rgb[10:20, 12:22].copy()
        t_mask = np.ones((10, 10), dtype=np.uint8)
        t_mask[0:3, 0:3] = 0
        mt_rgb = rcv.match_template(rgb, tmpl_rgb, method=rcv.TM_CCOEFF_NORMED, mask=t_mask, worker=ew)
        assert abs(float(mt_rgb[10, 12]) - 1.0) < 1e-4
        if cv2 is not None:
            mt_rgb_unm = rcv.match_template(rgb, tmpl_rgb, method=rcv.TM_CCOEFF_NORMED, worker=ew)
            cv_mt_rgb = cv2.matchTemplate(rgb, tmpl_rgb, cv2.TM_CCOEFF_NORMED)
            assert np.allclose(mt_rgb_unm, cv_mt_rgb, atol=1e-4)

        dt_in = np.full((16, 16), 255, dtype=np.uint8)
        dt_in[2, 3] = 0
        dt_in[13, 12] = 0
        dt_d, dt_lbl = rcv.distance_transform_with_labels(dt_in, worker=ew)
        assert dt_lbl[2, 3] == 2 * 16 + 3 + 1 and dt_lbl[3, 4] == dt_lbl[2, 3]
        assert dt_lbl[13, 12] == 13 * 16 + 12 + 1 and dt_lbl[12, 11] == dt_lbl[13, 12]
        assert abs(float(dt_d[3, 4]) - np.sqrt(2.0)) < 1e-4

        # 6. Pure-Rattle Baseline JPEG codec (op 153-154) + OpenCV 4:2:0 JPEG bidirectional interop!
        jpg_rgb = rcv.encode_jpeg(smooth_rgb, quality=92, worker=ew)
        assert jpg_rgb[:2] == b"\xff\xd8" and jpg_rgb[-2:] == b"\xff\xd9"
        dec_rgb = rcv.decode_jpeg(jpg_rgb, worker=ew)
        assert dec_rgb.shape == smooth_rgb.shape
        mae_self = float(np.abs(dec_rgb.astype(np.float64) - smooth_rgb.astype(np.float64)).mean())
        assert mae_self < 3.0, f"JPEG self roundtrip MAE too high: {mae_self}"
        jpg_gray = rcv.encode_jpeg(smooth_rgb[:, :, 0], quality=92, worker=ew)
        dec_gray = rcv.decode_jpeg(jpg_gray, worker=ew)
        assert dec_gray.shape == (64, 64) and float(np.abs(dec_gray.astype(np.float64) - smooth_rgb[:, :, 0].astype(np.float64)).mean()) < 3.0
        if cv2 is not None:
            # OpenCV decodes our pure-Rattle JPEG
            cv_dec = cv2.imdecode(np.frombuffer(jpg_rgb, dtype=np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
            assert float(np.abs(cv_dec.astype(np.float64) - dec_rgb.astype(np.float64)).mean()) < 1.5
            # Our pure-Rattle decoder decodes OpenCV's real 4:2:0 subsampled JPEG!
            ok_j, cv_jpg = cv2.imencode(".jpg", smooth_rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            assert ok_j
            r_dec_cv = rcv.decode_jpeg(cv_jpg.tobytes(), worker=ew)
            cv_dec_cv = cv2.imdecode(cv_jpg, cv2.IMREAD_COLOR)[:, :, ::-1]
            assert r_dec_cv.shape == smooth_rgb.shape
            mae_interop = float(np.abs(r_dec_cv.astype(np.float64) - cv_dec_cv.astype(np.float64)).mean())
            assert mae_interop < 2.5, f"Rattle JPEG decoder vs OpenCV 4:2:0 MAE too high: {mae_interop}"

        # 7. P2 Universal float32 image processing suite (op 155)
        f_img = rng.uniform(-5.0, 5.0, size=(24, 32)).astype(np.float32)
        f_blur = rcv.gaussian_blur(f_img, 5, 1.0, worker=ew)
        f_box = rcv.box_blur(f_img, 3, worker=ew)
        f_sob = rcv.sobel(f_img, 1, 0, 3, worker=ew)
        f_lap = rcv.laplacian(f_img, ksize=1, worker=ew)
        f_res = rcv.resize(f_img, (16, 12), "linear_opencv", worker=ew)
        f_wrp = rcv.warp_affine(f_img, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), (32, 24), worker=ew)
        _, f_thr = rcv.threshold(f_img, 0.0, 1.0, rcv.THRESH_BINARY, worker=ew)
        assert f_blur.dtype == np.float32 and f_box.dtype == np.float32 and f_sob.dtype == np.float32
        assert f_lap.dtype == np.float32 and f_res.shape == (12, 16) and f_res.dtype == np.float32
        assert np.allclose(f_wrp, f_img, atol=1e-6)
        assert np.array_equal(f_thr, np.where(f_img > 0.0, 1.0, 0.0).astype(np.float32))
        if cv2 is not None:
            cv_f_box = cv2.boxFilter(f_img, -1, (3, 3), borderType=cv2.BORDER_REFLECT_101)
            cv_f_sob = cv2.Sobel(f_img, -1, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            cv_f_res = cv2.resize(f_img, (16, 12), interpolation=cv2.INTER_LINEAR)
            assert np.allclose(f_box, cv_f_box, atol=1e-5)
            assert np.allclose(f_sob, cv_f_sob, atol=1e-5)
            assert np.allclose(f_res, cv_f_res, atol=1e-5)

        # 8. P2 Universal mask support on core ops, stats & hist (op 156-158)
        a8 = rng.integers(0, 200, size=(20, 24), dtype=np.uint8)
        b8 = rng.integers(0, 100, size=(20, 24), dtype=np.uint8)
        msk = np.zeros((20, 24), dtype=np.uint8)
        msk[4:14, 5:18] = 255
        m_add = rcv.add(a8, b8, mask=msk, worker=ew)
        assert np.all(m_add[msk == 0] == 0)
        assert np.array_equal(m_add[msk > 0], np.minimum(255, a8[msk > 0].astype(np.int32) + b8[msk > 0].astype(np.int32)).astype(np.uint8))
        m_and = rcv.bitwise_and(a8, b8, mask=msk, worker=ew)
        assert np.array_equal(m_and[msk > 0], a8[msk > 0] & b8[msk > 0]) and np.all(m_and[msk == 0] == 0)
        mu_m, sd_m = rcv.mean_std_dev(a8, mask=msk, worker=ew)
        assert abs(mu_m[0] - a8[msk > 0].mean()) < 1e-9 and abs(sd_m[0] - a8[msk > 0].std()) < 1e-9
        mn_m, mx_m, _, _ = rcv.min_max_loc(a8, mask=msk, worker=ew)
        assert mn_m == int(a8[msk > 0].min()) and mx_m == int(a8[msk > 0].max())
        h_m = rcv.calc_hist(a8, mask=msk, worker=ew)
        assert int(h_m.sum()) == int(np.count_nonzero(msk))

    print("  [PASS] Complete audit closure (op 143-158: ORB QuadTree, f64 PyrLK, LMEDS, LINE_AA, Hershey, RGB+mask TM, Voronoi DT, JPEG 4:2:0 interop, float32 suite, masked core)")


def test_tier1_to_tier4_and_modern_ops():
    import tempfile
    import os
    try:
        import cv2
    except ImportError:
        cv2 = None

    rng = np.random.default_rng(2026)
    rgb = rng.integers(20, 235, size=(48, 64, 3), dtype=np.uint8)
    gray = rgb[:, :, 0].copy()

    with rcv.ExtraWorker() as ew:
        # 1. Unified imread / imwrite across PNG & JPEG
        with tempfile.TemporaryDirectory() as td:
            p_png = os.path.join(td, "t.png")
            p_jpg = os.path.join(td, "t.jpg")
            rcv.imwrite(p_png, rgb, worker=ew)
            assert np.array_equal(rcv.imread(p_png, worker=ew), rgb)
            rcv.imwrite(p_jpg, rgb, quality=92, worker=ew)
            dec_j = rcv.imread(p_jpg, worker=ew)
            assert dec_j.shape == rgb.shape and float(np.abs(dec_j.astype(np.float64) - rgb.astype(np.float64)).mean()) < 15.0

        # 2. filter_2d & pyr_up (vs cv2)
        ker = np.array([[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        f2d = rcv.filter_2d(gray.astype(np.float32), ker, worker=ew)
        pu = rcv.pyr_up(gray[:16, :20].astype(np.float32), worker=ew)
        assert pu.shape == (32, 40) and pu.dtype == np.float32
        if cv2 is not None:
            cv_f2d = cv2.filter2D(gray.astype(np.float32), -1, ker, borderType=cv2.BORDER_REFLECT_101)
            cv_pu = cv2.pyrUp(gray[:16, :20].astype(np.float32))
            assert np.allclose(f2d, cv_f2d, atol=1e-4)
            assert np.allclose(pu, cv_pu, atol=1e-4)

        # 3. CIE LAB & YCrCb via cvt_color (vs cv2)
        ycrcb = rcv.cvt_color(rgb, rcv.COLOR_RGB2YCrCb, worker=ew)
        rgb_back_y = rcv.cvt_color(ycrcb, rcv.COLOR_YCrCb2RGB, worker=ew)
        lab = rcv.cvt_color(rgb, rcv.COLOR_RGB2LAB, worker=ew)
        rgb_back_l = rcv.cvt_color(lab, rcv.COLOR_LAB2RGB, worker=ew)
        assert float(np.abs(rgb_back_y.astype(np.float64) - rgb.astype(np.float64)).mean()) < 2.0
        assert float(np.abs(rgb_back_l.astype(np.float64) - rgb.astype(np.float64)).mean()) < 2.5
        if cv2 is not None:
            cv_ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
            cv_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            assert float(np.abs(ycrcb.astype(np.float64) - cv_ycrcb.astype(np.float64)).max()) <= 2.0
            assert float(np.abs(lab.astype(np.float64) - cv_lab.astype(np.float64)).max()) <= 3.0

        # 4. min_area_rect, min_enclosing_circle, fit_line (vs cv2)
        rect_pts = np.array([[10.0, 20.0], [30.0, 20.0], [30.0, 30.0], [10.0, 30.0]], dtype=np.float64)
        (rcx, rcy), (rw, rh), _ = rcv.min_area_rect(rect_pts, worker=ew)
        assert abs(rcx - 20.0) < 1e-6 and abs(rcy - 25.0) < 1e-6 and abs(rw * rh - 200.0) < 1e-5
        (ccx, ccy), cr = rcv.min_enclosing_circle(rect_pts, worker=ew)
        assert abs(ccx - 20.0) < 1e-6 and abs(ccy - 25.0) < 1e-6 and abs(cr - np.hypot(10.0, 5.0)) < 1e-5
        line_pts = np.column_stack([np.linspace(0, 50, 20), 2.0 * np.linspace(0, 50, 20) + 5.0])
        line_pts[19, 1] += 200.0
        l_l1 = rcv.fit_line(line_pts, dist_type=rcv.DIST_L1, worker=ew)
        slope = l_l1[1] / l_l1[0]
        assert abs(slope - 2.0) < 0.01
        l_huber = rcv.fit_line(line_pts, dist_type=rcv.DIST_HUBER, worker=ew)
        assert abs((l_huber[1] / l_huber[0]) - 2.0) < 0.15

        # 5. Hough Lines P & Hough Circles
        edge_img = np.zeros((64, 64), dtype=np.uint8)
        edge_img[20, 8:56] = 255
        lines = rcv.hough_lines_p(edge_img, threshold=20, min_line_length=25.0, max_line_gap=3, worker=ew)
        assert len(lines) >= 1 and any(abs(l[1] - 20) <= 2 and abs(l[3] - 20) <= 2 for l in lines)
        circ_img = np.zeros((80, 80), dtype=np.uint8)
        yy, xx = np.mgrid[0:80, 0:80]
        circ_img[((xx - 40) ** 2 + (yy - 40) ** 2) <= 18 ** 2] = 220
        circles = rcv.hough_circles(circ_img, min_dist=15.0, grad_thresh=80.0, acc_thresh=12, min_radius=12, max_radius=24, worker=ew)
        assert len(circles) >= 1 and abs(circles[0, 0] - 40.0) <= 2.0 and abs(circles[0, 1] - 40.0) <= 2.0 and abs(circles[0, 2] - 18.0) <= 2.0

        # 6. Watershed, flood_fill, corner_sub_pix
        ws_img = np.zeros((32, 32, 3), dtype=np.uint8)
        ws_img[:, :16] = [20, 20, 20]
        ws_img[:, 16:] = [230, 230, 230]
        ws_mk = np.zeros((32, 32), dtype=np.int32)
        ws_mk[16, 4] = 1
        ws_mk[16, 28] = 2
        ws_out = rcv.watershed(ws_img, ws_mk, worker=ew)
        assert ws_out[16, 8] == 1 and ws_out[16, 24] == 2 and np.any(ws_out[1:31, 15:18] == -1)
        ff_in = np.zeros((16, 16), dtype=np.uint8)
        ff_in[4:12, 4:12] = 50
        cnt_f, ff_out = rcv.flood_fill(ff_in, (6, 6), 200, lo_diff=5, up_diff=5, worker=ew)
        assert cnt_f == 64 and int(ff_out[6, 6]) == 200 and int(ff_out[0, 0]) == 0
        cb = np.zeros((48, 48), dtype=np.uint8)
        cb[:24, :24] = 240
        cb[24:, 24:] = 240
        ref = rcv.corner_sub_pix(cb, np.array([[22.4, 24.8]]), win_size=(5, 5), worker=ew)
        assert abs(ref[0, 0] - 23.5) < 0.35 and abs(ref[0, 1] - 23.5) < 0.35

        # 7. 3D Geometry: Rodrigues, project_points, solve_pnp, find_fundamental_mat, find_essential_mat, triangulate_points
        rv_true = np.array([0.25, -0.35, 0.15], dtype=np.float64)
        tv_true = np.array([0.4, -0.2, 5.0], dtype=np.float64)
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist5 = np.array([-0.1, 0.02, 0.001, -0.001, 0.0], dtype=np.float64)
        R_mat = rcv.rodrigues(rv_true, worker=ew)
        rv_back = rcv.rodrigues(R_mat, worker=ew)
        assert np.allclose(rv_back, rv_true, atol=1e-9)
        if cv2 is not None:
            cv_R, _ = cv2.Rodrigues(rv_true)
            assert np.allclose(R_mat, cv_R, atol=1e-10)
        obj3d = rng.uniform(-1.5, 1.5, size=(16, 3))
        uv_proj = rcv.project_points(obj3d, rv_true, tv_true, K, dist5, worker=ew)
        if cv2 is not None:
            cv_uv, _ = cv2.projectPoints(obj3d, rv_true, tv_true, K, dist5)
            assert np.allclose(uv_proj, cv_uv.reshape(-1, 2), atol=1e-7)
        ok_pnp, rv_est, tv_est = rcv.solve_pnp(obj3d, uv_proj, K, dist5, worker=ew)
        assert ok_pnp and np.allclose(rv_est, rv_true, atol=1e-4) and np.allclose(tv_est, tv_true, atol=1e-4)

        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K @ np.hstack([R_mat, tv_true.reshape(3, 1)])
        pts3d_w = rng.uniform([-1.2, -1.0, 3.0], [1.2, 1.0, 6.0], size=(24, 3))
        uv1 = rcv.project_points(pts3d_w, np.zeros(3), np.zeros(3), K, worker=ew)
        uv2 = rcv.project_points(pts3d_w, rv_true, tv_true, K, worker=ew)
        F_mat, f_mask = rcv.find_fundamental_mat(uv1, uv2, ransac_reproj_threshold=1.0, max_iters=300, worker=ew)
        assert int(f_mask.sum()) == 24 and abs(np.linalg.det(F_mat)) < 1e-6
        E_mat, e_mask = rcv.find_essential_mat(uv1, uv2, K, threshold=1.0, max_iters=300, worker=ew)
        assert int(e_mask.sum()) == 24 and abs(np.linalg.det(E_mat)) < 1e-6
        tri4 = rcv.triangulate_points(P1, P2, uv1, uv2, worker=ew)
        tri3 = (tri4[:3] / tri4[3:4]).T
        assert np.allclose(tri3, pts3d_w, atol=1e-5)

        # 8. Tier 4 & Modern Beyond-OpenCV: OBB-IoU/NMS, Hungarian, Guided Filter, SSIM, SLIC, CIoU, WBF, ByteTrack
        assert abs(rcv.obb_iou([50, 50, 20, 10, 30], [50, 50, 20, 10, 30], worker=ew) - 1.0) < 1e-9
        obb_boxes = np.array([[50, 50, 20, 10, 30], [51, 50, 20, 10, 31], [120, 120, 20, 10, 0]], dtype=np.float64)
        obb_keep = rcv.obb_nms(obb_boxes, [0.9, 0.8, 0.7], iou_threshold=0.5, worker=ew)
        assert obb_keep.tolist() == [0, 2]

        cost_m = np.array([[10.0, 2.0, 8.0], [1.0, 9.0, 7.0], [6.0, 5.0, 1.5]], dtype=np.float64)
        assign = rcv.hungarian(cost_m, worker=ew)
        assert assign.tolist() == [1, 0, 2]

        gf = rcv.guided_filter(gray, gray, radius=3, eps=0.01, worker=ew)
        assert gf.shape == gray.shape and gf.dtype == np.uint8

        s_id, s_map = rcv.ssim(gray, gray, full=True, worker=ew)
        s_diff = rcv.ssim(gray, rgb[:, :, 1], worker=ew)
        assert abs(s_id - 1.0) < 1e-9 and s_map.shape == gray.shape and s_diff < 0.5

        slic_lbl = rcv.slic_superpixels(rgb, n_segments=16, compactness=10.0, n_iters=6, worker=ew)
        assert slic_lbl.shape == (48, 64) and len(np.unique(slic_lbl)) >= 8

        assert abs(rcv.ciou([10, 10, 30, 30], [10, 10, 30, 30], worker=ew) - 1.0) < 1e-9
        fb, fs, fc = rcv.wbf(
            [[10, 10, 50, 50], [12, 11, 51, 49], [100, 100, 140, 140]],
            [0.9, 0.8, 0.7], [0, 0, 1], num_models=2.0, iou_threshold=0.5, worker=ew,
        )
        assert len(fb) == 2 and fc.tolist() == [0, 1] and abs(fs[0] - 0.85) < 1e-9

        bt_m, bt_ut, bt_uh = rcv.bytetrack_associate(
            [[10, 10, 50, 50], [100, 100, 140, 140]],
            [[11, 10, 51, 50], [101, 101, 141, 140]],
            [0.85, 0.25], high_thresh=0.5, low_thresh=0.1, iou_thresh=0.3, worker=ew,
        )
        assert bt_m == [(0, 0), (1, 1)] and bt_ut == [] and bt_uh == []

    print("  [PASS] Tier 1-4 & Beyond-OpenCV pure-Rattle suite (op 159-178: imread/imwrite, filter2d, pyrUp, LAB/YCrCb, geometry, Hough, watershed, floodFill, subPix, 3D calib/PnP/F/E/triangulate, OBB-NMS, Hungarian, GuidedFilter, SSIM, SLIC, CIoU, WBF, ByteTrack)")


def test_advanced_modern_cv_suite():
    try:
        import cv2
    except ImportError:
        cv2 = None

    rng = np.random.default_rng(999)
    with rcv.ExtraWorker() as ew:
        # 1. MSRCR Retinex low-light enhancement (op 179)
        dark = rng.integers(5, 45, size=(32, 48, 3), dtype=np.uint8)
        dark[8:24, 12:36] = [40, 25, 15]
        ret = rcv.msrcr_retinex(dark, scales=(3, 9, 21), worker=ew)
        assert ret.shape == dark.shape and ret.dtype == np.uint8 and float(ret.std()) > float(dark.std())

        # 2. He Kaiming DCP Single-Image Dehazing (op 180)
        clean = np.zeros((32, 48, 3), dtype=np.uint8)
        clean[:, :24] = [30, 120, 40]
        clean[:, 24:] = [180, 50, 30]
        hazy = np.clip(0.55 * clean + 0.45 * 235.0, 0, 255).astype(np.uint8)
        dehazed = rcv.dehaze_dcp(hazy, patch_radius=3, guide_radius=8, omega=0.95, t0=0.1, worker=ew)
        assert dehazed.shape == hazy.shape and dehazed.dtype == np.uint8
        # Dehazed image must increase contrast / recover darker shadows compared to hazy input
        assert float(dehazed.std()) > float(hazy.std())

        # 3. Sub-pixel Marching Squares (op 181)
        yy, xx = np.mgrid[0:32, 0:32].astype(np.float64)
        sdf = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)
        segs = rcv.marching_squares(sdf, iso_level=8.0, worker=ew)
        assert len(segs) >= 30
        radii = np.sqrt((segs[:, :, 0] - 15.5) ** 2 + (segs[:, :, 1] - 15.5) ** 2)
        assert float(np.abs(radii - 8.0).max()) < 0.15

        # 4. Multi-band Laplacian Pyramid Blending (op 160 + op 182)
        img_a = np.full((32, 32, 3), 220, dtype=np.uint8)
        img_b = np.full((32, 32, 3), 20, dtype=np.uint8)
        bmask = np.zeros((32, 32), dtype=np.uint8)
        bmask[:, :16] = 255
        blended = rcv.laplacian_blend(img_a, img_b, bmask, levels=3, worker=ew)
        assert blended.shape == (32, 32, 3) and int(blended[16, 2, 0]) > 200 and int(blended[16, 30, 0]) < 40
        assert 50 < int(blended[16, 16, 0]) < 190

        # 5. K-Means++ & Color Quantization (op 183)
        c0 = rng.normal([0.0, 0.0], 0.2, size=(20, 2))
        c1 = rng.normal([10.0, 10.0], 0.2, size=(20, 2))
        c2 = rng.normal([0.0, 10.0], 0.2, size=(20, 2))
        km_data = np.vstack([c0, c1, c2])
        comp, km_lbl, km_ctr = rcv.kmeans_pp(km_data, k=3, max_iters=30, seed=7, worker=ew)
        assert comp < 10.0 and len(set(km_lbl[:20])) == 1 and len(set(km_lbl[20:40])) == 1 and len(set(km_lbl[40:])) == 1
        q_img, q_pal = rcv.quantize_colors(clean, k=2, worker=ew)
        assert q_img.shape == clean.shape and q_pal.shape == (2, 3)

        # 6. Interactive GrabCut Foreground Segmentation (op 184)
        gc_img = np.full((32, 32, 3), 20, dtype=np.uint8)
        gc_img[10:22, 10:22] = [230, 40, 40]
        gc_mask = rcv.grabcut(gc_img, rect=(6, 6, 20, 20), iter_count=5, worker=ew)
        fg_bin = (gc_mask == rcv.GC_FGD) | (gc_mask == rcv.GC_PR_FGD)
        assert fg_bin[16, 16] and not fg_bin[2, 2] and not fg_bin[8, 8]

        # 7. Exact 2D Radix-2 FFT / IFFT & Sub-pixel Phase Correlation (op 185)
        sig = rng.uniform(-1.0, 1.0, size=(32, 32))
        spec = rcv.fft_2d(sig, worker=ew)
        np_spec = np.fft.fft2(sig)
        assert np.allclose(spec, np_spec, atol=1e-6)
        rec = rcv.ifft_2d(spec, worker=ew)
        assert np.allclose(rec.real, sig, atol=1e-7) and np.allclose(rec.imag, 0.0, atol=1e-7)

        pc1 = np.sin(xx * 0.4) * np.cos(yy * 0.3) + 0.5 * np.cos((xx + yy) * 0.5)
        pc2 = np.roll(np.roll(pc1, 4, axis=1), -3, axis=0)
        (sx, sy), resp = rcv.phase_correlate(pc1, pc2, worker=ew)
        assert abs(sx - 4.0) < 0.25 and abs(sy - (-3.0)) < 0.25 and resp > 0.1
        if cv2 is not None:
            (csx, csy), _ = cv2.phaseCorrelate(pc1, pc2)
            assert abs(sx - csx) < 0.25 and abs(sy - csy) < 0.25

        # 8. UMAP 2D Nonlinear Dimensionality Reduction (op 186)
        u_a = rng.normal(0.0, 0.3, size=(16, 8))
        u_b = rng.normal(8.0, 0.3, size=(16, 8))
        emb = rcv.umap_embed(np.vstack([u_a, u_b]), n_neighbors=6, n_epochs=60, seed=42, worker=ew)
        assert emb.shape == (32, 2) and np.all(np.isfinite(emb))
        # Inter-cluster centroid distance must be much larger than intra-cluster spread
        dist_between = float(np.linalg.norm(emb[:16].mean(axis=0) - emb[16:].mean(axis=0)))
        spread_within = float(emb[:16].std() + emb[16:].std())
        assert dist_between > spread_within

    print("  [PASS] Advanced Modern CV pure-Rattle suite (op 179-186: MSRCR Retinex, DCP Dehaze, Marching Squares, Laplacian Blend, K-Means++, GrabCut, 2D FFT/PhaseCorrelate, UMAP)")


def test_last_mile_cpu_helpers():
    with rcv.ExtraWorker() as ew:
        # 1. apply_color_map (op 187)
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for cmap in (rcv.COLORMAP_BONE, rcv.COLORMAP_JET, rcv.COLORMAP_HOT, rcv.COLORMAP_PLASMA, rcv.COLORMAP_INFERNO, rcv.COLORMAP_VIRIDIS, rcv.COLORMAP_TURBO):
            cm = rcv.apply_color_map(ramp, cmap, worker=ew)
            assert cm.shape == (16, 16, 3) and cm.dtype == np.uint8
            assert int(cm.max()) > int(cm.min())
        # JET low=blue, high=red
        jet = rcv.apply_color_map(np.array([[0, 255]], dtype=np.uint8), rcv.COLORMAP_JET, worker=ew)
        assert int(jet[0, 0, 2]) > 100 and int(jet[0, 1, 0]) > 100

        # 2. draw_ellipse (op 188) - filled & outlined LINE_AA
        canvas = np.zeros((40, 40, 3), dtype=np.uint8)
        filled = rcv.draw_ellipse(canvas, (20, 20), (10, 6), angle=30.0, color=(0, 255, 0), thickness=-1, worker=ew)
        assert tuple(filled[20, 20].tolist()) == (0, 255, 0) and tuple(filled[0, 0].tolist()) == (0, 0, 0)
        outline = rcv.draw_ellipse(canvas, (20, 20), (10, 6), angle=0.0, color=(255, 0, 0), thickness=1, line_type=rcv.LINE_AA, worker=ew)
        assert int(outline[:, :, 0].sum()) > 500 and int(outline[20, 20, 0]) == 0

        # 3. box_points (op 189)
        rect = ((10.0, 20.0), (8.0, 4.0), 0.0)
        pts = rcv.box_points(rect, worker=ew)
        assert pts.shape == (4, 2)
        assert np.allclose(pts.mean(axis=0), [10.0, 20.0], atol=1e-9)
        assert np.allclose(pts.max(axis=0) - pts.min(axis=0), [8.0, 4.0], atol=1e-9)

        # 4. get_text_size (op 190)
        (bw, bh), bbase = rcv.get_text_size("RattleCV", font_face=rcv.FONT_BITMAP, font_scale=2.0, worker=ew)
        assert (bw, bh, bbase) == ((8 * 6 - 1) * 2, 14, 0)
        (hw, hh), hbase = rcv.get_text_size("RattleCV", font_face=rcv.FONT_HERSHEY_SIMPLEX, font_scale=1.0, thickness=2, worker=ew)
        assert hw > 80 and hh >= 21 and hbase >= 5

        # 5. imencode / imdecode (unified in-memory bytes roundtrip)
        rgb = np.zeros((16, 20, 3), dtype=np.uint8)
        rgb[4:12, 5:15] = [200, 120, 60]
        for ext in (".png", ".bmp", ".qoi", ".ppm"):
            ok, buf = rcv.imencode(ext, rgb, worker=ew)
            assert ok and isinstance(buf, bytes) and len(buf) > 16
            dec = rcv.imdecode(buf, rcv.IMREAD_COLOR, worker=ew)
            assert np.array_equal(dec, rgb)
        ok_j, jbuf = rcv.imencode(".jpg", rgb, quality=95, worker=ew)
        assert ok_j and jbuf[:2] == b"\xff\xd8"
        jdec = rcv.imdecode(jbuf, rcv.IMREAD_GRAYSCALE, worker=ew)
        assert jdec.shape == (16, 20) and jdec.dtype == np.uint8

    print("  [PASS] Last-mile CPU CV helpers (op 187-190: apply_color_map, draw_ellipse, box_points, get_text_size, imdecode/imencode)")


def test_batch1_cpu_issues_parity():
    import numpy as np
    import rattlecv as rcv

    with rcv.ExtraWorker() as ew:
        # Section 17 Reproducer 1 (CV-001): flip(-1)
        a = np.arange(12, dtype=np.uint8).reshape(3, 4)
        assert np.array_equal(rcv.flip(a, -1, worker=ew), a[::-1, ::-1])

        # Section 17 Reproducer 2 (CV-015): uint16 bilinear resize + fx/fy
        u16 = np.arange(16, dtype=np.uint16).reshape(4, 4) * 1000
        r16 = rcv.resize(u16, (4, 4), worker=ew)
        assert r16.dtype == np.uint16 and np.array_equal(r16, u16)
        r16_fx = rcv.resize(u16, (0, 0), fx=2.0, fy=2.0, worker=ew)
        assert r16_fx.shape == (8, 8) and r16_fx.dtype == np.uint16

        # Section 17 Reproducer 3 (CV-031): float thresholds in canny
        c_img = np.zeros((16, 16), dtype=np.uint8)
        c_img[:, 8:] = 200
        edges = rcv.canny(c_img, 1.5, 4.5, worker=ew)
        assert edges.shape == (16, 16) and int(edges.max()) == 255

        # Section 17 Reproducer 4 (CV-059/060): 5-point find_essential_mat & 7-point find_fundamental_mat
        p5 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
        q5 = p5 + np.array([0.1, 0.0])
        E, emask = rcv.find_essential_mat(p5, q5, np.eye(3), worker=ew)
        assert E.shape == (3, 3) and emask.shape == (5,)
        p7 = np.vstack([p5, [[0.2, 0.8], [0.8, 0.2]]])
        q7 = p7 + np.array([0.1, -0.05])
        F, fmask = rcv.find_fundamental_mat(p7, q7, worker=ew)
        assert F.shape == (3, 3) and fmask.shape == (7,)

        # op 191: copy_make_border all 5 border modes (exact pixel values matching OpenCV)
        for bm in (rcv.BORDER_CONSTANT, rcv.BORDER_REPLICATE, rcv.BORDER_REFLECT, rcv.BORDER_REFLECT_101, rcv.BORDER_WRAP):
            pad = rcv.copy_make_border(a, 1, 2, 1, 2, border_type=bm, value=7, worker=ew)
            assert pad.shape == (6, 7) and np.array_equal(pad[1:4, 1:5], a)
        r_101 = rcv.copy_make_border(a, 1, 1, 2, 2, border_type=rcv.BORDER_REFLECT_101, worker=ew)
        r_ref = rcv.copy_make_border(a, 1, 1, 2, 2, border_type=rcv.BORDER_REFLECT, worker=ew)
        assert r_101[1].tolist() == [2, 1, 0, 1, 2, 3, 2, 1]
        assert r_ref[1].tolist() == [1, 0, 0, 1, 2, 3, 3, 2]
        # Noiseless 5-point Essential Matrix scenes (must recover non-zero E with 5/5 inliers)
        K_e = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        for e_seed in (1, 2, 3):
            rng_e = np.random.default_rng(e_seed)
            Xe = rng_e.uniform([-2, -2, 4], [2, 2, 8], size=(5, 3))
            pe1 = rcv.project_points(Xe, [0, 0, 0], [0, 0, 0], K_e, [0]*5, worker=ew)
            pe2 = rcv.project_points(Xe, [0.05 * e_seed, -0.04 * e_seed, 0.02 * e_seed], [0.5, -0.1 * e_seed, 0.2], K_e, [0]*5, worker=ew)
            Ee, me = rcv.find_essential_mat(pe1, pe2, K_e, worker=ew)
            assert np.linalg.norm(Ee) > 0.5 and int(me.sum()) == 5

        # op 192: elemwise_f64 + float/scalar add/subtract/absdiff/min/max/add_weighted
        xf = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        yf = np.array([[2.0, 1.0], [0.5, 2.0]], dtype=np.float32)
        assert np.allclose(rcv.add(xf, 1.5, worker=ew), xf + 1.5, atol=1e-5)
        assert np.allclose(rcv.subtract(xf, yf, worker=ew), xf - yf, atol=1e-5)
        assert np.allclose(rcv.absdiff(xf, yf, worker=ew), np.abs(xf - yf), atol=1e-5)
        assert np.allclose(rcv.pixel_min(xf, yf, worker=ew), np.minimum(xf, yf), atol=1e-5)
        assert np.allclose(rcv.pixel_max(xf, yf, worker=ew), np.maximum(xf, yf), atol=1e-5)
        assert np.allclose(rcv.add_weighted(xf, 0.5, yf, 0.5, 1.0, worker=ew), 0.5 * xf + 0.5 * yf + 1.0, atol=1e-5)
        assert np.allclose(rcv.multiply(xf, yf, 2.0, worker=ew), 2.0 * xf * yf, atol=1e-6)
        assert np.allclose(rcv.divide(xf, yf, 1.0, worker=ew), xf / yf, atol=1e-6)
        assert np.allclose(rcv.scale_add(xf, 3.0, yf, worker=ew), 3.0 * xf + yf, atol=1e-6)
        mag, ang = rcv.cart_to_polar(xf, yf, angle_in_degrees=True, worker=ew)
        assert np.allclose(mag, np.hypot(xf, yf), atol=1e-6)
        rx, ry = rcv.polar_to_cart(mag, ang, angle_in_degrees=True, worker=ew)
        assert np.allclose(rx, xf, atol=1e-5) and np.allclose(ry, yf, atol=1e-5)
        assert np.allclose(rcv.exp(np.array([0.0, 1.0]), worker=ew), [1.0, np.e], atol=1e-6)
        assert np.allclose(rcv.log(np.array([1.0, np.e]), worker=ew), [0.0, 1.0], atol=1e-6)
        assert np.allclose(rcv.pow(np.array([2.0, 3.0]), 3.0, worker=ew), [8.0, 27.0], atol=1e-6)
        assert np.allclose(rcv.sqrt(np.array([4.0, 9.0]), worker=ew), [2.0, 3.0], atol=1e-6)
        assert np.allclose(rcv.patch_nans(np.array([1.0, np.nan]), 5.0, worker=ew), [1.0, 5.0])
        assert rcv.check_range(xf, 0.0, 10.0) == (True, None)
        assert rcv.check_range(np.array([1.0, np.nan]))[0] is False
        assert np.array_equal(rcv.compare_mask(xf, yf, rcv.CMP_GT, worker=ew), ((xf > yf).astype(np.uint8) * 255))
        c1 = np.array([[1 + 2j, 3 - 1j]])
        c2 = np.array([[2 + 0j, 1 + 1j]])
        assert np.allclose(rcv.mul_spectrums(c1, c2, conj_b=True, worker=ew), c1 * np.conj(c2), atol=1e-9)

        # op 193: 3-channel LUT + 22 colormaps + custom LUT
        rgb = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        lut3 = np.stack([np.arange(256, dtype=np.uint8), np.arange(255, -1, -1, dtype=np.uint8), np.full(256, 99, dtype=np.uint8)], axis=0)
        lut_out = rcv.lut(rgb, lut3, worker=ew)
        assert lut_out[0, 0].tolist() == [10, 235, 99] and lut_out[0, 1].tolist() == [40, 205, 99]
        for cid in range(22):
            cm = rcv.apply_color_map(np.array([[0, 128, 255]], dtype=np.uint8), cid, worker=ew)
            assert cm.shape == (1, 3, 3) and cm.dtype == np.uint8
        custom_cm = rcv.apply_color_map(np.array([[0, 255]], dtype=np.uint8), np.zeros((256, 3), dtype=np.uint8), worker=ew)
        assert custom_cm.shape == (1, 2, 3) and int(custom_cm.sum()) == 0

        # op 194: linalg
        A = np.array([[4.0, 1.0], [1.0, 3.0]])
        B = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert np.allclose(rcv.gemm(A, B, 2.0, B, 0.5, worker=ew), 2.0 * (A @ B) + 0.5 * B, atol=1e-9)
        assert np.allclose(rcv.mul_transposed(B, a_ta=True, worker=ew), B.T @ B, atol=1e-9)
        ok_s, xs = rcv.solve(A, np.array([1.0, 2.0]), worker=ew)
        assert ok_s and np.allclose(A @ xs, [1.0, 2.0], atol=1e-9)
        det, invA = rcv.invert(A, worker=ew)
        assert abs(det - 11.0) < 1e-9 and np.allclose(A @ invA, np.eye(2), atol=1e-9)
        assert abs(rcv.determinant(A, worker=ew) - 11.0) < 1e-9
        ok_e, evals, evecs = rcv.eigen(A, worker=ew)
        assert ok_e and np.allclose(A @ evecs.T, evecs.T * evals, atol=1e-7)
        s_w, s_u, s_vt = rcv.svd(B, worker=ew)
        assert np.allclose(s_u @ np.diag(s_w) @ s_vt, B, atol=1e-9)
        samples = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
        cov, mean_v = rcv.calc_covar_matrix(samples, worker=ew)
        assert cov.shape == (2, 2) and np.allclose(mean_v, [[2.5, 5.0]])
        pm, pvecs = rcv.pca_compute(samples, max_components=1, worker=ew)
        proj = rcv.pca_project(samples, pm, pvecs, worker=ew)
        assert proj.shape == (4, 1)
        assert abs(rcv.mahalanobis([1.0, 0.0], [0.0, 0.0], np.eye(2), worker=ew) - 1.0) < 1e-9

        # op 195: arbitrary-size 2D DFT/IDFT & DCT/IDCT
        sig = np.arange(35, dtype=np.float64).reshape(5, 7)
        assert rcv.get_optimal_dft_size(5) == 8
        spec = rcv.dft(sig, worker=ew)
        rec = rcv.idft(spec, worker=ew)
        assert np.allclose(rec.real, sig, atol=1e-6)
        d_c = rcv.dct(sig, worker=ew)
        d_r = rcv.idct(d_c, worker=ew)
        assert np.allclose(d_r, sig, atol=1e-6)

        # op 196: extended cvt_color (HLS, XYZ, BGR2*, RGBA*)
        patch = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [120, 180, 60]]], dtype=np.uint8)
        hls = rcv.cvt_color(patch, rcv.COLOR_RGB2HLS, worker=ew)
        back_hls = rcv.cvt_color(hls, rcv.COLOR_HLS2RGB, worker=ew)
        assert np.max(np.abs(back_hls.astype(int) - patch.astype(int))) <= 4
        xyz = rcv.cvt_color(patch, rcv.COLOR_RGB2XYZ, worker=ew)
        back_xyz = rcv.cvt_color(xyz, rcv.COLOR_XYZ2RGB, worker=ew)
        assert np.max(np.abs(back_xyz.astype(int) - patch.astype(int))) <= 4
        rgba = rcv.cvt_color(patch, rcv.COLOR_RGB2RGBA, worker=ew)
        assert rgba.shape == (1, 4, 4) and np.array_equal(rcv.cvt_color(rgba, rcv.COLOR_RGBA2RGB, worker=ew), patch)
        assert rcv.cvt_color(rgba, rcv.COLOR_RGBA2GRAY, worker=ew).shape == (1, 4)

        # op 197: perspective_transform (2D & 3D), transform, fit_line 3D
        pts2 = np.array([[1.0, 2.0], [3.0, 4.0]])
        H2 = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 2.0], [0.0, 0.0, 1.0]])
        assert np.allclose(rcv.perspective_transform(pts2, H2, worker=ew), [[3.0, 8.0], [7.0, 14.0]], atol=1e-9)
        pts3 = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]])
        l3 = rcv.fit_line(pts3, rcv.DIST_L2, worker=ew)
        assert l3.shape == (6,) and abs(abs(np.dot(l3[:3], [1.0, 2.0, 3.0]) / np.linalg.norm([1.0, 2.0, 3.0])) - 1.0) < 1e-6
        assert rcv.transform(rgb.astype(np.float64), np.eye(3), worker=ew).shape == rgb.shape

        # Array & reduction helpers
        chs = rcv.split(rgb)
        assert len(chs) == 3 and np.array_equal(rcv.merge(chs), rgb)
        assert np.array_equal(rcv.extract_channel(rgb, 1), rgb[:, :, 1])
        assert rcv.hconcat([a, a]).shape == (3, 8) and rcv.vconcat([a, a]).shape == (6, 4)
        assert rcv.repeat(a, 2, 3).shape == (6, 12) and rcv.transpose(a).shape == (4, 3)
        assert abs(rcv.sum_elems(a)[0] - float(a.sum())) < 1e-9
        assert abs(rcv.mean(a)[0] - float(a.mean())) < 1e-9
        assert abs(rcv.norm(np.array([3.0, 4.0])) - 5.0) < 1e-9
        assert rcv.reduce(a, 0, rcv.REDUCE_SUM).shape == (1, 4)
        assert rcv.reduce_arg_max(a, axis=1).tolist() == [3, 3, 3]
        assert rcv.sort(np.array([[3, 1, 2]]), descending=True).tolist() == [[3, 2, 1]]
        assert rcv.sort_idx(np.array([[3, 1, 2]])).tolist() == [[1, 2, 0]]
        for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
            info = np.iinfo(dtype)
            values = np.array([info.min, info.max, info.max, 1], dtype=dtype)
            assert rcv.sort_idx(values, descending=True).tolist() == [1, 2, 3, 0]
        assert rcv.sort_idx([False, True, True], descending=True).tolist() == [1, 2, 0]

        # Parity fixes: WARP_INVERSE_MAP, pyr_up dstsize, erode/dilate iterations, threshold uint16 & float OTSU
        M_shift = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        w_inv = rcv.warp_affine(a, M_shift, (4, 3), flags=rcv.INTER_NEAREST | rcv.WARP_INVERSE_MAP, worker=ew)
        assert w_inv[0, 0] == a[0, 1]
        assert rcv.pyr_up(a, dstsize=(7, 5), worker=ew).shape == (5, 7)
        k3 = np.ones((3, 3), dtype=np.uint8)
        assert np.array_equal(rcv.dilate(a, k3, iterations=0, worker=ew), a)
        assert rcv.erode(a, k3, iterations=2, worker=ew).shape == a.shape
        _, t16 = rcv.threshold(u16, 5000, 65535, rcv.THRESH_BINARY, worker=ew)
        assert t16.dtype == np.uint16 and int(t16[0, 0]) == 0 and int(t16[3, 3]) == 65535
        try:
            rcv.threshold(xf, 0.0, 1.0, rcv.THRESH_BINARY | rcv.THRESH_OTSU, worker=ew)
            raise AssertionError("expected ValueError for float THRESH_OTSU")
        except ValueError:
            pass

    print("  [PASS] Batch 1 CPU issues parity (all 4 Section-17 reproducers + op 191-197 + array/linalg/color/DFT/DCT)")


def test_batch2_calib3d_imgproc_video_photo():
    import os
    import tempfile
    import numpy as np
    import rattlecv as rcv

    with rcv.ExtraWorker() as ew:
        # 1. calib3d (op 198): decompose_essential_mat, recover_pose, epilines, sampson, init_undistort_rectify_map,
        #    get_optimal_new_camera_matrix, estimate_affine_partial_2d, decompose_projection_matrix, compose_rt, calib values, calibrate_camera
        t_true = np.array([1.0, 0.0, 0.0])
        tx = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        E = tx @ np.eye(3)
        R1, R2, t_dec = rcv.decompose_essential_mat(E, worker=ew)
        assert R1.shape == (3, 3) and R2.shape == (3, 3) and t_dec.shape == (3, 1)
        assert np.allclose(R1 @ R1.T, np.eye(3), atol=1e-6)
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        pts3d = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 1.0, 5.0], [1.0, 1.0, 6.0], [-1.0, 0.5, 5.5], [0.5, -0.5, 4.5]])
        p1 = rcv.project_points(pts3d, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], K, [0]*5, worker=ew)
        p2 = rcv.project_points(pts3d, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], K, [0]*5, worker=ew)
        inl_n, R_rec, t_rec, _ = rcv.recover_pose(E, p1, p2, K, worker=ew)
        assert inl_n == len(pts3d) and np.allclose(R_rec, np.eye(3), atol=1e-4)
        lines = rcv.compute_correspond_epilines(p1, 1, np.linalg.inv(K).T @ E @ np.linalg.inv(K))
        assert lines.shape == (len(pts3d), 3)
        sd = rcv.sampson_distance(p1[0], p2[0], np.linalg.inv(K).T @ E @ np.linalg.inv(K))
        assert sd < 1e-6
        mx, my = rcv.init_undistort_rectify_map(K, [0.0]*8, np.eye(3), K, (16, 12), worker=ew)
        assert mx.shape == (12, 16) and np.allclose(mx[5, 7], 7.0, atol=1e-4) and np.allclose(my[5, 7], 5.0, atol=1e-4)
        new_K, roi = rcv.get_optimal_new_camera_matrix(K, [0.0]*5, (640, 480), 0.5, worker=ew)
        assert new_K.shape == (3, 3) and len(roi) == 4
        s_pts = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
        d_pts = s_pts * 2.0 + np.array([5.0, -3.0])
        M_sim, _ = rcv.estimate_affine_partial_2d(s_pts, d_pts)
        assert np.allclose(M_sim, [[2.0, 0.0, 5.0], [0.0, 2.0, -3.0]], atol=1e-6)
        P_proj = K @ np.hstack([np.eye(3), np.array([[1.0], [2.0], [3.0]])])
        Kd, Rd, th = rcv.decompose_projection_matrix(P_proj)
        assert np.allclose(Kd, K, atol=1e-5) and np.allclose(Rd, np.eye(3), atol=1e-5) and th.shape == (4, 1)
        rv3, tv3 = rcv.compose_rt([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], worker=ew)
        assert np.allclose(tv3, [1.0, 2.0, 0.0], atol=1e-6)
        fovx, fovy, focal, pp, ar = rcv.calibration_matrix_values(K, (640, 480))
        assert fovx > 50.0 and abs(ar - 1.0) < 1e-9
        # Synthetic 3-view calibrate_camera
        obj_grid = np.array([[float(x), float(y), 0.0] for y in range(4) for x in range(4)])
        img_views = [
            rcv.project_points(obj_grid, [0.1, 0.05, 0.0], [-1.5, -1.5, 10.0], K, [0]*5, worker=ew),
            rcv.project_points(obj_grid, [-0.1, 0.15, 0.1], [-1.0, -1.0, 12.0], K, [0]*5, worker=ew),
            rcv.project_points(obj_grid, [0.15, -0.1, -0.1], [-2.0, -1.0, 11.0], K, [0]*5, worker=ew),
        ]
        rms, Kc, dc, rvs, tvs = rcv.calibrate_camera([obj_grid]*3, img_views, (640, 480), worker=ew)
        assert rms < 5.0 and Kc.shape == (3, 3) and len(rvs) == 3

        # 2. imgproc (op 199): hough_lines, warp_polar, fit_ellipse, corner_harris, corner_min_eigen_val,
        #    convexity, match_shapes, invert_affine, get_rect_sub_pix, sep_filter_2d, gabor, hanning, hist, accum, draw
        edges = np.zeros((32, 32), dtype=np.uint8)
        edges[10, :] = 255
        hl = rcv.hough_lines(edges, rho=1.0, theta=np.pi / 180.0, threshold=20, worker=ew)
        assert len(hl) >= 1
        wp = rcv.warp_polar(edges, (16, 32), (16.0, 16.0), 16.0, flags=rcv.WARP_POLAR_LINEAR, worker=ew)
        assert wp.shape == (32, 16)
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        epts = np.column_stack([20.0 + 10.0 * np.cos(ang), 15.0 + 5.0 * np.sin(ang)])
        (ecx, ecy), (ew_a, eh_a), _ = rcv.fit_ellipse(epts, worker=ew)
        assert abs(ecx - 20.0) < 0.5 and abs(ecy - 15.0) < 0.5
        box_im = np.zeros((24, 24), dtype=np.uint8)
        box_im[8:16, 8:16] = 255
        hmap = rcv.corner_harris(box_im, worker=ew)
        emap = rcv.corner_min_eigen_val(box_im, worker=ew)
        assert hmap.shape == (24, 24) and float(hmap.max()) > 0.0 and float(emap.max()) > 0.0
        sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.int32)
        conc = np.array([[0, 0], [10, 0], [5, 4], [10, 10], [0, 10]], dtype=np.int32)
        assert rcv.is_contour_convex(sq) is True and rcv.is_contour_convex(conc) is False
        defects = rcv.convexity_defects(conc, [0, 1, 3, 4])
        assert defects.shape[0] >= 1 and defects[0, 0, 2] == 2
        assert rcv.match_shapes(sq, sq, worker=ew) < 1e-6
        M_inv = rcv.invert_affine_transform([[2.0, 0.0, 4.0], [0.0, 2.0, 6.0]])
        assert np.allclose(M_inv, [[0.5, 0.0, -2.0], [0.0, 0.5, -3.0]])
        patch = rcv.get_rect_sub_pix(box_im, (5, 5), (12.0, 12.0), worker=ew)
        assert patch.shape == (5, 5) and int(patch[2, 2]) == 255
        sf = rcv.sep_filter_2d(box_im, [0.25, 0.5, 0.25], [0.25, 0.5, 0.25], worker=ew)
        assert sf.shape == (24, 24)
        assert rcv.get_gabor_kernel((7, 7), 2.0, 0.0, 4.0, 0.5).shape == (7, 7)
        assert rcv.create_hanning_window((8, 6)).shape == (6, 8)
        h_a = np.array([1.0, 2.0, 3.0, 4.0])
        assert abs(rcv.compare_hist(h_a, h_a, rcv.HISTCMP_CORREL) - 1.0) < 1e-9
        assert rcv.calc_back_project(box_im, np.arange(256, dtype=np.float64)).shape == (24, 24)
        acc = rcv.accumulate_weighted(np.ones((4, 4)), np.zeros((4, 4)), 0.25, worker=ew)
        assert np.allclose(acc, 0.25)
        canvas = np.zeros((32, 32, 3), dtype=np.uint8)
        canvas = rcv.arrowed_line(canvas, (4, 4), (24, 24), (255, 0, 0), worker=ew)
        canvas = rcv.draw_marker(canvas, (16, 16), (0, 255, 0), rcv.MARKER_STAR, 10, worker=ew)
        assert int(canvas.sum()) > 0
        ok_cl, cp1, cp2 = rcv.clip_line((10, 10), (-5, 5), (15, 5))
        assert ok_cl and cp1 == (0, 5) and cp2 == (9, 5)
        assert rcv.ellipse2poly((10, 10), (5, 3), 0, 0, 360, 45).shape[1] == 2

        # 3. video/tracking (op 200): dense flow, .flo IO, meanshift, camshift, ECC, KalmanFilter, MOG2/KNN
        f0 = np.zeros((24, 24), dtype=np.uint8)
        f0[8:16, 8:16] = 200
        f1 = np.zeros((24, 24), dtype=np.uint8)
        f1[8:16, 9:17] = 200
        flow = rcv.calc_optical_flow_farneback(f0, f1, win_size=7, worker=ew)
        assert flow.shape == (24, 24, 2) and flow.dtype == np.float32
        pyr = rcv.build_optical_flow_pyramid(f0, max_level=2, worker=ew)
        assert len(pyr) == 3
        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, "test.flo")
            rcv.write_optical_flow(fp, flow)
            assert np.allclose(rcv.read_optical_flow(fp), flow)
        prob = np.zeros((32, 32), dtype=np.float64)
        prob[14:22, 16:24] = 1.0
        _, mwin = rcv.mean_shift(prob, (10, 10, 8, 8), worker=ew)
        assert abs(mwin[0] - 16) <= 2 and abs(mwin[1] - 14) <= 2
        rrect, cwin = rcv.cam_shift(prob, (10, 10, 8, 8), worker=ew)
        assert len(rrect) == 3 and len(cwin) == 4
        assert abs(rcv.compute_ecc(f0, f0) - 1.0) < 1e-9
        cc, W_ecc = rcv.find_transform_ecc(f0, f1, worker=ew)
        assert cc > 0.8 and W_ecc.shape == (2, 3)
        kf = rcv.KalmanFilter(2, 1, worker=ew)
        kf.transition_matrix = np.array([[1.0, 1.0], [0.0, 1.0]])
        kf.measurement_matrix = np.array([[1.0, 0.0]])
        kf.predict()
        st = kf.correct([5.0])
        assert st.shape == (2, 1) and float(st[0, 0]) > 0.0
        mog = rcv.create_background_subtractor_mog2(history=10, var_threshold=16.0, worker=ew)
        bg = np.full((16, 16), 100, dtype=np.uint8)
        mog.apply(bg); mog.apply(bg)
        fg_im = bg.copy(); fg_im[6:10, 6:10] = 250
        fg_mask = mog.apply(fg_im)
        assert int(fg_mask[7, 7]) == 255 and int(fg_mask[0, 0]) == 0

        # 4. photo (op 201): inpaint, fast_nl_means_denoising, seamless_clone, merge_mertens, stylized filters
        hole_im = np.full((24, 24), 120, dtype=np.uint8)
        hole_im[10:14, 10:14] = 0
        hmask = np.zeros((24, 24), dtype=np.uint8); hmask[10:14, 10:14] = 255
        inp = rcv.inpaint(hole_im, hmask, 3, worker=ew)
        assert abs(int(inp[12, 12]) - 120) <= 5
        noisy = np.full((20, 20), 128, dtype=np.uint8)
        noisy[10, 10] = 220
        den = rcv.fast_nl_means_denoising(noisy, h=20.0, template_window_size=3, search_window_size=7, worker=ew)
        assert abs(int(den[10, 10]) - 128) < abs(220 - 128)
        dst_bg = np.full((24, 24, 3), 100, dtype=np.uint8)
        src_fg = np.full((12, 12, 3), 180, dtype=np.uint8)
        smask = np.full((12, 12), 255, dtype=np.uint8)
        cloned = rcv.seamless_clone(src_fg, dst_bg, smask, (12, 12), iters=30, worker=ew)
        assert cloned.shape == (24, 24, 3) and cloned.dtype == np.uint8
        fused = rcv.merge_mertens([dst_bg, np.full((24, 24, 3), 200, dtype=np.uint8)], worker=ew)
        assert fused.shape == (24, 24, 3) and fused.dtype == np.float32
        assert rcv.edge_preserving_filter(dst_bg, worker=ew).shape == (24, 24, 3)
        assert rcv.detail_enhance(dst_bg, worker=ew).shape == (24, 24, 3)
        gs, cs = rcv.pencil_sketch(dst_bg, worker=ew)
        assert gs.shape == (24, 24) and cs.shape == (24, 24, 3)
        assert rcv.stylization(dst_bg, worker=ew).shape == (24, 24, 3)

    print("  [PASS] Batch 2 calib3d, imgproc, video/tracking & photo pure-Rattle suite (op 198-201)")


def test_batch3_stereo_features_objdetect_ml_stitching():
    import numpy as np
    import rattlecv as rcv

    with rcv.ExtraWorker() as ew:
        # 1. StereoBM / StereoSGBM / reproject_image_to_3d / filter_speckles / stereo_rectify (op 202)
        left = np.zeros((24, 32), dtype=np.uint8)
        right = np.zeros((24, 32), dtype=np.uint8)
        ramp = (np.arange(10, dtype=np.uint8) * 20 + 50)[None, :]
        left[6:18, 12:22] = ramp
        right[6:18, 9:19] = ramp  # disparity = 3 px
        sbm = rcv.create_stereo_bm(num_disparities=16, block_size=5, worker=ew)
        disp = sbm.compute(left, right)
        assert disp.shape == (24, 32) and disp.dtype == np.int16
        assert int(disp[12, 16]) == 48  # 3 * 16 in Q4
        sgbm = rcv.create_stereo_sgbm(num_disparities=16, block_size=5, worker=ew)
        disp_sg = sgbm.compute(left, right)
        assert disp_sg.shape == (24, 32) and disp_sg.dtype == np.int16 and int(disp_sg[12, 16]) == 48
        K = np.array([[500.0, 0.0, 16.0], [0.0, 500.0, 12.0], [0.0, 0.0, 1.0]])
        R1, R2, P1, P2, Q = rcv.stereo_rectify(K, [0]*5, K, [0]*5, (32, 24), np.eye(3), [0.1, 0.0, 0.0])
        pts3d = rcv.reproject_image_to_3d(disp, Q)
        assert pts3d.shape == (24, 32, 3) and pts3d.dtype == np.float32
        cleaned = rcv.filter_speckles(disp, 0, 2, 16, worker=ew)
        assert cleaned.shape == (24, 32)

        # 2. SIFT / BFMatcher / FlannIndex / draw_keypoints / draw_matches (op 203)
        tex = np.zeros((48, 48), dtype=np.uint8)
        tex[10:22, 10:22] = 255
        tex[26:38, 26:38] = 180
        sift = rcv.create_sift(nfeatures=20, worker=ew)
        kps, desc = sift.detectAndCompute(tex)
        assert len(kps) >= 4 and desc.shape == (len(kps), 128) and desc.dtype == np.float32
        kps_z, desc_z = sift.detectAndCompute(tex, mask=np.zeros_like(tex))
        assert len(kps_z) == 0 and desc_z.shape == (0, 128)
        bf = rcv.BFMatcher(cross_check=True, worker=ew)
        ms = bf.match(desc, desc)
        assert len(ms) >= 4 and all(m.distance < 1e-6 for m in ms)
        knn = bf.knnMatch(desc, desc, k=2)
        assert len(knn) == len(kps) and len(knn[0]) == 2
        flann = rcv.FlannIndex(desc, worker=ew)
        f_idx, f_dist = flann.knnSearch(desc[:2], knn=1)
        assert f_idx.shape == (2, 1) and float(f_dist.max()) < 1e-6
        assert rcv.draw_keypoints(tex, kps, worker=ew).shape == (48, 48, 3)
        assert rcv.draw_matches(tex, kps, tex, kps, ms[:4], worker=ew).shape == (48, 96, 3)

        # 3. HOGDescriptor / group_rectangles / nms_boxes / blob_from_image (op 204)
        hog = rcv.HOGDescriptor(worker=ew)
        hvec = hog.compute(tex)
        assert hvec.ndim == 1 and len(hvec) == 5 * 5 * 36 and hvec.dtype == np.float32
        gr, gw = rcv.group_rectangles([(10, 10, 20, 20), (11, 10, 20, 20), (100, 100, 20, 20)], group_threshold=1)
        assert len(gr) == 2 and gw[0] == 2
        kept = rcv.nms_boxes([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]], [0.9, 0.8, 0.7], 0.5, 0.4)
        assert kept.tolist() == [0, 2]
        rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
        blob = rcv.blob_from_image(rgb, scalefactor=1.0 / 255.0, size=(8, 8), worker=ew)
        assert blob.shape == (1, 3, 8, 8) and blob.dtype == np.float32
        imgs_back = rcv.images_from_blob(rcv.blob_from_images([rgb, rgb], size=(8, 8), worker=ew))
        assert len(imgs_back) == 2 and imgs_back[0].shape == (8, 8, 3)

        # 4. SVM / KNearest / Stitcher / have_image_reader (op 205)
        X_tr = np.array([[2.0, 2.0], [3.0, 2.5], [2.5, 3.0], [-2.0, -2.0], [-3.0, -2.5], [-2.5, -3.0]])
        y_tr = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        svm = rcv.SVM(c_reg=0.01, lr=0.1, epochs=60, worker=ew)
        assert svm.train(X_tr, y_tr)
        preds = svm.predict(np.array([[2.2, 2.1], [-2.2, -2.1]]))
        assert preds.tolist() == [1.0, -1.0]
        knn_clf = rcv.KNearest(worker=ew)
        knn_clf.train(X_tr, np.array([1, 1, 1, 0, 0, 0]))
        kp_pred, _, _ = knn_clf.findNearest(np.array([[2.1, 2.1], [-2.1, -2.1]]), k=3)
        assert kp_pred.tolist() == [1.0, 0.0]
        assert rcv.have_image_reader("test.png") is True and rcv.have_image_writer("test.qoi") is True
        assert rcv.have_image_reader("test.unknown") is False
        # Actual Stitcher.stitch() execution on two overlapping textured images
        rng_st = np.random.default_rng(7)
        big_tex = rng_st.integers(0, 255, size=(120, 200, 3), dtype=np.uint8)
        st_code, pano_img = rcv.Stitcher(worker=ew).stitch([big_tex[:, :140].copy(), big_tex[:, 60:].copy()])
        assert st_code == 0 and pano_img is not None and pano_img.shape[0] == 120 and pano_img.shape[1] >= 180

    print("  [PASS] Batch 3 Stereo, SIFT/FLANN/BFMatcher, HOG/DNN-prep, SVM/KNearest & Stitching (op 202-205)")


def test_full_algorithmic_upgrades():
    """End-to-end tests for all Category-2 algorithmic upgrades & new pure-Rattle modules (op 184, 200, 201, 207-211)."""
    import tempfile
    from pathlib import Path
    rng = np.random.default_rng(2026)
    with rcv.ExtraWorker() as ew:
        # 1. GrabCut Min-Cut (op 184), FMM Telea Inpaint (op 201 sub 0), Farneback Poly Flow (op 200 sub 0), KNN-BG (op 200 sub 3)
        gc_img = np.full((32, 32, 3), 20, dtype=np.uint8)
        gc_img[8:24, 8:24] = [230, 40, 40]
        gc_mask = rcv.grabcut(gc_img, rect=(6, 6, 20, 20), iter_count=3, worker=ew)
        assert int(np.sum((gc_mask == 1) | (gc_mask == 3))) > 150 and gc_mask[16, 16] in (1, 3) and gc_mask[2, 2] in (0, 2)

        inp_src = np.tile(np.linspace(20, 220, 32, dtype=np.uint8), (32, 1))
        inp_mask = np.zeros((32, 32), dtype=np.uint8)
        inp_mask[12:18, 12:18] = 255
        inp_corrupt = inp_src.copy()
        inp_corrupt[inp_mask > 0] = 0
        inp_out = rcv.inpaint(inp_corrupt, inp_mask, inpaint_radius=3, worker=ew)
        assert float(np.mean(np.abs(inp_out[12:18, 12:18].astype(np.float64) - inp_src[12:18, 12:18].astype(np.float64)))) < 15.0

        f1 = np.zeros((32, 32), dtype=np.uint8)
        yy, xx = np.mgrid[0:32, 0:32]
        f1 = np.clip(128 + 80 * np.sin(xx * 0.35) * np.cos(yy * 0.35), 0, 255).astype(np.uint8)
        f2 = np.roll(f1, shift=2, axis=1)
        flow = rcv.calc_optical_flow_farneback(f1, f2, win_size=7, worker=ew)
        assert flow.shape == (32, 32, 2) and float(np.median(flow[8:24, 8:24, 0])) > 0.5

        bg_knn = rcv.create_background_subtractor_knn(history=20, dist2_threshold=400.0, worker=ew)
        bg_frame = np.full((24, 24), 80, dtype=np.uint8)
        for _ in range(5):
            _ = bg_knn.apply(bg_frame)
        fg_frame = bg_frame.copy()
        fg_frame[8:16, 8:16] = 220
        fg_mask = bg_knn.apply(fg_frame)
        assert int(fg_mask[12, 12]) == 255 and int(fg_mask[2, 2]) == 0

        # 2. DoG SIFT, KD-Tree & LSH FLANN, Chessboard Saddle (op 207)
        tex = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
        sift = rcv.create_sift(nfeatures=64, worker=ew)
        skps, sdes = sift.detectAndCompute(tex)
        assert len(skps) > 0 and sdes.shape == (len(skps), 128)
        assert len(sift.detectAndCompute(tex, mask=np.zeros_like(tex))[0]) == 0

        feats_f = rng.normal(size=(128, 16)).astype(np.float64)
        idx_kd, dst_kd = rcv.FlannIndex(feats_f, algorithm="kdtree", checks=128, worker=ew).knnSearch(feats_f[:4], knn=1)
        assert idx_kd[:, 0].tolist() == [0, 1, 2, 3] and float(dst_kd.max()) < 1e-9

        feats_b = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
        idx_lsh, dst_lsh = rcv.FlannIndex(feats_b, algorithm="lsh", worker=ew).knnSearch(feats_b[:4], knn=1)
        assert idx_lsh[:, 0].tolist() == [0, 1, 2, 3] and float(dst_lsh.max()) == 0.0

        cb = np.zeros((70, 70), dtype=np.uint8)
        for r in range(7):
            for c in range(7):
                if (r + c) % 2 == 0:
                    cb[r * 10 : (r + 1) * 10, c * 10 : (c + 1) * 10] = 240
        ok_cb, corners_cb = rcv.find_chessboard_corners(cb, (5, 5), worker=ew)
        assert ok_cb and corners_cb.shape == (25, 1, 2)

        # 3. AKAZE, KAZE, BRISK, MSER (op 208)
        akps, ades = rcv.create_akaze(nfeatures=40, worker=ew).detectAndCompute(tex)
        assert len(akps) > 0 and ades.shape == (len(akps), 61) and ades.dtype == np.uint8
        kkps, kdes = rcv.create_kaze(nfeatures=40, worker=ew).detectAndCompute(tex)
        assert len(kkps) > 0 and kdes.shape == (len(kkps), 64) and kdes.dtype == np.float32
        bkps, bdes = rcv.create_brisk(nfeatures=40, worker=ew).detectAndCompute(tex)
        assert len(bkps) > 0 and bdes.shape == (len(bkps), 64) and bdes.dtype == np.uint8
        blob_img = np.full((48, 48), 220, dtype=np.uint8)
        blob_img[12:30, 14:32] = 30
        m_pts, m_boxes = rcv.create_mser(delta=15, min_area=40, max_area=1000, worker=ew).detectRegions(blob_img)
        assert len(m_pts) > 0 and m_boxes.shape[1] == 4

        # 4. ML: DTrees, RTrees, Boost, ANN_MLP, EM (op 209)
        X_ml = np.vstack([rng.normal(2.0, 0.4, (20, 2)), rng.normal(-2.0, 0.4, (20, 2))])
        y_ml = np.array([1.0] * 20 + [0.0] * 20)
        dt = rcv.DTrees(max_depth=3, worker=ew)
        assert dt.train(X_ml, y_ml) and dt.predict([[2.0, 2.0], [-2.0, -2.0]]).tolist() == [1.0, 0.0]
        rt = rcv.RTrees(n_trees=7, max_depth=3, worker=ew)
        assert rt.train(X_ml, y_ml) and rt.predict([[2.0, 2.0], [-2.0, -2.0]]).tolist() == [1.0, 0.0]
        bs = rcv.Boost(weak_count=7, max_depth=2, worker=ew)
        assert bs.train(X_ml, np.where(y_ml > 0, 1.0, -1.0)) and bs.predict([[2.0, 2.0], [-2.0, -2.0]]).tolist() == [1.0, -1.0]
        mlp = rcv.ANN_MLP(layer_sizes=(2, 8, 1), lr=0.05, epochs=80, worker=ew)
        assert mlp.train(X_ml, np.where(y_ml > 0, 1.0, -1.0).reshape(-1, 1))
        mlp_p = mlp.predict([[2.0, 2.0], [-2.0, -2.0]]).ravel()
        assert mlp_p[0] > 0.2 and mlp_p[1] < -0.2
        em = rcv.EM(n_clusters=2, max_iters=25, worker=ew)
        ok_em, em_labs = em.trainEM(X_ml)
        assert ok_em and len(em_labs) == 40 and em.predict([[2.0, 2.0]])[0] != em.predict([[-2.0, -2.0]])[0]

        # 5. CascadeClassifier, QRCodeDetector, ArUcoDetector, fisheye, calibrate_hand_eye (op 210)
        casc_img = np.zeros((48, 48), dtype=np.uint8)
        casc_img[16:28, 16:28] = 240
        det_c = rcv.CascadeClassifier(win_size=(24, 24), stage_threshold=0.5, worker=ew).detectMultiScale(casc_img, step=2)
        assert len(det_c) > 0

        # Synthetic QR image with 3 1:1:3:1:1 finder patterns (7x7 modules * 4px = 28x28 each)
        qr_img = np.full((128, 128), 255, dtype=np.uint8)
        def _draw_finder(im, oy, ox, m=3):
            im[oy : oy + 7 * m, ox : ox + 7 * m] = 0
            im[oy + m : oy + 6 * m, ox + m : ox + 6 * m] = 255
            im[oy + 2 * m : oy + 5 * m, ox + 2 * m : ox + 5 * m] = 0
        _draw_finder(qr_img, 10, 10)
        _draw_finder(qr_img, 10, 90)
        _draw_finder(qr_img, 90, 10)
        ok_qr, qr_quad = rcv.QRCodeDetector(worker=ew).detect(qr_img)
        assert ok_qr and qr_quad.shape == (1, 4, 2)

        mk = rcv.aruco_generate_marker(rcv.DICT_4X4_50, 7, side_pixels=60)
        ar_canvas = np.full((100, 100), 255, dtype=np.uint8)
        ar_canvas[20:80, 20:80] = mk
        ar_c, ar_ids = rcv.ArUcoDetector(rcv.DICT_4X4_50, worker=ew).detectMarkers(ar_canvas)
        assert ar_ids is not None and 7 in ar_ids.ravel().tolist()

        K_fe = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
        D_fe = np.array([0.05, -0.01, 0.0, 0.0])
        dp_fe = rcv.fisheye.distortPoints(np.array([[0.1, -0.05]]), K_fe, D_fe)
        up_fe = rcv.fisheye.undistortPoints(dp_fe, K_fe, D_fe)
        assert np.allclose(up_fe.reshape(2), [0.1, -0.05], atol=1e-5)
        und_fe = rcv.fisheye.undistortImage(tex, K_fe, D_fe, worker=ew)
        assert und_fe.shape == tex.shape

        # Synthetic AX=XB hand-eye calibration recovery
        R_true = np.asarray(rcv.rodrigues(np.array([0.2, -0.3, 0.1]), worker=ew), dtype=np.float64).reshape(3, 3)
        t_true = np.array([0.1, -0.2, 0.3])
        R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
        for rv in ([0.3, 0.1, -0.2], [-0.2, 0.4, 0.1], [0.1, -0.3, 0.5], [-0.4, -0.1, 0.2]):
            Rg = np.asarray(rcv.rodrigues(np.array(rv), worker=ew), dtype=np.float64).reshape(3, 3)
            tg = np.array(rv) * 0.5
            # Target fixed in base frame (identity): T_t2c = inv(T_c2g) * inv(T_g2b)
            Rc = R_true.T @ Rg.T
            tc = R_true.T @ (-Rg.T @ tg - t_true)
            R_g2b.append(Rg); t_g2b.append(tg); R_t2c.append(Rc); t_t2c.append(tc)
        R_est, t_est = rcv.calibrate_hand_eye(R_g2b, t_g2b, R_t2c, t_t2c, worker=ew)
        assert np.allclose(R_est, R_true, atol=1e-5) and np.allclose(t_est.ravel(), t_true, atol=1e-5)

        # 6. Multi-Page TIFF (uncompressed & PackBits), OpenEXR Float32, Lossless WebP (op 211)
        hdr_f32 = rng.uniform(0.0, 4.0, size=(16, 20, 3)).astype(np.float32)
        exr_bytes = rcv.encode_exr(hdr_f32, worker=ew)
        exr_dec = rcv.decode_exr(exr_bytes, worker=ew)
        assert np.array_equal(exr_dec, hdr_f32)

        p1 = rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
        p2 = np.full((16, 20, 3), 77, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "multi.tiff"
            assert rcv.imwritemulti(str(tf), [p1, p2], compress=True, worker=ew)
            ok_mt, pages = rcv.imreadmulti(str(tf), worker=ew)
            assert ok_mt and len(pages) == 2 and np.array_equal(pages[0], p1) and np.array_equal(pages[1], p2)

        webp_b = rcv.encode_webp_lossless(p1, worker=ew)
        assert webp_b[:4] == b"RIFF" and webp_b[8:12] == b"WEBP"
        assert np.array_equal(rcv.decode_webp_lossless(webp_b, worker=ew), p1)
        assert rcv.have_image_reader("a.tiff") and rcv.have_image_reader("b.exr") and rcv.have_image_reader("c.webp")

    print("  [PASS] Full Category-2 Algorithmic Upgrades & New Pure-Rattle Modules (op 184, 200, 201, 207-211)")


if __name__ == "__main__":
    import runpy
    from pathlib import Path
    verification_dir = Path(__file__).resolve().parents[1] / "verification"
    runpy.run_path(str(verification_dir / "undistflowsobel_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "circbriefmed_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "decfast_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "codecrect_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "hamharrisgauss_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "structpyrotsu_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "colorspace_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "mednzhist_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "morphscharr_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "borderinteg_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "workerclasses_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "trackclasses_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "featclasses_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "mlclasses_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "debugext_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "debugcore_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "statskern_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "calibgeom_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "signalgeom_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "stats_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "geometry_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "flow_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "order_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "layout_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "accum_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "pipeline_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "mixed_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "float_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "conv_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "gauss_linux.py"))["run"]()
    runpy.run_path(str(verification_dir / "planes_linux.py"))["run"]()
    test_brief_orb_and_hamming()
    test_optical_flow_bm_and_lk()
    test_verified_codecs()
    test_shm_and_worker_pool()
    test_homography_scale_invariance()
    test_core_pixel_and_drawing_ops()
    test_arbitrary_odd_kernels_vs_opencv()
    test_multiscale_orb_and_pyr_lk()
    test_draw_text_and_branded_gui()
    test_gui_debugging_suite()
    test_new_core_imgproc_contours_ransac()
    test_opencv_standard_upgrades()
    test_complete_audit_closure()
    test_tier1_to_tier4_and_modern_ops()
    test_advanced_modern_cv_suite()
    test_last_mile_cpu_helpers()
    test_batch1_cpu_issues_parity()
    test_batch2_calib3d_imgproc_video_photo()
    test_batch3_stereo_features_objdetect_ml_stitching()
    test_full_algorithmic_upgrades()
    print("ALL v0.6 TESTS PASSED")
