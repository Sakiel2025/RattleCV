"""Tests for ORB/BRIEF-256, optical flow (BM & LK), verified codecs (PNM/BMP/QOI), SHM & ExtraWorkerPool."""
import time
import numpy as np
import rattlecv as cv


def test_brief_orb_and_hamming():
    rng = np.random.default_rng(2026)
    img1 = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    # Shift by (+3, +2)
    img2 = np.zeros_like(img1)
    img2[2:, 3:] = img1[:-2, :-3]
    kpts1 = np.array([[20, 20], [32, 24], [40, 36], [16, 44]], dtype=np.uint16)
    kpts2 = kpts1 + np.array([3, 2], dtype=np.uint16)

    with cv.ExtraWorker() as ew:
        d1 = cv.brief_descriptors(img1, kpts1, oriented=False, worker=ew)
        d2 = cv.brief_descriptors(img2, kpts2, oriented=False, worker=ew)
        assert d1.shape == (4, 32) and d1.dtype == np.uint8
        # Exact shift -> identical upright BRIEF descriptors!
        assert np.array_equal(d1, d2)

        idx, dist = cv.match_hamming(d1, d2, max_dist=32, ratio=0.8, worker=ew)
        assert idx.tolist() == [0, 1, 2, 3]
        assert dist.tolist() == [0, 0, 0, 0]

        # Cross-check exact Hamming distance against NumPy popcount on random descriptors
        r1 = rng.integers(0, 256, size=(12, 32), dtype=np.uint8)
        r2 = rng.integers(0, 256, size=(15, 32), dtype=np.uint8)
        m_idx, m_dist = cv.match_hamming(r1, r2, max_dist=256, worker=ew)
        for i in range(12):
            dists = np.unpackbits(np.bitwise_xor(r1[i], r2), axis=1).sum(axis=1)
            best_j = int(np.argmin(dists))
            assert int(m_idx[i]) == best_j
            assert int(m_dist[i]) == int(dists[best_j])

        # Rotation-aware ORB descriptors on 90-deg rotated patch
        o1 = cv.orb_descriptors(img1, kpts1, worker=ew)
        o2 = cv.orb_descriptors(img2, kpts2, worker=ew)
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

    with cv.ExtraWorker() as ew:
        dx, dy, sad = cv.optical_flow_bm(img1, img2, pts, win_radius=4, max_disp=6, worker=ew)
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
        flow, status = cv.optical_flow_lk(smooth1, smooth2, pts, win_radius=5, max_iters=20, worker=ew)
        assert status.tolist() == [1, 1, 1]
        assert np.all(np.abs(flow[:, 0] - 1.5) < 0.25), f"bad LK dx: {flow[:, 0]}"
        assert np.all(np.abs(flow[:, 1] - 1.0) < 0.25), f"bad LK dy: {flow[:, 1]}"

        # Flat image should report status == 0 (singular structure tensor)
        flat = np.full((32, 32), 100, dtype=np.uint8)
        _, flat_st = cv.optical_flow_lk(flat, flat, np.array([[16, 16]], dtype=np.uint16), worker=ew)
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

    with cv.ExtraWorker() as ew:
        # PNM (P5 PGM & P6 PPM)
        pgm_bytes = cv.encode_pnm(gray, worker=ew)
        assert pgm_bytes.startswith(b"P5\n")
        assert np.array_equal(cv.decode_pnm(pgm_bytes, worker=ew), gray)

        ppm_bytes = cv.encode_pnm(rgb, worker=ew)
        assert ppm_bytes.startswith(b"P6\n")
        assert np.array_equal(cv.decode_pnm(ppm_bytes, worker=ew), rgb)

        # BMP 24-bit (odd width 67 -> row_bytes=201, padded stride=204)
        bmp_bytes = cv.encode_bmp(rgb, worker=ew)
        assert bmp_bytes[:2] == b"BM"
        assert len(bmp_bytes) == 54 + 204 * 41
        assert np.array_equal(cv.decode_bmp(bmp_bytes, worker=ew), rgb)

        # QOI RGB & RGBA
        qoi_rgb = cv.encode_qoi(rgb, worker=ew)
        assert qoi_rgb[:4] == b"qoif"
        assert np.array_equal(cv.decode_qoi(qoi_rgb, worker=ew), rgb)

        qoi_rgba = cv.encode_qoi(rgba, worker=ew)
        assert qoi_rgba[:4] == b"qoif"
        assert np.array_equal(cv.decode_qoi(qoi_rgba, worker=ew), rgba)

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
            for fn in (cv.decode_pnm, cv.decode_bmp, cv.decode_qoi):
                try:
                    fn(bad, worker=ew)
                    raise AssertionError(f"{fn.__name__} accepted malformed input {bad!r}")
                except ValueError:
                    pass
        # Worker must still be healthy after malformed inputs
        assert np.array_equal(cv.decode_qoi(qoi_rgb, worker=ew), rgb)
    print("  [PASS] Verified codecs (PGM/PPM/BMP/QOI roundtrip + malformed safety)")


def test_shm_and_worker_pool():
    rng = np.random.default_rng(999)
    rgb = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    gray = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)

    with cv.ExtraWorker(shm_bytes=0) as w_sock, \
         cv.ExtraWorker(shm_bytes=16 * 1024 * 1024) as w_shm, \
         cv.ExtraWorkerPool(num_workers=4, shm_bytes=16 * 1024 * 1024) as pool:
        # 1. Socket vs SHM bit-exact equality
        assert np.array_equal(cv.resize(rgb, (160, 120), "linear_opencv", worker=w_sock),
                              cv.resize(rgb, (160, 120), "linear_opencv", worker=w_shm))
        assert np.array_equal(cv.resize(rgb, (160, 120), "nearest", worker=w_sock),
                              cv.resize(rgb, (160, 120), "nearest", worker=w_shm))
        lb_sock, _, _ = cv.letterbox(rgb, (160, 160), swap_rb=True, worker=w_sock)
        lb_shm, _, _ = cv.letterbox(rgb, (160, 160), swap_rb=True, worker=w_shm)
        assert np.array_equal(lb_sock, lb_shm)
        assert np.array_equal(cv.gaussian_blur_3x3(rgb, worker=w_sock), cv.gaussian_blur_3x3(rgb, worker=w_shm))
        assert np.array_equal(cv.gaussian_blur_3x3(gray, worker=w_sock), cv.gaussian_blur_3x3(gray, worker=w_shm))
        assert np.array_equal(cv.median_blur_3x3(gray, worker=w_sock), cv.median_blur_3x3(gray, worker=w_shm))
        assert np.array_equal(cv.sobel_mag_3x3(gray, worker=w_sock), cv.sobel_mag_3x3(gray, worker=w_shm))
        assert np.array_equal(cv.erode_3x3(gray, worker=w_sock), cv.erode_3x3(gray, worker=w_shm))
        assert np.array_equal(cv.dilate_3x3(gray, worker=w_sock), cv.dilate_3x3(gray, worker=w_shm))
        assert np.array_equal(cv.rgb_to_gray(rgb, worker=w_sock), cv.rgb_to_gray(rgb, worker=w_shm))
        assert np.array_equal(cv.threshold_binary(gray, 120, worker=w_sock), cv.threshold_binary(gray, 120, worker=w_shm))

        # 2. Strip-parallel 4-worker pool bit-exact equality against single worker
        assert np.array_equal(cv.gaussian_blur_3x3(rgb, worker=w_sock), pool.gaussian_blur_3x3(rgb))
        assert np.array_equal(cv.gaussian_blur_3x3(gray, worker=w_sock), pool.gaussian_blur_3x3(gray))
        assert np.array_equal(cv.median_blur_3x3(gray, worker=w_sock), pool.median_blur_3x3(gray))
        assert np.array_equal(cv.sobel_mag_3x3(gray, worker=w_sock), pool.sobel_mag_3x3(gray))
        assert np.array_equal(cv.erode_3x3(gray, worker=w_sock), pool.erode_3x3(gray))
        assert np.array_equal(cv.dilate_3x3(gray, worker=w_sock), pool.dilate_3x3(gray))
        assert np.array_equal(cv.rgb_to_gray(rgb, worker=w_sock), pool.rgb_to_gray(rgb))
        assert np.array_equal(cv.threshold_binary(gray, 120, worker=w_sock), pool.threshold_binary(gray, 120))

        # 3. Multi-frame batch parallel letterbox & resize
        frames = [rng.integers(0, 256, size=(180, 240, 3), dtype=np.uint8) for _ in range(4)]
        batch_res = pool.resize_batch(frames, (120, 90), "linear_opencv")
        for f, r in zip(frames, batch_res):
            assert np.array_equal(r, cv.resize(f, (120, 90), "linear_opencv", worker=w_sock))

        # 4. Quick 1080p throughput comparison (informational)
        hd = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        hd_batch = [hd] * 4
        # Warmup
        cv.gaussian_blur_3x3(hd, worker=w_sock)
        cv.gaussian_blur_3x3(hd, worker=w_shm)
        pool.gaussian_blur_3x3(hd)
        pool.letterbox_batch(hd_batch, (640, 640), swap_rb=True)

        t0 = time.perf_counter()
        for _ in range(5):
            cv.gaussian_blur_3x3(hd, worker=w_sock)
        ms_sock = (time.perf_counter() - t0) * 1000 / 5

        t0 = time.perf_counter()
        for _ in range(5):
            cv.gaussian_blur_3x3(hd, worker=w_shm)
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
    with cv.ExtraWorker() as ew:
        a = cv.warp_perspective(x, H, (8, 8), worker=ew)
        b = cv.warp_perspective(x, 1024.0 * H, (8, 8), worker=ew)
        c = cv.warp_perspective(x, -7.0 * H, (8, 8), worker=ew)
        assert np.array_equal(a, b), "warp_perspective not scale-invariant for 1024*H when c22==0"
        assert np.array_equal(a, c), "warp_perspective not scale-invariant for -7*H when c22==0"
        assert int(np.count_nonzero(b)) == 56
    print("  [PASS] Homography scale invariance (c22 == 0: H == 1024*H == -7*H)")


if __name__ == "__main__":
    test_brief_orb_and_hamming()
    test_optical_flow_bm_and_lk()
    test_verified_codecs()
    test_shm_and_worker_pool()
    test_homography_scale_invariance()
    print("ALL v0.6 TESTS PASSED")
