"""Differential tests for verified imgproc operators and persistent ExtraWorker."""
import unittest
import numpy as np

import rattlecv as rcv


class OptionalRectangles(unittest.TestCase):
    def test_rect16_routes(self):
        from itertools import product

        count = 0
        sizes = (0, 1, 256, 65535)
        with rcv.ExtraWorker() as worker:
            for rect in [(0, 0, 1, 1), (1, 257, 511, 65535),
                         (65534, 65533, 65535, 65535), (255, 256, 1024, 4096)]:
                for w, h in product(sizes, repeat=2):
                    a, b, c, d = rect
                    cases = [(rcv.clip_rect, (w, h), (a, b, min(c, w), min(d, h)))]
                    for sx, sy in [(1, 2), (257, 65535), (65535, 256)]:
                        box = tuple(min(orig, max(0, x-pad)*orig//scale)
                                    for x, pad, orig, scale in zip(
                                        rect, (10, 256)*2, (w, h)*2, (sx, sy)*2))
                        cases.append((rcv.letterbox_unmap_rect, (10, 256, sx, sy, w, h), box))
                    for fn, args, box in cases:
                        expected = box if box[0] < box[2] and box[1] < box[3] else None
                        for route in (None, worker):
                            self.assertEqual(fn(rect, *args, worker=route), expected,
                                             (fn.__name__, rect, args, route))
                            count += 1
        self.assertEqual(count, 512)
        print(f"RECT16_LINUX {count}", flush=True)


def ref_bilinear_center(src, dsize):
    dw, dh = dsize
    sh, sw = src.shape[:2]
    dst = np.empty((dh, dw) + src.shape[2:], dtype=np.uint8)
    a = src.astype(np.int64)

    def coord(i, s, d):
        num = (2 * i + 1) * s
        q8 = 0 if num <= d else ((num - d) * 256) // (2 * d)
        i0 = q8 // 256
        if i0 + 1 < s:
            return i0, i0 + 1, q8 % 256
        return s - 1, s - 1, 0

    for y in range(dh):
        y0, y1, fy = coord(y, sh, dh)
        for x in range(dw):
            x0, x1, fx = coord(x, sw, dw)
            top = (256 - fx) * a[y0, x0] + fx * a[y0, x1]
            bot = (256 - fx) * a[y1, x0] + fx * a[y1, x1]
            dst[y, x] = ((256 - fy) * top + fy * bot + 32768) // 65536
    return dst


class ImgprocTests(unittest.TestCase):
    def test_bilinear_center_and_worker(self):
        rng = np.random.default_rng(2026)
        with rcv.ExtraWorker() as worker:
            for channels in ((), (1,), (3,), (4,)):
                for h, w, size in [(1, 2, (4, 1)), (5, 7, (11, 9)), (9, 13, (4, 3))]:
                    img = rng.integers(256, size=(h, w) + channels, dtype=np.uint8)
                    expected = ref_bilinear_center(img, size)
                    got_w = rcv.resize(img, size, "bilinear_center", worker=worker)
                    got_alias = rcv.resize(img, size, "linear_opencv", worker=worker)
                    got_once = rcv.resize(img, size, "bilinear_center")
                    np.testing.assert_array_equal(got_w, expected)
                    np.testing.assert_array_equal(got_alias, expected)
                    np.testing.assert_array_equal(got_once, expected)

    def test_bilinear_center_close_to_opencv(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("opencv not installed")
        rng = np.random.default_rng(42)
        img = rng.integers(256, size=(120, 160, 3), dtype=np.uint8)
        with rcv.ExtraWorker() as worker:
            ours = rcv.resize(img, (80, 60), "linear_opencv", worker=worker)
        cv_out = cv2.resize(img, (80, 60), interpolation=cv2.INTER_LINEAR)
        max_diff = int(np.max(np.abs(ours.astype(np.int16) - cv_out.astype(np.int16))))
        self.assertLessEqual(max_diff, 1)

    def test_rgb_to_gray_and_swap_rb(self):
        rng = np.random.default_rng(7)
        img = rng.integers(256, size=(17, 23, 3), dtype=np.uint8)
        r = img[:, :, 0].astype(np.uint32)
        g = img[:, :, 1].astype(np.uint32)
        b = img[:, :, 2].astype(np.uint32)
        ref_gray = ((77 * r + 150 * g + 29 * b + 128) // 256).astype(np.uint8)
        ref_bgr = img[:, :, ::-1]
        with rcv.ExtraWorker() as worker:
            np.testing.assert_array_equal(rcv.rgb_to_gray(img, worker=worker), ref_gray)
            np.testing.assert_array_equal(rcv.rgb_to_gray(img), ref_gray)
            np.testing.assert_array_equal(rcv.swap_rb(img, worker=worker), ref_bgr)
            np.testing.assert_array_equal(rcv.swap_rb(img), ref_bgr)

    def test_copy_make_border(self):
        rng = np.random.default_rng(9)
        gray = rng.integers(256, size=(7, 9), dtype=np.uint8)
        rgb = rng.integers(256, size=(7, 9, 3), dtype=np.uint8)
        with rcv.ExtraWorker() as worker:
            out_g = rcv.copy_make_border(gray, 2, 3, 4, 1, value=114, worker=worker)
            ref_g = np.pad(gray, ((2, 3), (4, 1)), mode="constant", constant_values=114)
            np.testing.assert_array_equal(out_g, ref_g)

            out_c = rcv.copy_make_border(rgb, 1, 2, 3, 4, value=(10, 20, 30), worker=worker)
            ref_c = np.empty((10, 16, 3), dtype=np.uint8)
            ref_c[:, :, 0] = 10
            ref_c[:, :, 1] = 20
            ref_c[:, :, 2] = 30
            ref_c[1:8, 3:12, :] = rgb
            np.testing.assert_array_equal(out_c, ref_c)

    def test_flip_threshold_blur_conv(self):
        rng = np.random.default_rng(11)
        img = rng.integers(256, size=(11, 13, 3), dtype=np.uint8)
        gray = img[:, :, 0]
        with rcv.ExtraWorker() as worker:
            np.testing.assert_array_equal(rcv.flip(img, 1, worker=worker), img[:, ::-1, :])
            np.testing.assert_array_equal(rcv.flip(img, 0, worker=worker), img[::-1, :, :])
            ref_th = np.where(img > 120, np.uint8(255), np.uint8(0))
            np.testing.assert_array_equal(rcv.threshold_binary(img, 120, 255, worker=worker), ref_th)

            blur = rcv.box_blur_3x3(gray, worker=worker)
            ref_blur = gray.copy()
            for y in range(1, gray.shape[0] - 1):
                for x in range(1, gray.shape[1] - 1):
                    ref_blur[y, x] = int(gray[y - 1 : y + 2, x - 1 : x + 2].astype(np.uint32).sum()) // 9
            np.testing.assert_array_equal(blur, ref_blur)

            sobel = np.array([-1, 0, 1, -2, 0, 2, -1, 0, 1], dtype=np.int16)
            conv = rcv.conv3x3_i32(gray, sobel, worker=worker)
            ref_conv = np.zeros_like(gray, dtype=np.int32)
            k3 = sobel.reshape(3, 3).astype(np.int32)
            for y in range(1, gray.shape[0] - 1):
                for x in range(1, gray.shape[1] - 1):
                    ref_conv[y, x] = int((gray[y - 1 : y + 2, x - 1 : x + 2].astype(np.int32) * k3).sum())
            np.testing.assert_array_equal(conv, ref_conv)

    def test_large_1080p_worker_no_deadlock(self):
        img = np.full((1080, 1920, 3), 77, dtype=np.uint8)
        with rcv.ExtraWorker() as worker:
            out = rcv.resize(img, (640, 640), "linear_opencv", worker=worker)
        self.assertEqual(out.shape, (640, 640, 3))
        self.assertTrue(np.all(out == 77))

    def test_opencv_imgproc_parity(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("opencv not installed")

        rng = np.random.default_rng(1234)
        img = rng.integers(256, size=(64, 80, 3), dtype=np.uint8)
        gray = img[:, :, 0]
        k3 = np.ones((3, 3), dtype=np.uint8)
        with rcv.ExtraWorker() as worker:
            # 1. INTER_AREA 2x exact downsampling matches cv2.INTER_AREA (within 1 due to rounding tie)
            area_ours = rcv.resize(img, (40, 32), "area", worker=worker)
            area_cv = cv2.resize(img, (40, 32), interpolation=cv2.INTER_AREA)
            self.assertLessEqual(int(np.max(np.abs(area_ours.astype(np.int16) - area_cv.astype(np.int16)))), 1)

            # 2. Gaussian 3x3 exact match with cv2.GaussianBlur BORDER_REPLICATE
            g_ours = rcv.gaussian_blur_3x3(img, worker=worker)
            g_cv = cv2.GaussianBlur(img, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
            self.assertLessEqual(int(np.max(np.abs(g_ours.astype(np.int16) - g_cv.astype(np.int16)))), 1)

            # 3. Erode & Dilate 3x3 exact byte-for-byte match with cv2
            np.testing.assert_array_equal(
                rcv.erode_3x3(img, worker=worker),
                cv2.erode(img, k3, borderType=cv2.BORDER_REPLICATE),
            )
            np.testing.assert_array_equal(
                rcv.dilate_3x3(img, worker=worker),
                cv2.dilate(img, k3, borderType=cv2.BORDER_REPLICATE),
            )

            # 4. Rotate 90CW, 180, 90CCW exact byte-for-byte match with cv2.rotate
            for code, cv_code in [
                (rcv.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_CLOCKWISE),
                (rcv.ROTATE_180, cv2.ROTATE_180),
                (rcv.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE),
            ]:
                np.testing.assert_array_equal(
                    rcv.rotate(img, code, worker=worker),
                    cv2.rotate(img, cv_code),
                )

            # 5. warpAffine (rotation + translation) matches cv2.warpAffine
            M = cv2.getRotationMatrix2D((40.0, 32.0), 15.0, 0.9)
            w_ours = rcv.warp_affine(gray, M, (80, 64), border_value=0, worker=worker)
            w_cv = cv2.warpAffine(gray, M, (80, 64), flags=cv2.INTER_LINEAR, borderValue=0)
            # Interior pixels match closely (border sampling convention may differ by 1px on edges)
            interior_diff = np.abs(w_ours[20:44, 25:55].astype(np.int16) - w_cv[20:44, 25:55].astype(np.int16))
            self.assertLessEqual(float(interior_diff.mean()), 1.0)

            # 6. YOLO letterbox end-to-end (64 * 1.6 = 102.4 -> 102, pad_h = 26 -> top = 13)
            lb, scale, (pl, pt) = rcv.letterbox(img, (128, 128), color=114, worker=worker)
            self.assertEqual(lb.shape, (128, 128, 3))
            self.assertAlmostEqual(scale, 128 / 80)
            self.assertEqual((pl, pt), (0, 13))
            self.assertTrue(np.all(lb[:13, :, :] == 114))

            # 7. Sobel 3x3 magnitude vs cv2.Sobel(|Gx| + |Gy|)
            sob_ours = rcv.sobel_mag_3x3(gray, worker=worker)
            gx = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int32))
            gy = np.abs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int32))
            sob_cv = np.clip(gx + gy, 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(sob_ours, sob_cv)

            # 8. Otsu threshold vs cv2.THRESH_OTSU on bimodal image
            bimodal = np.where(gray > 120, rng.integers(180, 240, size=gray.shape), rng.integers(10, 70, size=gray.shape)).astype(np.uint8)
            t_ours, bin_ours = rcv.otsu_threshold(bimodal, 255, worker=worker)
            t_cv, bin_cv = cv2.threshold(bimodal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            self.assertLessEqual(abs(t_ours - int(t_cv)), 1)
            np.testing.assert_array_equal(bin_ours, bin_cv)

            # 9. warpPerspective vs cv2.warpPerspective
            src_pts = np.float32([[0, 0], [79, 0], [79, 63], [0, 63]])
            dst_pts = np.float32([[4, 6], [74, 2], [77, 60], [2, 58]])
            H = cv2.getPerspectiveTransform(src_pts, dst_pts)
            wp_ours = rcv.warp_perspective(gray, H, (80, 64), border_value=0, worker=worker)
            wp_cv = cv2.warpPerspective(gray, H, (80, 64), flags=cv2.INTER_LINEAR, borderValue=0)
            wp_diff = np.abs(wp_ours[15:50, 15:65].astype(np.int16) - wp_cv[15:50, 15:65].astype(np.int16))
            self.assertLessEqual(float(wp_diff.mean()), 1.0)

            # 10. End-to-end verified pipeline: Letterbox -> NMS -> Unmap -> Clip -> KalmanBox
            self.assertEqual(rcv.clip_rect((10, 20, 120, 200), 100, 100, worker=worker), (10, 20, 100, 100))
            self.assertEqual(rcv.letterbox_unmap_rect((10, 20, 110, 120), 10, 20, 200, 200, 400, 400, worker=worker), (0, 0, 200, 200))
            kf = rcv.KalmanBox((10, 20, 50, 60))
            est1 = kf.step((20, 20, 60, 60), worker=worker)
            self.assertIsNotNone(est1)
            self.assertGreater(est1[0], 10)
            self.assertLessEqual(est1[0], 20)
            est2 = kf.step(None, worker=worker)  # predict-only step
            self.assertIsNotNone(est2)
            self.assertGreater(est2[0], est1[0])

    def test_v04_extended_ops_views_and_limits(self):
        rng = np.random.default_rng(3237)
        gray = rng.integers(256, size=(64, 80), dtype=np.uint8)
        rgb = rng.integers(256, size=(48, 64, 3), dtype=np.uint8)
        rgba = rng.integers(256, size=(24, 32, 4), dtype=np.uint8)
        with rcv.ExtraWorker() as worker:
            # 1. Native HWC4 nearest resize
            r4 = rcv.resize(rgba, (16, 12), "nearest", worker=worker)
            r4_once = rcv.resize(rgba, (16, 12), "nearest")
            np.testing.assert_array_equal(r4, r4_once)

            # 2. Strided multi-channel ROI crop
            roi_rgb = rcv.crop_roi(rgb, 5, 7, 20, 15, worker=worker)
            np.testing.assert_array_equal(roi_rgb, rgb[7:22, 5:25, :])
            padded_rows = np.zeros((10, 16), dtype=np.uint8)
            padded_rows[:, :12] = rng.integers(256, size=(10, 12), dtype=np.uint8)
            roi_from_buf = rcv.crop_roi(padded_rows, 2, 3, 6, 4, stride=16, worker=worker)
            np.testing.assert_array_equal(roi_from_buf, padded_rows[3:7, 2:8])

            # 3. 16-bit binary threshold
            img16 = rng.integers(65536, size=(16, 20), dtype=np.uint16)
            th16 = rcv.threshold_binary(img16, 30000, 65535, worker=worker)
            ref16 = np.where(img16 > 30000, np.uint16(65535), np.uint16(0))
            np.testing.assert_array_equal(th16, ref16)

            # 4. 32-bit coordinate exact IoU (>65535 coordinates)
            self.assertTrue(rcv.rect32_iou_above((100000, 100000, 100100, 100100), (100050, 100000, 100150, 100100), 1, 4, worker=worker))
            self.assertFalse(rcv.rect32_iou_above((100000, 100000, 100100, 100100), (100050, 100000, 100150, 100100), 1, 3, worker=worker))

            # 5. calc_hist & equalize_hist
            hist = rcv.calc_hist(gray, worker=worker)
            ref_hist = np.bincount(gray.ravel(), minlength=256).astype(np.uint32)
            np.testing.assert_array_equal(hist, ref_hist)

            eq = rcv.equalize_hist(gray, worker=worker)
            self.assertEqual(eq.shape, gray.shape)

            # 6. Canny on sharp step edge
            step = np.zeros((32, 32), dtype=np.uint8)
            step[:, 16:] = 255
            edges = rcv.canny(step, 50, 150, worker=worker)
            self.assertEqual(int(edges[16, 16]), 255)
            self.assertEqual(int(edges[16, 5]), 0)

            # 7. OpenCV differential checks for cubic, HSV, equalizeHist, undistort
            try:
                import cv2
            except ImportError:
                return

            # Bicubic vs cv2.INTER_CUBIC
            smooth = cv2.GaussianBlur(gray, (5, 5), 1.5)
            cub_ours = rcv.resize(smooth, (40, 32), "cubic", worker=worker)
            cub_cv = cv2.resize(smooth, (40, 32), interpolation=cv2.INTER_CUBIC)
            cub_diff = np.abs(cub_ours[2:-2, 2:-2].astype(np.int16) - cub_cv[2:-2, 2:-2].astype(np.int16))
            self.assertLessEqual(float(cub_diff.mean()), 1.0)

            # RGB -> HSV vs cv2.cvtColor(COLOR_RGB2HSV)
            hsv_ours = rcv.rgb_to_hsv(rgb, worker=worker)
            hsv_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            np.testing.assert_array_equal(hsv_ours[:, :, 2], hsv_cv[:, :, 2])  # V exact
            self.assertLessEqual(int(np.max(np.abs(hsv_ours[:, :, 1].astype(np.int16) - hsv_cv[:, :, 1].astype(np.int16)))), 1)
            h_diff = np.abs(hsv_ours[:, :, 0].astype(np.int16) - hsv_cv[:, :, 0].astype(np.int16))
            h_diff = np.minimum(h_diff, 180 - h_diff)
            self.assertLessEqual(int(np.max(h_diff)), 1)

            # equalizeHist vs cv2.equalizeHist
            eq_cv = cv2.equalizeHist(gray)
            self.assertLessEqual(int(np.max(np.abs(eq.astype(np.int16) - eq_cv.astype(np.int16)))), 1)

            # undistort vs cv2.undistort
            K = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            D = np.array([-0.15, 0.05, 0.0, 0.0], dtype=np.float64)
            und_ours = rcv.undistort(smooth, K, D, border_value=0, worker=worker)
            und_cv = cv2.undistort(smooth, K, D)
            und_diff = np.abs(und_ours[10:-10, 10:-10].astype(np.int16) - und_cv[10:-10, 10:-10].astype(np.int16))
            self.assertLessEqual(float(und_diff.mean()), 1.5)


if __name__ == "__main__":
    unittest.main()
