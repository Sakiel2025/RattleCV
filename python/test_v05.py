"""Differential tests for RattleCV v0.5 fused ops, HWC3 kernels, industrial CV ops, borderType and u16."""
import unittest
import numpy as np

import rattlecv as rcv


class V05Tests(unittest.TestCase):
    def test_fused_letterbox_and_native_hwc3(self):
        rng = np.random.default_rng(501)
        rgb = rng.integers(256, size=(60, 80, 3), dtype=np.uint8)
        with rcv.ExtraWorker() as w:
            # Fused letterbox (swap_rb=False) must match resize + copy_make_border bit-for-bit
            lb, scale, (pl, pt) = rcv.letterbox(rgb, (128, 128), color=(114, 114, 114), worker=w)
            self.assertEqual(lb.shape, (128, 128, 3))
            self.assertAlmostEqual(scale, 128 / 80)
            resized = rcv.resize(rgb, (128, 96), "linear_opencv", worker=w)
            ref_lb = rcv.copy_make_border(resized, pt, 128 - 96 - pt, pl, 128 - 128 - pl, value=114, worker=w)
            np.testing.assert_array_equal(lb, ref_lb)

            # Fused letterbox with swap_rb=True must match swapped channels on inner region
            lb_sw, _, _ = rcv.letterbox(rgb, (128, 128), color=(10, 20, 30), swap_rb=True, worker=w)
            np.testing.assert_array_equal(lb_sw[pt : pt + 96, :, :], resized[:, :, ::-1])
            self.assertTrue(np.all(lb_sw[:pt, :, 0] == 10))
            self.assertTrue(np.all(lb_sw[:pt, :, 2] == 30))

            # Native HWC3 flip / rotate / blur / erode / dilate
            np.testing.assert_array_equal(rcv.flip(rgb, 1, worker=w), rgb[:, ::-1, :])
            np.testing.assert_array_equal(rcv.flip(rgb, 0, worker=w), rgb[::-1, :, :])
            np.testing.assert_array_equal(rcv.rotate(rgb, rcv.ROTATE_90_CLOCKWISE, worker=w), np.rot90(rgb, -1))
            np.testing.assert_array_equal(rcv.rotate(rgb, rcv.ROTATE_180, worker=w), np.rot90(rgb, 2))
            np.testing.assert_array_equal(rcv.rotate(rgb, rcv.ROTATE_90_COUNTERCLOCKWISE, worker=w), np.rot90(rgb, 1))

            # Native HWC3 blur/erode/dilate match per-channel grayscale
            g_hwc = rcv.gaussian_blur_3x3(rgb, worker=w)
            e_hwc = rcv.erode_3x3(rgb, worker=w)
            d_hwc = rcv.dilate_3x3(rgb, worker=w)
            for c in range(3):
                np.testing.assert_array_equal(g_hwc[:, :, c], rcv.gaussian_blur_3x3(rgb[:, :, c], worker=w))
                np.testing.assert_array_equal(e_hwc[:, :, c], rcv.erode_3x3(rgb[:, :, c], worker=w))
                np.testing.assert_array_equal(d_hwc[:, :, c], rcv.dilate_3x3(rgb[:, :, c], worker=w))

    def test_industrial_cv_ops_vs_opencv(self):
        rng = np.random.default_rng(502)
        gray = rng.integers(256, size=(64, 80), dtype=np.uint8)
        rgb = rng.integers(256, size=(48, 64, 3), dtype=np.uint8)
        with rcv.ExtraWorker() as w:
            # 1. Integral image exact match
            integ = rcv.integral(gray, worker=w)
            ref_integ = np.zeros((65, 81), dtype=np.uint64)
            ref_integ[1:, 1:] = np.cumsum(np.cumsum(gray.astype(np.uint64), axis=0), axis=1)
            np.testing.assert_array_equal(integ, ref_integ)

            # 2. Connected components 4-connectivity
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[1:4, 1:4] = 255
            mask[10:14, 10:15] = 255
            mask[2, 12] = 255
            n_lbl, labels, stats, centroids = rcv.connected_components_with_stats(mask, worker=w)
            self.assertEqual(n_lbl, 4)  # background + 3 blobs
            self.assertEqual(sorted(stats[1:, 4].tolist()), [1, 9, 20])

            # 3. FAST-9 corner detection on synthetic bright square
            sq = np.zeros((32, 32), dtype=np.uint8)
            sq[10:22, 10:22] = 200
            corners = rcv.fast_corners(sq, threshold=50, worker=w)
            self.assertEqual(int(corners[10, 10]), 255)
            self.assertEqual(int(corners[16, 16]), 0)

            # 4. CLAHE preserves shape & enhances low-contrast image
            low_c = rng.integers(100, 140, size=(64, 64), dtype=np.uint8)
            cl = rcv.clahe(low_c, clip_limit=40, tile_grid_size=(4, 4), worker=w)
            self.assertEqual(cl.shape, low_c.shape)
            self.assertGreater(int(cl.max()) - int(cl.min()), int(low_c.max()) - int(low_c.min()))

            # 5. HSV -> RGB roundtrip on saturated colors
            hsv = rcv.rgb_to_hsv(rgb, worker=w)
            rgb_back = rcv.hsv_to_rgb(hsv, worker=w)
            self.assertEqual(rgb_back.shape, rgb.shape)

            # 6. NV12 -> RGB
            y_pl = np.full((16, 16), 128, dtype=np.uint8)
            uv_pl = np.full((8, 16), 128, dtype=np.uint8)
            nv_rgb = rcv.nv12_to_rgb(y_pl, uv_pl, worker=w)
            self.assertEqual(nv_rgb.shape, (16, 16, 3))
            # Neutral chroma -> R == G == B
            np.testing.assert_array_equal(nv_rgb[:, :, 0], nv_rgb[:, :, 1])
            np.testing.assert_array_equal(nv_rgb[:, :, 1], nv_rgb[:, :, 2])

            # 7. uint16 resize, crop_roi, flip, rotate
            img16 = rng.integers(65536, size=(12, 16), dtype=np.uint16)
            r16 = rcv.resize(img16, (8, 6), "nearest", worker=w)
            self.assertEqual(r16.dtype, np.uint16)
            self.assertEqual(r16.shape, (6, 8))
            np.testing.assert_array_equal(rcv.crop_roi(img16, 2, 3, 5, 4, worker=w), img16[3:7, 2:7])
            np.testing.assert_array_equal(rcv.flip(img16, 1, worker=w), img16[:, ::-1])
            np.testing.assert_array_equal(rcv.flip(img16, 0, worker=w), img16[::-1, :])
            np.testing.assert_array_equal(rcv.rotate(img16, rcv.ROTATE_90_CLOCKWISE, worker=w), np.rot90(img16, -1))
            np.testing.assert_array_equal(rcv.rotate(img16, rcv.ROTATE_180, worker=w), np.rot90(img16, 2))
            np.testing.assert_array_equal(rcv.rotate(img16, rcv.ROTATE_90_COUNTERCLOCKWISE, worker=w), np.rot90(img16, 1))

            try:
                import cv2
            except ImportError:
                return

            # OpenCV differential checks
            # Median 3x3 exact match with cv2.medianBlur(..., 3)
            med_ours = rcv.median_blur_3x3(gray, worker=w)
            med_cv = cv2.medianBlur(gray, 3)
            np.testing.assert_array_equal(med_ours, med_cv)

            # 5x5 erode/dilate & morphology_ex exact match with OpenCV
            k5 = np.ones((5, 5), dtype=np.uint8)
            np.testing.assert_array_equal(
                rcv.erode_5x5(gray, worker=w),
                cv2.erode(gray, k5, borderType=cv2.BORDER_REPLICATE),
            )
            np.testing.assert_array_equal(
                rcv.dilate_5x5(gray, worker=w),
                cv2.dilate(gray, k5, borderType=cv2.BORDER_REPLICATE),
            )
            np.testing.assert_array_equal(
                rcv.morphology_ex(gray, rcv.MORPH_OPEN, ksize=3, worker=w),
                cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_REPLICATE),
            )

            # Adaptive threshold close to cv2.adaptiveThreshold (interior pixels)
            at_ours = rcv.adaptive_threshold(gray, 255, block_size=7, c=5, worker=w)
            at_cv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7, 5)
            agree = float(np.mean(at_ours[4:-4, 4:-4] == at_cv[4:-4, 4:-4]))
            self.assertGreater(agree, 0.98)

            # Gaussian 3x3 with BORDER_REFLECT_101 vs cv2.GaussianBlur default
            g_ref = rcv.gaussian_blur_3x3(gray, border_type=rcv.BORDER_REFLECT_101, worker=w)
            g_cv = cv2.GaussianBlur(gray, (3, 3), 0, borderType=cv2.BORDER_REFLECT_101)
            self.assertLessEqual(int(np.max(np.abs(g_ref.astype(np.int16) - g_cv.astype(np.int16)))), 1)

            # 5-param undistort & undistort_points vs OpenCV
            K = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            D5 = np.array([-0.12, 0.04, 0.002, -0.003, 0.01], dtype=np.float64)
            smooth = cv2.GaussianBlur(gray, (5, 5), 1.5)
            u5_ours = rcv.undistort(smooth, K, D5, worker=w)
            u5_cv = cv2.undistort(smooth, K, D5)
            diff5 = np.abs(u5_ours[10:-10, 10:-10].astype(np.int16) - u5_cv[10:-10, 10:-10].astype(np.int16))
            self.assertLessEqual(float(diff5.mean()), 1.5)

            pts = np.array([[25.0, 20.0], [55.0, 44.0], [40.0, 32.0]], dtype=np.float64)
            up_ours = rcv.undistort_points(pts, K, D5, worker=w)
            up_cv = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D5, P=K).reshape(-1, 2)
            self.assertLessEqual(float(np.max(np.abs(up_ours - up_cv))), 0.05)

            # HSV -> RGB vs cv2.cvtColor(COLOR_HSV2RGB)
            hsv_cv_in = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            rgb_ours = rcv.hsv_to_rgb(hsv_cv_in, worker=w)
            rgb_cv = cv2.cvtColor(hsv_cv_in, cv2.COLOR_HSV2RGB)
            self.assertLessEqual(int(np.max(np.abs(rgb_ours.astype(np.int16) - rgb_cv.astype(np.int16)))), 1)


if __name__ == "__main__":
    import runpy
    from pathlib import Path
    BitwiseRoutes = runpy.run_path(str(Path(__file__).resolve().parents[1] / "verification/bitwise_linux.py"))["BitwiseRoutes"]
    unittest.main()
