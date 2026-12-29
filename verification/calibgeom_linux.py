"""Independent analytical fixtures for epipolar lines, intrinsics, RQ decomposition, similarity RANSAC and stereo rectification."""
import math
import numpy as np
import rattlecv as cv


def run():
    count = 0

    def check(got, want, tol=1e-11):
        nonlocal count
        np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
        count += 1

    # 1. compute_correspond_epilines: both image sides, unit normal, epipolar incidence, degenerate zero F
    F = np.array([[0.0, -0.001, 0.2], [0.002, 0.0, -0.3], [-0.1, 0.4, 1.0]], dtype=np.float64)
    pts = np.array([[10.0, 20.0], [50.0, -15.0]], dtype=np.float64)
    for side in (1, 2):
        lines = cv.compute_correspond_epilines(pts, side, F)
        assert lines.shape == (2, 3) and lines.dtype == np.float64
        M = F if side == 1 else F.T
        for i, (x, y) in enumerate(pts):
            raw = M @ np.array([x, y, 1.0])
            norm = math.hypot(raw[0], raw[1])
            check(lines[i], raw / norm)
            check(math.hypot(lines[i, 0], lines[i, 1]), 1.0)
    zero_lines = cv.compute_correspond_epilines(pts, 1, np.zeros((3, 3)))
    check(zero_lines, np.zeros((2, 3)))

    # 2. calibration_matrix_values: standard, physical aperture, degenerate fx=0
    K = np.array([[320.0, 0.0, 320.0], [0.0, 240.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fovx, fovy, focal, pp, aspect = cv.calibration_matrix_values(K, (640, 480))
    check([fovx, fovy, focal, pp[0], pp[1], aspect], [90.0, 90.0, 320.0, 320.0, 240.0, 0.75])
    _, _, focal_mm, _, _ = cv.calibration_matrix_values(K, (640, 480), aperture_width=6.4, aperture_height=4.8)
    check(focal_mm, 3.2)
    fovx0, fovy0, focal0, _, aspect0 = cv.calibration_matrix_values(np.zeros((3, 3)), (640, 480))
    check([fovx0, fovy0, focal0, aspect0], [0.0, 0.0, 0.0, 1.0])

    # 3. get_optimal_new_camera_matrix: default size, resized, alpha=0/1, non-mutation
    K_orig = K.copy()
    nk0, roi0 = cv.get_optimal_new_camera_matrix(K_orig, None, (640, 480), 0.0)
    check(K_orig, K)
    check(nk0, K)
    assert roi0 == (0, 0, 640, 480)
    count += 1
    nk1, roi1 = cv.get_optimal_new_camera_matrix(K_orig, None, (640, 480), 1.0, (320, 240))
    want_nk1 = np.array([[320.0 * 0.5 * 0.9, 0.0, 160.0], [0.0, 240.0 * 0.5 * 0.9, 120.0], [0.0, 0.0, 1.0]])
    check(nk1, want_nk1)
    assert roi1 == (0, 0, 320, 240)
    count += 1

    # 4. decompose_projection_matrix: exact recovery of K, R (SO(3)), and camera center t_h
    th = 0.4
    R_gt = np.array([[math.cos(th), -math.sin(th), 0.0],
                     [math.sin(th), math.cos(th), 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    K_gt = np.array([[500.0, 2.0, 320.0], [0.0, 480.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    C_gt = np.array([[1.5], [-2.0], [4.0]], dtype=np.float64)
    t_gt = -R_gt @ C_gt
    P = K_gt @ np.hstack([R_gt, t_gt])
    K_rec, R_rec, t_h = cv.decompose_projection_matrix(P)
    check(K_rec, K_gt, tol=1e-9)
    check(R_rec, R_gt, tol=1e-9)
    check(R_rec @ R_rec.T, np.eye(3), tol=1e-9)
    check(np.linalg.det(R_rec), 1.0, tol=1e-9)
    check(P @ t_h, np.zeros((3, 1)), tol=1e-9)
    check(t_h[:3] / t_h[3], C_gt, tol=1e-9)
    # Negative determinant branch: -P still yields det(R) == +1 and K[2,2] == 1
    K_neg, R_neg, t_neg = cv.decompose_projection_matrix(-P)
    check(np.linalg.det(R_neg), 1.0, tol=1e-9)
    check(K_neg[2, 2], 1.0, tol=1e-9)
    check((-P) @ t_neg, np.zeros((3, 1)), tol=1e-9)

    # 5. estimate_affine_partial_2d: exact 2-point fit, outlier rejection with 4-DOF structure, error on <2 pts
    s2 = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    # scale=2, rot=90 deg, tx=5, ty=-3 => [[0, -2, 5], [2, 0, -3]]
    M_gt = np.array([[0.0, -2.0, 5.0], [2.0, 0.0, -3.0]], dtype=np.float64)
    d2 = s2 @ M_gt[:, :2].T + M_gt[:, 2]
    M2, inl2 = cv.estimate_affine_partial_2d(s2, d2)
    check(M2, M_gt, tol=1e-10)
    assert inl2.dtype == np.uint8 and np.array_equal(inl2, [1, 1])
    count += 1
    s_all = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.], [5., 5.], [2., 8.]], dtype=np.float64)
    d_all = s_all @ M_gt[:, :2].T + M_gt[:, 2]
    d_all[-1] += np.array([100.0, -100.0])  # strong outlier
    M_r, inl_r = cv.estimate_affine_partial_2d(s_all, d_all, ransac_reproj_threshold=1.0, max_iters=200, seed=42)
    check(M_r, M_gt, tol=1e-10)
    check(M_r[0, 0], M_r[1, 1], tol=1e-12)
    check(M_r[0, 1], -M_r[1, 0], tol=1e-12)
    assert inl_r.dtype == np.uint8 and np.array_equal(inl_r, [1, 1, 1, 1, 1, 0])
    count += 1
    try:
        cv.estimate_affine_partial_2d([[0, 0]], [[0, 0]])
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for <2 points")

    # 6. stereo_rectify: general baseline + pure-z fallback baseline
    K1 = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    K2 = np.array([[620.0, 0.0, 310.0], [0.0, 620.0, 250.0], [0.0, 0.0, 1.0]])
    R1, R2, P1, P2, Q = cv.stereo_rectify(K1, None, K2, None, (640, 480), R_gt, [0.12, -0.05, 0.02])
    check(R1 @ R1.T, np.eye(3), tol=1e-12)
    check(R2 @ R2.T, np.eye(3), tol=1e-12)
    check(np.linalg.det(R1), 1.0, tol=1e-12)
    check(np.linalg.det(R2), 1.0, tol=1e-12)
    tx = math.sqrt(0.12**2 + 0.05**2 + 0.02**2)
    check(P1[0, 0], 610.0)
    check(P2[0, 3], -610.0 * tx)
    check(Q[3, 2], -1.0 / tx)
    # Pure-z baseline exercises the n2 <= 1e-12 fallback e2 = [0, 1, 0]
    R1z, _, _, _, Qz = cv.stereo_rectify(K1, None, K2, None, (640, 480), np.eye(3), [0.0, 0.0, 0.2])
    check(R1z[0], [0.0, 0.0, 1.0])
    check(R1z[1], [0.0, 1.0, 0.0])
    check(R1z[2], [-1.0, 0.0, 0.0])
    check(Qz[3, 2], -5.0)

    print("CALIBGEOM_LINUX", count)


if __name__ == "__main__":
    run()
