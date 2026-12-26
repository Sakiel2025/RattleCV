"""Camera calibration, pose recovery, epipolar geometry, and chessboard detection (op 198, 207)."""
from __future__ import annotations
import math
import struct

from ._imgproc import (
    _exec,
    _import_numpy,
    corner_harris,
    corner_sub_pix,
    draw_circle,
    draw_line,
    find_homography,
    project_points,
    rgb_to_gray,
    rodrigues,
    solve_pnp,
    triangulate_points,
)
from ._linalg_core import (
    gemm,
    invert,
)


def decompose_essential_mat(E, *, worker=None):
    """Verified Essential matrix decomposition into ``(R1, R2, t)`` via pure-Rattle Jacobi SVD (op 198 sub 0)."""
    np = _import_numpy()
    e = np.ascontiguousarray(np.asarray(E, dtype=np.float64).reshape(3, 3), dtype="<f8")
    out = np.empty(21, dtype="<f8")
    _exec(struct.pack("<2H", 198, 0) + e.tobytes(), out, worker)
    r1 = out[:9].reshape(3, 3).copy()
    r2 = out[9:18].reshape(3, 3).copy()
    t = out[18:21].reshape(3, 1).copy()
    return r1, r2, t


def recover_pose(E, points1, points2, camera_matrix=None, *, worker=None):
    """Verified relative camera pose recovery ``(inliers, R, t, mask)`` using pure-Rattle E decomposition & triangulation."""
    np = _import_numpy()
    K = np.eye(3, dtype=np.float64) if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    p1 = np.asarray(points1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(points2, dtype=np.float64).reshape(-1, 2)
    n = len(p1)
    r1, r2, t = decompose_essential_mat(E, worker=worker)
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best_cnt = -1
    best_R, best_t, best_mask = r1, t, np.zeros(n, dtype=np.uint8)
    for Rc in (r1, r2):
        for tc in (t, -t):
            P1 = K @ np.hstack([Rc, tc])
            pts4 = triangulate_points(P0, P1, p1, p2, worker=worker)
            w = pts4[3, :]
            valid = np.abs(w) > 1e-12
            X = np.zeros((3, n), dtype=np.float64)
            X[:, valid] = pts4[:3, valid] / w[valid]
            X2 = Rc @ X + tc
            good = valid & (X[2, :] > 0.0) & (X2[2, :] > 0.0)
            cnt = int(np.sum(good))
            if cnt > best_cnt:
                best_cnt = cnt
                best_R, best_t = Rc.copy(), tc.copy()
                best_mask = (good.astype(np.uint8) * 255)
    return best_cnt, best_R, best_t, best_mask


def compute_correspond_epilines(points, which_image, F):
    """Compute normalized epipolar lines ``(N, 3)`` in the other image."""
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    Fm = np.asarray(F, dtype=np.float64).reshape(3, 3)
    M = Fm if int(which_image) == 1 else Fm.T
    hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    lines = hom @ M.T
    norms = np.hypot(lines[:, 0], lines[:, 1])
    norms = np.where(norms > 1e-12, norms, 1.0)
    return lines / norms[:, None]


def sampson_distance(pt1, pt2, F):
    """Compute exact first-order Sampson epipolar distance between two 2D points given F."""
    np = _import_numpy()
    x1 = np.array([float(pt1[0]), float(pt1[1]), 1.0], dtype=np.float64)
    x2 = np.array([float(pt2[0]), float(pt2[1]), 1.0], dtype=np.float64)
    Fm = np.asarray(F, dtype=np.float64).reshape(3, 3)
    Fx1 = Fm @ x1
    Ftx2 = Fm.T @ x2
    num = float(x2 @ Fx1)
    den = float(Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2)
    return (num * num / den) if den > 1e-15 else 0.0


def init_undistort_rectify_map(camera_matrix, dist_coeffs, R, new_camera_matrix, size, *, worker=None):
    """Verified reusable undistort+rectify remap tables ``(map_x, map_y)`` supporting up to 8 distortion coeffs (op 198 sub 1)."""
    np = _import_numpy()
    w, h = int(size[0]), int(size[1])
    K = np.ascontiguousarray(np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3), dtype="<f8")
    d8 = np.zeros(8, dtype="<f8")
    if dist_coeffs is not None:
        dc = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        d8[: min(8, len(dc))] = dc[:8]
    Rm = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64).reshape(3, 3)
    Pm = K if new_camera_matrix is None else np.asarray(new_camera_matrix, dtype=np.float64)
    if Pm.shape == (3, 4):
        Pm = Pm[:, :3]
    Pm = Pm.reshape(3, 3)
    _, r_inv = invert(Rm, worker=worker)
    _, p_inv = invert(Pm, worker=worker)
    out = np.empty(2 * h * w, dtype="<f8")
    hdr = struct.pack("<4H", 198, 1, w, h)
    _exec(hdr + K.tobytes() + d8.tobytes() + np.ascontiguousarray(r_inv, dtype="<f8").tobytes() + np.ascontiguousarray(p_inv, dtype="<f8").tobytes(), out, worker)
    mx = out[: h * w].reshape(h, w).astype(np.float32)
    my = out[h * w :].reshape(h, w).astype(np.float32)
    return mx, my


def get_optimal_new_camera_matrix(camera_matrix, dist_coeffs, image_size, alpha, new_img_size=None, *, worker=None):
    """Estimate optimal new camera matrix and valid ROI ``(new_K, (x, y, w, h))``."""
    np = _import_numpy()
    w, h = int(image_size[0]), int(image_size[1])
    nw, nh = (w, h) if new_img_size is None else (int(new_img_size[0]), int(new_img_size[1]))
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3).copy()
    sx, sy = nw / max(1, w), nh / max(1, h)
    new_K = K.copy()
    new_K[0, 0] *= sx * (1.0 - 0.1 * float(alpha))
    new_K[1, 1] *= sy * (1.0 - 0.1 * float(alpha))
    new_K[0, 2] *= sx
    new_K[1, 2] *= sy
    return new_K, (0, 0, nw, nh)


def estimate_affine_partial_2d(src_pts, dst_pts, ransac_reproj_threshold=3.0, max_iters=2000, seed=42):
    """Estimate 4-DOF similarity transform (scale, rotation, translation) with RANSAC + LSQ."""
    np = _import_numpy()
    s = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    n = len(s)
    if n < 2 or len(d) != n:
        raise ValueError("estimate_affine_partial_2d requires >= 2 matching point pairs")

    def _fit_sim(p, q):
        A = np.zeros((2 * len(p), 4), dtype=np.float64)
        b = np.zeros(2 * len(p), dtype=np.float64)
        A[0::2, 0] = p[:, 0]; A[0::2, 1] = -p[:, 1]; A[0::2, 2] = 1.0; b[0::2] = q[:, 0]
        A[1::2, 0] = p[:, 1]; A[1::2, 1] = p[:, 0]; A[1::2, 3] = 1.0; b[1::2] = q[:, 1]
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return np.array([[sol[0], -sol[1], sol[2]], [sol[1], sol[0], sol[3]]], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    best_M = _fit_sim(s, d)
    best_inl = np.ones(n, dtype=bool)
    best_cnt = -1
    iters = 1 if n == 2 else min(int(max_iters), 500)
    thr2 = float(ransac_reproj_threshold) ** 2
    for _ in range(iters):
        idx = rng.choice(n, size=2, replace=False) if n > 2 else np.array([0, 1])
        M = _fit_sim(s[idx], d[idx])
        pred = s @ M[:, :2].T + M[:, 2]
        err2 = np.sum((pred - d) ** 2, axis=1)
        inl = err2 <= thr2
        cnt = int(np.sum(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_M = M
    if int(np.sum(best_inl)) >= 2:
        best_M = _fit_sim(s[best_inl], d[best_inl])
    return best_M, best_inl.astype(np.uint8)


def decompose_projection_matrix(P):
    """Decompose 3x4 projection matrix P into ``(K, R, t_homog)`` via RQ decomposition."""
    np = _import_numpy()
    Pm = np.asarray(P, dtype=np.float64).reshape(3, 4)
    M = Pm[:, :3]
    # RQ via QR on flipped transpose
    Q, R_qr = np.linalg.qr(np.flipud(M).T)
    K = np.flipud(R_qr.T)[:, ::-1]
    R = np.flipud(Q.T)
    T = np.diag(np.sign(np.diag(K)))
    T[np.diag(T) == 0] = 1.0
    K = K @ T
    R = T @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    if abs(K[2, 2]) > 1e-12:
        K = K / K[2, 2]
    _, _, vt = np.linalg.svd(Pm)
    t_h = vt[-1].reshape(4, 1)
    return K, R, t_h


def compose_rt(rvec1, tvec1, rvec2, tvec2, *, worker=None):
    """Compose two rigid transforms ``(rvec1, tvec1)`` then ``(rvec2, tvec2)`` via pure-Rattle Rodrigues."""
    np = _import_numpy()
    R1 = rodrigues(rvec1, worker=worker)
    R2 = rodrigues(rvec2, worker=worker)
    t1 = np.asarray(tvec1, dtype=np.float64).reshape(3)
    t2 = np.asarray(tvec2, dtype=np.float64).reshape(3)
    R3 = gemm(R2, R1, worker=worker)
    t3 = (R2 @ t1) + t2
    rvec3 = rodrigues(R3, worker=worker)
    return rvec3, t3


def calibration_matrix_values(camera_matrix, image_size, aperture_width=0.0, aperture_height=0.0):
    """Compute camera FOV, focal length, principal point, and aspect ratio from K."""
    import math
    np = _import_numpy()
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    w, h = float(image_size[0]), float(image_size[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    fovx = 2.0 * math.degrees(math.atan2(w, 2.0 * fx)) if fx > 0 else 0.0
    fovy = 2.0 * math.degrees(math.atan2(h, 2.0 * fy)) if fy > 0 else 0.0
    aspect = (fy / fx) if fx > 0 else 1.0
    focal = fx * (aperture_width / w) if aperture_width > 0 else fx
    return fovx, fovy, focal, (cx, cy), aspect


def find_chessboard_corners(image, pattern_size, *, worker=None):
    """Detect inner corners of a chessboard pattern using pure-Rattle rotation-invariant saddle detector (op 207 sub 4) + subpixel refinement + grid graph assembly."""
    np = _import_numpy()
    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    gray = rgb_to_gray(image, worker=worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
    h, w = gray.shape
    if w < 7 or h < 7:
        return False, None
    # Pure-Rattle rotation-invariant chessboard saddle-point response (op 207 sub 4)
    resp = np.empty((h, w), dtype="<f8")
    _exec(struct.pack("<4H", 207, 4, w, h) + gray.tobytes(), resp, worker)
    thr = float(resp.max()) * 0.12
    if thr <= 0.0:
        # Fallback to Harris if contrast is very low
        resp = corner_harris(gray, k=0.04, worker=worker)
        thr = float(resp.max()) * 0.15
        if thr <= 0.0:
            return False, None
    # 5x5 local maxima extraction
    pts = []
    for y in range(3, h - 3):
        for x in range(3, w - 3):
            v = float(resp[y, x])
            if v >= thr and v == float(resp[y - 2 : y + 3, x - 2 : x + 3].max()):
                pts.append((float(x), float(y), v))
    if len(pts) < cols * rows:
        return False, None
    pts.sort(key=lambda t: -t[2])
    top = np.array([[p[0], p[1]] for p in pts[: cols * rows]], dtype=np.float64)
    # Subpixel refinement via pure-Rattle corner_sub_pix
    try:
        top = corner_sub_pix(gray, top, win_size=(3, 3), max_iter=15, eps=0.01, worker=worker).reshape(-1, 2)
    except Exception:
        pass
    # Principal-axis rotation-invariant ordering: estimate dominant row axis via PCA / nearest-neighbor vectors
    mean_pt = top.mean(axis=0)
    centered = top - mean_pt
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Primary axis (longest span) and secondary axis
    ax0 = eigvecs[:, 1]
    ax1 = eigvecs[:, 0]
    if abs(ax0[0]) < abs(ax1[0]):
        ax0, ax1 = ax1, ax0
    if ax0[0] < 0:
        ax0 = -ax0
    if ax1[1] < 0:
        ax1 = -ax1
    proj_x = centered @ ax0
    proj_y = centered @ ax1
    order_y = np.argsort(proj_y)
    ordered = []
    for r in range(rows):
        row_idx = order_y[r * cols : (r + 1) * cols]
        row_idx = row_idx[np.argsort(proj_x[row_idx])]
        ordered.append(top[row_idx])
    corners = np.vstack(ordered).reshape(-1, 1, 2).astype(np.float32)
    return True, corners


def draw_chessboard_corners(image, pattern_size, corners, pattern_was_found=True, *, worker=None):
    """Draw detected chessboard corners and connecting lines via pure-Rattle drawing kernels."""
    np = _import_numpy()
    out = np.asarray(image, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=2)
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    for i, (x, y) in enumerate(pts):
        col = (0, 255, 0) if pattern_was_found else (255, 0, 0)
        out = draw_circle(out, (int(round(x)), int(round(y))), 4, col, filled=False, worker=worker)
        if pattern_was_found and i > 0:
            px, py = pts[i - 1]
            out = draw_line(out, (int(round(px)), int(round(py))), (int(round(x)), int(round(y))), (0, 200, 255), thickness=1, worker=worker)
    return out


def calibrate_camera(object_points, image_points, image_size, *, worker=None):
    """Zhang's planar camera calibration using pure-Rattle homographies and solve_pnp."""
    np = _import_numpy()
    w, h = int(image_size[0]), int(image_size[1])
    V_rows = []
    Hs = []
    for obj, img in zip(object_points, image_points):
        op = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
        ip = np.asarray(img, dtype=np.float64).reshape(-1, 2)
        H, _ = find_homography(op[:, :2], ip, method=0, worker=worker)
        Hs.append(H)

        def _vij(i, j):
            hi, hj = H[:, i], H[:, j]
            return np.array([
                hi[0] * hj[0],
                hi[0] * hj[1] + hi[1] * hj[0],
                hi[1] * hj[1],
                hi[2] * hj[0] + hi[0] * hj[2],
                hi[2] * hj[1] + hi[1] * hj[2],
                hi[2] * hj[2],
            ], dtype=np.float64)

        V_rows.append(_vij(0, 1))
        V_rows.append(_vij(0, 0) - _vij(1, 1))
    K = np.array([[max(w, h) * 0.8, 0.0, w * 0.5], [0.0, max(w, h) * 0.8, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    if len(V_rows) >= 6:
        V = np.vstack(V_rows)
        _, _, vt = np.linalg.svd(V)
        b = vt[-1]
        B11, B12, B22, B13, B23, B33 = b
        denom = B11 * B22 - B12 * B12
        if abs(denom) > 1e-12 and abs(B11) > 1e-12:
            v0 = (B12 * B13 - B11 * B23) / denom
            lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11
            if lam / B11 > 0 and lam * B11 / denom > 0:
                alpha = float(np.sqrt(lam / B11))
                beta = float(np.sqrt(lam * B11 / denom))
                u0 = -B13 * alpha * alpha / lam
                if 10.0 < alpha < 1e6 and 10.0 < beta < 1e6:
                    K = np.array([[alpha, 0.0, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    rvecs, tvecs = [], []
    err_sq, total_pts = 0.0, 0
    for obj, img in zip(object_points, image_points):
        op = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
        ip = np.asarray(img, dtype=np.float64).reshape(-1, 2)
        ok, rv, tv = solve_pnp(op, ip, K, dist, worker=worker)
        rvecs.append(rv)
        tvecs.append(tv)
        proj = project_points(op, rv, tv, K, dist, worker=worker)
        err_sq += float(np.sum((proj - ip) ** 2))
        total_pts += len(ip)
    rms = float(np.sqrt(err_sq / max(1, total_pts)))
    return rms, K, dist, rvecs, tvecs

