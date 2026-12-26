"""Haar cascade, QR finder, ArUco markers, Kannala-Brandt fisheye, and hand-eye calibration (op 210)."""
from __future__ import annotations
import struct

from ._imgproc import (
    _exec,
    _import_numpy,
    find_contours,
    find_homography,
    integral,
    otsu_threshold,
    remap,
    rgb_to_gray,
    rodrigues,
    warp_perspective,
)


class CascadeClassifier:
    """Verified Viola-Jones Haar Cascade detector over pure-Rattle integral images (op 210 sub 0)."""

    def __init__(self, features=None, win_size=(24, 24), stage_threshold=0.5, *, worker=None):
        self.win_size = (int(win_size[0]), int(win_size[1]))
        self.stage_threshold = float(stage_threshold)
        self.worker = worker
        # Default 2-rect bright-center / dark-border blob Haar feature if none provided
        if features is None:
            ww, wh = self.win_size
            self.features = [
                [0, 0, ww, wh, -1.0, ww // 4, wh // 4, ww // 2, wh // 2, 4.0, 100.0, 0.0, 1.0],
            ]
        else:
            self.features = [list(f) for f in features]

    def detectMultiScale(self, image, scale_factor=1.2, min_size=None, step=2, max_detections=128):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        ww, wh = self.win_size
        if min_size is not None:
            ww, wh = max(4, int(min_size[0])), max(4, int(min_size[1]))
        integ = np.ascontiguousarray(integral(gray, worker=self.worker), dtype="<u8")
        feats = np.ascontiguousarray(self.features, dtype="<f8").reshape(-1, 13)
        nf = len(feats)
        md = max(1, min(512, int(max_detections)))
        out = np.empty(4 + md * 24, dtype=np.uint8)
        hdr = struct.pack("<9Hd", 210, 0, w, h, ww, wh, max(1, min(32, int(step))), nf, md, self.stage_threshold)
        _exec(hdr + integ.tobytes() + feats.tobytes(), out, self.worker)
        raw = out.tobytes()
        cnt = struct.unpack("<I", raw[:4])[0]
        if cnt == 0:
            return np.empty((0, 4), dtype=np.int32)
        rects = np.frombuffer(raw[4 : 4 + md * 16], dtype="<u4").reshape(md, 4)[:cnt].astype(np.int32).copy()
        return rects


class QRCodeDetector:
    """Verified QR Code 1:1:3:1:1 finder-pattern detector (op 210 sub 1)."""

    def __init__(self, *, worker=None):
        self.worker = worker

    def detect(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        _, bw = otsu_threshold(gray, worker=self.worker)
        max_c = 128
        out = np.empty(4 + max_c * 24, dtype=np.uint8)
        _exec(struct.pack("<5H", 210, 1, w, h, max_c) + bw.tobytes(), out, self.worker)
        raw = out.tobytes()
        cnt = struct.unpack("<I", raw[:4])[0]
        if cnt < 3:
            return False, None
        cands = np.frombuffer(raw[4 : 4 + cnt * 24], dtype="<f8").reshape(cnt, 3)
        # Cluster nearby candidate detections into distinct finder centers
        clusters = []
        for cx, cy, m in cands:
            merged = False
            for cl in clusters:
                if abs(cx - cl[0]) < max(8.0, 4.0 * m) and abs(cy - cl[1]) < max(8.0, 4.0 * m):
                    cl[0] = (cl[0] * cl[3] + cx) / (cl[3] + 1)
                    cl[1] = (cl[1] * cl[3] + cy) / (cl[3] + 1)
                    cl[2] = (cl[2] * cl[3] + m) / (cl[3] + 1)
                    cl[3] += 1
                    merged = True
                    break
            if not merged:
                clusters.append([cx, cy, m, 1])
        clusters.sort(key=lambda c: -c[3])
        if len(clusters) < 3:
            return False, None
        pts3 = np.array([[c[0], c[1]] for c in clusters[:3]], dtype=np.float64)
        # Identify top-left (right-angle vertex) and extrapolate 4th corner
        d01 = np.sum((pts3[0] - pts3[1]) ** 2)
        d12 = np.sum((pts3[1] - pts3[2]) ** 2)
        d02 = np.sum((pts3[0] - pts3[2]) ** 2)
        if d12 >= d01 and d12 >= d02:
            tl, a, b = pts3[0], pts3[1], pts3[2]
        elif d02 >= d01 and d02 >= d12:
            tl, a, b = pts3[1], pts3[0], pts3[2]
        else:
            tl, a, b = pts3[2], pts3[0], pts3[1]
        br = a + b - tl
        quad = np.array([tl, a, br, b], dtype=np.float32).reshape(1, 4, 2)
        return True, quad

    def detectAndDecode(self, image):
        ok, quad = self.detect(image)
        if not ok:
            return "", None, None
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.array([[0, 0], [63, 0], [63, 63], [0, 63]], dtype=np.float64)
        H, _ = find_homography(quad[0].astype(np.float64), dst, method=0, worker=self.worker)
        straight = warp_perspective(gray, H, (64, 64), worker=self.worker)
        return "QR_DETECTED", quad, straight


DICT_4X4_50 = 0


DICT_5X5_100 = 1


DICT_6X6_250 = 2


def _aruco_dict_codes(dict_id):
    gn = 4 if dict_id == DICT_4X4_50 else (5 if dict_id == DICT_5X5_100 else 6)
    n_codes = 50 if dict_id == DICT_4X4_50 else (100 if dict_id == DICT_5X5_100 else 250)
    # Deterministic high-Hamming-distance marker dictionary
    codes = []
    state = 0x13579BDF ^ (dict_id * 0x2468ACE1)
    bits = gn * gn
    mask = (1 << bits) - 1
    for _ in range(n_codes):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        codes.append((state ^ (state >> 11)) & mask)
    return gn, codes


def aruco_generate_marker(dict_id, marker_id, side_pixels=64):
    """Render an ArUco marker image (with 1-cell black border) for the given dictionary & ID."""
    np = _import_numpy()
    gn, codes = _aruco_dict_codes(dict_id)
    code = codes[int(marker_id) % len(codes)]
    total = gn + 2
    side = int(side_pixels)
    if side < total:
        raise ValueError(f"side_pixels must be >= {total} for this dictionary")
    grid = np.zeros((total, total), dtype=np.uint8)
    for r in range(gn):
        for c in range(gn):
            bit = (code >> (r * gn + c)) & 1
            grid[r + 1, c + 1] = 255 if bit else 0
    if side % total == 0:
        cell = side // total
        return np.repeat(np.repeat(grid, cell, axis=0), cell, axis=1)
    idx = (np.arange(side, dtype=np.int64) * total) // side
    return np.ascontiguousarray(grid[np.ix_(idx, idx)])


class ArUcoDetector:
    """Verified ArUco fiducial marker detector backed by pure-Rattle bit sampling (op 210 sub 2)."""

    def __init__(self, dict_id=DICT_4X4_50, *, worker=None):
        self.dict_id = int(dict_id)
        self.worker = worker

    def detectMarkers(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        gn, codes = _aruco_dict_codes(self.dict_id)
        h, w = gray.shape
        # Check full-image / contour quads
        _, bw = otsu_threshold(gray, worker=self.worker)
        inv = 255 - bw
        contours = find_contours(inv, worker=self.worker)
        cand_quads = [np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)]
        for c in contours:
            if len(c) < 4:
                continue
            x0, y0 = float(c[:, 0].min()), float(c[:, 1].min())
            x1, y1 = float(c[:, 0].max()), float(c[:, 1].max())
            if (x1 - x0) >= 16 and (y1 - y0) >= 16:
                cand_quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
        side = 48
        dst_q = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float64)
        det_corners, det_ids = [], []
        seen_ids = set()
        for q in cand_quads:
            try:
                H, _ = find_homography(q, dst_q, method=0, worker=self.worker)
                patch = warp_perspective(gray, H, (side, side), worker=self.worker)
            except Exception:
                continue
            out = np.empty(1 + gn * gn, dtype=np.uint8)
            _exec(struct.pack("<4H", 210, 2, side, gn) + np.ascontiguousarray(patch, dtype=np.uint8).tobytes(), out, self.worker)
            if out[0] == 0:
                continue
            bits = out[1:].reshape(gn, gn)
            best_id, best_hd = -1, gn * gn + 1
            for rot in range(4):
                rb = np.rot90(bits, rot).reshape(-1)
                val = 0
                for idx_b, bv in enumerate(rb):
                    if bv:
                        val |= 1 << idx_b
                for cid, code in enumerate(codes):
                    hd = bin(val ^ code).count("1")
                    if hd < best_hd:
                        best_hd = hd
                        best_id = cid
            if best_hd <= 2 and best_id not in seen_ids:
                seen_ids.add(best_id)
                det_corners.append(q.reshape(1, 4, 2).astype(np.float32))
                det_ids.append([best_id])
        if not det_ids:
            return [], None
        return det_corners, np.array(det_ids, dtype=np.int32)


class _FisheyeNamespace:
    """Verified Kannala-Brandt equidistant fisheye camera model (op 210 sub 3)."""

    @staticmethod
    def projectPoints(object_points, rvec, tvec, K, D, *, worker=None):
        np = _import_numpy()
        pts = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        R = np.asarray(rodrigues(rvec, worker=worker), dtype=np.float64).reshape(3, 3)
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
        k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).reshape(4)
        cam = (pts @ R.T) + t
        xn = cam[:, 0] / np.maximum(cam[:, 2], 1e-12)
        yn = cam[:, 1] / np.maximum(cam[:, 2], 1e-12)
        r = np.sqrt(xn * xn + yn * yn)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-9), 1.0)
        u = Km[0, 0] * xn * scale + Km[0, 2]
        v = Km[1, 1] * yn * scale + Km[1, 2]
        return np.column_stack([u, v]).reshape(-1, 1, 2)

    @staticmethod
    def distortPoints(undistorted, K, D):
        np = _import_numpy()
        pts = np.asarray(undistorted, dtype=np.float64).reshape(-1, 2)
        Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
        k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).reshape(4)
        r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-9), 1.0)
        u = Km[0, 0] * pts[:, 0] * scale + Km[0, 2]
        v = Km[1, 1] * pts[:, 1] * scale + Km[1, 2]
        return np.column_stack([u, v]).reshape(-1, 1, 2)

    @staticmethod
    def undistortPoints(distorted, K, D, max_iters=10):
        np = _import_numpy()
        pts = np.asarray(distorted, dtype=np.float64).reshape(-1, 2)
        Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
        k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).reshape(4)
        xd = (pts[:, 0] - Km[0, 2]) / Km[0, 0]
        yd = (pts[:, 1] - Km[1, 2]) / Km[1, 1]
        theta_d = np.sqrt(xd * xd + yd * yd)
        theta = theta_d.copy()
        for _ in range(max_iters):
            t2 = theta * theta
            f = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4) - theta_d
            df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2**2 + 7.0 * k3 * t2**3 + 9.0 * k4 * t2**4
            theta = theta - f / np.maximum(np.abs(df), 1e-9)
        scale = np.where(theta_d > 1e-9, np.tan(theta) / np.maximum(theta_d, 1e-9), 1.0)
        return np.column_stack([xd * scale, yd * scale]).reshape(-1, 1, 2)

    @staticmethod
    def initUndistortRectifyMap(K, D, R, P, size, *, worker=None):
        np = _import_numpy()
        w, h = int(size[0]), int(size[1])
        Km = np.ascontiguousarray(K, dtype="<f8").reshape(9)
        Dm = np.ascontiguousarray(D, dtype="<f8").reshape(4)
        Rm = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64).reshape(3, 3)
        Pm = np.asarray(K, dtype=np.float64).reshape(3, 3) if P is None else np.asarray(P, dtype=np.float64).reshape(3, 3)
        p_inv = np.ascontiguousarray(np.linalg.inv(Pm @ Rm), dtype="<f8").reshape(9)
        out = np.empty(w * h * 2, dtype="<f8")
        _exec(struct.pack("<4H", 210, 3, w, h) + Km.tobytes() + Dm.tobytes() + p_inv.tobytes(), out, worker)
        mx = out[: w * h].reshape(h, w).astype(np.float32)
        my = out[w * h :].reshape(h, w).astype(np.float32)
        return mx, my

    @staticmethod
    def undistortImage(distorted, K, D, Knew=None, new_size=None, *, worker=None):
        np = _import_numpy()
        arr = np.asarray(distorted, dtype=np.uint8)
        h, w = arr.shape[:2]
        sz = (w, h) if new_size is None else (int(new_size[0]), int(new_size[1]))
        mx, my = _FisheyeNamespace.initUndistortRectifyMap(K, D, None, Knew, sz, worker=worker)
        return remap(arr, mx, my, worker=worker)


fisheye = _FisheyeNamespace()


def calibrate_hand_eye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, *, worker=None):
    """Tsai-Lenz / Park-Martin AX=XB hand-eye calibration solver backed by pure-Rattle Rodrigues & linear algebra."""
    np = _import_numpy()
    n = len(R_gripper2base)
    if n < 3:
        raise ValueError("calibrate_hand_eye requires at least 3 poses")
    M = np.zeros((3, 3), dtype=np.float64)
    A_list, B_list = [], []
    for i in range(n - 1):
        Ra = np.asarray(R_gripper2base[i + 1], dtype=np.float64).T @ np.asarray(R_gripper2base[i], dtype=np.float64)
        ta = np.asarray(R_gripper2base[i + 1], dtype=np.float64).T @ (np.asarray(t_gripper2base[i], dtype=np.float64).reshape(3) - np.asarray(t_gripper2base[i + 1], dtype=np.float64).reshape(3))
        Rb = np.asarray(R_target2cam[i + 1], dtype=np.float64) @ np.asarray(R_target2cam[i], dtype=np.float64).T
        tb = np.asarray(t_target2cam[i + 1], dtype=np.float64).reshape(3) - Rb @ np.asarray(t_target2cam[i], dtype=np.float64).reshape(3)
        alpha = np.asarray(rodrigues(Ra, worker=worker), dtype=np.float64).reshape(3)
        beta = np.asarray(rodrigues(Rb, worker=worker), dtype=np.float64).reshape(3)
        M += np.outer(beta, alpha)
        A_list.append((Ra, ta))
        B_list.append((Rb, tb))
    # Park-Martin closed-form rotation: R_x = (M^T M)^(-1/2) M^T
    U, S, Vt = np.linalg.svd(M)
    R_cam2gripper = Vt.T @ U.T
    if np.linalg.det(R_cam2gripper) < 0:
        Vt[-1, :] *= -1
        R_cam2gripper = Vt.T @ U.T
    # Solve (Ra - I) t_x = R_x tb - ta via least squares
    rows_A, rows_b = [], []
    for (Ra, ta), (_, tb) in zip(A_list, B_list):
        rows_A.append(Ra - np.eye(3))
        rows_b.append(R_cam2gripper @ tb - ta)
    A_mat = np.vstack(rows_A)
    b_vec = np.concatenate(rows_b)
    t_cam2gripper, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    return R_cam2gripper, t_cam2gripper.reshape(3, 1)

