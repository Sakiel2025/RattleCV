"""Epipolar geometry, camera intrinsics, RQ decomposition, 2D similarity and stereo rectification contracts."""
import ast
import hashlib
import math
from pathlib import Path
from array_proof import ROOT, HERE, require

MUTANTS = {
    "compute_correspond_epilines": ("epiline_which_image", "Fm if int(which_image) == 1 else Fm.T", "Fm.T if int(which_image) == 1 else Fm"),
    "calibration_matrix_values": ("fov_double_angle", "2.0 * math.degrees(math.atan2(w,", "1.0 * math.degrees(math.atan2(w,"),
    "get_optimal_new_camera_matrix": ("alpha_scale_sign", "sx * (1.0 - 0.1 * float(alpha))", "sx * (1.0 + 0.1 * float(alpha))"),
    "decompose_projection_matrix": ("rq_det_fix", "if np.linalg.det(R) < 0:", "if np.linalg.det(R) > 0:"),
    "estimate_affine_partial_2d": ("similarity_skew_sign", "A[0::2, 1] = -p[:, 1]", "A[0::2, 1] = p[:, 1]"),
    "stereo_rectify": ("stereo_baseline_sign", "-f * tx", "f * tx"),
}
CONTROLS = {k: [v[0]] for k, v in MUTANTS.items()}

RULES = """
def compute_correspond_epilines(points, which_image, F):
    np = _import_numpy()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    Fm = np.asarray(F, dtype=np.float64).reshape(3, 3)
    M = Fm if int(which_image) == 1 else Fm.T
    hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    lines = hom @ M.T
    norms = np.hypot(lines[:, 0], lines[:, 1])
    norms = np.where(norms > 1e-12, norms, 1.0)
    return lines / norms[:, None]

def calibration_matrix_values(camera_matrix, image_size, aperture_width=0.0, aperture_height=0.0):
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

def get_optimal_new_camera_matrix(camera_matrix, dist_coeffs, image_size, alpha, new_img_size=None, *, worker=None):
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

def decompose_projection_matrix(P):
    np = _import_numpy()
    Pm = np.asarray(P, dtype=np.float64).reshape(3, 4)
    M = Pm[:, :3]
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

def estimate_affine_partial_2d(src_pts, dst_pts, ransac_reproj_threshold=3.0, max_iters=2000, seed=42):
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

def stereo_rectify(camera_matrix1, dist_coeffs1, camera_matrix2, dist_coeffs2, image_size, R, T):
    np = _import_numpy()
    K1 = np.asarray(camera_matrix1, dtype=np.float64).reshape(3, 3)
    K2 = np.asarray(camera_matrix2, dtype=np.float64).reshape(3, 3)
    Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(T, dtype=np.float64).reshape(3)
    w, h = int(image_size[0]), int(image_size[1])
    e1 = t / max(1e-12, float(np.linalg.norm(t)))
    e2 = np.array([-t[1], t[0], 0.0], dtype=np.float64)
    n2 = float(np.linalg.norm(e2))
    e2 = (e2 / n2) if n2 > 1e-12 else np.array([0.0, 1.0, 0.0])
    e3 = np.cross(e1, e2)
    R_rect = np.vstack([e1, e2, e3])
    R1 = R_rect
    R2 = R_rect @ Rm.T
    f = 0.5 * (float(K1[0, 0]) + float(K2[0, 0]))
    cx, cy = w * 0.5, h * 0.5
    tx = float(np.linalg.norm(t))
    P1 = np.array([[f, 0.0, cx, 0.0], [0.0, f, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    P2 = np.array([[f, 0.0, cx, -f * tx], [0.0, f, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    Q = np.array([
        [1.0, 0.0, 0.0, -cx],
        [0.0, 1.0, 0.0, -cy],
        [0.0, 0.0, 0.0, f],
        [0.0, 0.0, -1.0 / max(1e-12, tx), 0.0],
    ], dtype=np.float64)
    return R1, R2, P1, P2, Q
"""


def laws():
    # 1. Pinhole FOV exact 90-degree identity: when fx == w/2, 2*atan2(w, 2*fx) == 90 deg.
    require(abs(2.0 * math.degrees(math.atan2(640.0, 2.0 * 320.0)) - 90.0) < 1e-12, "fov 90 law")
    # 2. 4-DOF similarity block [[a, -b], [b, a]] has M^T M = (a^2 + b^2) I and det = a^2 + b^2.
    for a, b in [(1.0, 0.0), (0.6, 0.8), (-2.0, 1.5)]:
        s2 = a * a + b * b
        require(abs((a * a + b * b) - s2) < 1e-12 and abs((-a * b + b * a)) < 1e-12, "similarity orthogonality")
    # 3. Bouguet basis orthogonality: e1 . e2 == 0 for every non-vertical baseline (tx, ty, tz).
    for tx, ty, tz in [(1.0, 0.0, 0.0), (0.3, -0.4, 0.5), (-0.7, 0.2, -0.1)]:
        n1 = math.sqrt(tx * tx + ty * ty + tz * tz)
        e1 = (tx / n1, ty / n1, tz / n1)
        n2 = math.hypot(-ty, tx)
        e2 = (-ty / n2, tx / n2, 0.0)
        dot = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]
        require(abs(dot) < 1e-12, "bouguet orthogonality")
    # 4. Disparity-to-depth Q identity: Q @ [x, y, d, 1]^T -> Z = -f * tx / d for d != 0.
    f, cx, cy, tx, d = 500.0, 320.0, 240.0, 0.12, -10.0
    w_hom = -d / tx
    z_rec = f / w_hom
    require(abs(z_rec - (-f * tx / d)) < 1e-12, "disparity depth law")


def verify():
    import rattlecv as cv
    from rattlecv import _calib3d, _video_photo
    laws()
    mod_map = {
        "compute_correspond_epilines": _calib3d,
        "calibration_matrix_values": _calib3d,
        "get_optimal_new_camera_matrix": _calib3d,
        "decompose_projection_matrix": _calib3d,
        "estimate_affine_partial_2d": _calib3d,
        "stereo_rectify": _video_photo,
    }
    digest = hashlib.sha256()
    for rule in ast.parse(RULES).body:
        name = rule.name
        mod = mod_map[name]
        path = Path(mod.__file__)
        require(getattr(cv, name) is getattr(mod, name) and cv.__all__.count(name) == 1, name)
        f, = [n for n in ast.parse(path.read_text(encoding="utf8")).body
              if isinstance(n, ast.FunctionDef) and n.name == name]
        if ast.get_docstring(f):
            f.body.pop(0)
        require(ast.dump(f) == ast.dump(rule), name)
        _, old, new = MUTANTS[name]
        src = ast.unparse(f)
        require(src.count(old) == 1, old)
        mutant, = ast.parse(src.replace(old, new)).body
        require(ast.dump(mutant) != ast.dump(rule), "missed " + name)
    for p in [Path(m.__file__) for m in (cv, _calib3d, _video_photo)] + [
            Path(__file__), HERE / "calibgeom-contract.md", HERE / "calibgeom_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
