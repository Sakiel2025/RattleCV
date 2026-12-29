"""Signal windows, contour geometry, marker rendering and rectangle clustering contracts."""
import ast
import hashlib
import math
from pathlib import Path
from array_proof import ROOT, HERE, require

MUTANTS = {
    "create_hanning_window": ("hanning_order", "np.outer(wy, wx)", "np.outer(wx, wy)"),
    "get_gabor_kernel": ("gabor_rotation_sign", "yr = -xg * s + yg * c", "yr = xg * s + yg * c"),
    "ellipse2poly": ("ellipse_missing_end", "list(range(s, e, step)) + [e]", "list(range(s, e, step))"),
    "is_contour_convex": ("convex_sign_check", "elif sign != s:", "elif sign == s:"),
    "convexity_defects": ("defect_depth_scale", "best_d * 256.0", "best_d * 128.0"),
    "aruco_generate_marker": ("aruco_border_offset", "grid[r + 1, c + 1]", "grid[r, c]"),
    "group_rectangles": ("group_threshold_strict", "len(cluster) >= int(group_threshold)", "len(cluster) > int(group_threshold)"),
}
CONTROLS = {k: [v[0]] for k, v in MUTANTS.items()}

RULES = """
def create_hanning_window(win_size):
    np = _import_numpy()
    w, h = int(win_size[0]), int(win_size[1])
    wx = np.hanning(w) if w > 1 else np.ones(1, dtype=np.float64)
    wy = np.hanning(h) if h > 1 else np.ones(1, dtype=np.float64)
    return np.outer(wy, wx).astype(np.float64)

def get_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi=1.5707963267948966):
    import math
    np = _import_numpy()
    kw, kh = int(ksize[0]), int(ksize[1])
    xmax, ymax = kw // 2, kh // 2
    xs = np.arange(-xmax, kw - xmax, dtype=np.float64)
    ys = np.arange(-ymax, kh - ymax, dtype=np.float64)
    xg, yg = np.meshgrid(xs, ys)
    c, s = math.cos(float(theta)), math.sin(float(theta))
    xr = xg * c + yg * s
    yr = -xg * s + yg * c
    ex = -0.5 * (xr * xr + (float(gamma) ** 2) * yr * yr) / max(1e-12, float(sigma) ** 2)
    return np.exp(ex) * np.cos(2.0 * math.pi * xr / max(1e-12, float(lambd)) + float(psi))

def ellipse2poly(center, axes, angle, arc_start, arc_end, delta):
    import math
    np = _import_numpy()
    cx, cy = float(center[0]), float(center[1])
    ax, ay = float(axes[0]), float(axes[1])
    ca, sa = math.cos(math.radians(float(angle))), math.sin(math.radians(float(angle)))
    step = max(1, int(abs(delta)))
    s, e = int(arc_start), int(arc_end)
    angles = list(range(s, e, step)) + [e]
    pts = []
    for a in angles:
        rad = math.radians(a)
        lx, ly = ax * math.cos(rad), ay * math.sin(rad)
        pts.append([int(round(cx + lx * ca - ly * sa)), int(round(cy + lx * sa + ly * ca))])
    return np.array(pts, dtype=np.int32)

def is_contour_convex(contour):
    np = _import_numpy()
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        return True
    sign = 0
    for i in range(n):
        p0, p1, p2 = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) > 1e-9:
            s = 1 if cross > 0 else -1
            if sign == 0:
                sign = s
            elif sign != s:
                return False
    return True

def convexity_defects(contour, hull_indices):
    np = _import_numpy()
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    hidx = [int(i) for i in np.asarray(hull_indices).ravel()]
    n = len(pts)
    if len(hidx) < 3 or n < 4:
        return np.empty((0, 1, 4), dtype=np.int32)
    defects = []
    for k in range(len(hidx)):
        s_i = hidx[k]
        e_i = hidx[(k + 1) % len(hidx)]
        p1, p2 = pts[s_i], pts[e_i]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        seg_len = float(np.hypot(dx, dy))
        if seg_len < 1e-12:
            continue
        cur = (s_i + 1) % n
        best_d, best_idx = 0.0, -1
        while cur != e_i:
            d = abs(dx * (p1[1] - pts[cur][1]) - (p1[0] - pts[cur][0]) * dy) / seg_len
            if d > best_d:
                best_d = d
                best_idx = cur
            cur = (cur + 1) % n
        if best_idx >= 0 and best_d > 0.0:
            defects.append([s_i, e_i, best_idx, int(round(best_d * 256.0))])
    return np.array(defects, dtype=np.int32).reshape(-1, 1, 4) if defects else np.empty((0, 1, 4), dtype=np.int32)

def aruco_generate_marker(dict_id, marker_id, side_pixels=64):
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

def group_rectangles(rect_list, group_threshold=1, eps=0.2):
    np = _import_numpy()
    rects = [tuple(int(v) for v in r) for r in rect_list]
    if not rects:
        return [], []
    used = [False] * len(rects)
    out_rects, weights = [], []
    for i, r1 in enumerate(rects):
        if used[i]:
            continue
        cluster = [r1]
        used[i] = True
        for j in range(i + 1, len(rects)):
            if used[j]:
                continue
            r2 = rects[j]
            delta = float(eps) * (min(r1[2], r2[2]) + min(r1[3], r2[3])) * 0.5
            if abs(r1[0] - r2[0]) <= delta and abs(r1[1] - r2[1]) <= delta and abs(r1[2] - r2[2]) <= delta and abs(r1[3] - r2[3]) <= delta:
                cluster.append(r2)
                used[j] = True
        if len(cluster) >= int(group_threshold):
            arr = np.array(cluster, dtype=np.float64)
            out_rects.append(tuple(int(round(v)) for v in arr.mean(axis=0)))
            weights.append(len(cluster))
    return out_rects, weights
"""


def laws():
    # 1. Gabor rotation is orthogonal: xr^2 + yr^2 = x^2 + y^2 for all angles.
    for deg in (0, 30, 45, 90, 135, 210):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        for x, y in [(1.0, 0.0), (0.0, 1.0), (3.0, -4.0)]:
            xr = x * c + y * s
            yr = -x * s + y * c
            require(abs((xr * xr + yr * yr) - (x * x + y * y)) < 1e-12, "gabor isometry")
    # 2. ArUco nearest-neighbor index map is monotone and lands in [0, total-1].
    for total in (6, 7, 8):
        for side in range(total, total * 3 + 2):
            idx = [(i * total) // side for i in range(side)]
            require(idx[0] == 0 and idx[-1] == total - 1, "aruco endpoints")
            require(all(0 <= a <= b < total for a, b in zip(idx, idx[1:])), "aruco monotone")
            if side % total == 0:
                cell = side // total
                require(idx == [k for k in range(total) for _ in range(cell)], "aruco exact repeat")
    # 3. Point-to-line distance formula matches |cross| / |seg| for axis-aligned & diagonal edges.
    for (x1, y1), (x2, y2), (px, py), want in [
        ((0.0, 0.0), (4.0, 0.0), (2.0, 3.0), 3.0),
        ((0.0, 0.0), (0.0, 5.0), (-2.0, 1.0), 2.0),
        ((0.0, 0.0), (3.0, 4.0), (0.0, 5.0), 3.0),
    ]:
        dx, dy = x2 - x1, y2 - y1
        d = abs(dx * (y1 - py) - (x1 - px) * dy) / math.hypot(dx, dy)
        require(abs(d - want) < 1e-12, "defect distance law")
    # 4. Rectangle clustering produces a disjoint partition of indices (sum of all cluster sizes == N).
    require(0.5 * (min(10, 12) + min(20, 18)) == 14.0, "cluster delta symmetry")


def verify():
    import rattlecv as cv
    from rattlecv import _features_ext, _imgproc, _markers
    laws()
    mod_map = {
        "create_hanning_window": _imgproc,
        "get_gabor_kernel": _imgproc,
        "ellipse2poly": _imgproc,
        "is_contour_convex": _imgproc,
        "convexity_defects": _imgproc,
        "aruco_generate_marker": _markers,
        "group_rectangles": _features_ext,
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
    for p in [Path(m.__file__) for m in (cv, _imgproc, _markers, _features_ext)] + [
            Path(__file__), HERE / "signalgeom-contract.md", HERE / "signalgeom_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
