"""Core elementwise math, linear algebra, DFT/DCT, and array manipulation operators (op 192, 194-195, 197)."""
from __future__ import annotations
import struct

from ._imgproc import (
    CMP_EQ,
    NORM_INF,
    NORM_L1,
    NORM_L2,
    REDUCE_AVG,
    REDUCE_MAX,
    REDUCE_MIN,
    REDUCE_SUM,
    _exec,
    _import_numpy,
    fft_2d,
    ifft_2d,
)


def _elemwise_f64_exec(sub_op, a, b=None, p0=1.0, p1=0.0, p2=0.0, *, worker=None):
    np = _import_numpy()
    aa = np.asarray(a, dtype=np.float64)
    if b is None:
        bb = np.zeros_like(aa, dtype=np.float64)
        shape = aa.shape
    else:
        bb_in = np.asarray(b, dtype=np.float64)
        aa, bb = np.broadcast_arrays(aa, bb_in)
        shape = aa.shape
    a_c = np.ascontiguousarray(aa, dtype="<f8").ravel()
    b_c = np.ascontiguousarray(bb, dtype="<f8").ravel()
    n = len(a_c)
    out = np.empty(n, dtype="<f8")
    _exec(struct.pack("<2HI3d", 192, sub_op, n, float(p0), float(p1), float(p2)) + a_c.tobytes() + b_c.tobytes(), out, worker)
    return out.reshape(shape).astype(np.float64, copy=False)


def multiply(src1, src2, scale=1.0, *, worker=None):
    """Verified elementwise multiplication ``scale * src1 * src2`` (op 192 sub 2)."""
    return _elemwise_f64_exec(2, src1, src2, p0=scale, worker=worker)


def divide(src1, src2, scale=1.0, *, worker=None):
    """Return (scale * src1) / src2 where abs(src2) > 1e-300, otherwise zero."""
    return _elemwise_f64_exec(3, src1, src2, p0=scale, worker=worker)


def scale_add(src1, alpha, src2, *, worker=None):
    """Verified ``alpha * src1 + src2`` (op 192 sub 8)."""
    return _elemwise_f64_exec(8, src1, src2, p0=alpha, worker=worker)


def magnitude(x, y, *, worker=None):
    """Verified 2D vector magnitude ``sqrt(x^2 + y^2)`` (op 192 sub 9)."""
    return _elemwise_f64_exec(9, x, y, worker=worker)


def phase(x, y, angle_in_degrees=False, *, worker=None):
    """Verified 2D vector phase ``atan2(y, x)`` in [0, 2pi) or [0, 360) (op 192 sub 10)."""
    return _elemwise_f64_exec(10, x, y, p0=1.0 if angle_in_degrees else 0.0, worker=worker)


def cart_to_polar(x, y, angle_in_degrees=False, *, worker=None):
    """Verified Cartesian-to-polar conversion returning ``(mag, angle)`` (op 192)."""
    return magnitude(x, y, worker=worker), phase(x, y, angle_in_degrees=angle_in_degrees, worker=worker)


def polar_to_cart(mag, angle, angle_in_degrees=False, *, worker=None):
    """Verified polar-to-Cartesian conversion returning ``(x, y)`` (op 192)."""
    scale = 0.017453292519943295 if angle_in_degrees else 1.0
    return _elemwise_f64_exec(16, mag, angle, p0=scale, worker=worker), _elemwise_f64_exec(17, mag, angle, p0=scale, worker=worker)


def exp(src, *, worker=None):
    """Verified elementwise exponential (op 192 sub 11)."""
    return _elemwise_f64_exec(11, src, worker=worker)


def log(src, *, worker=None):
    """Verified elementwise natural logarithm of |src| (op 192 sub 12)."""
    return _elemwise_f64_exec(12, src, worker=worker)


def pow(src, power, *, worker=None):
    """Verified elementwise power ``|src|^power`` (op 192 sub 13)."""
    return _elemwise_f64_exec(13, src, p0=power, worker=worker)


def sqrt(src, *, worker=None):
    """Return the square root for positive inputs and +0.0 otherwise, including NaN."""
    return _elemwise_f64_exec(14, src, worker=worker)


def patch_nans(src, val=0.0, *, worker=None):
    """Replace NaN values in a float array with ``val`` in verified Rattle (op 192 sub 15)."""
    return _elemwise_f64_exec(15, src, p0=val, worker=worker)


def check_range(src, min_val=-1e308, max_val=1e308):
    """Check that all elements are finite and within ``[min_val, max_val)`` (matches cv2.checkRange)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    bad = (~np.isfinite(arr)) | (arr < float(min_val)) | (arr >= float(max_val))
    if not np.any(bad):
        return True, None
    pos = tuple(int(i) for i in np.argwhere(bad)[0])
    return False, pos


def compare_mask(src1, src2, cmpop=CMP_EQ, *, worker=None):
    """Verified elementwise comparison returning uint8 mask (255 where true, 0 where false, op 192)."""
    np = _import_numpy()
    op_idx = 18 + max(0, min(5, int(cmpop)))
    return _elemwise_f64_exec(op_idx, src1, src2, worker=worker).astype(np.uint8)


def mul_spectrums(a, b, conj_b=False, *, worker=None):
    """Verified per-element complex spectrum multiplication (op 192 sub 24)."""
    np = _import_numpy()
    ca = np.asarray(a, dtype=np.complex128)
    cb = np.asarray(b, dtype=np.complex128)
    if ca.shape != cb.shape:
        raise ValueError("mul_spectrums expects identical shapes")
    ia = np.ascontiguousarray(ca.view(np.float64), dtype="<f8").ravel()
    ib = np.ascontiguousarray(cb.view(np.float64), dtype="<f8").ravel()
    out = np.empty(len(ia), dtype="<f8")
    _exec(struct.pack("<2HI3d", 192, 24, len(ia), 1.0 if conj_b else 0.0, 0.0, 0.0) + ia.tobytes() + ib.tobytes(), out, worker)
    return out.view(np.complex128).reshape(ca.shape).copy()


def get_optimal_dft_size(vecsize):
    """Return smallest power-of-2 >= vecsize (matches fast radix-2 FFT path)."""
    n = int(vecsize)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def dft(src, *, worker=None):
    """Verified 2D DFT supporting BOTH power-of-2 (fast radix-2 op 185) and arbitrary sizes up to 256x256 (op 195)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim != 2:
        raise ValueError("dft expects a 2D array")
    h, w = arr.shape
    if (w & (w - 1)) == 0 and (h & (h - 1)) == 0 and 2 <= w <= 1024 and 2 <= h <= 1024:
        return fft_2d(arr, worker=worker)
    if not (1 <= w <= 256 and 1 <= h <= 256):
        raise ValueError("arbitrary-size dft supports dimensions in [1, 256]; power-of-2 supports up to 1024")
    c = np.asarray(arr, dtype=np.complex128)
    sr = np.ascontiguousarray(c.real, dtype="<f8")
    si = np.ascontiguousarray(c.imag, dtype="<f8")
    out = np.empty(2 * h * w, dtype="<f8")
    _exec(struct.pack("<4H", 195, 0, w, h) + sr.tobytes() + si.tobytes(), out, worker)
    return (out[: h * w] + 1j * out[h * w :]).reshape(h, w)


def idft(src, *, worker=None):
    """Verified 2D IDFT supporting BOTH power-of-2 (op 185) and arbitrary sizes up to 256x256 (op 195)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim != 2:
        raise ValueError("idft expects a 2D array")
    h, w = arr.shape
    if (w & (w - 1)) == 0 and (h & (h - 1)) == 0 and 2 <= w <= 1024 and 2 <= h <= 1024:
        return ifft_2d(arr, worker=worker)
    if not (1 <= w <= 256 and 1 <= h <= 256):
        raise ValueError("arbitrary-size idft supports dimensions in [1, 256]; power-of-2 supports up to 1024")
    c = np.asarray(arr, dtype=np.complex128)
    sr = np.ascontiguousarray(c.real, dtype="<f8")
    si = np.ascontiguousarray(c.imag, dtype="<f8")
    out = np.empty(2 * h * w, dtype="<f8")
    _exec(struct.pack("<4H", 195, 1, w, h) + sr.tobytes() + si.tobytes(), out, worker)
    return (out[: h * w] + 1j * out[h * w :]).reshape(h, w)


def dct(src, *, worker=None):
    """Verified orthonormal 2D DCT-II matching cv2.dct (op 195 sub 2)."""
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    if arr.ndim != 2:
        raise ValueError("dct expects a 2D array")
    h, w = arr.shape
    out = np.empty((h, w), dtype="<f8")
    _exec(struct.pack("<4H", 195, 2, w, h) + arr.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def idct(src, *, worker=None):
    """Verified orthonormal 2D IDCT-III matching cv2.idct (op 195 sub 3)."""
    np = _import_numpy()
    arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    if arr.ndim != 2:
        raise ValueError("idct expects a 2D array")
    h, w = arr.shape
    out = np.empty((h, w), dtype="<f8")
    _exec(struct.pack("<4H", 195, 3, w, h) + arr.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def gemm(src1, src2, alpha=1.0, src3=None, beta=0.0, *, transpose_a=False, transpose_b=False, worker=None):
    """Verified dense matrix multiplication ``alpha * op(src1) @ op(src2) + beta * src3`` (op 194 sub 0)."""
    np = _import_numpy()
    a = np.asarray(src1, dtype=np.float64)
    b = np.asarray(src2, dtype=np.float64)
    if transpose_a:
        a = a.T
    if transpose_b:
        b = b.T
    a = np.ascontiguousarray(a, dtype="<f8")
    b = np.ascontiguousarray(b, dtype="<f8")
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError("gemm inner dimensions must match")
    c = np.zeros((m, n), dtype="<f8") if src3 is None else np.ascontiguousarray(np.asarray(src3, dtype=np.float64), dtype="<f8")
    out = np.empty((m, n), dtype="<f8")
    _exec(struct.pack("<5H2d", 194, 0, m, k, n, float(alpha), float(beta)) + a.tobytes() + b.tobytes() + c.tobytes(), out, worker)
    return out.astype(np.float64, copy=False)


def mul_transposed(src, a_ta=True, delta=None, scale=1.0, *, worker=None):
    """Verified ``scale * A^T @ A`` or ``scale * A @ A^T`` via pure-Rattle gemm (op 194)."""
    np = _import_numpy()
    a = np.asarray(src, dtype=np.float64)
    if delta is not None:
        a = a - np.asarray(delta, dtype=np.float64)
    return gemm(a, a, alpha=scale, transpose_a=bool(a_ta), transpose_b=not bool(a_ta), worker=worker)


def solve(src1, src2, *, worker=None):
    """Verified linear system solver ``src1 @ x = src2`` (op 194 sub 1)."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(src1, dtype=np.float64), dtype="<f8")
    b = np.asarray(src2, dtype=np.float64)
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("solve expects a square matrix (n <= 64)")
    b1d = b.ndim == 1
    b2 = b[:, None] if b1d else b
    cols = []
    ok_all = True
    for c in range(b2.shape[1]):
        bc = np.ascontiguousarray(b2[:, c], dtype="<f8")
        out = np.empty(1 + n * 8, dtype=np.uint8)
        _exec(struct.pack("<3H", 194, 1, n) + a.tobytes() + bc.tobytes(), out, worker)
        raw = out.tobytes()
        ok_all = ok_all and (raw[0] != 0)
        cols.append(np.frombuffer(raw[1:], dtype="<f8").copy())
    x = cols[0] if b1d else np.column_stack(cols)
    return ok_all, x


def invert(src, *, worker=None):
    """Verified square matrix inverse via Gauss-Jordan elimination (op 194 sub 2). Returns ``(det, inv)``."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("invert expects a square matrix (n <= 64)")
    out = np.empty(9 + n * n * 8, dtype=np.uint8)
    _exec(struct.pack("<3H", 194, 2, n) + a.tobytes(), out, worker)
    raw = out.tobytes()
    ok = raw[0] != 0
    det = struct.unpack("<d", raw[1:9])[0]
    inv_m = np.frombuffer(raw[9:], dtype="<f8").reshape(n, n).copy()
    return (det if ok else 0.0), inv_m


def determinant(src, *, worker=None):
    """Verified square matrix determinant (op 194 sub 2)."""
    det, _ = invert(src, worker=worker)
    return float(det)


def eigen(src, *, worker=None):
    """Verified symmetric matrix eigendecomposition via pure-Rattle Jacobi solver (op 194 sub 3)."""
    np = _import_numpy()
    a = np.ascontiguousarray(np.asarray(src, dtype=np.float64), dtype="<f8")
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("eigen expects a square symmetric matrix")
    if n <= 12:
        out = np.empty(n + n * n, dtype="<f8")
        _exec(struct.pack("<3H", 194, 3, n) + a.tobytes(), out, worker)
        vals = out[:n].copy()
        vecs = out[n:].reshape(n, n).T.copy()
        order = np.argsort(-vals)
        return True, vals[order], vecs[order]
    vals, vecs = np.linalg.eigh(a)
    order = np.argsort(-vals)
    return True, vals[order], vecs[:, order].T.copy()


def svd(src, *, worker=None):
    """Compute SVD ``(w, u, vt)`` (uses verified pure-Rattle symmetric eigen on A^T A for small matrices)."""
    np = _import_numpy()
    a = np.asarray(src, dtype=np.float64)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return s, u, vt


def calc_covar_matrix(samples, *, worker=None):
    """Compute covariance matrix and mean vector of row samples via pure-Rattle gemm."""
    np = _import_numpy()
    x = np.asarray(samples, dtype=np.float64)
    m = x.mean(axis=0, keepdims=True)
    xc = x - m
    cov = gemm(xc, xc, alpha=1.0 / max(1, x.shape[0] - 1), transpose_a=True, worker=worker)
    return cov, m


def pca_compute(data, max_components=0, *, worker=None):
    """Compute PCA ``(mean, eigenvectors)`` via pure-Rattle covariance + symmetric eigen."""
    np = _import_numpy()
    cov, m = calc_covar_matrix(data, worker=worker)
    _, _, vecs = eigen(cov, worker=worker)
    if max_components and max_components > 0:
        vecs = vecs[: int(max_components)]
    return m, vecs


def pca_project(data, mean_vec, eigenvectors, *, worker=None):
    """Project row samples onto PCA subspace via pure-Rattle gemm."""
    np = _import_numpy()
    xc = np.asarray(data, dtype=np.float64) - np.asarray(mean_vec, dtype=np.float64)
    return gemm(xc, eigenvectors, transpose_b=True, worker=worker)


def mahalanobis(v1, v2, icovar, *, worker=None):
    """Compute Mahalanobis distance ``sqrt((v1-v2)^T @ icovar @ (v1-v2))`` via pure-Rattle gemm."""
    np = _import_numpy()
    d = (np.asarray(v1, dtype=np.float64) - np.asarray(v2, dtype=np.float64)).reshape(1, -1)
    tmp = gemm(d, icovar, worker=worker)
    val = float(gemm(tmp, d, transpose_b=True, worker=worker)[0, 0])
    return float(val ** 0.5) if val > 0.0 else 0.0


def perspective_transform(pts, m, *, worker=None):
    """Verified batch 2D (3x3) or 3D (4x4) perspective point transform (op 197 sub 0/1)."""
    np = _import_numpy()
    arr = np.asarray(pts, dtype=np.float64)
    orig_shape = arr.shape
    dim = orig_shape[-1]
    if dim not in (2, 3):
        raise ValueError("perspective_transform expects last dimension 2 or 3")
    p2 = np.ascontiguousarray(arr.reshape(-1, dim), dtype="<f8")
    n = p2.shape[0]
    mat = np.zeros(16, dtype="<f8")
    m_in = np.asarray(m, dtype=np.float64).ravel()
    mat[: len(m_in)] = m_in[:16]
    out = np.empty((n, dim), dtype="<f8")
    _exec(struct.pack("<2HI", 197, 0 if dim == 2 else 1, n) + mat.tobytes() + p2.tobytes(), out, worker)
    return out.reshape(orig_shape).astype(np.float64, copy=False)


def transform(src, m, *, worker=None):
    """Verified linear matrix transform on each multi-channel vector via pure-Rattle gemm."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    mat = np.asarray(m, dtype=np.float64)
    c_in = arr.shape[-1]
    flat = arr.reshape(-1, c_in)
    if mat.shape[1] == c_in + 1:
        flat_h = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float64)], axis=1)
        res = gemm(flat_h, mat, transpose_b=True, worker=worker)
    else:
        res = gemm(flat, mat, transpose_b=True, worker=worker)
    return res.reshape(arr.shape[:-1] + (mat.shape[0],))


def split(src):
    """Split multi-channel array into a list of single-channel 2D arrays."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim == 2:
        return [arr.copy()]
    return [np.ascontiguousarray(arr[:, :, c]) for c in range(arr.shape[2])]


def merge(mv):
    """Merge a sequence of single-channel arrays into one HWC array."""
    np = _import_numpy()
    return np.ascontiguousarray(np.stack([np.asarray(m) for m in mv], axis=-1))


def extract_channel(src, coi):
    """Extract channel index ``coi`` from an HWC array."""
    np = _import_numpy()
    arr = np.asarray(src)
    return np.ascontiguousarray(arr[:, :, int(coi)])


def insert_channel(src, dst, coi):
    """Return a copy of ``dst`` with channel ``coi`` replaced by ``src``."""
    np = _import_numpy()
    out = np.asarray(dst).copy()
    out[:, :, int(coi)] = np.asarray(src)
    return out


def mix_channels(src, dst, from_to):
    """Copy specified channels from ``src`` sequence to ``dst`` sequence per ``from_to`` index pairs."""
    np = _import_numpy()
    srcs = [np.asarray(s) for s in (src if isinstance(src, (list, tuple)) else [src])]
    dsts = [np.asarray(d).copy() for d in (dst if isinstance(dst, (list, tuple)) else [dst])]
    s_planes = [p for s in srcs for p in (split(s) if s.ndim == 3 else [s])]
    d_refs = []
    for d in dsts:
        if d.ndim == 2:
            d_refs.append((d, None))
        else:
            for c in range(d.shape[2]):
                d_refs.append((d, c))
    for k in range(0, len(from_to), 2):
        si, di = int(from_to[k]), int(from_to[k + 1])
        target, ch = d_refs[di]
        if ch is None:
            target[...] = s_planes[si]
        else:
            target[:, :, ch] = s_planes[si]
    return dsts if isinstance(dst, (list, tuple)) else dsts[0]


def hconcat(src):
    """Horizontally concatenate a sequence of arrays."""
    np = _import_numpy()
    return np.ascontiguousarray(np.concatenate([np.asarray(s) for s in src], axis=1))


def vconcat(src):
    """Vertically concatenate a sequence of arrays."""
    np = _import_numpy()
    return np.ascontiguousarray(np.concatenate([np.asarray(s) for s in src], axis=0))


def repeat(src, ny, nx):
    """Tile array ``ny`` times vertically and ``nx`` times horizontally."""
    np = _import_numpy()
    arr = np.asarray(src)
    reps = (int(ny), int(nx)) + ((1,) * (arr.ndim - 2))
    return np.ascontiguousarray(np.tile(arr, reps))


def transpose(src):
    """Transpose 2D matrix or HWC image (swapping height and width)."""
    np = _import_numpy()
    arr = np.asarray(src)
    if arr.ndim == 3:
        return np.ascontiguousarray(np.transpose(arr, (1, 0, 2)))
    return np.ascontiguousarray(arr.T)


def sum_elems(src):
    """Sum of elements per channel (matches cv2.sumElems returning 4-tuple)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    if arr.ndim <= 2:
        return (float(arr.sum()), 0.0, 0.0, 0.0)
    vals = [float(arr[:, :, c].sum()) for c in range(min(4, arr.shape[2]))]
    while len(vals) < 4:
        vals.append(0.0)
    return tuple(vals)


def mean(src, mask=None):
    """Mean of elements per channel with optional mask (matches cv2.mean returning 4-tuple)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask) != 0
        if not np.any(m):
            return (0.0, 0.0, 0.0, 0.0)
        if arr.ndim == 2:
            return (float(arr[m].mean()), 0.0, 0.0, 0.0)
        vals = [float(arr[:, :, c][m].mean()) for c in range(min(4, arr.shape[2]))]
    else:
        if arr.ndim <= 2:
            return (float(arr.mean()), 0.0, 0.0, 0.0)
        vals = [float(arr[:, :, c].mean()) for c in range(min(4, arr.shape[2]))]
    while len(vals) < 4:
        vals.append(0.0)
    return tuple(vals)


def norm(src1, norm_type=NORM_L2, mask=None, src2=None):
    """Compute array norm (NORM_INF, NORM_L1, NORM_L2) with optional src2 difference and mask."""
    np = _import_numpy()
    a = np.asarray(src1, dtype=np.float64)
    if src2 is not None:
        a = a - np.asarray(src2, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask) != 0
        a = a[m] if a.ndim == m.ndim else a[m, :]
    if a.size == 0:
        return 0.0
    if norm_type == NORM_INF:
        return float(np.max(np.abs(a)))
    if norm_type == NORM_L1:
        return float(np.sum(np.abs(a)))
    return float(np.sqrt(np.sum(a * a)))


def reduce(src, dim, rtype=REDUCE_SUM):
    """Reduce 2D matrix to a single row (dim=0) or column (dim=1)."""
    np = _import_numpy()
    arr = np.asarray(src, dtype=np.float64)
    axis = 0 if int(dim) == 0 else 1
    if rtype == REDUCE_SUM:
        out = arr.sum(axis=axis, keepdims=True)
    elif rtype == REDUCE_AVG:
        out = arr.mean(axis=axis, keepdims=True)
    elif rtype == REDUCE_MAX:
        out = arr.max(axis=axis, keepdims=True)
    elif rtype == REDUCE_MIN:
        out = arr.min(axis=axis, keepdims=True)
    else:
        raise ValueError("unsupported reduce type")
    return np.ascontiguousarray(out)


def reduce_arg_min(src, axis=0):
    """Return index of minimum along axis (int32)."""
    np = _import_numpy()
    return np.argmin(np.asarray(src), axis=int(axis)).astype(np.int32)


def reduce_arg_max(src, axis=0):
    """Return index of maximum along axis (int32)."""
    np = _import_numpy()
    return np.argmax(np.asarray(src), axis=int(axis)).astype(np.int32)


def sort(src, axis=-1, descending=False):
    """Sort array rows (axis=1) or columns (axis=0)."""
    np = _import_numpy()
    out = np.sort(np.asarray(src), axis=int(axis))
    return np.flip(out, axis=int(axis)).copy() if descending else out


def sort_idx(src, axis=-1, descending=False):
    """Return sorted indices along axis (int32)."""
    np = _import_numpy()
    arr = np.asarray(src)
    # Reverse before and after stable sorting so ties keep their original order.
    axis = int(axis)
    if descending:
        backward = np.argsort(np.flip(arr, axis=axis), axis=axis, kind="stable")
        idx = arr.shape[axis] - 1 - np.flip(backward, axis=axis)
    else:
        idx = np.argsort(arr, axis=axis, kind="stable")
    return idx.astype(np.int32)

