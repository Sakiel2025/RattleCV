# Epipolar geometry, camera intrinsics, projection decomposition, 2D similarity and stereo rectification

Assume ordinary numeric arrays and NumPy's binary64 linear algebra (`qr`, `svd`,
`lstsq`, `det`, `cross`, `norm`) and `default_rng` semantics. These are
conditional derivations of the public Python layer for the remaining six
Group B camera-geometry and calibration operators.

## Epipolar lines and pinhole camera intrinsics

`compute_correspond_epilines(points, which_image, F)` reshapes `points` to
`(N, 2)` and `F` to `(3, 3)` in binary64. It selects `M = F` when
`int(which_image) == 1` and `M = F.T` otherwise, augments each 2D point to
homogeneous `[x, y, 1]`, and forms `lines = hom @ M.T` (row-wise `M @ [x, y, 1]^T`).
Each line `[a, b, c]` is divided by `hypot(a, b)` when `hypot(a, b) > 1e-12`
and by `1.0` otherwise, guaranteeing unit normal `a^2 + b^2 = 1` for every
non-degenerate epipolar line.

`calibration_matrix_values(camera_matrix, image_size, aperture_width=0.0, aperture_height=0.0)`
reads `fx = K[0, 0]`, `fy = K[1, 1]`, `cx = K[0, 2]`, `cy = K[1, 2]` and
`(w, h)` as binary64. It returns `(fovx, fovy, focal, (cx, cy), aspect)` where:
- `fovx = 2 * degrees(atan2(w, 2*fx))` if `fx > 0` else `0.0`
- `fovy = 2 * degrees(atan2(h, 2*fy))` if `fy > 0` else `0.0`
- `aspect = fy / fx` if `fx > 0` else `1.0`
- `focal = fx * (aperture_width / w)` if `aperture_width > 0` else `fx`.

`get_optimal_new_camera_matrix(camera_matrix, dist_coeffs, image_size, alpha, new_img_size=None, *, worker=None)`
uses `(nw, nh) = (w, h)` when `new_img_size is None` else `new_img_size`,
computes scale factors `sx = nw / max(1, w)` and `sy = nh / max(1, h)`,
scales `new_K[0, 0]` by `sx * (1 - 0.1 * alpha)`, `new_K[1, 1]` by
`sy * (1 - 0.1 * alpha)`, `new_K[0, 2]` by `sx`, and `new_K[1, 2]` by `sy`,
without mutating the caller's matrix, and returns `(new_K, (0, 0, nw, nh))`.

## Projection matrix RQ decomposition

`decompose_projection_matrix(P)` reshapes `P` to `(3, 4)` binary64 and splits
`M = P[:, :3]`. It performs RQ decomposition via QR on `flipud(M).T`:
`K = flipud(R_qr.T)[:, ::-1]` (upper triangular) and `R = flipud(Q.T)`
(orthogonal), so `K @ R == M`. Multiplying by diagonal sign matrix
`T = diag(sign(diag(K)))` with zero entries replaced by `1.0` preserves
`K @ R` while making `diag(K) >= 0`. If `det(R) < 0`, both `R` and `K` are
negated so `det(R) = +1` while preserving `K @ R == M`. If `|K[2, 2]| > 1e-12`,
`K` is normalized by `K[2, 2]` so `K[2, 2] == 1`. The homogeneous camera center
`t_h` is the last right singular vector of `P` reshaped to `(4, 1)`, satisfying
`P @ t_h == 0` for any rank-3 projection matrix.

## 4-DOF similarity estimation (RANSAC + LSQ)

`estimate_affine_partial_2d(src_pts, dst_pts, ransac_reproj_threshold=3.0, max_iters=2000, seed=42)`
reshapes `src_pts` and `dst_pts` to `(n, 2)` binary64 and raises `ValueError`
if `n < 2` or `len(dst_pts) != n`. The inner solver `_fit_sim(p, q)` solves the
linear least-squares system for `[a, b, tx, ty]` representing the 4-DOF
similarity matrix `[[a, -b, tx], [b, a, ty]]`. Using `default_rng(int(seed))`,
it runs `1` iteration for `n == 2` and `min(int(max_iters), 500)` iterations
for `n > 2`, sampling 2 distinct points per iteration, counting inliers with
squared reprojection error `<= ransac_reproj_threshold^2`, tracking the largest
inlier set, and refitting `_fit_sim` on all best inliers when at least 2 exist.
It returns `(best_M, best_inl.astype(np.uint8))`.

## Bouguet stereo rectification

`stereo_rectify(camera_matrix1, dist_coeffs1, camera_matrix2, dist_coeffs2, image_size, R, T)`
normalizes the baseline `e1 = t / max(1e-12, ||t||)`, constructs orthogonal
unit vector `e2 = [-t_y, t_x, 0] / ||[-t_y, t_x, 0]||` (falling back to
`[0, 1, 0]` when `n2 <= 1e-12`), and completes the right-handed orthonormal
frame `e3 = e1 x e2`. Setting `R_rect = vstack([e1, e2, e3])`, it outputs
`R1 = R_rect`, `R2 = R_rect @ R.T`, shared focal length
`f = 0.5 * (K1[0, 0] + K2[0, 0])`, principal point `(cx, cy) = (w/2, h/2)`,
baseline length `tx = ||t||`, rectified projection matrices `P1` and `P2`
(with `P2[0, 3] = -f * tx`), and the 4x4 disparity-to-depth matrix `Q` with
`Q[3, 2] = -1 / max(1e-12, tx)`.
