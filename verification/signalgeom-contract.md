# Signal windows, contour geometry, marker rendering and rectangle clustering

Assume ordinary numeric arrays and NumPy's binary64, int32, int64 and uint8
conversion, outer-product, trigonometric, nearest-even rounding and indexing
semantics. These are conditional derivations of the public Python layer for
seven Group B operators.

## 2D separable window and Gabor kernel

`create_hanning_window(win_size)` unpacks integer width `w` and height `h`.
For `w > 1` it forms the 1D Hanning vector `wx` of length `w`, and for `w <= 1`
the singleton `[1.0]` (likewise `wy` for `h`). The result is the binary64 outer
product `wy[:, None] * wx[None, :]` of shape `(max(1, h), max(1, w))`. For
`w > 1` and `h > 1`, `W[y, x] = wy[y] * wx[x]` is symmetric in both axes and
vanishes on the boundary (`x in {0, w-1}` or `y in {0, h-1}`).

`get_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi=pi/2)` constructs the
centered grid `xs = [-kw//2, ..., kw - kw//2 - 1]` and
`ys = [-kh//2, ..., kh - kh//2 - 1]` of shape `(kh, kw)`. Rotating by `theta`
gives `xr = x cos(theta) + y sin(theta)` and `yr = -x sin(theta) + y cos(theta)`.
The Gaussian envelope exponent is
`-0.5 * (xr^2 + gamma^2 * yr^2) / max(1e-12, sigma^2)` and the output is
`exp(ex) * cos(2*pi*xr / max(1e-12, lambd) + psi)`. The `1e-12` denominators
guard against division by zero for degenerate `sigma` or `lambd`.

## Elliptic polyline and polygon convexity

`ellipse2poly(center, axes, angle, arc_start, arc_end, delta)` converts `angle`
to radians (`ca = cos(angle)`, `sa = sin(angle)`), clamps `step = max(1, |delta|)`,
and evaluates integer degrees `list(range(arc_start, arc_end, step)) + [arc_end]`.
Each degree `a` maps to local coordinates `(lx, ly) = (ax cos(a), ay sin(a))`,
rotated by `angle` and translated by `(cx, cy)`, then rounded to Python `int`
and packed into an `(N, 2)` `int32` array. The endpoint `arc_end` is always
included as the final vertex.

`is_contour_convex(contour)` reshapes the input to `(n, 2)` binary64. Any
polygon with `n < 3` is vacuously convex (`True`). For `n >= 3`, it evaluates
the 2D cross product `(p_{i+1} - p_i) x (p_{i+2} - p_{i+1})` cyclically modulo
`n`. Collinear triples with `|cross| <= 1e-9` are skipped; the first non-zero
turn fixes the orientation sign `s in {-1, +1}`, and any subsequent opposite
sign returns `False`. Otherwise the contour is convex (`True`).

`convexity_defects(contour, hull_indices)` reshapes `contour` to `(n, 2)`
binary64 and flattens `hull_indices` to integer indices `hidx`. If
`len(hidx) < 3` or `n < 4`, it returns an empty `(0, 1, 4)` `int32` array.
For each consecutive hull edge `(s_i, e_i)` with segment length
`seg_len = hypot(dx, dy) >= 1e-12`, it walks contour indices cyclically from
`(s_i + 1) % n` until `e_i`, maximizing the perpendicular distance
`|dx*(y1 - y) - (x1 - x)*dy| / seg_len`. If a strictly positive maximum
`best_d > 0` is found at `best_idx`, it appends
`[s_i, e_i, best_idx, int(round(best_d * 256.0))]`. The result is reshaped to
`(M, 1, 4)` `int32` (or `(0, 1, 4)` when `M == 0`).

## ArUco marker rendering and rectangle clustering

`aruco_generate_marker(dict_id, marker_id, side_pixels=64)` resolves
`(gn, codes) = _aruco_dict_codes(dict_id)`, wraps `marker_id % len(codes)`,
and sets `total = gn + 2`. If `side < total`, it raises `ValueError`. Otherwise
it builds a `(total, total)` `uint8` grid with a 1-cell black (0) border and
interior bit `(code >> (r * gn + c)) & 1` mapped to `255` or `0`. When
`side % total == 0` it upsamples by exact `side // total` Kronecker repetition;
otherwise it maps each output coordinate `i` to `(i * total) // side` and
returns a C-contiguous `(side, side)` `uint8` array.

`group_rectangles(rect_list, group_threshold=1, eps=0.2)` converts each input
rectangle to a 4-tuple of Python `int` `(x, y, w, h)`. Empty input returns
`([], [])`. Otherwise it greedily partitions unassigned rectangles into
clusters seeded by the first unused rectangle `r1`: any later unused `r2` whose
four coordinates each lie within
`delta = eps * (min(w1, w2) + min(h1, h2)) * 0.5` of `r1` joins the cluster and
is marked used (disjoint partition invariant). Clusters with
`len(cluster) >= int(group_threshold)` emit the rounded component-wise mean
tuple and cluster size `len(cluster)`.
