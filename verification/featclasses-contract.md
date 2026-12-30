# Feature, Matcher, HOG, and Stitcher Class Contracts

Covers all 9 feature-pipeline classes in `python/rattlecv/_features_ext.py`:

- `SIFT`: clamps `nfeatures >= 1` and `n_octave_layers in [1, 4]`; rejects mismatched mask shape with `ValueError`; returns empty `(0, 128)` float32 on zero mask or `<5x5` image; dispatches DoG extrema (`op 207 sub 0`) and 128-D descriptors (`op 207 sub 1`).
- `BFMatcher`: stores `norm_type`, `bool(cross_check)`, and `worker`; `knnMatch`/`match`/`radiusMatch` dispatch via `_knn_l2_exec` (`op 203 sub 1`) with mutual nearest-neighbor filtering when `cross_check=True` and `dist <= max_distance` filtering in `radiusMatch`.
- `FlannIndex`: auto-selects `"lsh"` for `uint8` features and `"kdtree"` otherwise; clamps `checks in [1, 4096]`; dispatches `op 207 sub 3` (LSH Hamming) or `op 207 sub 2` (KD-Tree BBF); `radiusSearch` returns `(idx, dist, dist <= radius)`.
- `HOGDescriptor`: rejects images smaller than `8x8` with `ValueError`; dispatches `op 204` cell histograms and applies 2x2 L2-Hys block normalization (clip at `0.2`).
- `Stitcher`: returns `(0, images[0].copy())` for 1 image and `(1, None)` for 0 images; composes `orb_detect_and_compute`, `match_hamming`, `find_homography`, and `warp_perspective`, returning `(1, None)` if fewer than 4 keypoints or valid matches exist.
- `AKAZE`: clamps `nfeatures >= 1`, `n_steps in [1, 16]`; returns empty `(0, 61)` uint8 on zero mask or zero keypoints; dispatches nonlinear diffusion (`op 208 sub 0`) and 61-byte M-LDB (`op 208 sub 1`).
- `KAZE`: clamps `nfeatures >= 1`, `n_steps in [1, 16]`; returns empty `(0, 64)` float32 on zero mask or zero keypoints; dispatches `op 208 sub 0` + `op 207 sub 1` and folds to L2-normalized 64-D float32.
- `BRISK`: clamps `nfeatures >= 1`; returns empty `(0, 64)` uint8 on zero mask or zero keypoints; dispatches 512-bit concentric-ring descriptor (`op 208 sub 2`).
- `MSER`: clamps `delta in [1, 64]`, `min_area >= 1`, `max_area >= min_area`, `max_regions in [1, 512]`; dispatches `op 208 sub 3` and returns `([], empty(0, 4, int32))` when count is 0.

## Verification

- Static AST & inventory proof + 18 mutations: `verification/featclasses_proof.py`
- Linux native runtime round-trip & guard suite: `verification/featclasses_linux.py`
