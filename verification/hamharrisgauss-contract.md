# Hamming Matcher, Harris Response, and 1D Gaussian Kernel Public Contract

Covers the end-to-end public IPC, wire-format, input validation, and L4 Rattle kernel dispatch for:

- `match_hamming` (op `62` → `match_hamming_256` + `hamming_distance_256` + `popcount_u8`)
- `harris_response` (op `98` → `harris_response_pts_gray`)
- `get_gaussian_kernel` (op `95` → `gaussian_kernel_1d_q15` + `exp_neg_q20`)

## Contract Summary

1. **Exports**: All three symbols are exported once in `rattlecv.__all__` and re-exported identically from `rattlecv._imgproc`.
2. **Wire Format & Validation**:
   - `match_hamming(descs1, descs2, *, max_dist=64, ratio=None, worker=None)` validates `(N, 32)` `uint8` shapes, `n1, n2 <= 16384`, `0 <= max_dist <= 256`, `0 <= ratio <= 1`, packs `<6H` header `(62, n1, n2, md, r_num, r_den)` + descriptor bytes, and returns `(indices, distances)` as `uint16` 1D arrays.
   - `harris_response(image, keypoints, *, worker=None)` validates 2D/HWC1 `uint8` image and `(N, 2)` keypoints (`N <= 65535`), packs `<4H` header `(98, sw, sh, n_pts)` + `<u2` keypoints + image bytes, and returns `int64` response scores.
   - `get_gaussian_kernel(ksize, sigma=0.0, *, worker=None)` validates odd `1 <= ksize <= 63`, packs `<HHI` header `(95, k, sig_q8)`, and returns `<i4` Q15 taps summing to `32768`.
3. **Kernel Backing**:
   - `extra_cli/src/main.rt` dispatches op `62` to `match_hamming_256` (`wrong_match_hamming`), op `98` to `harris_response_pts_gray` (`wrong_harris_response`), and op `95` to `gaussian_kernel_1d_q15` (`wrong_gaussian_kernel`).
4. **Differential Verification**:
   - `verification/hamharrisgauss_linux.py` executes 13 end-to-end Linux checks (`HAMHARRISGAUSS_LINUX 13`) comparing one-shot and `ExtraWorker` outputs against independent scalar Python references and verifying boundary error checks.
