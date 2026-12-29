# End-to-end public IPC contracts for min_max_loc, mean_std_dev and calc_hist

These three Set A operators dispatch every execution branch (unmasked and
masked) to L4-proved Rattle kernels in `vision/src/lib.rt` via `extra_cli`:

1. **`min_max_loc(image, *, mask=None, worker=None)`**:
   - Validates single-channel `uint8` image via `_check_u8_hw_or_hwc(..., allow_channels=(1,))` (`1 <= sw, sh <= 8192`).
   - **Unmasked (`mask is None`)**: packs `<3H` `(85, sw, sh)` + `src_c.tobytes()`, dispatches `extra_cli` `op 85` → `min_max_loc_gray`, unpacks 18-byte `<BB4I` `(mn, mx, mnx, mny, mxx, mxy)`, returns `(int(mn), int(mx), (int(mnx), int(mny)), (int(mxx), int(mxy)))`.
   - **Masked (`mask is not None`)**: checks `m.shape == src_c.shape`, packs `<3H` `(157, sw, sh)` + `src_c.tobytes() + m.tobytes()`, dispatches `extra_cli` `op 157` → `masked_stats_gray`, reads `<u8[9]` slots `[3, 4, 5, 6, 7, 8]` as `(min_v, max_v, (min_x, min_y), (max_x, max_y))` (returning `0` values when `cnt == 0`).

2. **`mean_std_dev(image, *, mask=None, worker=None)`**:
   - Validates non-empty `uint8` input and splits into per-channel C-contiguous planes.
   - **Unmasked (`mask is None`)**: for each plane of size `n`, packs `<HI` `(105, n)` + `pl.tobytes()`, dispatches `extra_cli` `op 105` → `mean_std_dev_u8`, unpacks `<2Q` `(s, s2)` matching exact `(sum_prefix, sum_sq_prefix)`, computes `mu = s / float(n)` and `std = sqrt(max(0.0, s2 / float(n) - mu * mu))`.
   - **Masked (`mask is not None`)**: checks `m.shape == (sh, sw)`, packs `<3H` `(157, sw, sh)` + `pl.tobytes() + m.tobytes()`, dispatches `extra_cli` `op 157` → `masked_stats_gray`, reads exact `(cnt, s, s2)` from `<u8[9]` slots `[0, 1, 2]`; returns `(0.0, 0.0)` when `cnt == 0`, else `mu = s / float(cnt)` and `std = sqrt(max(0.0, s2 / float(cnt) - mu * mu))`.

3. **`calc_hist(image, *, mask=None, worker=None)`**:
   - Validates single-channel `uint8` image via `_check_u8_hw_or_hwc(..., allow_channels=(1,))`.
   - **Unmasked (`mask is None`)**: packs `<3H` `(35, sw, sh)`, dispatches `extra_cli` `op 35` → `calc_hist_u8` (via `worker.exchange_hdr_into` when `worker` is supplied, else `_exec`), returning `<u4[256]` matching `hist_bin_prefix` for every bin `0..255`.
   - **Masked (`mask is not None`)**: checks `m.shape == plane.shape`, packs `<HI` `(158, sw * sh)` + `plane.tobytes() + m.tobytes()`, dispatches `extra_cli` `op 158` → `masked_calc_hist_u8`, returning `<u4[256]` matching `masked_hist_bin_prefix` for every bin `0..255`.
