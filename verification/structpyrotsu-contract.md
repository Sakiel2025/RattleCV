# Structuring Element, Pyramid Downsampling, and Otsu Threshold Public Contract

Covers the end-to-end public IPC, wire-format, input validation, and L4 Rattle kernel dispatch for:

- `get_structuring_element` (op `94` → `make_structuring_element_u8`)
- `pyr_down` (op `97` → `pyr_down_2x_gray`)
- `otsu_threshold` (op `28` → `otsu_threshold_value` + `threshold_binary_gray`)

## Contract Summary

1. **Exports**: All three symbols are exported once in `rattlecv.__all__` and re-exported identically from `rattlecv._imgproc`.
2. **Wire Format & Validation**:
   - `get_structuring_element(shape, ksize, *, worker=None)` validates `0 <= shape <= 2`, `1 <= kw <= 63`, `1 <= kh <= 63`, packs `<4H` header `(94, sh, kw, kh)`, and returns a `(kh, kw)` `uint8` mask via `_exec(payload, out, worker)`.
   - `pyr_down(image, *, worker=None)` validates `uint8` 2D or HWC (`1/3/4` channels) with `min_side=2`, computes `dw = (sw + 1) // 2`, `dh = (sh + 1) // 2`, packs `<3H` header `(97, sw, sh)` per plane, and returns a `(dh, dw)` or `(dh, dw, C)` `uint8` image.
   - `otsu_threshold(image, maxval=255, *, worker=None)` validates `uint8` 2D or HWC1 grayscale and integer (non-bool) `0 <= maxval <= 255`, packs `<4H` header `(28, sw, sh, maxval)`, executes via `worker.exchange_hdr_into(header, plane, out)` or `_exec(header + plane.tobytes(), out, None)`, and returns `(int(out[0]), binary)`.
3. **Kernel Backing**:
   - `extra_cli/src/main.rt` dispatches op `94` to `make_structuring_element_u8` (`wrong_structuring_elem`), op `97` to `pyr_down_2x_gray` (`wrong_pyr_down`), and op `28` to `otsu_threshold_value` + `threshold_binary_gray` (`wrong_otsu_score`).
4. **Differential Verification**:
   - `verification/structpyrotsu_linux.py` executes 14 end-to-end Linux checks (`STRUCTPYROTSU_LINUX 14`) comparing one-shot and `ExtraWorker` outputs against independent scalar Python references and verifying boundary error checks.
