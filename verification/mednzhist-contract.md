# Median 3x3, FindNonZero and Histogram Equalization End-to-End IPC Contracts

Covers the end-to-end Python-to-`cvextra` IPC, wire-format, validation, and L4 kernel dispatch for:

- `median_blur_3x3` (`rattlecv._imgproc`):
  - Routes uint8 HW/HWC inputs through `_planar_op(image, 48, worker)` to `median_blur_3x3_gray` (op 48) and reconstructs the original HW/HWC shape over one-shot and `ExtraWorker` transports.
- `find_non_zero` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC1 input, caps `max_pts` at `262144`, packs `<3HI` header `(108, sw, sh, mp)`, dispatches `find_non_zero_gray` (op 108) via `_exec_var_raw`, and returns an exact `(N, 2)` `int32` array of row-major `(x, y)` coordinates (or empty `(0, 2)` `int32` when `cnt == 0`).
- `equalize_hist` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC1 input, packs `<3H` header `(36, sw, sh)`, dispatches `equalize_hist_gray` (op 36) over both `ExtraWorker.exchange_hdr_into` and one-shot `_exec`, and preserves HW vs HWC1 shape.

## Verification

- Static AST, wire-format, `extra_cli` L4 dispatch, and 3 opcode mutations: `verification/mednzhist_proof.py`
- Linux independent scalar reference differential tests: `verification/mednzhist_linux.py`
