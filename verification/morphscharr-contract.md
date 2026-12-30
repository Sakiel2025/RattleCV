# 5x5 Morphology and 3x3 Scharr Gradient End-to-End IPC Contracts

Covers the end-to-end Python-to-`cvextra` IPC, wire-format, validation, and L4 kernel dispatch for:

- `erode_5x5` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC input, splits planes, packs `<4H` header `(52, sw, sh, 0)` per plane, dispatches `erode_5x5_gray` (op 52 mode 0), and reconstructs the original HW/HWC shape over one-shot and `ExtraWorker` transports.
- `dilate_5x5` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC input, splits planes, packs `<4H` header `(52, sw, sh, 1)` per plane, dispatches `dilate_5x5_gray` (op 52 mode 1), and reconstructs the original HW/HWC shape over one-shot and `ExtraWorker` transports.
- `scharr` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC1 input and `(dx, dy) in ((1, 0), (0, 1))`, packs `<6H` header `(110, sw, sh, is_dx, border_type, border_value)`, dispatches `scharr_3x3_i32_gray` (op 110), and returns an exact `(H, W)` `int32` gradient array across all 5 OpenCV border modes over one-shot and `ExtraWorker` transports.

## Verification

- Static AST, wire-format, `extra_cli` L4 dispatch, and 3 opcode/mode mutations: `verification/morphscharr_proof.py`
- Linux independent scalar reference differential tests: `verification/morphscharr_linux.py`
