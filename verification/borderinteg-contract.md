# Border Padding and Integral Image End-to-End IPC Contracts

Covers the end-to-end Python-to-`cvextra` IPC, wire-format, validation, and L4 kernel dispatch for:

- `copy_make_border` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC input, non-negative integer border sizes, padded dimensions `<= 8192`, channel-matched border values in `[0, 255]`, and valid `border_type` in `{BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101, BORDER_WRAP}`.
  - Dispatches `BORDER_CONSTANT` gray/planar via `op 12` (`copy_make_border_constant_gray`), `BORDER_CONSTANT` HWC3 via `op 44` (`copy_make_border_hwc3`), and non-constant modes via `op 191` (`copy_make_border_ext_u8`).
- `integral` (`rattlecv._imgproc`):
  - Validates uint8 HW/HWC1 input, dispatches `op 49` (`integral_image_u64`), and returns an exact `(H + 1, W + 1)` `uint64` 2D prefix-sum array over both one-shot and persistent `ExtraWorker` transports.

## Verification

- Static AST, wire-format, `extra_cli` L4 dispatch, and 4 opcode mutations: `verification/borderinteg_proof.py`
- Linux independent scalar reference differential tests: `verification/borderinteg_linux.py`
