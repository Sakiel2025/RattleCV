# RGB/HSV and NV12 Color-Space End-to-End IPC Contracts

Covers the end-to-end Python-to-`cvextra` IPC, wire-format, validation, and L4 kernel dispatch for:

- `rgb_to_hsv` (`rattlecv._imgproc`):
  - Validates uint8 HxWx3 RGB input and dimensions in `[1, 8192]`, packs `<3H` header `(34, sw, sh)`, dispatches `rgb_to_hsv_image` (op 34) over both `ExtraWorker.exchange_hdr_into` and one-shot `_exec`, and returns exact `(H, W, 3)` `uint8` OpenCV 8-bit HSV.
- `hsv_to_rgb` (`rattlecv._imgproc`):
  - Validates uint8 HxWx3 HSV input and dimensions in `[1, 8192]`, packs `<3H` header `(55, sw, sh)`, dispatches `hsv_to_rgb_image` (op 55) over both `ExtraWorker.exchange_hdr_into` and one-shot `_exec`, and returns exact `(H, W, 3)` `uint8` RGB across all 6 hue sectors.
- `nv12_to_rgb` (`rattlecv._imgproc`):
  - Validates even uint8 2D `Y` plane in `[2, 8192]` and `UV` plane of size `(H // 2) * W`, packs `<3H` header `(56, sw, sh)` + `Y` + `UV`, dispatches `nv12_to_rgb_image` (op 56), and returns exact BT.601 `(H, W, 3)` `uint8` RGB.

## Verification

- Static AST, wire-format, `extra_cli` L4 dispatch, and 3 opcode mutations: `verification/colorspace_proof.py`
- Linux independent scalar reference differential tests: `verification/colorspace_linux.py`
