# Public IPC Contract: `encode_pnm`, `encode_bmp`, `draw_rect` (`codecrect`)

## Scope

End-to-end public Python API, binary IPC framing, `extra_cli` dispatch, and L4 Rattle kernel refinement for three Set A operators:

1. `rattlecv.encode_pnm` (`python/rattlecv/_imgproc.py`, op `65` → `vision/src/lib.rt::encode_pnm`, spec `vision/specs/Lib.antt::pnm_byte`)
2. `rattlecv.encode_bmp` (`python/rattlecv/_imgproc.py`, op `67` → `vision/src/lib.rt::encode_bmp_rgb24`, spec `vision/specs/Lib.antt::bmp_hdr_byte`)
3. `rattlecv.draw_rect` (`python/rattlecv/_imgproc.py`, op `86` → `vision/src/lib.rt::draw_rect_hwc3`, spec `vision/specs/Lib.antt::on_rect_pixel`)

## Contract Obligations

- **Export uniqueness**: All 3 symbols are re-exported identically from `rattlecv` and listed exactly once in `rattlecv.__all__`.
- **Wire framing & guards**:
  - `encode_pnm`: validates uint8 HW or HWC(1/3), packs `<4H` `(65, sw, sh, ch)` via `_exec_var_encode`, dispatches in `extra_cli` op 65 to `encode_pnm`.
  - `encode_bmp`: validates uint8 HWC3, packs `<3H` `(67, sw, sh)` via `_exec_var_encode`, dispatches in `extra_cli` op 67 to `encode_bmp_rgb24`.
  - `draw_rect`: validates uint8 HWC3, color channels in `[0, 255]`, `thickness <= 1024` (with `thickness <= 0` normalized to `0`), packs `<3H4i4H` `(86, sw, sh, x1, y1, x2, y2, r, g, b, t)` via `_exec`, dispatches in `extra_cli` op 86 to `draw_rect_hwc3`.
- **Mutation controls**: 3 AST opcode mutations (`encode_pnm_op65`, `encode_bmp_op67`, `draw_rect_op86`) rejected by `codecrect_proof.py`.
- **Linux differential fixtures**: 13 live-IPC cases in `codecrect_linux.py` (`CODECRECT_LINUX 13`) verified against independent scalar PNM/BMP/rectangle references.
