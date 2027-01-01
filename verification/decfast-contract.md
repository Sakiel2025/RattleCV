# Public IPC Contract: `decode_pnm`, `decode_bmp`, `fast_corners` (`decfast`)

## Scope

End-to-end public Python API, binary IPC framing, `extra_cli` dispatch, and L4 Rattle kernel refinement for three Set A operators:

1. `rattlecv.decode_pnm` (`python/rattlecv/_imgproc.py`, op `66` → `vision/src/lib.rt::decode_pnm_header` + `decode_pnm`, spec `vision/specs/Lib.antt::pnm_hdr_ok`)
2. `rattlecv.decode_bmp` (`python/rattlecv/_imgproc.py`, op `68` → `vision/src/lib.rt::decode_bmp_header` + `decode_bmp_rgb24`, spec `vision/specs/Lib.antt::bmp_dec_ok`)
3. `rattlecv.fast_corners` (`python/rattlecv/_imgproc.py`, op `58` → `vision/src/lib.rt::fast9_detect_gray`, spec `vision/specs/Lib.antt::fast9_pixel`)

## Contract Obligations

- **Export uniqueness**: All 3 symbols are re-exported identically from `rattlecv` and listed exactly once in `rattlecv.__all__`.
- **Wire framing & guards**:
  - `decode_pnm`: calls `_exec_var_decode(66, data, worker)`, which packs `<HI` `(66, len(raw_in))`, parses `<BHHB` `(ok, w, h, ch)`, raises `ValueError` when `ok == 0`, reshapes `(h, w)` for `ch == 1` or `(h, w, ch)` otherwise; dispatches in `extra_cli` op 66 to `decode_pnm_header` and `decode_pnm`.
  - `decode_bmp`: calls `_exec_var_decode(68, data, worker)` with the same response framing; dispatches in `extra_cli` op 68 to `decode_bmp_header` and `decode_bmp_rgb24`.
  - `fast_corners`: validates uint8 HW or HWC1 via `_check_u8_hw_or_hwc(..., allow_channels=(1,))`, checks `0 <= thresh <= 255`, packs `<4H` `(58, sw, sh, thresh)`, dispatches in `extra_cli` op 58 to `fast9_detect_gray`.
- **Mutation controls**: 3 AST opcode mutations (`decode_pnm_op66`, `decode_bmp_op68`, `fast_corners_op58`) rejected by `decfast_proof.py`.
- **Linux differential fixtures**: 12 live-IPC cases in `decfast_linux.py` (`DECFAST_LINUX 12`) verified against independent scalar BMP/PNM/FAST-9 references.
