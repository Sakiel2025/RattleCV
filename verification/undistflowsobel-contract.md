# Public IPC Contract: `undistort_points`, `optical_flow_bm`, `sobel` (`undistflowsobel`)

## Scope

End-to-end public Python API, binary IPC framing, `extra_cli` dispatch, and L4 Rattle kernel refinement for three Set A operators:

1. `rattlecv.undistort_points` (`python/rattlecv/_imgproc.py`, op `54` → `vision/src/lib.rt::undistort_point_q16`, spec `vision/specs/Lib.antt::undistort_q16_ux` / `undistort_q16_uy`)
2. `rattlecv.optical_flow_bm` (`python/rattlecv/_imgproc.py`, op `63` → `vision/src/lib.rt::optical_flow_bm_gray`, spec `vision/specs/Lib.antt::bm_pt_res`)
3. `rattlecv.sobel` (`python/rattlecv/_imgproc.py`, uint8 op `96` → `vision/src/lib.rt::sobel_sep_i32_gray` + `sobel_1d_kernel_i32`, spec `vision/specs/Lib.antt::sobel_sep_pixel`; float32/float64 `ksize=3` → `_sep_filter_f64`)

## Contract Obligations

- **Export uniqueness**: All 3 symbols are re-exported identically from `rattlecv` and listed exactly once in `rattlecv.__all__`.
- **Wire framing & guards**:
  - `undistort_points`: validates `n_pts <= 65535`, `camera_matrix.shape == (3, 3)`, packs Q16 intrinsics/distortion via `<2H9i` `(54, n_pts, *q16)` + `<i4` Q16 points, dispatches in `extra_cli` op 54 to `undistort_point_q16`, rescales output by `/ 65536.0`.
  - `optical_flow_bm`: validates matching uint8 HW/HWC1 `prev`/`curr`, `(N, 2)` points with `n_pts <= 16384`, `1 <= wr <= 8`, `1 <= md <= 16`, empty short-circuit, packs `<6H` `(63, w, h, n_pts, wr, md)` + `<u2` points + `prev` + `curr`, dispatches in `extra_cli` op 63 to `optical_flow_bm_gray`, unpacks `(<i2, <i2, <u4)`.
  - `sobel`: validates `dx/dy in 0..=2`, odd `ksize in [3, 15]`, `border_type in 0..=4`, `border_value in 0..=255`, packs `<8H` `(96, sw, sh, dx_i, dy_i, k, bm, bv)` per uint8 plane, dispatches in `extra_cli` op 96 to `sobel_sep_i32_gray`.
- **Mutation controls**: 3 AST opcode mutations (`undistort_points_op54`, `optical_flow_bm_op63`, `sobel_op96`) rejected by `undistflowsobel_proof.py`.
- **Linux differential fixtures**: 12 live-IPC cases in `undistflowsobel_linux.py` (`UNDISTFLOWSOBEL_LINUX 12`) verified against independent scalar Q16 Brown-Conrady, L1 SAD block-matching, and arbitrary-order separable Sobel references.
