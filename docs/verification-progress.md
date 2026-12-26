# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Last 100% Green Full CI Run**: [51941369095](https://github.com/Sakiel2025/RattleCV/actions/runs/51941369095) (`e4035ca`, `mode=full`: `plan` ✅, `verify` ✅, `negative (0/1/2)` ✅, `wheel` ✅, `verify-x86-model` ✅, `ci-result` ✅)
- **Current Phase**: Phase 2 Batch 3 (`PixelsHwc3` reusable lemma + L4 proofs for `flip` and `rotate` across all gray/HWC3/u16 kernels + `crop_roi` gray/u16 + `lut` 1ch/3ch + `diou_above` + `conv3x3_i32`).

## Coverage Snapshot (Exact Integers)

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 18/266 | 0/266 | 266/266 |
| A + B (All operators) | 18/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 18/551 | 0/551 | 551/551 |

### Audited Kernel L4 Symbols (18)
- **Original A1 audited & verified L4 (11)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above` *(strengthened with `diou_gt` + `inclusive_diou`)*, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`.
- **Phase 1 Pilots (2, full CI green on `51941369095`)**: `rect32_iou_above` (`rect32_iou_above_spec` + symmetry/eq-threshold/disjoint corollaries + `inclusive_rect32_iou`), `clip_rect` (`min` exact bounds + `wrong_clip_rect`).
- **Phase 2 Batches 1–3 (5 new complete multi-path L4)**:
  - `conv3x3_i32` (`PixelsI32`/`conv3x3_i32` + `wrong_conv3x3`)
  - `lut` (`lut_u8` `ElemSpec`/`lut_spec` + `lut_u8_3ch` `Lut3Ch` + `wrong_lut`)
  - `crop_roi` (`copy_roi_u8` + `copy_roi_u16` `Pixels`/`roi_byte` + `wrong_crop_roi`)
  - `flip` (`flip_h/v` across gray, HWC3 `PixelsHwc3`, and u16 + `wrong_flip_h`)
  - `rotate` (`rotate_90_cw/ccw/180` across gray, HWC3 `PixelsHwc3`, and u16 + `wrong_rot90_cw`)

### Reusable Lemma Library Built So Far
- `rect32_inter`, `rect32_union`, `rect32_iou_above_spec` (`vision/specs/Lib.antt`)
- `diou_gt`, `abs_diff_nat`, `center_dist_sq_4_spec`, `diag_sq_4_spec` (`metrics/specs/Lib.antt`)
- `lut_spec`, `Lut3Ch` + `extend_lut_3ch` (`vision/specs/Lib.antt`, `vision/proofs/Lib.antt`)
- `PixelsHwc3` + `extend_pixels_hwc3` (`vision/specs/Lib.antt`, `vision/proofs/Lib.antt`)

## Next Concrete Work Batch
1. Verify Phase 2 Batch 3 commit on GitHub Actions (`mode=full`, all jobs green including 35 negative controls).
2. Phase 2 Batch 4: `count_non_zero_u8`, `in_range_u8`, `add_weighted_q8_u8`, `copy_make_border_hwc3`, `convert_scale_abs_i32`.
3. Phase 1 Pilot 3 & 4: SIMD equivalence proof for `absdiff_simd_u8` / `bitwise_op_simd_u8` and `bytetrack_associate` Rattle kernel migration.
