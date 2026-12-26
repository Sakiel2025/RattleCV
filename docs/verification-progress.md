# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Last 100% Green Full CI Run**: [51941369095](https://github.com/Sakiel2025/RattleCV/actions/runs/51941369095) (`e4035ca`, `mode=full`: `plan` ✅, `verify` ✅, `negative (0/1/2)` ✅, `wheel` ✅, `verify-x86-model` ✅, `ci-result` ✅)
- **Phase 2 Batch 3 CI Run**: [51945739497](https://github.com/Sakiel2025/RattleCV/actions/runs/51945739497) (`dd4fb93`, `verify` all steps passed ✅, `wheel`/`x86-model`/`negative` finishing)
- **Current Phase**: Phase 2 Batch 4 (`in_range` 1ch+3ch L4 + `count_non_zero` recursive prefix-count L4 + negative controls `wrong_in_range` & `wrong_count_nz`).

## Coverage Snapshot (Exact Integers)

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 20/266 | 0/266 | 266/266 |
| A + B (All operators) | 20/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 20/551 | 0/551 | 551/551 |

### Audited Kernel L4 Symbols (20)
- **Original A1 audited & verified L4 (11)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above` *(strengthened with `diou_gt` + `inclusive_diou`)*, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`.
- **Phase 1 Pilots (2, full CI green on `51941369095`)**: `rect32_iou_above`, `clip_rect`.
- **Phase 2 Batches 1–4 (7 new complete multi-path L4)**: `conv3x3_i32`, `lut` (1ch+3ch), `crop_roi` (u8+u16), `flip` (gray/HWC3/u16), `rotate` (gray/HWC3/u16), `in_range` (1ch+3ch), `count_non_zero`.

### Reusable Lemma Library
- `rect32_inter`, `rect32_union`, `rect32_iou_above_spec` (`vision/specs/Lib.antt`)
- `diou_gt`, `abs_diff_nat`, `center_dist_sq_4_spec`, `diag_sq_4_spec` (`metrics/specs/Lib.antt`)
- `lut_spec`, `Lut3Ch` + `extend_lut_3ch`
- `PixelsHwc3` + `extend_pixels_hwc3`
- `in_range_pix`, `count_nz_prefix` + `count_nz_step`

## Next Concrete Work Batch
1. Verify Phase 2 Batch 4 commit on GitHub Actions (`mode=full`, all jobs green including 36 negative controls).
2. Phase 2 Batch 5: `add_weighted_q8_u8`, `convert_scale_abs_i32`, `copy_make_border_hwc3`, `gaussian_blur_3x3_hwc3`, `erode_3x3_hwc3`, `dilate_3x3_hwc3`.
3. Phase 1 Pilot 3 & 4: SIMD equivalence proof for `absdiff_simd_u8` / `bitwise_op_simd_u8` and `bytetrack_associate` Rattle kernel migration.
