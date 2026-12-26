# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Phase 0+1 CI run**: [51941369095](https://github.com/Sakiel2025/RattleCV/actions/runs/51941369095) (`e4035ca`, `mode=full`: `plan` ✅, `verify` ✅, `wheel` ✅, `verify-x86-model` ✅, `negative (0/1/2)` in progress)
- **Current Phase**: Phase 2 Batch 1 (`diou_above`, `lut` 1ch+3ch, `conv3x3_i32` negative control, + 163-constant independent spec `verification/constants_spec.json`).

## Coverage Snapshot (Exact Integers)

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 15/266 | 0/266 | 266/266 |
| A + B (All operators) | 15/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 15/551 | 0/551 | 551/551 |

### Audited Kernel L4 Symbols (15)
- **Original A1 verified L4 (11)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above` *(upgraded in Phase 2 B1 — previously had no `ensures`!)*, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`.
- **Phase 1 Pilots verified in CI (2)**: `rect32_iou_above` (`rect32_iou_above_spec` + symmetry/eq-threshold/disjoint corollaries + `inclusive_rect32_iou`), `clip_rect` (`min` exact bounds + `wrong_clip_rect`).
- **Phase 2 Batch 1 (2 new + 1 audited & strengthened)**: `lut` (`lut_u8` `ElemSpec`/`lut_spec` + `lut_u8_3ch` `Lut3Ch` + `wrong_lut`), `conv3x3_i32` (`PixelsI32`/`conv3x3_i32` + `wrong_conv3x3`), `diou_above` (`diou_gt` + `inclusive_diou`).

## Next Concrete Work Batch
1. Confirm `51941369095` and Phase 2 Batch 1 CI runs pass all jobs (`plan`, `verify`, `negative (0/1/2)`, `wheel`, `verify-x86-model`, `ci-result`).
2. Phase 2 Batch 2: `count_non_zero_u8`, `in_range_u8`, `add_weighted_q8_u8`, `copy_roi_u16`, `flip` (`flip_h_hwc3`/`flip_v_hwc3`/`flip_u16`).
3. Phase 1 Pilot 3 & 4: SIMD equivalence investigation for `absdiff_simd_u8` / `bitwise_op_simd_u8` and `bytetrack_associate` Rattle kernel migration.
