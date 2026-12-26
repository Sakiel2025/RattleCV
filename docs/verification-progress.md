# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Last 100% Green Full CI Run**: [51945739497](https://github.com/Sakiel2025/RattleCV/actions/runs/51945739497) (`dd4fb93`, #103: `18/266` Kernel L4 verified)
- **Batch 7 Run #114**: [51961328021](https://github.com/Sakiel2025/RattleCV/actions/runs/51961328021) (`f3390e6`): `plan` ✅, `verify` ✅ (18m14s), `negative (0)` ✅, `negative (1)` ✅, `verify-x86-model` ✅ (1m10s), `wheel` ✅ (30s); `negative (2)` hit 60m job timeout on 43 controls ÷ 3 shards (zero proof/control failures) → scaled negative matrix to 6 shards (`[0..5]`, all 43 controls preserved).
- **Current Phase**: Stabilizing Batch 7 to 100% full CI green with strict `CI-Verified` vs `Pending CI` separation (`verification/check_coverage.py`), 6-shard negative parallelism, and lightweight `fast-proof-check.yml` (`workflow_dispatch`). No new algorithm batch pushed until full CI is 100% green.

## Coverage Snapshot (Exact Integers — Strict CI-Verified vs Pending CI)

| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (Original non-Python ops) | 18/266 | 10 | 0/266 | 0 | 266/266 |
| A + B (All operators) | 18/312 | 10 | 0/312 | 0 | 312/312 |
| A + B + C (All public symbols) | 18/551 | 10 | 0/551 | 163 | 551/551 |

- **Group C Contract Verification (separate from algorithm proofs)**: `C_constant`: **0/163 CI-Verified (+163 Pending CI)**, `C_class`: 0/33, `C_gui`: 0/32, `C_debug`: 0/8, `C_nonfree_api`: 0/3.

### Audited Kernel L4 Symbols (28)
- **Original A1 audited & verified L4 (11)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above` *(strengthened with `diou_gt` + `inclusive_diou`)*, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`.
- **Phase 1 Pilots (2, full CI green on `51941369095`)**: `rect32_iou_above`, `clip_rect`.
- **Phase 2 Batches 1–7 (15 new complete multi-path L4)**: `conv3x3_i32`, `lut` (1ch+3ch), `crop_roi` (u8+u16), `flip` (gray/HWC3/u16), `rotate` (gray/HWC3/u16), `in_range` (1ch+3ch), `count_non_zero`, `letterbox_unmap_rect`, `gaussian_blur_3x3` (gray + HWC3 + selectable border), `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not` (AVX2 `u8x32` SIMD + masked), `threshold_binary` (gray + u16 + AVX2 `u8x32` SIMD), `convert_scale_abs`.

### Reusable Lemma Library
- `rect32_inter`, `rect32_union`, `rect32_iou_above_spec` (`vision/specs/Lib.antt`)
- `diou_gt`, `abs_diff_nat`, `center_dist_sq_4_spec`, `diag_sq_4_spec` (`metrics/specs/Lib.antt`)
- `lut_spec`, `Lut3Ch` + `extend_lut_3ch`
- `PixelsHwc3` + `extend_pixels_hwc3`
- `PixelsHwc3Val` + `extend_pixels_hwc3_val`
- `in_range_pix`, `count_nz_prefix` + `count_nz_step`
- `unmap_coord_spec`, `MinMaxBound` + `extend_minmax`
- `border_oob_3x3`, `border_coord_3x3`, `sample_border_3x3`, `gaussian_3x3_hwc3`, `gaussian_3x3_border`

## Next Concrete Work Batch
1. Verify Phase 2 Batch 5 on GitHub Actions (`mode=full`, 39 negative controls).
2. Phase 1 Pilot 3: Investigate Rattle `3237c1496` `std::simd` (`u8x32`) contracts for SIMD-to-scalar equivalence (`absdiff_simd_u8`, `bitwise_op_simd_u8`, `threshold_binary_simd_u8`, `erode_3x3_simd_gray`, `dilate_3x3_simd_gray`).
3. Phase 1 Pilot 4: Migrate `bytetrack_associate` two-stage association logic into a verified Rattle kernel (`vision/src/lib.rt` + `extra_cli/src/main.rt` op 212) with complete two-stage partitioning/injectivity proofs + negative controls.
4. Phase 2 Batch 6: `convert_scale_abs_i32` (single-path L4), `erode_3x3_hwc3` + `dilate_3x3_hwc3`, `masked_stats_gray` (completes `min_max_loc` L4!), `add_weighted_q8_u8`, `normalize_minmax_u8`, `mat_transpose_u16`, `mat_mul_u16`.
