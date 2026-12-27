# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Last 100% Green Full CI Run**: [#117](https://github.com/Sakiel2025/RattleCV/actions/runs/51978722249) (`7c6a79c`, 12 shards and 47 distinct controls audited against the log archive). The inventory now counts 18 kernel candidates with full-run references.
- **Next proof**: linear Soft-NMS score (op 3), including class mismatch and strict threshold behavior. Pending CI.
- **Batch 7**: [#115](https://github.com/Sakiel2025/RattleCV/actions/runs/51968958196) passed verify, wheel and x86 checks. Negative shard 5 failed at wrong_convert_scale_abs. Its edit also rewrote sep_filter_1d_q15_gray and caused a parse error. The replacement now targets saturation in convert_scale_abs_pix only.
- **Revalidation**: 44 prior controls plus independent OR, XOR and NOT mutations. Every control must change exactly one line. Restore the source after each rejection.
- **Coverage**: see [generated inventory](../verification/reports/latest.md). Nine other historical L4 labels lack a complete path inventory or negative control. Keep those out of the totals pending review. The 163 constant consistency checks are separate from public contract proofs.

- **[#116](https://github.com/Sakiel2025/RattleCV/actions/runs/51972943605)**: the three new SIMD controls triggered theorem failures. The compiler printed locations in vision/proofs/Lib.antt without the theorem names. Match the enclosing declaration and proof diagnostic together. Replaying each log identified only its own theorem. Split the same 47 mutations across 12 Linux jobs to reduce timeout risk.

### Historical kernel candidates (28)
- **Original A1 candidates (11)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above` *(strengthened with `diou_gt` + `inclusive_diou`)*, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`.
- **Phase 1 Pilots (2, full CI green on `51941369095`)**: `rect32_iou_above`, `clip_rect`.
- **Phase 2 Batches 1–7 (15 candidates)**: `conv3x3_i32`, `lut` (1ch+3ch), `crop_roi` (u8+u16), `flip` (gray/HWC3/u16), `rotate` (gray/HWC3/u16), `in_range` (1ch+3ch), `count_non_zero`, `letterbox_unmap_rect`, `gaussian_blur_3x3` (gray + HWC3 + selectable border), `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not` (AVX2 `u8x32` SIMD + masked), `threshold_binary` (gray + u16 + AVX2 `u8x32` SIMD), `convert_scale_abs`.

### Reusable Lemma Library
- `rect32_inter`, `rect32_union`, `rect32_iou_above_spec` (`vision/specs/Lib.antt`)
- `diou_gt`, `abs_diff_nat`, `center_dist_sq_4_spec`, `diag_sq_4_spec` (`metrics/specs/Lib.antt`)
- `lut_spec`, `Lut3Ch` + `extend_lut_3ch`
- `PixelsHwc3` + `extend_pixels_hwc3`
- `PixelsHwc3Val` + `extend_pixels_hwc3_val`
- `in_range_pix`, `count_nz_prefix` + `count_nz_step`
- `unmap_coord_spec`, `MinMaxBound` + `extend_minmax`
- `border_oob_3x3`, `border_coord_3x3`, `sample_border_3x3`, `gaussian_3x3_hwc3`, `gaussian_3x3_border`

## Next checks

1. Require a successful full run including all twelve negative shards before promoting pending candidates.
2. Audit incomplete paths and the actual public dispatch. In particular, the CLI call to adaptive_classify must have its own return-value contract.
3. Verify masked and floating-point paths independently before expanding kernel claims.
4. Keep Python orchestration, IPC and GUI protocol obligations open until verified.
