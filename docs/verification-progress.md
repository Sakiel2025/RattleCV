# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Historical full run**: [#121](https://github.com/Sakiel2025/RattleCV/actions/runs/52063491709) at `4aa1414`, 12 shards, 49 distinct mutations. [#117](https://github.com/Sakiel2025/RattleCV/actions/runs/51978722249) passed 47 controls at `7c6a79c`.
- **Kernel review at #121**: 28/266, 28/312. Eight historical paths were traced through the CLI, including the full pipeline for NumPy NMS. Soft-NMS now specifies the class gate, strict overlap comparison and integer decay. CLI op 4 now uses adaptive_classify_code with an exact grid decision contract. Run #120 failed to parse a multiline contract. Run #121 passed after formatting it correctly.
- **Public contracts**: [#127](https://github.com/Sakiel2025/RattleCV/actions/runs/52073753176) checked the stable registry query and its three mutations. See the [proof scope](../verification/registry-contract.md). The 163 constant checks cover value, type and export consistency only. ByteTrack tests cover thresholds, both stages, index mapping and unmatched outputs. A composition proof is still open.
- **Evidence**: run `python verification/audit_run.py RUN.json JOBS.json LOGS.zip --revision 4aa1414` with the historical checker from that revision to reproduce its archived record. Recompute coverage with `python verification/check_coverage.py`. Changing a tracked kernel, proof, build rule or verification workflow invalidates the archived kernel counts until a new full run is audited. The report trusts the reviewed archive and does not authenticate its origin.

- **Batch 7**: [#115](https://github.com/Sakiel2025/RattleCV/actions/runs/51968958196) passed verify, wheel and x86 checks. Negative shard 5 failed at wrong_convert_scale_abs. Its edit also rewrote sep_filter_1d_q15_gray and caused a parse error. The replacement now targets saturation in convert_scale_abs_pix only.
- **Revalidation**: 44 prior controls plus independent OR, XOR and NOT mutations. Every control must change exactly one line. Restore the source after each rejection.
- **Coverage**: see [generated inventory](../verification/reports/latest.md). The 163 constant consistency checks are separate from public contract proofs.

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

## Current work

- The latest [coverage report](../verification/reports/latest.md) distinguishes audited results and unconfirmed candidates.
- The morphological SIMD proof covers replicated edges, interior windows, short rows and scalar tails. Independent sliding-window tests exercise both gray and color inputs.
- Op 192 now exposes postconditions for sub-operations 0 through 9, 14, 15 and 18 through 23. Arithmetic follows ordered binary64 operations, modulo NaN payloads. Selectors preserve the chosen operand. The Q8 branch of add_weighted has a separate integer specification.
- ByteTrack has conditional injection and remainder theorems. Its full functional proof stays open. See the [contract](bytetrack-contract.md).
- The [GUI scope](../verification/gui-contract.md) describes four local state operations. Browser event delivery and external I/O remain open.

## Next checks

1. Prove the two-stage ByteTrack composition. Connect original-index mapping and assignment completeness to the conditional lemmas.
2. Establish public argument and IPC refinement for the interval decision.
3. Keep Python orchestration, IPC and GUI protocol obligations open until verified.
