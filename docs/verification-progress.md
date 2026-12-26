# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`
- **Baseline full CI run**: [51941059303](https://github.com/Sakiel2025/RattleCV/actions/runs/51941059303) (`59348c6`, `workflow_dispatch`, `mode=full`)
- **Current Phase**: Phase 0 (Infrastructure) complete; Phase 1 (Prototypes: `rect32_iou_above`, `clip_rect`) ready for CI proof verification.

## Coverage Snapshot (Exact Integers)

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 13/266 | 0/266 | 266/266 |
| A + B (All operators) | 13/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 13/551 | 0/551 | 551/551 |

> Note: Re-auditing the original 29 `A1` labels under strict L4 criteria yielded **11/266** true kernel-L4 proofs (`adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above`, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`), with 17 downgraded honestly to L3 (partial properties or unproved SIMD/multi-channel paths) and 1 to L2 (`equalize_hist`). Phase 1 Pilot 1 (`rect32_iou_above`) and Pilot 2 (`clip_rect`) bring Kernel L4 to **13/266** pending CI check.

## Proven Patterns & Lessons Learned
- **Exact geometry specs (`rattlecv::above` / `vision::rect32_iou_above`)**: Defining independent `Nat` specs (`min`, `max`, `ltb`) in `specs/Lib.antt` and proving `#[total]` corollaries (`ensures { result ≡ true }`) for symmetry, equal-threshold-false, and disjoint-false integrates cleanly with Rattle's default `auto` tactic.
- **Negative controls**: Mutating `>` to `>=` in `rect32_iou_above` (`inclusive_rect32_iou`) and dropping `min` in `clip_rect` (`wrong_clip_rect`) target specific `goal returns` obligations in `scripts/verify.sh --negative`.

## Next Concrete Work Batch
1. Push Phase 0 + Phase 1 (`rect32_iou_above`, `clip_rect`) to `verify/functional-coverage-100` and verify full GitHub Actions (`plan`, `verify`, `negative`, `verify-x86-model`, `wheel`, `ci-result`).
2. Phase 1 Pilot 3: Prove `absdiff_simd_u8` and `bitwise_op_simd_u8` SIMD + scalar tail equivalence to independent scalar `ElemSpec` specs (`vision/specs/Lib.antt` + `vision/proofs/Lib.antt`).
3. Phase 1 Pilot 4: Audit and migrate `bytetrack_associate` core two-stage matching logic into verified Rattle with complete injectivity + partitioning theorems.
