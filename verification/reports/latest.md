# RattleCV Formal Verification Coverage Report

> Reported kernel levels are review metadata. CI references identify historical builds. This script checks inventory consistency, not the mathematical strength of theorems or the current run status.

Excluded until all paths and negative controls are documented: adaptive_classify, bilinear_q8, box_blur_3x3, detect, giou_above, nms, rgb_to_gray, sobel_mag_3x3, swap_rb.
Constant value, type and export checks: 163/163. These checks do not establish public contract proofs.

| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (Original non-Python ops) | 18/266 | 1 | 0/266 | 0 | 266/266 |
| A + B (All operators) | 18/312 | 1 | 0/312 | 0 | 312/312 |
| A + B + C (All public symbols) | 18/551 | 1 | 0/551 | 0 | 551/551 |

## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)

- `C_constant`: 0/163 CI-Verified (0 Pending CI)
- `C_class`: 0/33 CI-Verified
- `C_gui`: 0/32 CI-Verified
- `C_debug`: 0/8 CI-Verified
- `C_nonfree_api`: 0/3 CI-Verified

- **Registered negative controls in `scripts/verify.sh`**: 48
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 284, 'L3': 15, 'L4': 28, 'L5': 0}`
- **CI-Verified Kernel L4 symbols (18)**: `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `clip_rect`, `conv3x3_i32`, `convert_scale_abs`, `count_non_zero`, `crop_roi`, `diou_above`, `flip`, `gaussian_blur_3x3`, `in_range`, `letterbox_unmap_rect`, `lut`, `rect32_iou_above`, `rotate`, `threshold_binary`
- **Pending CI Kernel L4 symbols (1)**: `soft_nms_score`
