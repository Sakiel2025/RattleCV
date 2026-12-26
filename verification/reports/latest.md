# RattleCV Formal Verification Coverage Report

> **Strict CI Accounting**: `CI-Verified` counts ONLY symbols backed by a 100% green full `Verify RattleCV` run (all jobs including `verify`, `negative (0/1/2)`, `wheel`, `verify-x86-model`). `Pending CI` counts proofs written on disk awaiting full CI acceptance.

| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (Original non-Python ops) | 18/266 | 10 | 0/266 | 0 | 266/266 |
| A + B (All operators) | 18/312 | 10 | 0/312 | 0 | 312/312 |
| A + B + C (All public symbols) | 18/551 | 10 | 0/551 | 163 | 551/551 |

## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)

- `C_constant`: 0/163 CI-Verified (163 Pending CI)
- `C_class`: 0/33 CI-Verified
- `C_gui`: 0/32 CI-Verified
- `C_debug`: 0/8 CI-Verified
- `C_nonfree_api`: 0/3 CI-Verified

- **Registered negative controls in `scripts/verify.sh`**: 44
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 284, 'L3': 15, 'L4': 28, 'L5': 0}`
- **CI-Verified Kernel L4 symbols (18)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `clip_rect`, `conv3x3_i32`, `crop_roi`, `detect`, `diou_above`, `flip`, `giou_above`, `lut`, `nms`, `rect32_iou_above`, `rgb_to_gray`, `rotate`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`
- **Pending CI Kernel L4 symbols (10)**: `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `convert_scale_abs`, `count_non_zero`, `gaussian_blur_3x3`, `in_range`, `letterbox_unmap_rect`, `threshold_binary`
