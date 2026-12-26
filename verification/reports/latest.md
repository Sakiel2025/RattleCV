# RattleCV Formal Verification Coverage Report

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 26/266 | 0/266 | 266/266 |
| A + B (All operators) | 26/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 26/551 | 163/551 | 551/551 |

## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)

- `C_constant`: 163/163
- `C_class`: 0/33
- `C_gui`: 0/32
- `C_debug`: 0/8
- `C_nonfree_api`: 0/3

- **Registered negative controls in `scripts/verify.sh`**: 42
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 285, 'L3': 16, 'L4': 26, 'L5': 0}`
- **Kernel L4 symbols (26)**: `adaptive_classify`, `bilinear_q8`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `box_blur_3x3`, `clip_rect`, `conv3x3_i32`, `count_non_zero`, `crop_roi`, `detect`, `diou_above`, `flip`, `gaussian_blur_3x3`, `giou_above`, `in_range`, `letterbox_unmap_rect`, `lut`, `nms`, `rect32_iou_above`, `rgb_to_gray`, `rotate`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`
