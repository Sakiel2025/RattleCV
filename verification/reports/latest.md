# RattleCV Formal Verification Coverage Report

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 22/266 | 0/266 | 266/266 |
| A + B (All operators) | 22/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 22/551 | 0/551 | 551/551 |

- **Registered negative controls in `scripts/verify.sh`**: 40
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 290, 'L3': 15, 'L4': 22, 'L5': 0}`
- **Kernel L4 symbols (22)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `clip_rect`, `conv3x3_i32`, `count_non_zero`, `crop_roi`, `detect`, `diou_above`, `flip`, `gaussian_blur_3x3`, `giou_above`, `in_range`, `letterbox_unmap_rect`, `lut`, `nms`, `rect32_iou_above`, `rgb_to_gray`, `rotate`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`
