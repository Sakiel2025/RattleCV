# RattleCV Formal Verification Coverage Report

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 16/266 | 0/266 | 266/266 |
| A + B (All operators) | 16/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 16/551 | 0/551 | 551/551 |

- **Registered negative controls in `scripts/verify.sh`**: 33
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 294, 'L3': 17, 'L4': 16, 'L5': 0}`
- **Kernel L4 symbols (16)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `clip_rect`, `conv3x3_i32`, `crop_roi`, `detect`, `diou_above`, `giou_above`, `lut`, `nms`, `rect32_iou_above`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`
