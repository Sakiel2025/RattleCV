# RattleCV Formal Verification Coverage Report

| Frozen Set | Kernel L4 Proved | Public End-to-End Complete | Target |
| --- | ---: | ---: | ---: |
| A (Original non-Python ops) | 13/266 | 0/266 | 266/266 |
| A + B (All operators) | 13/312 | 0/312 | 312/312 |
| A + B + C (All public symbols) | 13/551 | 0/551 | 551/551 |

- **Registered negative controls in `scripts/verify.sh`**: 29
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 297, 'L3': 17, 'L4': 13, 'L5': 0}`
- **Kernel L4 symbols (13)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `clip_rect`, `detect`, `diou_above`, `giou_above`, `nms`, `rect32_iou_above`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`
