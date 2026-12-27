# RattleCV Formal Verification Coverage Report

> Reported kernel levels are review metadata. CI references identify historical builds. This script checks inventory consistency, not the mathematical strength of theorems or the current run status.

Kernel run: 52063491709 (4aa1414). Inputs match: False.
Missing path inventories or controls among L4 candidates: none.
Constant value, type and export checks: 163/163. These checks do not establish public contract proofs.

| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (Original non-Python ops) | 0/266 | 43 | 0/266 | 0 | 266/266 |
| A + B (All operators) | 0/312 | 43 | 0/312 | 0 | 312/312 |
| A + B + C (All public symbols) | 0/551 | 43 | 1/551 | 4 | 551/551 |

## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)

- `C_constant`: 0/163 CI-Verified (0 Pending CI)
- `C_class`: 0/33 CI-Verified
- `C_gui`: 0/32 CI-Verified
- `C_debug`: 0/8 CI-Verified
- `C_nonfree_api`: 1/3 CI-Verified

- **Public contract proofs**: list_algorithms
- **Public contracts awaiting CI**: current_ui_framework, get_trackbar_pos, get_window_image_rect, set_mouse_callback
- **Registered negative controls in `scripts/verify.sh`**: 70
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 272, 'L3': 12, 'L4': 43, 'L5': 0}`
- **CI-Verified Kernel L4 symbols (0)**:
- **Pending CI Kernel L4 symbols (43)**: `absdiff`, `adaptive_classify`, `add`, `add_weighted`, `bilinear_q8`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `box_blur_3x3`, `clip_rect`, `compare_mask`, `conv3x3_i32`, `convert_scale_abs`, `count_non_zero`, `crop_roi`, `detect`, `dilate_3x3`, `diou_above`, `divide`, `erode_3x3`, `flip`, `gaussian_blur_3x3`, `giou_above`, `in_range`, `letterbox_unmap_rect`, `lut`, `magnitude`, `multiply`, `nms`, `patch_nans`, `pixel_max`, `pixel_min`, `rect32_iou_above`, `rgb_to_gray`, `rotate`, `scale_add`, `sobel_mag_3x3`, `soft_nms_score`, `sqrt`, `subtract`, `swap_rb`, `threshold_binary`
