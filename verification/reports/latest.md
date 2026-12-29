# RattleCV Formal Verification Coverage Report

> Reported kernel levels are review metadata. CI references identify historical builds. This script checks inventory consistency, not the mathematical strength of theorems or the current run status.

Kernel run: 52108904262 (61bd652). Inputs match: True.
Missing path inventories or controls among L4 candidates: none.
Constant value, type and export checks: 163/163. These checks do not establish public contract proofs.

| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (Original non-Python ops) | 43/266 | 4 | 27/266 | 20 | 266/266 |
| A + B (All operators) | 43/312 | 4 | 30/312 | 50 | 312/312 |
| A + B + C (All public symbols) | 43/551 | 4 | 120/551 | 63 | 551/551 |

## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)

| Type | Audited | Awaiting CI | Remaining including pending |
| --- | ---: | ---: | ---: |
| C_constant | 74/163 | 13 | 89 |
| C_class | 4/33 | 0 | 29 |
| C_gui | 9/32 | 0 | 23 |
| C_debug | 0/8 | 0 | 8 |
| C_nonfree_api | 3/3 | 0 | 0 |

- **Public contract proofs**: COLORMAP_AUTUMN, COLORMAP_BONE, COLORMAP_CIVIDIS, COLORMAP_COOL, COLORMAP_DEEPGREEN, COLORMAP_HOT, COLORMAP_HSV, COLORMAP_INFERNO, COLORMAP_JET, COLORMAP_MAGMA, COLORMAP_OCEAN, COLORMAP_PARULA, COLORMAP_PINK, COLORMAP_PLASMA, COLORMAP_RAINBOW, COLORMAP_SPRING, COLORMAP_SUMMER, COLORMAP_TURBO, COLORMAP_TWILIGHT, COLORMAP_TWILIGHT_SHIFTED, COLORMAP_VIRIDIS, COLORMAP_WINTER, COLOR_BGR2BGRA, COLOR_BGR2GRAY, COLOR_BGR2HSV, COLOR_BGR2LAB, COLOR_BGR2RGB, COLOR_BGR2YCrCb, COLOR_BGRA2BGR, COLOR_BGRA2GRAY, COLOR_GRAY2RGB, COLOR_HLS2RGB, COLOR_HSV2BGR, COLOR_HSV2RGB, COLOR_LAB2BGR, COLOR_LAB2RGB, COLOR_RGB2BGR, COLOR_RGB2GRAY, COLOR_RGB2HLS, COLOR_RGB2HSV, COLOR_RGB2LAB, COLOR_RGB2RGBA, COLOR_RGB2XYZ, COLOR_RGB2YCrCb, COLOR_RGBA2GRAY, COLOR_RGBA2RGB, COLOR_XYZ2RGB, COLOR_YCrCb2BGR, COLOR_YCrCb2RGB, CONTOURS_MATCH_I1, CONTOURS_MATCH_I2, CONTOURS_MATCH_I3, DICT_5X5_100, DICT_6X6_250, DMatch, Frame, HISTCMP_BHATTACHARYYA, HISTCMP_CHISQR, HISTCMP_CORREL, HISTCMP_INTERSECT, KeyPoint, MARKER_CROSS, MARKER_DIAMOND, MARKER_SQUARE, MARKER_STAR, MARKER_TILTED_CROSS, MARKER_TRIANGLE_DOWN, MARKER_TRIANGLE_UP, MORPH_BLACKHAT, MORPH_CLOSE, MORPH_CROSS, MORPH_ELLIPSE, MORPH_GRADIENT, MORPH_HITMISS, MORPH_OPEN, MORPH_RECT, MORPH_TOPHAT, NonFreeAlgorithmError, adaptive_classify, algorithm_info, bilinear_q8, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, box_blur_3x3, clip_line, clip_rect, command, conv3x3_i32, count_non_zero, crop_roi, current_ui_framework, dilate_3x3, diou_above, encode, erode_3x3, flip, gaussian_blur_3x3, get_trackbar_pos, get_window_image_rect, get_window_property, giou_above, in_range, letterbox_unmap_rect, list_algorithms, lut, nonfree_enabled, poll_key, rect32_iou_above, rgb_to_gray, rotate, save_window_parameters, set_mouse_callback, sobel_mag_3x3, soft_nms_score, swap_rb, threshold_binary, wait_key, wait_key_ex
- **Public contracts awaiting CI**: CMP_EQ, CMP_GE, CMP_GT, CMP_LE, CMP_LT, CMP_NE, REDUCE_AVG, REDUCE_MAX, REDUCE_MIN, REDUCE_SUM, ROTATE_180, ROTATE_90_CLOCKWISE, ROTATE_90_COUNTERCLOCKWISE, absdiff, accumulate, accumulate_product, accumulate_square, accumulate_weighted, add, add_weighted, calc_back_project, check_range, compare_hist, compare_mask, compute_ecc, convert_scale_abs, detect, divide, extract_channel, get_optimal_dft_size, have_image_reader, have_image_writer, hconcat, images_from_blob, insert_channel, invert_affine_transform, magnitude, mean, merge, mix_channels, multiply, nms, norm, patch_nans, pixel_max, pixel_min, read_optical_flow, reduce, reduce_arg_max, reduce_arg_min, repeat, reproject_image_to_3d, sampson_distance, scale_add, sort, sort_idx, split, sqrt, subtract, sum_elems, transpose, vconcat, write_optical_flow
- **Registered negative controls in `scripts/verify.sh`**: 70
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 268, 'L3': 12, 'L4': 47, 'L5': 0}`
- **CI-Verified Kernel L4 symbols (43)**: `absdiff`, `adaptive_classify`, `add`, `add_weighted`, `bilinear_q8`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `box_blur_3x3`, `clip_rect`, `compare_mask`, `conv3x3_i32`, `convert_scale_abs`, `count_non_zero`, `crop_roi`, `detect`, `dilate_3x3`, `diou_above`, `divide`, `erode_3x3`, `flip`, `gaussian_blur_3x3`, `giou_above`, `in_range`, `letterbox_unmap_rect`, `lut`, `magnitude`, `multiply`, `nms`, `patch_nans`, `pixel_max`, `pixel_min`, `rect32_iou_above`, `rgb_to_gray`, `rotate`, `scale_add`, `sobel_mag_3x3`, `soft_nms_score`, `sqrt`, `subtract`, `swap_rb`, `threshold_binary`
- **Pending CI Kernel L4 symbols (4)**: `accumulate`, `accumulate_product`, `accumulate_square`, `accumulate_weighted`
