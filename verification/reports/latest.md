# RattleCV Formal Verification Coverage Report

> Reported kernel levels are review metadata. CI references identify historical builds. This script checks inventory consistency, not the mathematical strength of theorems or the current run status.

Kernel run: 52518453788 (8abcf7a). Inputs match: True.
Missing path inventories or controls among L4 candidates: none.
Constant value, type and export checks: 163/163. These checks do not establish public contract proofs.

| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (Original non-Python ops) | 50/266 | 0 | 50/266 | 0 | 266/266 |
| A + B (All operators) | 50/312 | 0 | 96/312 | 0 | 312/312 |
| A + B + C (All public symbols) | 50/551 | 0 | 245/551 | 0 | 551/551 |

## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)

| Type | Audited | Awaiting CI | Remaining including pending |
| --- | ---: | ---: | ---: |
| C_constant | 133/163 | 0 | 30 |
| C_class | 4/33 | 0 | 29 |
| C_gui | 9/32 | 0 | 23 |
| C_debug | 0/8 | 0 | 8 |
| C_nonfree_api | 3/3 | 0 | 0 |

- **Public contract proofs**: ADAPTIVE_THRESH_GAUSSIAN_C, ADAPTIVE_THRESH_MEAN_C, BORDER_CONSTANT, BORDER_REFLECT, BORDER_REFLECT_101, BORDER_REPLICATE, BORDER_WRAP, CHAIN_APPROX_NONE, CHAIN_APPROX_SIMPLE, CMP_EQ, CMP_GE, CMP_GT, CMP_LE, CMP_LT, CMP_NE, COLORMAP_AUTUMN, COLORMAP_BONE, COLORMAP_CIVIDIS, COLORMAP_COOL, COLORMAP_DEEPGREEN, COLORMAP_HOT, COLORMAP_HSV, COLORMAP_INFERNO, COLORMAP_JET, COLORMAP_MAGMA, COLORMAP_OCEAN, COLORMAP_PARULA, COLORMAP_PINK, COLORMAP_PLASMA, COLORMAP_RAINBOW, COLORMAP_SPRING, COLORMAP_SUMMER, COLORMAP_TURBO, COLORMAP_TWILIGHT, COLORMAP_TWILIGHT_SHIFTED, COLORMAP_VIRIDIS, COLORMAP_WINTER, COLOR_BGR2BGRA, COLOR_BGR2GRAY, COLOR_BGR2HSV, COLOR_BGR2LAB, COLOR_BGR2RGB, COLOR_BGR2YCrCb, COLOR_BGRA2BGR, COLOR_BGRA2GRAY, COLOR_GRAY2RGB, COLOR_HLS2RGB, COLOR_HSV2BGR, COLOR_HSV2RGB, COLOR_LAB2BGR, COLOR_LAB2RGB, COLOR_RGB2BGR, COLOR_RGB2GRAY, COLOR_RGB2HLS, COLOR_RGB2HSV, COLOR_RGB2LAB, COLOR_RGB2RGBA, COLOR_RGB2XYZ, COLOR_RGB2YCrCb, COLOR_RGBA2GRAY, COLOR_RGBA2RGB, COLOR_XYZ2RGB, COLOR_YCrCb2BGR, COLOR_YCrCb2RGB, CONTOURS_MATCH_I1, CONTOURS_MATCH_I2, CONTOURS_MATCH_I3, DICT_5X5_100, DICT_6X6_250, DIST_C, DIST_HUBER, DIST_L1, DIST_L2, DMatch, Frame, HISTCMP_BHATTACHARYYA, HISTCMP_CHISQR, HISTCMP_CORREL, HISTCMP_INTERSECT, IMREAD_COLOR, IMREAD_GRAYSCALE, IMREAD_UNCHANGED, INTER_CUBIC, INTER_LINEAR, INTER_NEAREST, KeyPoint, LMEDS, MARKER_CROSS, MARKER_DIAMOND, MARKER_SQUARE, MARKER_STAR, MARKER_TILTED_CROSS, MARKER_TRIANGLE_DOWN, MARKER_TRIANGLE_UP, MORPH_BLACKHAT, MORPH_CLOSE, MORPH_CROSS, MORPH_ELLIPSE, MORPH_GRADIENT, MORPH_HITMISS, MORPH_OPEN, MORPH_RECT, MORPH_TOPHAT, NORM_INF, NORM_L1, NORM_L2, NORM_MINMAX, NonFreeAlgorithmError, RANSAC, REDUCE_AVG, REDUCE_MAX, REDUCE_MIN, REDUCE_SUM, RETR_CCOMP, RETR_EXTERNAL, RETR_LIST, RETR_TREE, ROTATE_180, ROTATE_90_CLOCKWISE, ROTATE_90_COUNTERCLOCKWISE, THRESH_BINARY, THRESH_BINARY_INV, THRESH_OTSU, THRESH_TOZERO, THRESH_TOZERO_INV, THRESH_TRIANGLE, THRESH_TRUNC, TM_CCOEFF, TM_CCOEFF_NORMED, TM_CCORR, TM_CCORR_NORMED, TM_SQDIFF, TM_SQDIFF_NORMED, WARP_INVERSE_MAP, WARP_POLAR_LINEAR, WARP_POLAR_LOG, __version__, absdiff, accumulate, accumulate_product, accumulate_square, accumulate_weighted, adaptive_classify, add, add_weighted, algorithm_info, aruco_generate_marker, bilinear_q8, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, box_blur_3x3, calc_back_project, calc_hist, calibration_matrix_values, check_range, clip_line, clip_rect, command, compare_hist, compare_mask, compute_correspond_epilines, compute_ecc, conv3x3_i32, convert_scale_abs, convexity_defects, count_non_zero, create_hanning_window, crop_roi, current_ui_framework, decompose_projection_matrix, detect, dilate_3x3, diou_above, divide, ellipse2poly, encode, erode_3x3, estimate_affine_partial_2d, extract_channel, flip, gaussian_blur_3x3, get_gabor_kernel, get_optimal_dft_size, get_optimal_new_camera_matrix, get_trackbar_pos, get_window_image_rect, get_window_property, giou_above, group_rectangles, have_image_reader, have_image_writer, hconcat, images_from_blob, in_range, insert_channel, invert_affine_transform, is_contour_convex, letterbox_unmap_rect, list_algorithms, lut, magnitude, mean, mean_std_dev, merge, min_max_loc, mix_channels, multiply, nms, nonfree_enabled, norm, patch_nans, pixel_max, pixel_min, poll_key, read_optical_flow, rect32_iou_above, reduce, reduce_arg_max, reduce_arg_min, repeat, reproject_image_to_3d, rgb_to_gray, rotate, sampson_distance, save_window_parameters, scale_add, set_mouse_callback, sobel_mag_3x3, soft_nms_score, sort, sort_idx, split, sqrt, stereo_rectify, subtract, sum_elems, swap_rb, threshold_binary, transpose, vconcat, wait_key, wait_key_ex, write_optical_flow
- **Public contracts awaiting CI**: none
- **Registered negative controls in `scripts/verify.sh`**: 74
- **Kernel level distribution**: `{'L0': 224, 'L1': 0, 'L2': 267, 'L3': 10, 'L4': 50, 'L5': 0}`
- **CI-Verified Kernel L4 symbols (50)**: `absdiff`, `accumulate`, `accumulate_product`, `accumulate_square`, `accumulate_weighted`, `adaptive_classify`, `add`, `add_weighted`, `bilinear_q8`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `box_blur_3x3`, `calc_hist`, `clip_rect`, `compare_mask`, `conv3x3_i32`, `convert_scale_abs`, `count_non_zero`, `crop_roi`, `detect`, `dilate_3x3`, `diou_above`, `divide`, `erode_3x3`, `flip`, `gaussian_blur_3x3`, `giou_above`, `in_range`, `letterbox_unmap_rect`, `lut`, `magnitude`, `mean_std_dev`, `min_max_loc`, `multiply`, `nms`, `patch_nans`, `pixel_max`, `pixel_min`, `rect32_iou_above`, `rgb_to_gray`, `rotate`, `scale_add`, `sobel_mag_3x3`, `soft_nms_score`, `sqrt`, `subtract`, `swap_rb`, `threshold_binary`
- **Pending CI Kernel L4 symbols (0)**:
