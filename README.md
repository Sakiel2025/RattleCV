<div align="center">
  <img src="https://raw.githubusercontent.com/Sakiel2025/RattleCV/main/docs/assets/rattlecv-shrimp.png" alt="RattleCV" width="140" />
  <h1>RattleCV</h1>
  <p><strong>See it. Box it. Prove it.</strong></p>
  <p>
    <kbd><strong>🌐 English</strong></kbd> &nbsp; <a href="README.zh-CN.md"><kbd>简体中文</kbd></a>
  </p>
  <p>
    <a href="https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml"><img src="https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml/badge.svg?branch=main" alt="Verify RattleCV" /></a>
    <a href="https://pypi.org/project/rattlecv/"><img src="https://img.shields.io/badge/PyPI-v0.6.0-blue" alt="PyPI" /></a>
    <a href="https://github.com/Sakiel2025/RattleCV/releases/tag/v0.6.0"><img src="https://img.shields.io/badge/Release-v0.6.0-orange" alt="GitHub Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License: Apache-2.0" /></a>
  </p>
</div>

> **Supported platform: Linux x86-64 (AMD64) with AVX2 only.** The PyPI wheel requires glibc 2.28 or later and Python 3.9+.
> On Windows, install and run RattleCV inside a compatible WSL2 Linux distribution using its Python and pip. Native Windows, macOS and ARM64 are unsupported. The source distribution does not include the Rattle executables.

**Computer vision with Rattle and AnTT.** RattleCV is a computer vision library whose core algorithms are implemented entirely in Rattle, with Python bindings and a lightweight C transport layer. It provides a formally verified pipeline for confidence filtering and class-aware non-maximum suppression (NMS), alongside operators for image preprocessing, filtering, geometric transforms, feature detection, optical flow, lightweight codecs and object tracking. Formal guarantees vary by operator.

[Feature coverage](#feature-coverage) · [Quick start](#verification) · [Python](#python) · [Proofs](#what-is-verified) · [Results](#soccernet-experiments) · [Tutorial](docs/tutorial/en/README.md) · [Verification guide](docs/verification.en.md)

```bash
pip install rattlecv          # Linux x86-64 (AVX2), glibc >= 2.28
pip install "rattlecv[numpy]" # NumPy NMS and image processing
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Sakiel2025/RattleCV/main/docs/assets/rattlecv-showcase.png" alt="RattleCV Live Verified imgproc & CPU Speedup Showcase" width="100%" />
</p>

## Feature coverage

The table lists the top-level Python functions and classes in **0.6.0**. For `adaptive_detect`, install `pip install "rattlecv[adaptive]"` (NumPy only; no Numba required).

| Task | Python API |
| --- | --- |
| Detection post-processing | `detect`, `nms`, `adaptive_detect`, `adaptive_classify`, `soft_nms_score` |
| Box clipping, coordinate mapping and overlap tests | `clip_rect`, `letterbox_unmap_rect`, `rect32_iou_above`, `giou_above`, `diou_above` |
| Tracking and state estimation | `associate_greedy`, `KalmanBox` |
| Resizing, padding and cropping | `resize`, `letterbox`, `copy_make_border`, `crop_roi`, `bilinear_q8` |
| Geometric transforms and lens correction | `flip`, `rotate`, `warp_affine`, `warp_perspective`, `undistort`, `undistort_points` |
| Color conversion | `rgb_to_gray`, `rgb_to_hsv`, `hsv_to_rgb`, `nv12_to_rgb`, `swap_rb` |
| Filtering and convolution | `box_blur_3x3`, `gaussian_blur_3x3`, `median_blur_3x3`, `conv3x3_i32` |
| Thresholding and connected components | `threshold_binary`, `otsu_threshold`, `adaptive_threshold`, `connected_components`, `connected_components_with_stats` |
| Histograms, contrast and integral images | `calc_hist`, `equalize_hist`, `clahe`, `integral` |
| Morphology | `erode_3x3`, `dilate_3x3`, `erode_5x5`, `dilate_5x5`, `morphology_ex` |
| Edges and corners | `sobel_mag_3x3`, `canny`, `fast_corners` |
| Descriptors, matching and optical flow | `brief_descriptors`, `orb_descriptors`, `orb_detect_and_compute` (multi-scale pyramid + Harris ranking + QuadTree), `match_hamming`, `optical_flow_bm`, `optical_flow_lk`, `optical_flow_pyr_lk` (multi-level `f64` pyramid + `err` + `backward_check`), `pyr_down`, `harris_response` |
| Image codecs & unified I/O | `encode_pnm`, `decode_pnm`, `encode_bmp`, `decode_bmp`, `encode_qoi`, `decode_qoi`, `encode_png`, `decode_png` (RFC 2083/1951 DEFLATE), `encode_jpeg`, `decode_jpeg` (ITU-T T.81 Baseline DCT, 4:4:4/4:2:2/4:2:0), `imread`, `imwrite`, `imdecode`, `imencode` (unified magic-byte/extension file & memory I/O) |
| Pixel-level core ops, color, drawing & stats | `absdiff`, `add`, `subtract`, `pixel_min`, `pixel_max`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `in_range`, `lut`, `add_weighted`, `count_non_zero`, `min_max_loc`, `mean_std_dev`, `convert_scale_abs`, `normalize` (`MINMAX/L1/L2/INF`), `find_non_zero` (`mask` supported on `add`, `subtract`, `pixel_min`, `pixel_max`, `absdiff`, `bitwise_*`, `mean_std_dev`, `min_max_loc`, `calc_hist`, `normalize`), `cvt_color`, `rgb_to_lab`, `lab_to_rgb`, `rgb_to_ycrcb`, `ycrcb_to_rgb`, `apply_color_map` (`BONE/JET/HOT/PLASMA/INFERNO/VIRIDIS/TURBO`), `draw_rect`, `draw_line` (thick `1..64` + `LINE_AA`), `draw_circle`, `draw_ellipse` (filled & `LINE_AA`), `draw_text` (5×7 bitmap + `FONT_HERSHEY_SIMPLEX` vector font + `LINE_AA`), `get_text_size`, `polylines`, `fill_poly` |
| Arbitrary odd-kernel filters, morphology & float32/64 | `get_structuring_element`, `erode`, `dilate`, `morphology_ex` (`OPEN/CLOSE/GRADIENT/TOPHAT/BLACKHAT/HITMISS`), `get_gaussian_kernel`, `gaussian_blur`, `box_blur`, `median_blur`, `filter_2d` (up to 31×31), `pyr_up`, `sobel`, `scharr`, `laplacian` (`ksize=1/3/5/7`), `bilateral_filter` (3D RGB Euclidean), `threshold` (5 modes + `OTSU`/`TRIANGLE`), `adaptive_threshold` (`MEAN_C`/`GAUSSIAN_C`), `canny` (`aperture=3/5/7`, `L2`), `connected_components` (4/8-conn), `match_template` (all 6 modes, Gray/RGB + `mask`), `good_features_to_track` (pure Rattle + `mask`/Harris), `corner_sub_pix`, `remap` (`f64` sub-pixel), `warp_affine`/`warp_perspective`/`undistort` (`INTER_NEAREST/LINEAR/CUBIC`, 5 borders, `new_camera_matrix`; core filters/resize/warp/remap/threshold also support `float32`/`float64`) |
| Contours, shape geometry, Hough, segmentation & 3D calib | `find_contours` (Suzuki-Abe with holes, `RETR_EXTERNAL/LIST/CCOMP/TREE`, `CHAIN_APPROX_NONE/SIMPLE`), `draw_contours`, `convex_hull`, `contour_area`, `arc_length`, `bounding_rect`, `min_area_rect`, `box_points`, `min_enclosing_circle`, `fit_line` (`L2/L1/HUBER`), `moments` (24 0th–3rd order components), `hu_moments` (7 Hu invariants), `point_polygon_test` (`measure_dist=True/False`), `approx_poly_dp`, `distance_transform` (`DIST_L1`, Felzenszwalb `DIST_L2`, `DIST_C`), `distance_transform_with_labels` (Voronoi), `hough_lines_p`, `hough_circles`, `watershed`, `flood_fill`, `grabcut`, `get_rotation_matrix_2d`, `get_affine_transform`, `get_perspective_transform`, `estimate_affine_2d`, `find_homography` (`RANSAC`/`LMEDS` + Hartley-LM), `rodrigues`, `project_points`, `solve_pnp`, `solve_pnp_ransac`, `find_fundamental_mat`, `find_essential_mat`, `triangulate_points` |
| Modern CV & beyond-OpenCV kernels | `obb_iou`, `obb_nms` (exact Sutherland-Hodgman rotated NMS), `hungarian` (exact $O(N^3)$ assignment), `ciou`, `wbf` (Weighted Boxes Fusion), `bytetrack_associate` (two-stage MOT), `guided_filter` (He Kaiming $O(N)$), `ssim` (Wang et al. 11×11 Gaussian + map), `slic_superpixels` (5D LAB+XY), `msrcr_retinex` (multi-scale Retinex), `dehaze_dcp` (Dark Channel Prior + guided filter), `marching_squares` (sub-pixel iso-contours), `laplacian_blend` (multi-band pyramid blend), `kmeans_pp`, `quantize_colors`, `fft_2d`, `ifft_2d`, `phase_correlate`, `umap_embed` (2D UMAP) |
| Pure-Rattle native GUI & terminal preview | `named_window`, `imshow` (with `inspect=True` Pixel Inspector, `history=N` QOI ring buffer, float auto-normalization), `resize_window`, `move_window`, `set_window_title`, `set_window_property`, `get_window_property`, `get_window_image_rect`, `save_window_parameters`, `load_window_parameters`, `create_trackbar`, `get_trackbar_pos`, `set_trackbar_pos`, `set_trackbar_min`, `set_trackbar_max`, `create_button`, `display_overlay`, `display_status_bar`, `set_mouse_callback`, `select_roi`, `select_rois`, `wait_key`, `wait_key_ex`, `poll_key`, `current_ui_framework`, `start_window_thread`, `destroy_window`, `destroy_all_windows`, `serve`, `enable_history`, `set_inspect`, `term_show` |
| Interactive CV debugging & validation suite | `diff_heatmap` (verified `op 102`), `compare` (MAE/RMSE/PSNR/heatmap), `inspect_detections` (NMS suppression trace & FP32 vs exact IoU divergence), `tensor_view` (float/multi-dim tensors & NaN/Inf detection), `capture_on` (QOI anomaly clip capture), `pipeline` / `PipelineInspector` (visual step profiler), `export_case`, `verify_case` (reproducible failure bundles) |
| Batch processing, workers, SHM and parallelism | `Frame`, `run_batch`, `Worker`, `ExtraWorker`, `ExtraWorkerPool`, `command`, `encode` |

- `detect` processes candidate boxes. `soft_nms_score` updates one candidate’s score against one retained box. The GIoU and DIoU tests compare the metric with `p/q - 1`, while the IoU test uses `p/q`.
- Connected components support 4- and 8-connectivity, `morphology_ex` supports `OPEN`/`CLOSE`/`GRADIENT`/`TOPHAT`/`BLACKHAT`/`HITMISS` with arbitrary odd structuring elements, and `fast_corners` returns a FAST-9 mask.
- `brief_descriptors` / `orb_descriptors` extract 256-bit (32-byte) binary descriptors, and `orb_detect_and_compute` provides a 1.2× 8-level pyramid with QuadTree distribution and continuous angles. `match_hamming` supports `max_dist` and an integer Lowe's ratio test. `optical_flow_bm`, `optical_flow_lk`, and `optical_flow_pyr_lk` provide integer SAD block-matching, Q4 fixed-point Lucas-Kanade, and `f64` multi-level pyramidal LK with `err` and `backward_check`.
- Image codecs support P5/P6 PNM (PGM/PPM), 24-bit uncompressed BMP, RGB/RGBA QOI, RFC 2083/1951 PNG, and ITU-T T.81 Baseline JPEG, with unified `imread`/`imwrite`/`imdecode`/`imencode`; all decoders are `#[total]` and bounds-checked so malformed or truncated inputs safely raise `ValueError`.
- `ExtraWorker(shm_bytes=...)` enables Linux `memfd` shared-memory transport, and `ExtraWorkerPool` runs multiple persistent workers in parallel for multi-frame batches and strip-parallel single-image filters (scheduling and memory mapping sit outside the formal proof boundary).
- `threshold_binary`, `erode_3x3`, `dilate_3x3`, morphological gradient (`saturating_sub`), `absdiff`, and `bitwise_*` use native Rattle `std::simd` (`u8x32`) vector kernels while preserving `proved = True` (emitting AVX2 `%ymm` instructions).

**Verification tiers vary by layer.** To state guarantees precisely, RattleCV distinguishes four layers:
1. **Functional semantic proofs (AnTT)**: End-to-end functional specifications for the integer detection `pipeline` (stable ranking, confidence filtering, exact class-aware NMS), pixel-level specs for core `resize`/filter/color kernels, histogram sum conservation (`sum(hist) == n`), plus flagship semantic theorems for `adaptive_bounds_u16`/`adaptive_classify_u16`/`adaptive_nms_f64` (interval soundness `i_lo ≤ i_hi`, `u_lo ≤ u_hi`, cutoff/ranked/distinctness `AdaptiveKept`, `refines ≤ comps`), `hungarian_f64` (valid column range, one-to-one partial bijection / injectivity, and IEEE-754 cost-gating `cost[r, c] ≤ max_cost`), `obb_iou_pair_f64` (IEEE-754 `0.0 ≤ result ≤ 1.0`, non-NaN), `obb_nms_f64` (valid & pairwise-distinct indices), and `wbf_fuse_f64` (non-empty clusters).
2. **Memory, bounds, overflow safety & termination (`#[total]`)**: All Rattle compute kernels (including 72-limb exact IoU, codecs, and extended `op 33–190` operators) are formally proved free of OOB access, integer overflow/underflow, division by zero, and non-termination, with explicit output-length/bound postconditions.
3. **Compilation & x86-64 machine-code verification**: All three standalone CLIs (`cvpipe`, `cvextra`, `cvgui`) are compiled with `proved = True`, checked against `.verdict` files, and validated for native vs `x86-run` byte-for-byte execution equivalence.
4. **Python bindings, C transport & differential tests (outside the proof boundary)**: Parameter validation, IPC/SHM transport, GUI/process orchestration, light adapter logic (such as `connected_components` float centroids, `moments` `cx`/`cy`, and `letterbox` returned scale), and numerical correctness against OpenCV, NumPy, and `fractions.Fraction`.

**Additional Rattle APIs** include [matrix multiplication and transpose, 3D dot and cross products, and pinhole projection](vision/src/lib.rt), plus the [one-dimensional Kalman filter](tracker/src/lib.rt). These have no standalone top-level Python bindings.

**Current scope.** RattleCV implements its computer vision kernels (including standard NMS, adaptive-precision FP64 NMS with exact binary64 rational IoU, geometry/filtering/morphology, Suzuki-Abe contours, 24 moments + Hu invariants, Felzenszwalb L2 distance transform, Hartley+LM RANSAC homography, ORB/optical flow, and pure-Rattle codecs) in Rattle, with Python and C providing bindings, input quantization, orchestration, transport, and minimal adapter logic (such as final float centroid division and the returned letterbox float scale). RattleCV includes pure-Rattle codecs (P5/P6 PNM, 24-bit uncompressed BMP, RGB/RGBA QOI, RFC 2083/1951 PNG, and ITU-T T.81 Baseline JPEG) and a pure-Rattle native WebGUI / live stream & terminal preview (`cvgui` + `imshow`, `compare`, `inspect_detections`, `tensor_view`, `create_trackbar`, `set_mouse_callback`, `select_roi`, `wait_key`, `term_show`), and does not currently provide video capture or file I/O (`videoio`), neural network inference (`dnn`), or GPU acceleration. Upstream Rattle supports C ABI shared libraries (`extern "C"`), but foreign-called exports require `proved = False`; RattleCV uses standalone verified executables over IPC to preserve full executable proofs.

## What is verified?

```text
Typed detections (xyxy, class, score)
  → stable descending sort → confidence cutoff → reorder detections
  → class-aware greedy NMS → retained original indices
```

The [Rattle implementation](pipeline/src/lib.rt) satisfies the [AnTT Output contract](pipeline/specs/Lib.antt) for valid, non-empty rectangles with u16 coordinates and a rational threshold 0 ≤ p/q ≤ 1, q > 0. An empty input list is valid.

| Stage | Guarantee |
| --- | --- |
| [Stable ranking](sort/specs/Lib.antt) | Every input index occurs exactly once. Equal scores retain input order. |
| [Filtering and reordering](pipeline/specs/Lib.antt) | The retained prefix contains exactly the scores at or above the cutoff. Each copied record matches its original index. |
| [Geometry and NMS](rattlecv/specs/Lib.antt) | Suppression requires a previously kept box of the same class with strictly greater IoU than the threshold. Equality keeps the candidate eligible. |
| [Output](pipeline/proofs/Lib.antt) | The result contains the original indices selected by the keep mask, in ranked order. |

The integer kernel compares `intersection × q > union × p` without floating-point division. The proof starts with typed detections and ends with indices. It excludes model inference, coordinate conversion, binary I/O and the C transport.

### Proof reach (Contract → MIR → x86 bytes → x86 model)

| Step | Scope in RattleCV | How it is checked |
| --- | --- | --- |
| **1. Contract** | `requires`, `ensures` and `#[total]` clauses across `rattlecv`, `sort`, `pipeline`, `metrics`, `vision`, `tracker`, `cli`, `extra_cli` | Checked on build via `scripts/verify.sh` |
| **2. MIR** | The build checks the declared proof obligations. The script checks for nonempty `.typing` files for six libraries. | `scripts/verify.sh --negative` adds 27 negative controls. |
| **3. x86 bytes** | All three CLIs (`cvpipe`, `cvextra`, `cvgui`) must be executable static-PIE x86-64 ELFs with no adjacent `.unproved` file. | `scripts/verify.sh` compares each executable with its `.verdict` file when that file exists and is nonempty. |
| **4. x86 model** | Checks native vs `x86-run` **machine-code execution equivalence** (byte-for-byte identical outputs across `cvpipe` and `cvextra` `op 33–88, 91–211`), plus decoding checks on 4 `cvpipe` frames and response-length sanity checks on `cvextra`. Algorithmic numerical accuracy is verified separately by Python differential tests. | [Model checks](scripts/verify-x86-model.sh) |

## Adaptive precision NMS

Rounding the coordinates of tiny boxes can change IoU by almost 1, even with a fine grid. The [error analysis](docs/quantization.en.md) derives a conservative interval [L, H] for each pair from its rounded endpoints.

| Condition for threshold τ | Decision for the current pair |
| --- | --- |
| L > τ | Suppress the candidate. |
| H ≤ τ | Continue checking other kept boxes. |
| L ≤ τ < H | Compare the stored binary64 coordinates exactly using integer arithmetic. |

The [adaptive kernel](metrics/src/lib.rt) runs in verified Rattle using `#[total]` integer bounds and 72-limb exact binary64 rational arithmetic (exposed via `cvextra` `op 77/78` and the [Python wrapper](python/adaptive.py), with no Numba required), refining only ambiguous comparisons while preserving score quantization and tie rules. The [independent Fraction tests](python/test_adaptive.py) cover boundary cases and randomized inputs.

## SoccerNet experiments

<p align="center">
  <img src="https://raw.githubusercontent.com/Sakiel2025/RattleCV/main/docs/assets/rattlecv-pipeline.gif" alt="Integer-Pixel vs Adaptive Exact NMS on real SoccerNet SNMOT-116" width="100%" />
</p>

**The adaptive method matched the ordered FP64 output on all 36,750 frames.** Only 1,899 of 41,284,030 comparisons (0.00460%) required exact refinement.

The paired experiment used 5,232,408 pre-NMS candidates from 49 sequences, with 750 consecutive frames each. All variants used the same scores, class labels and strict IoU threshold of 0.3. Only the coordinates used for NMS changed. Tracking used the original coordinates of the selected detections.

| NMS coordinates | Frames differing from FP64 | HOTA | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: |
| FP64 baseline | 0 | 50.455988 | 81.653255 | 52.263626 |
| Whole pixels | 1,119 | 50.475365 | 81.662466 | 52.281502 |
| 1/32 pixel | 33 | 50.456101 | 81.653963 | 52.263618 |
| 1/32 pixel + adaptive refinement | **0** | 50.455988 | 81.653255 | 52.263626 |

A frame counts as different if any retained index or its position changes. The [grid cross-check](benchmarks/check_grid.py) matched the Rattle executable on all frames at 1/32-pixel precision. The tracker used adjacent-frame Hungarian matching. These sequences were used during development, so the results measure numerical sensitivity under this protocol. Changes in selected boxes can move tracking metrics in either direction.

[Tracking protocol and reproduction](benchmarks/tracking.en.md) · [Raw metrics](benchmarks/results/tracking.json) · [FP32 and threshold stress tests](benchmarks/README.en.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| [rattlecv/](rattlecv/) | Rectangle geometry, exact IoU and class-aware NMS |
| [metrics/](metrics/) | GIoU and DIoU comparisons, linear Soft-NMS score decay and adaptive interval classification |
| [vision/](vision/) | Whole-image resize/bilinear/blur/conv, BT.601 RGB-to-gray, box clipping, letterbox unmap, matrix ops and 3D pinhole projection |
| [tracker/](tracker/) | One-to-one greedy IoU association and fixed-point Kalman filter (`Kalman1D` / `KalmanBox`) |
| [sort/](sort/) | Stable index sorting and confidence cutoff |
| [pipeline/](pipeline/) | End-to-end contract from typed detections to retained input indices |
| [native/](native/) | Linux C transport for a persistent Rattle process |
| [cli/](cli/) | Binary stream processor (`cvpipe`) calling the verified pipeline |
| [extra_cli/](extra_cli/) | Binary stream processor (`cvextra`) exposing metrics, vision and tracker kernels |
| [nonfree/](nonfree/) | Optional default-OFF nonfree backend (`cvnonfree`, requires `--//nonfree:enable_nonfree=true`) |
| [python/](python/) | Python interface, example and PyTorch differential tests |
| [benchmarks/](benchmarks/README.en.md) | Experiment scripts and [recorded results](benchmarks/results/) |
| [scripts/](scripts/) | Build, proof checks and negative controls |
| [docs/](docs/) | [Verification guide](docs/verification.en.md) and [tutorial](docs/tutorial/en/README.md) |

The libraries keep implementation in `src/`, mathematical contracts in `specs/` and AnTT proofs in `proofs/`.

## Verification

Use the inner `rattle/` directory of [Rattle 3237c1496](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) with a matching compiler at `build/rattle` and Bazelisk on PATH as `bazel`.

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify.sh --negative
```

RattleCV is an independent Bazel module. The script checks all six libraries and all three CLIs (`cvpipe`, `cvextra`, `cvgui`, built with Rattle `o3 = True, whole_program = True` while preserving full formal verdicts), runs twenty-four Rattle tests across five suites and checks twenty-seven deliberate errors. Only the negative controls use temporary source copies. See [verification notes](docs/verification.en.md).

## Python

### NumPy, persistent `ExtraWorker` and `imgproc` (0.6.0)

Install with `python3 -m pip install --upgrade --only-binary=rattlecv "rattlecv[numpy]"` (NumPy >=1.24). [CPU benchmark](benchmarks/opencv-cpu.md) · [OpenCV CPU roadmap](docs/opencv-cpu-roadmap.md) · [Pixel specification](vision/specs/Lib.antt)

`nms` consumes integer xyxy boxes, scores and optional class IDs in [0,65535] (and `rect32_iou_above` supports 32-bit coordinates via `u128` exact arithmetic). A persistent `Worker` avoids starting a process per frame. Keep the scores in their original integer scale. Floating-point inputs are rejected to avoid silent rounding.

`resize` accepts uint8 HW or HWC arrays (1, 3 or 4 channels) up to **8192×8192**. Input requirements vary by operator. For example, `canny`, `calc_hist`, `connected_components` and `fast_corners` require single-channel uint8 images. The following operations also support `uint16` images — `threshold_binary`, `resize("nearest")`, `crop_roi`, `flip`, and `rotate`. `resize` supports `nearest` (native zero-split HWC3 & HWC4), `bilinear`, `linear_opencv` / `bilinear_center`, `area` (neither dimension may increase), and `cubic` (OpenCV `a = -0.75`).

CPU image operations support strided multichannel views in `crop_roi`, constant, replicate and reflect-101 borders in `gaussian_blur_3x3`, and five distortion coefficients in `undistort` (`k1, k2, p1, p2, k3`). The histogram proof establishes `sum(hist) == n` for n pixels.

For uint8 HWC3 inputs, `letterbox(..., swap_rb=True)` combines channel swapping, resizing and padding in one request. The grayscale and four-channel paths ignore `swap_rb`.

> **New in `0.6.0`**: Core numerical kernels implemented in Rattle (`#[total]`, `proved = True` for memory/bounds/overflow safety and termination, with Python bindings/orchestration and OpenCV/NumPy differential tests):
> - **Core SIMD, stats, masks, colormaps & float32/64 (`op 79–85, 103–108, 155–158, 187`)**: `add`, `subtract`, `pixel_min`, `pixel_max`, `absdiff`, `bitwise_and/or/xor/not`, `in_range`, `lut`, `add_weighted`, `count_non_zero`, `min_max_loc`, `mean_std_dev`, `convert_scale_abs`, `normalize`, `find_non_zero`, `apply_color_map` (`mask` parameter supported on `add`, `subtract`, `pixel_min`, `pixel_max`, `absdiff`, `bitwise_*`, `mean_std_dev`, `min_max_loc`, `calc_hist`, `normalize`), plus native `float32`/`float64` filtering, resize, warp, remap and threshold.
> - **Arbitrary odd kernels, filtering, color, codecs & features (`op 91–99, 109–114, 130–147, 159–161, 168`)**: `erode`/`dilate`/`morphology_ex` (`TOPHAT`/`BLACKHAT`/`HITMISS`), `gaussian_blur`, `box_blur`, `median_blur`, `filter_2d`, `sobel`, `laplacian` (`ksize=1/3/5/7`), `scharr`, `remap` (`f64`), `bilateral_filter` (3D RGB), `match_template` (6 modes, RGB + `mask`), `good_features_to_track` (with `mask`), `corner_sub_pix`, `pyr_down`/`pyr_up`, `cvt_color` (`LAB`/`YCrCb`), `orb_detect_and_compute` (1.2× 8-level + QuadTree + continuous angle), `optical_flow_pyr_lk` (`f64` + `err` + `backward_check`), `encode_png`/`decode_png`, `encode_jpeg`/`decode_jpeg`, `imread`/`imwrite`/`imdecode`/`imencode`.
> - **Contours, geometry, drawing, Hough, segmentation & 3D calib (`op 86–88, 100, 115–129, 148–152, 162–172, 184, 188–190`)**: Suzuki-Abe `find_contours`, `moments` (24 0th–3rd order components) + 7 `hu_moments`, Felzenszwalb `DIST_L2` + Voronoi `distance_transform_with_labels`, `min_area_rect`, `box_points`, `min_enclosing_circle`, `fit_line`, `hough_lines_p`, `hough_circles`, `watershed`, `flood_fill`, `grabcut`, `draw_ellipse`, `get_text_size`, `LINE_AA` + `FONT_HERSHEY_SIMPLEX`, `estimate_affine_2d`, `find_homography` (`RANSAC`/`LMEDS` + Hartley-LM), `rodrigues`, `project_points`, `solve_pnp`/`solve_pnp_ransac`, `find_fundamental_mat`, `find_essential_mat`, `triangulate_points`.
> - **Modern CV & beyond-OpenCV kernels (`op 173–183, 185–186`)**: `obb_iou`/`obb_nms`, `hungarian`, `ciou`, `wbf`, `bytetrack_associate`, `guided_filter`, `ssim`, `slic_superpixels`, `msrcr_retinex`, `dehaze_dcp`, `marching_squares`, `laplacian_blend`, `kmeans_pp`/`quantize_colors`, `fft_2d`/`ifft_2d`/`phase_correlate`, `umap_embed`.
> - **Interactive GUI & CV Debugging Suite (`cvgui`, `op 101–102`)**: `imshow`, `compare` (Image Diff), `inspect_detections`, `tensor_view`, QOI-compressed `history` & `capture_on`, `pipeline`, `serve`, `export_case` / `verify_case`, `term_show`.
>
> **Unreleased (`main` branch, since `v0.6.0`)** *(remember to fold into the next release notes when publishing)*:
> - **Core math, linalg, DFT/DCT, color & OpenCV parity (`op 191–197`)**: `flip(-1)`, `uint16` bilinear/cubic `resize` + `fx`/`fy`, float `canny` thresholds, 5-pt `find_essential_mat` / 7-pt `find_fundamental_mat` (without-replacement sampling), 5-mode `copy_make_border`, float/scalar `add`/`subtract`/`absdiff`/`pixel_min`/`pixel_max`/`add_weighted`, `multiply`/`divide`/`scale_add`/`magnitude`/`phase`/`cart_to_polar`/`polar_to_cart`/`exp`/`log`/`pow`/`sqrt`/`patch_nans`/`check_range`/`compare_mask`/`mul_spectrums`, 3-channel `lut`, all 22 `COLORMAP_*` presets + custom LUT, `gemm`/`mul_transposed`/`solve`/`invert`/`determinant`/`eigen`/`svd`/`calc_covar_matrix`/`pca_compute`/`pca_project`/`mahalanobis`, arbitrary-size 2D `dft`/`idft` & `dct`/`idct`, extended `cvt_color` (`HLS`/`XYZ`/`BGR2*`/`RGBA*`), 2D/3D `perspective_transform` & 3D `fit_line`, `WARP_INVERSE_MAP`, `pyr_up(..., dstsize=...)`, `erode`/`dilate(..., iterations=...)`, `uint16` `threshold`, plus `split`/`merge`/`mix_channels`/`hconcat`/`vconcat`/`repeat`/`transpose`/`sum_elems`/`mean`/`norm`/`reduce`/`sort`/`sort_idx`.
> - **`calib3d`, `imgproc`, `video/tracking` & `photo` (`op 198–201`)**: `decompose_essential_mat`, `recover_pose`, `compute_correspond_epilines`, `sampson_distance`, 8-coeff `init_undistort_rectify_map`, `get_optimal_new_camera_matrix`, `estimate_affine_partial_2d`, `decompose_projection_matrix`, `compose_rt`, `calibration_matrix_values`, `find_chessboard_corners`, `draw_chessboard_corners`, `calibrate_camera`; standard `(rho, theta)` `hough_lines`, `warp_polar`, `fit_ellipse`, full-map `corner_harris` / `corner_min_eigen_val`, `is_contour_convex`, `convexity_defects`, `match_shapes`, `invert_affine_transform`, `get_rect_sub_pix`, `sep_filter_2d`, `get_gabor_kernel`, `create_hanning_window`, `compare_hist`, `calc_back_project`, `accumulate*`, `arrowed_line`, `draw_marker`, `clip_line`, `ellipse2poly`, `fill_convex_poly`; dense `calc_optical_flow_farneback`, `build_optical_flow_pyramid`, `.flo` I/O, `mean_shift`, `cam_shift`, `compute_ecc`/`find_transform_ecc`, generic multi-dim `KalmanFilter`, `BackgroundSubtractorMOG2`/`KNN`; `inpaint`, `fast_nl_means_denoising` / `_colored`, Poisson `seamless_clone`, `merge_mertens`, `edge_preserving_filter`, `detail_enhance`, `pencil_sketch`, `stylization`.
> - **Stereo, `features2d`/`flann`, `objdetect`/`dnn`-prep, `ml` & `stitching` (`op 202–208`)**: `StereoBM`/`StereoSGBM` (real semi-global path aggregation, `op 206`), `stereo_rectify`, `reproject_image_to_3d`, `filter_speckles`; multi-octave DoG `SIFT`, `AKAZE`/`KAZE`/`BRISK`/`MSER`, `KeyPoint`, `DMatch`, `BFMatcher`, `FlannIndex` (KD-Tree & LSH), `draw_keypoints`, `draw_matches`; `HOGDescriptor`, `group_rectangles`, `nms_boxes`, `blob_from_image`/`blob_from_images`/`images_from_blob`; linear `SVM`, `KNearest`, `Stitcher`, `have_image_reader`/`have_image_writer`.
> - **Classical ML, markers, fisheye, hand-eye & extended codecs (`op 209–211`)**: `DTrees`, `RTrees`, `Boost`, `ANN_MLP`, `EM`; `CascadeClassifier`, `QRCodeDetector`, `ArUcoDetector`/`aruco_generate_marker` (`DICT_4X4_50`/`5X5_100`/`6X6_250`), Kannala-Brandt `fisheye`, `calibrate_hand_eye`; pure-Rattle `encode_exr`/`decode_exr` (OpenEXR Float32), `encode_tiff_multi`/`decode_tiff_multi`/`imreadmulti`/`imwritemulti` (uncompressed & PackBits), `encode_webp_lossless`/`decode_webp_lossless`, plus unified `imread`/`imwrite`/`imdecode`/`imencode` dispatch and malformed-input hardening.
> - **Opt-in Nonfree isolation, algorithm registry & PEP 561 typing**: default-OFF `//nonfree:cvnonfree`, `NonFreeAlgorithmError`, `nonfree_enabled()`, `algorithm_info()`, `list_algorithms()`, machine-readable registry ([`algorithm_registry.json`](python/rattlecv/_assets/algorithm_registry.json)), [`PATENTS.md`](PATENTS.md), modular Python domain submodules, and PEP 561 `py.typed` + auto-generated `__init__.pyi` stubs ([`docs/v0.7-audit.md`](docs/v0.7-audit.md)).

With `ExtraWorker` persistent buffer and `memfd` SHM reuse (`taskset -c 2`, resolved Linux-native binary path, 5 warmup + 30 interleaved rounds; raw data in [imgproc-cpu.json](benchmarks/results/imgproc-cpu.json)), single-core 1920×1080×3 → 640×640×3 `linear_opencv` resize runs in **2.45 ms (~408 FPS)**, and single-IPC fused YOLO letterbox (BGR→RGB + resize + pad) runs in **1.70 ms (~589 FPS)**; batched 4-worker `ExtraWorkerPool` reaches **1.44 ms/frame (~694 FPS)**.

The table below compares RattleCV (out-of-process SHM + formally verified standalone binary) directly against OpenCV 5.1 (in-process C++ SIMD) on 1080p inputs across 1 core (`CPU 2`) and 4 cores (`CPU 2,4,6,8`), 30-round median (ms):

| 1080p Operator | OpenCV 1-core | RattleCV 1-core (`ExtraWorker`) | OpenCV 4-thread | RattleCV 4-worker (`Pool`) |
| --- | ---: | ---: | ---: | ---: |
| Resize `1080p→640` (`linear_opencv`) | 0.61 | 2.45 | 0.40 / frame | 1.59 / frame |
| Fused Letterbox `1080p→640` (`swap_rb`) | 0.44 | 1.70 | 0.61 / frame | 1.44 / frame |
| Gaussian Blur 3×3 (RGB) | 2.96 | 10.69 | 1.11 | 3.73 |
| Threshold Binary (Gray, SIMD) | 0.09 | 0.60 | 0.05 | 0.64 |
| Erode 3×3 (Gray, SIMD) | 0.17 | 0.71 | 0.14 | 0.68 |

```python
import numpy as np
import rattlecv as rcv  # convention: use `rcv` to coexist cleanly with `import cv2`

boxes = np.array([[0, 0, 4, 4], [0, 0, 4, 4], [5, 5, 7, 7]], dtype=np.uint16)
scores = np.array([70, 90, 80], dtype=np.uint16)
with rcv.Worker() as worker:
    keep = rcv.nms(boxes, scores, minimum=70, p=1, q=2, worker=worker)
assert keep.tolist() == [1, 2]

image = np.array([[0, 255]], dtype=np.uint8)
with rcv.ExtraWorker() as ew:
    assert rcv.resize(image, (4, 1), "bilinear", worker=ew).tolist() == [[0, 128, 255, 255]]
    assert rcv.resize(image, (4, 1), "linear_opencv", worker=ew).tolist() == [[0, 64, 191, 255]]
    assert rcv.resize(image, (4, 1), "nearest", worker=ew).tolist() == [[0, 0, 255, 255]]
```

Single-threaded CPU NMS benchmark on 196 SoccerNet frames (`taskset -c 2`, resolved Linux-native binary path, 5 warmup + 30 interleaved rounds, 32,707 candidates, 3,000 kept, 0 mismatches; raw data in [opencv-cpu.json](benchmarks/results/opencv-cpu.json) and [worker.json](benchmarks/results/worker.json), details in [CPU benchmark](benchmarks/opencv-cpu.md)):

**Same-input end-to-end comparison (starting from the same NumPy `xyxy` arrays, per-frame)**

| Implementation & path | 196-frame median (ms) | P10 – P90 (ms) | Notes |
| --- | ---: | ---: | --- |
| **RattleCV `Worker` (NumPy `xyxy`)** | **6.33** | 6.08 – 6.85 | **1.23× faster than OpenCV list path, non-overlapping P10–P90** |
| OpenCV 5.1 (NumPy `xyxy` → `xywh` list) | 7.81 | 7.63 – 8.43 | Fastest OpenCV path starting from NumPy `xyxy` |
| OpenCV 5.1 (NumPy `xyxy` → `xywh` array) | 24.31 | 18.59 – 34.40 | Passing NumPy arrays directly |

**Pre-converted / pre-encoded comparison**

| Implementation & path | Call mode | 196-frame median (ms) | Notes |
| --- | --- | ---: | --- |
| RattleCV `cvpipe` (pre-encoded binary stream) | Single batch | **3.50** | Pre-encoded protocol buffer fed in one batch |
| OpenCV 5.1 (pre-converted `xywh` list) | Per-frame | **5.24** | Fastest per-frame path when `xywh` list already exists (P10–P90: 5.04–5.80 ms) |
| OpenCV 5.1 (pre-converted `xywh` array) | Per-frame | 17.56 | Pre-converted `xywh` NumPy array |
| RattleCV `Worker` (pre-built row list) | Per-frame | 17.19 | Legacy Python tuple-list interface |

### PyPI installation

Install the Python package from [PyPI](https://pypi.org/project/rattlecv/). The [wheel build](scripts/build-wheel.sh) bundles three Linux executables and a C transport library (`cvpipe`, `cvextra`, `cvgui`, `librcv.so`) so x86-64 Linux (AVX2) users can run `rattlecv.detect`, `rattlecv.giou_above`, `rattlecv.associate_greedy`, `rattlecv.imshow` and `rattlecv.Worker` out of the box without Bazel:

```bash
python3 -m pip install --only-binary=rattlecv rattlecv
# Optional: NumPy for NumPy and adaptive precision NMS interfaces (no Numba required)
python3 -m pip install --only-binary=rattlecv "rattlecv[adaptive]"
```

On Linux x86-64, including compatible WSL2 environments (from PyPI or after building locally from the repository root):

```bash
PYTHONPATH=python python3 - <<'PYTHON'
import rattlecv as rcv
# Half-open x1, y1, x2, y2, class ID, confidence. All fields are u16.
rows = [(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90), (5, 5, 7, 7, 1, 80)]
print(rcv.detect(rows, minimum=70, p=1, q=2))  # [1, 2]
PYTHON
```

The [batch interface](python/rattlecv/__init__.py) returns original indices in descending score order. Ties preserve input order. Confidence uses an inclusive cutoff. Only same-class overlaps strictly above p/q suppress a box. The lower-level `nms` function expects sorted input.

[Stable sort proof](sort/proofs/Lib.antt) · [CLI](cli/src/main.rt) · [Differential tests](python/test_pipeline.py) · [SoccerNet experiments](benchmarks/README.en.md)

## Streaming and adaptive Python examples

[IoU bounds and adaptive decisions](docs/quantization.en.md) · [End-to-end theorem](pipeline/specs/Lib.antt) · [Tracking and latency](benchmarks/tracking.en.md) · [CI](.github/workflows/verify.yml)

The adaptive Python path accepts floating-point xyxy coordinates, integer classes and normalized scores, requiring only NumPy (sorting, interval classification and exact binary64 rational IoU all execute in the verified Rattle `cvextra` binary). The Linux native transport uses the verified integer executable and a persistent socket. Build `cvpipe` and `cvextra` first using the verification instructions above.

```bash
bash native/build.sh
PYTHONPATH=python python3 - <<'PYTHON'
import rattlecv as rcv
ids, counts = rcv.adaptive_detect([[0,0,1,1,0,1], [0,0,0.5,1,0,0.9]], scale=1, p=1, q=2)
print(ids.tolist(), counts.tolist())  # [0, 1] [1, 1]
with rcv.Worker() as worker:
    print(worker.detect(rcv.Frame([(0,0,32,32,0,65535)])))  # [0]
PYTHON
```

### Streaming performance

On 196 frames in Linux/WSL2 (`taskset -c 2`, resolved Linux-native path), the median total time over nine measured runs was **17.39 ms** for a persistent worker (row list; **6.33 ms** via NumPy interface) versus **324.80 ms** for launching one process per frame. A single batch took **16.74 ms**, or **3.50 ms** with pre-encoded input. These timings measure interface overhead and processing together. The persistent measurement excludes worker startup.

Use `Worker` for frames arriving one at a time and `run_batch` when the full input is ready. The [C bridge](native/bridge.c) passes data over a Unix socket to a separate Rattle process. See the [benchmark](benchmarks/native.py) and [timing samples](benchmarks/results/worker.json).

## Continuous integration

[GitHub Actions](.github/workflows/verify.yml) uses path-based scope planning with four modes:
- **`light`**: Markdown/doc-only changes (fast lint/plan; skips heavy proof/build jobs).
- **`automation`**: CI/workflow/script config checks.
- **`runtime`**: Python, native C transport, and wheel packaging tests (skips `negative` and `verify-x86-model` when Rattle sources/proofs are unchanged).
- **`full`**: Complete formal verification (`scripts/verify.sh`), all 27 `negative` controls, `verify-x86-model`, Python/native tests, and wheel build (also triggerable anytime via **Run workflow**).

Bazel reuses cached dependencies and build outputs across compatible runs. The [setup script](scripts/setup-ci.sh) uses pinned upstream sources and a [third-party prebuilt compiler](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496) with archive and binary SHA-256 checks. Private datasets and weights are not required by CI.

## Rattle tutorial for beginners

No previous experience with Rust or formal verification is required. Start with the [course overview](docs/tutorial/en/README.md) or open a chapter below.

| Chapter | Topic | What you will learn |
| --- | --- | --- |
| 1 | [Rattle and project structure](docs/tutorial/en/01-project.md) | Dialects, crates, Bazel targets and build checks |
| 2 | [Syntax from the ground up](docs/tutorial/en/02-syntax.md) | Bindings, data types, control flow, generics and traits |
| 3 | [Ownership, borrowing and linear types](docs/tutorial/en/03-ownership.md) | Moves, exclusive access, Drop, Copy, Slot and Seen |
| 4 | [Proof obligations for operators](docs/tutorial/en/04-operators.md) | Overflow, indexing, conversions, shifts and NaN |
| 5 | [Contracts and type invariants](docs/tutorial/en/05-contracts.md) | Preconditions, postconditions, borrow states and models |
| 6 | [AnTT for Rattle programmers](docs/tutorial/en/06-antt.md) | Unicode notation, specifications, generated goals and tactics |
| 7 | [Loop invariants, manual proofs and trust](docs/tutorial/en/07-loops.md) | A counting loop, termination, separation logic and the trust model |
| 8 | [From maximum to exact rectangle IoU](docs/tutorial/en/08-geometry.md) | A four-file example, area bounds, intersection and threshold tests |

## Optional Nonfree Mechanism & Patent Policy

RattleCV separates algorithm **maturity** (`main` / `contrib` / `experimental`) from **distribution status** (`unreviewed` / `review_pending` / `restricted`) via a machine-readable registry ([`python/rattlecv/_assets/algorithm_registry.json`](python/rattlecv/_assets/algorithm_registry.json)). See [`PATENTS.md`](PATENTS.md) for full details.

- **Default build (`//nonfree:enable_nonfree=false`)**: Never builds or bundles `//nonfree:cvnonfree`. Currently `restricted` is empty (`[]`), and no existing public operator is disabled.
- **Runtime inspection**:
  ```python
  import rattlecv as rcv

  rcv.nonfree_enabled()                  # False in default builds (probes actual backend handshake)
  rcv.algorithm_info("dehaze_dcp")       # availability, review status, maturity & verification scope
  rcv.list_algorithms(status="review_pending")
  ```
- **Explicit local opt-in build** (requires user to hold any applicable third-party patent licenses; do not upload to default public PyPI):
  ```bash
  bazel build --//nonfree:enable_nonfree=true //nonfree:cvnonfree
  ```
- **No third-party patent warranty**: Apache-2.0 and optional build flags do not grant third-party patent licenses. Verification scope (`functional_and_safety`, `safety_and_termination`, `python_composition`, `unknown`) is reported explicitly per symbol.

## License and notice

Licensed under the [Apache License 2.0](LICENSE). RattleCV is an independent community project and is not affiliated with or endorsed by Anthropic.
