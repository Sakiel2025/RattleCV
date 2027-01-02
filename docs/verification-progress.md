# RattleCV 100% Formal Verification Progress Log

- **Branch**: `verify/functional-coverage-100`
- **Base commit (`main`)**: `23dea0c54d90cc5d6b48016689f342da3f88eda2`

## Coverage snapshot for `44ccfc0` (2027-01-02)

| Run | Revision | L4 kernels out of 266 | Negative controls | Evidence |
|---|---|---:|---:|---|
| [#121](https://github.com/Sakiel2025/RattleCV/actions/runs/52063491709) | `4aa1414` | 28 | 49 | Historical baseline |
| [#129](https://github.com/Sakiel2025/RattleCV/actions/runs/52106433656) | `7fc07af` | 33 | 57 | Full run and log audit passed |
| [#130](https://github.com/Sakiel2025/RattleCV/actions/runs/52107154750) | `9125fff` | 40 | 65 | Full run and log audit passed |
| [#132](https://github.com/Sakiel2025/RattleCV/actions/runs/52108904262) | `61bd652` | 43 | 70 | Full run and log audit passed |
| [52469347236](https://github.com/Sakiel2025/RattleCV/actions/runs/52469347236) | `93e1214` | 47 | 70 | 4 accumulation L4 kernels + 63 public contracts accepted (`c6b0424`) |
| [52489967714](https://github.com/Sakiel2025/RattleCV/actions/runs/52489967714) | `18fd4fa` | 47 | 70 | Remaining 13 Group B Python ops accepted — **Group B 46/46 = 100%** (`470a5b7`) |
| [52496622972](https://github.com/Sakiel2025/RattleCV/actions/runs/52496622972) | `d486050` | 47 | 70 | 46 `C_constant` consumer dispatch contracts accepted (`d1cff5a`) |
| [52518453788](https://github.com/Sakiel2025/RattleCV/actions/runs/52518453788) | `8abcf7a` | 50 | 74 | 4 L4 kernels (`mean_std_dev_u8`, `masked_stats_gray`, `calc_hist_u8`, `masked_calc_hist_u8`) → `min_max_loc`, `mean_std_dev`, `calc_hist` multi-path L4 |
| [52528578725](https://github.com/Sakiel2025/RattleCV/actions/runs/52528578725) | `0ac8ed2` | 50 | 74 | 3 `statskern` Set A public IPC contracts accepted (`aa6c8b2`) → Set A Public Complete `50/266` |
| [52700408508](https://github.com/Sakiel2025/RattleCV/actions/runs/52700408508) | `152df4f` | 50 | 74 | 42 Group C contracts (`guiconsts` 14 + `guiwire` 23 + `debugcore` 5) accepted (`63741c7`) — **C_gui 32/32 = 100%** |
| [52719672477](https://github.com/Sakiel2025/RattleCV/actions/runs/52719672477) | `cd0d4f4` | 50 | 74 | 11 Group C contracts (`debugext` 4 + `mlclasses` 7) accepted (`2d09e14`) — **C_debug 8/8 = 100%** |
| [52730808779](https://github.com/Sakiel2025/RattleCV/actions/runs/52730808779) | `a721922` | 50 | 74 | All 21 remaining `C_class` contracts (`featclasses` 9 + `trackclasses` 9 + `workerclasses` 3) accepted (`584d203`) — **C_class 33/33 = 100%** |
| [52747286988](https://github.com/Sakiel2025/RattleCV/actions/runs/52747286988) | `30a7eda` | 52 | 77 | 3 L4 kernels (`copy_make_border_hwc3`, `copy_make_border_ext_u8`, `integral_image_u64`) → `copy_make_border` & `integral` multi-path L4 (`fb3b3c7`) |
| [52755885250](https://github.com/Sakiel2025/RattleCV/actions/runs/52755885250) | `b641354` | 52 | 77 | 2 `borderinteg` Set A public IPC contracts accepted (`d2d5daa`) → Set A **`52/266`**, Set A+B **`98/312`**, Set A+B+C **`321/551 (58.26%)`** |
| [52766874341](https://github.com/Sakiel2025/RattleCV/actions/runs/52766874341) | `40689c4` | 55 | 80 | 3 L4 kernels (`erode_5x5_gray`, `dilate_5x5_gray`, `scharr_3x3_i32_gray`) → **55/266 (20.68%)** L4 kernels, **80** negative controls (`61881c4`) |
| [52778980964](https://github.com/Sakiel2025/RattleCV/actions/runs/52778980964) | `af2ebe8` | 55 | 80 | 3 `morphscharr` Set A public IPC contracts accepted (`f9a8972`) → Set A **`55/266 (20.68%)`**, Set A+B **`101/312 (32.37%)`**, Set A+B+C **`324/551 (58.80%)`** |
| [52814405414](https://github.com/Sakiel2025/RattleCV/actions/runs/52814405414) | `95c5dfd` | 58 | 83 | 3 L4 kernels (`median_blur_3x3_gray` + `median9_u8`, `find_non_zero_gray`, `equalize_hist_gray`) → **58/266 (21.80%)** L4 kernels, **83** negative controls (`b327388`) |
| [52824911332](https://github.com/Sakiel2025/RattleCV/actions/runs/52824911332) | `92f8d87` | 58 | 83 | 3 `mednzhist` Set A public IPC contracts accepted (`db00d8a`) → Set A **`58/266 (21.80%)`**, Set A+B **`104/312 (33.33%)`**, Set A+B+C **`327/551 (59.35%)`** |
| [52836576568](https://github.com/Sakiel2025/RattleCV/actions/runs/52836576568) | `b7510b1` | 61 | 86 | 3 L4 color-space kernels (`rgb_to_hsv_image`, `hsv_to_rgb_image`, `nv12_to_rgb_image`) → **61/266 (22.93%)** L4 kernels, **86** negative controls (`9c501d4`) |
| [52851706636](https://github.com/Sakiel2025/RattleCV/actions/runs/52851706636) | `9ddee99` | 61 | 86 | 3 `colorspace` Set A public IPC contracts accepted (`a120827`) → Set A **`61/266 (22.93%)`**, Set A+B **`107/312 (34.29%)`**, Set A+B+C **`330/551 (59.89%)`** |
| [52951436304](https://github.com/Sakiel2025/RattleCV/actions/runs/52951436304) | `2caee73` | 64 | 89 | 3 L4 kernels (`make_structuring_element_u8`, `pyr_down_2x_gray`, `otsu_threshold_value`) → **64/266 (24.06%)** L4 kernels, **89** negative controls (`1d2bc09`) |
| [52967252234](https://github.com/Sakiel2025/RattleCV/actions/runs/52967252234) | `e416ebc` | 64 | 89 | 3 `structpyrotsu` Set A public IPC contracts accepted (`188d133`) → Set A **`64/266 (24.06%)`**, Set A+B **`110/312 (35.26%)`**, Set A+B+C **`333/551 (60.44%)`** |
| [53090717267](https://github.com/Sakiel2025/RattleCV/actions/runs/53090717267) | `f1286bd` | 67 | 92 | 3 L4 kernels (`match_hamming_256`, `harris_response_pts_gray`, `gaussian_kernel_1d_q15`) + 16 negative shards → **67/266 (25.19%)** L4 kernels, **92** controls (`b6404d2`) |
| [53095929529](https://github.com/Sakiel2025/RattleCV/actions/runs/53095929529) | `1edba22` | 67 | 92 | 3 `hamharrisgauss` Set A public IPC contracts accepted (`c403b59`) → Set A **`67/266 (25.19%)`**, Set A+B **`113/312 (36.22%)`**, Set A+B+C **`336/551 (60.98%)`** |
| [53117838518](https://github.com/Sakiel2025/RattleCV/actions/runs/53117838518) | `f1e39c9` | 70 | 95 | 3 L4 kernels (`encode_pnm`, `encode_bmp_rgb24`, `draw_rect_hwc3`) + 3 negative controls (`c243a23`) → **70/266 (26.32%)** L4 kernels, **95** controls |
| [53126986528](https://github.com/Sakiel2025/RattleCV/actions/runs/53126986528) | `df3951a` | 70 | 95 | 3 `codecrect` Set A public IPC contracts accepted (`3b767cc`) → Set A **`70/266 (26.32%)`**, Set A+B **`116/312 (37.18%)`**, Set A+B+C **`339/551 (61.52%)`** |
| [53146378764](https://github.com/Sakiel2025/RattleCV/actions/runs/53146378764) | `2d40c7b` | 73 | 98 | 3 L4 kernels (`decode_bmp_rgb24`, `decode_pnm`, `fast9_detect_gray`) + 3 negative controls (`a6388ed`) → **73/266 (27.44%)** L4 kernels, **98** controls |
| [53153275391](https://github.com/Sakiel2025/RattleCV/actions/runs/53153275391) | `2253ccf` | 73 | 98 | 3 `decfast` Set A public IPC contracts accepted (`a99a180`) → Set A **`73/266 (27.44%)`**, Set A+B **`119/312 (38.14%)`**, Set A+B+C **`342/551 (62.07%)`** |
| [53261535010](https://github.com/Sakiel2025/RattleCV/actions/runs/53261535010) | `1ace0ae` | 76 | 101 | 3 L4 kernels (`draw_circle_hwc3`, `brief_descriptors_gray` + `ic_angle_bin16`, `median_blur_hist_gray`) + 20 negative shards (`3e9378b`) → **76/266 (28.57%)** L4 kernels, **101** controls |
| [53267684325](https://github.com/Sakiel2025/RattleCV/actions/runs/53267684325) | `f148622` | 76 | 101 | 3 `circbriefmed` Set A public IPC contracts accepted (`ef4379d`) → Set A **`76/266 (28.57%)`**, Set A+B **`122/312 (39.10%)`**, Set A+B+C **`345/551 (62.61%)`** |
| [53277383982](https://github.com/Sakiel2025/RattleCV/actions/runs/53277383982) | `f591769` | 76 | 101 | Final 16 `C_constant` contracts (`remconsts`) accepted (`7f577ec`) — **Group C 239/239 = 100%** → Set A+B+C **`361/551 (65.52%)`** |
| [53303675626](https://github.com/Sakiel2025/RattleCV/actions/runs/53303675626) | `44ccfc0` | 79 | 104 | 3 L4 kernels (`undistort_point_q16`, `optical_flow_bm_gray`, `sobel_1d_kernel_i32` + `sobel_sep_i32_gray`) + 3 negative controls (`072c5c2`) → **79/266 (29.70%)** L4 kernels, **104** controls |
| [53309505178](https://github.com/Sakiel2025/RattleCV/actions/runs/53309505178) | `9886eef` | 79 | 104 | 3 `undistflowsobel` Set A public IPC contracts accepted → Set A **`79/266 (29.70%)`**, Set A+B **`125/312 (40.06%)`**, Set A+B+C **`364/551 (66.06%)`**, 0 pending |

The **79 audited L4 kernel proofs** cover **29.70%** of the 266 non-composite operators and **25.32%** of all 312 operators, backed by **104 negative controls** across 20 CI shards. Both **Group B (`46/46 = 100%`)** and **Group C (`239/239 = 100%`)** are **100% CI-Verified**, and **Set A + B has crossed 40% (`125/312 = 40.06%`)**. The [generated report](../verification/reports/latest.md) matches the archived inputs through Run [53309505178](https://github.com/Sakiel2025/RattleCV/actions/runs/53309505178) (`9886eef`).

### Recent verified milestones (2026-12-29 – 2027-01-01)

- **Run [52469347236](https://github.com/Sakiel2025/RattleCV/actions/runs/52469347236) (`93e1214`)**: Accepted 4 accumulation L4 kernels + 63 public contracts (`c6b0424`), bringing Public Complete to `183/551`.
- **Run [52489967714](https://github.com/Sakiel2025/RattleCV/actions/runs/52489967714) (`18fd4fa`)**: Proved and accepted all remaining 13 Group B Python operators ([signalgeom](../verification/signalgeom-contract.md) + [calibgeom](../verification/calibgeom-contract.md)), completing **100% of Group B (`46/46`)** (`470a5b7`).
- **Run [52496622972](https://github.com/Sakiel2025/RattleCV/actions/runs/52496622972) (`d486050`)**: Proved and accepted 46 `C_constant` consumer-dispatch contracts ([imgflags](../verification/imgflags-contract.md) + [cvmodes](../verification/cvmodes-contract.md)), bringing `C_constant` to `133/163` and Public Complete to `242/551` (`d1cff5a`).
- **Run [52518453788](https://github.com/Sakiel2025/RattleCV/actions/runs/52518453788) (`8abcf7a`)**: Proved 4 new L4 Rattle kernels (`mean_std_dev_u8`, `masked_stats_gray`, `calc_hist_u8`, `masked_calc_hist_u8`) with 4 new negative controls (74 total), elevating `min_max_loc`, `mean_std_dev`, and `calc_hist` to multi-path L4 (**50/266** kernels) and re-auditing all 242 public contracts (`63b9aff`).
- **Run [52528578725](https://github.com/Sakiel2025/RattleCV/actions/runs/52528578725) (`0ac8ed2`)**: Proved and accepted end-to-end IPC public contracts ([statskern](../verification/statskern-contract.md)) for `min_max_loc`, `mean_std_dev`, and `calc_hist` (`aa6c8b2`, Set A Public Complete `50/266`).
- **Run [52700408508](https://github.com/Sakiel2025/RattleCV/actions/runs/52700408508) (`152df4f`)**: Proved and accepted 42 Group C contracts ([guiconsts](../verification/guiconsts-contract.md), [guiwire](../verification/guiwire-contract.md), [debugcore](../verification/debugcore-contract.md)), completing **100% of `C_gui` (`32/32`)** and crossing 50% Public Complete (`287/551`, `63741c7`).
- **Run [52719672477](https://github.com/Sakiel2025/RattleCV/actions/runs/52719672477) (`cd0d4f4`)**: Proved and accepted the remaining 4 `C_debug` symbols ([debugext](../verification/debugext-contract.md)) and all 7 ML `C_class` estimators ([mlclasses](../verification/mlclasses-contract.md)), completing **100% of `C_debug` (`8/8`)** (`2d09e14`).
- **Run [52730808779](https://github.com/Sakiel2025/RattleCV/actions/runs/52730808779) (`a721922`)**: Proved and accepted all remaining 21 `C_class` symbols ([featclasses](../verification/featclasses-contract.md), [trackclasses](../verification/trackclasses-contract.md), [workerclasses](../verification/workerclasses-contract.md)), completing **100% of `C_class` (`33/33`)** (`584d203`).
- **Run [52747286988](https://github.com/Sakiel2025/RattleCV/actions/runs/52747286988) (`30a7eda`)**: Proved 3 new L4 Rattle kernels (`copy_make_border_hwc3`, `copy_make_border_ext_u8`, `integral_image_u64`) with 3 new negative controls (**77 total**), elevating `copy_make_border` and `integral` to multi-path L4 (**52/266** kernels) and re-auditing all **319/551** public contracts (`fb3b3c7`).
- **Run [52755885250](https://github.com/Sakiel2025/RattleCV/actions/runs/52755885250) (`b641354`)**: Proved and accepted end-to-end IPC public contracts ([borderinteg](../verification/borderinteg-contract.md)) for `copy_make_border` and `integral` (`d2d5daa`, Set A Public Complete `52/266`, Set A+B+C `321/551`).
- **Run [52766874341](https://github.com/Sakiel2025/RattleCV/actions/runs/52766874341) (`40689c4`)**: Proved 3 new L4 Rattle kernels (`erode_5x5_gray`, `dilate_5x5_gray`, `scharr_3x3_i32_gray`) with 3 new negative controls (**80 total**), elevating `erode_5x5`, `dilate_5x5`, and `scharr` to **55/266 (20.68%)** L4 kernels (`61881c4`).
- **Run [52778980964](https://github.com/Sakiel2025/RattleCV/actions/runs/52778980964) (`af2ebe8`)**: Proved and accepted end-to-end IPC public contracts ([morphscharr](../verification/morphscharr-contract.md)) for `erode_5x5`, `dilate_5x5`, and `scharr` (`f9a8972`, Set A `55/266`, Set A+B `101/312`, Set A+B+C `324/551`).
- **Run [52814405414](https://github.com/Sakiel2025/RattleCV/actions/runs/52814405414) (`95c5dfd`)**: Proved 3 new L4 Rattle kernels (`median9_u8` + `median_blur_3x3_gray` via order-statistic `IsMedian9`, `find_non_zero_gray`, and `equalize_hist_gray` reusing `calc_hist_u8`) with 3 new negative controls (**83 total**), elevating `median_blur_3x3`, `find_non_zero`, and `equalize_hist` to **58/266 (21.80%)** L4 kernels (`b327388`).
- **Run [52824911332](https://github.com/Sakiel2025/RattleCV/actions/runs/52824911332) (`92f8d87`)**: Proved and accepted end-to-end IPC public contracts ([mednzhist](../verification/mednzhist-contract.md)) for `median_blur_3x3`, `find_non_zero`, and `equalize_hist` (`db00d8a`, Set A `58/266`, Set A+B `104/312`, Set A+B+C `327/551`).
- **Run [52836576568](https://github.com/Sakiel2025/RattleCV/actions/runs/52836576568) (`b7510b1`)**: Proved 3 new L4 color-space Rattle kernels (`rgb_to_hsv_pixel` + `rgb_to_hsv_image`, `hsv_to_rgb_pixel` + `hsv_to_rgb_image`, `clamp_u8_i32` + `nv12_to_rgb_image`) with 3 new negative controls (**86 total**), elevating `rgb_to_hsv`, `hsv_to_rgb`, and `nv12_to_rgb` to **61/266 (22.93%)** L4 kernels (`9c501d4`).
- **Run [52851706636](https://github.com/Sakiel2025/RattleCV/actions/runs/52851706636) (`9ddee99`)**: Proved and accepted end-to-end IPC public contracts ([colorspace](../verification/colorspace-contract.md)) for `rgb_to_hsv`, `hsv_to_rgb`, and `nv12_to_rgb` (`a120827`, Set A `61/266`, Set A+B `107/312`, Set A+B+C `330/551`).
- **Run [52951436304](https://github.com/Sakiel2025/RattleCV/actions/runs/52951436304) (`2caee73`)**: Proved 3 new L4 Rattle kernels (`make_structuring_element_u8`, `pyr_down_2x_gray` with 5×5 `[1,4,6,4,1]/16` `BORDER_REFLECT_101`, and `otsu_threshold_value` reusing `calc_hist_u8` + exact non-clamping `weighted_cdf_le`) with 3 new negative controls (**89 total**), elevating `get_structuring_element`, `pyr_down`, and `otsu_threshold` to **64/266 (24.06%)** L4 kernels (`1d2bc09`).
- **Run [52967252234](https://github.com/Sakiel2025/RattleCV/actions/runs/52967252234) (`e416ebc`)**: Proved and accepted end-to-end IPC public contracts ([structpyrotsu](../verification/structpyrotsu-contract.md)) for `get_structuring_element`, `pyr_down`, and `otsu_threshold` (`188d133`, crossing **60% Public Complete**: `333/551 = 60.44%`).
- **Run [53090717267](https://github.com/Sakiel2025/RattleCV/actions/runs/53090717267) (`f1286bd`)**: Proved 3 new L4 Rattle kernels (`popcount_u8` + `hamming_distance_256` + `match_hamming_256`, `harris_response_pts_gray`, and `exp_neg_q20` + `gaussian_kernel_1d_q15` with non-clamping Q15 sum bound) with 3 new negative controls (**92 total**, scaled CI to **16 negative shards**), crossing **25% L4 kernels (`67/266 = 25.19%`)** (`b6404d2`).
- **Run [53095929529](https://github.com/Sakiel2025/RattleCV/actions/runs/53095929529) (`1edba22`)**: Proved and accepted end-to-end IPC public contracts ([hamharrisgauss](../verification/hamharrisgauss-contract.md)) for `match_hamming`, `harris_response`, and `get_gaussian_kernel` (`c403b59`, Set A `67/266`, Set A+B `113/312`, Set A+B+C `336/551`).
- **Run [53117838518](https://github.com/Sakiel2025/RattleCV/actions/runs/53117838518) (`f1e39c9`)**: Proved 3 new L4 Rattle kernels opening two new domains — lossless codecs (`write_dec_u16` + `encode_pnm`, `write_u32_le` + `encode_bmp_rgb24`) and clipped HWC3 drawing (`put_hline_hwc3_exact` + `clamp_i32_16384` + `draw_rect_hwc3`) — with 3 new negative controls (**95 total** across 16 shards), advancing L4 kernels to **70/266 (26.32%)** (`c243a23`).
- **Run [53126986528](https://github.com/Sakiel2025/RattleCV/actions/runs/53126986528) (`df3951a`)**: Proved and accepted end-to-end IPC public contracts ([codecrect](../verification/codecrect-contract.md)) for `encode_pnm`, `encode_bmp`, and `draw_rect` (`3b767cc`, Set A `70/266`, Set A+B `116/312`, Set A+B+C `339/551`).
- **Run [53146378764](https://github.com/Sakiel2025/RattleCV/actions/runs/53146378764) (`2d40c7b`)**: Proved 3 new L4 Rattle kernels completing both lossless codec pairs (`read_u16_le` + `read_u32_le` + `decode_bmp_header` + `decode_bmp_rgb24`, `is_pnm_ws` + `parse_pnm_uint` + `decode_pnm_header` + `decode_pnm`) and FAST-9 corner detection (`fast9_detect_gray`), with 3 new negative controls (**98 total** across 16 shards), advancing L4 kernels to **73/266 (27.44%)** and re-auditing all **339/551** public contracts with **0 pending**.

<!-- public-coverage:start -->

| Frozen set | Accepted public contracts | Pending | Remaining |
|---|---:|---:|---:|
| Non-composite operators | 0/266 (0.00%) | 79 | 266 |
| All operators | 46/312 (14.74%) | 79 | 266 |
| All public symbols | 214/551 (38.84%) | 150 | 337 |

| Contract family | Accepted | Pending |
|---|---:|---:|
| Non-composite operators | 0/266 | 79 |
| Python operators | 46/46 | 0 |
| Constants | 92/163 | 71 |
| Classes | 33/33 | 0 |
| GUI | 32/32 | 0 |
| Debug | 8/8 | 0 |
| Registry queries | 3/3 | 0 |

Pending includes 13 rechecks after the shared sorting module changed.

`CMP_EQ`, `CMP_GE`, `CMP_GT`, `CMP_LE`, `CMP_LT`, `CMP_NE`, `REDUCE_AVG`, `REDUCE_MAX`, `REDUCE_MIN`, `REDUCE_SUM`, `ROTATE_180`, `ROTATE_90_CLOCKWISE`, `ROTATE_90_COUNTERCLOCKWISE`

Public evidence runs  [53303675626](https://github.com/Sakiel2025/RattleCV/actions/runs/53303675626) (214)

<!-- public-coverage:end -->

Four accumulation contracts compose op 192 with checked broadcast projections and separate rounding. 84 Linux witnesses passed.

Single-frame detect and nms include both transports, eight mutations and 102 Linux checks.

Seven mixed arithmetic contracts include byte, mask, binary64 and Q8 dispatch with 148 Linux checks (accepted in Run 52469347236 and re-audited in Run 52518453788).

[Binary64 operations](../verification/float-contract.md) cover seven operators, ten mutations and 100 Linux cases. Arithmetic NaN payloads are unspecified.

[Image plane contracts](../verification/planes-contract.md) cover flip, rotate, crop_roi and threshold_binary on byte and word inputs. Eight mutations and 1,440 Linux cases are checked. Only tightly packed explicit row strides are accepted after contiguous conversion.

[Run #151](https://github.com/Sakiel2025/RattleCV/actions/runs/52445593112) accepted 17 operators, including three revalidations and 14 first-time approvals. This completes all 94 revalidations after the shared wrapper change.

[Gaussian blur](../verification/gauss-contract.md) adds three boundary modes, five mutations and 216 Linux cases across three transport configurations.

Run #150 was cancelled during negative shard 8. No contracts were accepted from it. [Signed 3x3 correlation](../verification/conv-contract.md) adds four mutations and 146 Linux cases.

[Run #149](https://github.com/Sakiel2025/RattleCV/actions/runs/52305660340) requalified 87 constants and four Python operators. Changes to the test inputs require a newer run for 12 contracts plus four new neighborhood operations.

The empty three-channel LUT now returns an empty image on both transports. Invalid mask sizes are rejected before IPC. The shared wrapper digest changed, so 94 previously accepted contracts require a new full audit.

[Planar neighbourhood operators](../verification/planar-contract.md) cover `box_blur_3x3`, `sobel_mag_3x3`, `erode_3x3` and `dilate_3x3` through one frame per plane on the byte stream, header and shared-memory transports, plus the interleaved HWC3 morphology route. The audit requires twenty-two mutations and 345 Linux cases against an independent padded-window reference.

[Grayscale conversion](../verification/gray-contract.md) covers `rgb_to_gray` on the one-shot, header and shared-memory transports. The audit requires thirteen mutations and 84 Linux cases. The [transport checker](../verification/hdr_proof.py) is shared by the wrappers that select header or shared-memory routes.

[Lookup tables and range masks](../verification/lookup-contract.md) cover `lut` through the shared and planar table routes and `in_range` for one and three channels with closed bounds. The audit requires five mutations and 114 Linux cases.

[Bitwise routes](../verification/bitwise-contract.md) cover four public operators including spatial and per-element masks. The audit requires eight mutations and 184 Linux cases.

[Variable-length byte streams](../verification/array-contract.md) cover swap_rb and count_non_zero. The check requires seven source mutations and 72 Linux comparisons and validation cases across both transports.

[Line clipping](../verification/clipline-contract.md) verifies closed interval intersection, tangency, rejection and endpoint rounding under binary64 with the specified parallel tolerance.

[Morphology selectors](../verification/morph-contract.md) include six operations and three shapes. Linux checks all 11,907 masks with widths and heights from 1 through 63. Operator obligations remain separate.

[Dictionary verification](../verification/dictionaries-contract.md) enumerated 37,300 ID pairs over four relative rotations. The 5x5 and 6x6 minima are 3 and 6. The 4x4 selector remains open because IDs 1 and 17 collide under rotation. Existing printed codes remain unchanged.

[Color selector contracts](../verification/colors-contract.md) cover 27 conversion routes, including channel order, alpha handling and four extended modes. Numerical operator accuracy remains separate.

[Image selectors](../verification/imageopts-contract.md) cover seven markers, four histogram methods and three contour methods. [Optional rectangles](../verification/rect16-contract.md) cover clipping and inverse letterboxing. Acceptance requires 512 Linux comparisons over both transports in the full run.

Kernel counts exclude the Python and transport obligations required for end-to-end acceptance.

## Python operator candidates

Three [scalar contracts](../verification/scalar-contract.md) are tracked above. The radix-two bound is symbolic in the bit length. The filename queries use a partition by suffix, with a separate check for corresponding codec names. The six mutations and source digest are checked independently of kernel evidence. No codec correctness is claimed.

Two [batch contracts](../verification/batch-contract.md) are tracked above. The encoder checker derives the length polynomial and little-endian field order from the nested loops. Command selection distinguishes an absent override from an explicitly empty override.

## Registry capability candidates

[Two capability queries](../verification/capability-contract.md) are tracked above. The checker covers 64 selector valuations, the handshake decision and copy isolation with seven mutations. The WSL fixture build passed all 11 tests. These queries do not certify an external executable.

## Record class candidates

Four [class contracts](../verification/records-contract.md) are tracked above. Ordered conversion traces include the state at each possible failure. The class inventory now records direct writes to public instance fields separately from annotations and properties. Dynamic attribute creation remains outside that scan.

## Palette identifier candidates

The [22 preset mappings](../verification/palette-contract.md) now have a restricted source derivation and one native branch substitution per preset. WSL checked all 256 intensities on both routes for each preset. This contributes no algorithm-level proof for apply_color_map.

The [13 numerical option mappings](../verification/options-contract.md) cover comparison, rotation and reduction. WSL checked 588 comparison results, 48 image rotations and eight reductions. These mappings do not add operator proofs.

## GUI queue and snapshot candidates

Five [local GUI operations](../verification/localui-contract.md) are tracked above. The key domain follows the native nonnegative guard. A negative integer injected directly into the private queue is outside that domain. Nine mutations check key handling, window queries and copy isolation.

## Fixed-width subprocess queries

[Five fixed-width paths](../verification/fixed-contract.md) use explicit field validation. The earlier shifted-threshold packer silently reduced a numerator of 2^32 to zero. Two malformed rectangles of lengths three and five could also be interpreted as two four-field rectangles. Both cases were reproduced with the Linux binary. The fix rejects malformed inputs before launch and preserves the full legal high word. Seven Python mutations and four CLI mutations check the public route.

## Op 42 refinement

The [wire checker](../verification/wire_proof.py) now checks integer guards, opcode reachability, one-shot framing, all positive read partitions and C buffer offsets for the 38-byte request and one-byte reply. All twelve mutations were rejected in [#133](https://github.com/Sakiel2025/RattleCV/actions/runs/52118600500). The full audit also confirmed 70 kernel controls. The [geometry checker](../verification/rect_geometry.py) independently verifies 169 order types using symbolic cell areas. See the [remaining assumptions](../verification/trusted_base.md#6-symbolic-frame-lemma-for-op-42). A [worker check](../verification/worker_proof.py) derives buffer provenance and rejects seven mutations. Running `python3 verification/rect_linux.py` in WSL exercised 1,352 calls across both real transports with an independent rational oracle. The Linux hardening suite now includes these calls, and the full-run auditor requires all five op 42 log markers. Selection checks distinguish overrides and mixed artifacts. The [joined public contract](../verification/rect42-contract.md) requires a separate full-run audit with binary hashes and a matching kernel evidence digest.

## Reproducing acceptance

Run `python verification/accept_public.py RUN.json JOBS.json LOGS.zip --revision SHA` on evidence obtained from GitHub. The default operation previews eligible symbols. Add `--apply` to update matching pending contracts, regenerate reports and check the exact set difference. A run predating a proof cannot promote that proof.

## Historical evidence

- **Historical full run**: [#121](https://github.com/Sakiel2025/RattleCV/actions/runs/52063491709) at `4aa1414`, 12 shards, 49 distinct mutations. [#117](https://github.com/Sakiel2025/RattleCV/actions/runs/51978722249) passed 47 controls at `7c6a79c`.
- **Kernel review at #121**: 28/266, 28/312. Eight historical paths were traced through the CLI, including the full pipeline for NumPy NMS. Soft-NMS now specifies the class gate, strict overlap comparison and integer decay. CLI op 4 now uses adaptive_classify_code with an exact grid decision contract. Run #120 failed to parse a multiline contract. Run #121 passed after formatting it correctly.
- **Public contracts**: [#127](https://github.com/Sakiel2025/RattleCV/actions/runs/52073753176) checked the stable registry query and its three mutations. See the [proof scope](../verification/registry-contract.md). The 163 constant checks cover value, type and export consistency only. ByteTrack tests cover thresholds, both stages, index mapping and unmatched outputs. A composition proof is still open.
- **Evidence**: run `python verification/audit_run.py RUN.json JOBS.json LOGS.zip --revision 4aa1414` with the historical checker from that revision to reproduce its archived record. Recompute coverage with `python verification/check_coverage.py`. Changing a tracked kernel, proof, build rule or verification workflow invalidates the archived kernel counts until a new full run is audited. The report trusts the reviewed archive and does not authenticate its origin.

- **Batch 7**: [#115](https://github.com/Sakiel2025/RattleCV/actions/runs/51968958196) passed verify, wheel and x86 checks. Negative shard 5 failed at wrong_convert_scale_abs. Its edit also rewrote sep_filter_1d_q15_gray and caused a parse error. The replacement now targets saturation in convert_scale_abs_pix only.
- **Revalidation**: 44 prior controls plus independent OR, XOR and NOT mutations. Every control must change exactly one line. Restore the source after each rejection.
- **Coverage**: see [generated inventory](../verification/reports/latest.md). The 163 constant consistency checks are separate from public contract proofs.

- **[#116](https://github.com/Sakiel2025/RattleCV/actions/runs/51972943605)**: the three new SIMD controls triggered theorem failures. The compiler printed locations in vision/proofs/Lib.antt without the theorem names. Match the enclosing declaration and proof diagnostic together. Replaying each log identified only its own theorem. Split the same 47 mutations across 12 Linux jobs to reduce timeout risk.

### Historical kernel candidates (28)
- **Original A1 candidates (11)**: `adaptive_classify`, `bilinear_q8`, `box_blur_3x3`, `detect`, `diou_above` *(strengthened with `diou_gt` + `inclusive_diou`)*, `giou_above`, `nms`, `rgb_to_gray`, `sobel_mag_3x3`, `soft_nms_score`, `swap_rb`.
- **Phase 1 Pilots (2, full CI green on `51941369095`)**: `rect32_iou_above`, `clip_rect`.
- **Phase 2 Batches 1–7 (15 candidates)**: `conv3x3_i32`, `lut` (1ch+3ch), `crop_roi` (u8+u16), `flip` (gray/HWC3/u16), `rotate` (gray/HWC3/u16), `in_range` (1ch+3ch), `count_non_zero`, `letterbox_unmap_rect`, `gaussian_blur_3x3` (gray + HWC3 + selectable border), `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not` (AVX2 `u8x32` SIMD + masked), `threshold_binary` (gray + u16 + AVX2 `u8x32` SIMD), `convert_scale_abs`.

### Reusable Lemma Library
- `rect32_inter`, `rect32_union`, `rect32_iou_above_spec` (`vision/specs/Lib.antt`)
- `diou_gt`, `abs_diff_nat`, `center_dist_sq_4_spec`, `diag_sq_4_spec` (`metrics/specs/Lib.antt`)
- `lut_spec`, `Lut3Ch` + `extend_lut_3ch`
- `PixelsHwc3` + `extend_pixels_hwc3`
- `PixelsHwc3Val` + `extend_pixels_hwc3_val`
- `in_range_pix`, `count_nz_prefix` + `count_nz_step`
- `unmap_coord_spec`, `MinMaxBound` + `extend_minmax`
- `border_oob_3x3`, `border_coord_3x3`, `sample_border_3x3`, `gaussian_3x3_hwc3`, `gaussian_3x3_border`

## Current work

- The latest [coverage report](../verification/reports/latest.md) distinguishes audited results and unconfirmed candidates.
- The morphological SIMD proof covers replicated edges, interior windows, short rows and scalar tails. Independent sliding-window tests exercise both gray and color inputs.
- Op 192 now exposes postconditions for sub-operations 0 through 9, 14, 15 and 18 through 23. Arithmetic follows ordered binary64 operations, modulo NaN payloads. Selectors preserve the chosen operand. The Q8 branch of add_weighted has a separate integer specification.
- ByteTrack has conditional injection and remainder theorems. Its full functional proof stays open. See the [contract](bytetrack-contract.md).
- The [GUI scope](../verification/gui-contract.md) describes four local state operations. Browser event delivery and external I/O remain open.

## Next checks

1. Prove the two-stage ByteTrack composition. Connect original-index mapping and assignment completeness to the conditional lemmas.
2. Establish public argument and IPC refinement for the interval decision.
3. Keep Python orchestration, IPC and GUI protocol obligations open until verified.
