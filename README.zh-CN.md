<div align="center">
  <img src="https://raw.githubusercontent.com/Sakiel2025/RattleCV/main/docs/assets/rattlecv-shrimp.png" alt="RattleCV" width="140" />
  <h1>RattleCV</h1>
  <p><strong>See it. Box it. Prove it.</strong></p>
  <p>
    <a href="README.md"><kbd>🌐 English</kbd></a> &nbsp; <kbd><strong>简体中文</strong></kbd>
  </p>
  <p>
    <a href="https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml"><img src="https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml/badge.svg?branch=main" alt="验证 RattleCV" /></a>
    <a href="https://pypi.org/project/rattlecv/"><img src="https://img.shields.io/badge/PyPI-v0.6.0-blue" alt="PyPI" /></a>
    <a href="https://github.com/Sakiel2025/RattleCV/releases/tag/v0.6.0"><img src="https://img.shields.io/badge/Release-v0.6.0-orange" alt="GitHub Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License: Apache-2.0" /></a>
  </p>
</div>

> **仅支持具备 AVX2 指令集的 Linux x86-64（AMD64）环境。** PyPI 预编译包要求 glibc 2.28 及以上、Python 3.9 及以上。
> Windows 用户请在符合上述要求的 WSL2 Linux 发行版内使用 Linux 的 Python 和 pip 安装、运行。暂不支持原生 Windows、macOS 或 ARM64。源码包不含 Rattle 可执行文件。

**用 Rattle 和 AnTT 验证计算机视觉算法。** RattleCV 是一个核心视觉算法全部使用 Rattle 实现的计算机视觉库，通过 Python 提供易用接口，并使用轻量级 C 通信层连接计算后端。它提供经过形式化验证的目标检测后处理流水线（置信度过滤与同类 NMS），以及图像预处理、滤波、几何变换、特征检测、光流、轻量编解码与目标跟踪算子。各算子的形式化证明范围因契约而异。

[功能清单](#功能清单) · [快速开始](#构建与验证) · [调用示例](#调用示例) · [证明范围](#证明范围) · [实验结果](#跟踪实验) · [中文教程](docs/tutorial/README.md) · [验证指南](docs/verification.md)

```bash
pip install rattlecv          # 仅限 Linux x86-64 (AVX2)，glibc >= 2.28
pip install "rattlecv[numpy]" # 含 NumPy NMS 与图像处理接口
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Sakiel2025/RattleCV/main/docs/assets/rattlecv-showcase.png" alt="RattleCV 纯 Rattle 实跑视觉算子与单核 CPU 性能演进总览" width="100%" />
</p>

## 功能清单

下表列出 **0.6.0** 的 Python 顶层函数和类。使用 `adaptive_detect` 时，请运行 `pip install "rattlecv[adaptive]"` 安装 NumPy（无需 Numba）。

| 任务 | Python 接口 |
| --- | --- |
| 检测后处理 | `detect`, `nms`, `adaptive_detect`, `adaptive_classify`, `soft_nms_score` |
| 检测框裁剪、坐标还原与重叠度判断 | `clip_rect`, `letterbox_unmap_rect`, `rect32_iou_above`, `giou_above`, `diou_above` |
| 跟踪关联与状态估计 | `associate_greedy`, `KalmanBox` |
| 缩放、填充与裁剪 | `resize`, `letterbox`, `copy_make_border`, `crop_roi`, `bilinear_q8` |
| 几何变换与镜头去畸变 | `flip`, `rotate`, `warp_affine`, `warp_perspective`, `undistort`, `undistort_points` |
| 颜色空间与通道转换 | `rgb_to_gray`, `rgb_to_hsv`, `hsv_to_rgb`, `nv12_to_rgb`, `swap_rb` |
| 滤波与卷积 | `box_blur_3x3`, `gaussian_blur_3x3`, `median_blur_3x3`, `conv3x3_i32` |
| 阈值分割与连通域分析 | `threshold_binary`, `otsu_threshold`, `adaptive_threshold`, `connected_components`, `connected_components_with_stats` |
| 直方图、对比度增强与积分图 | `calc_hist`, `equalize_hist`, `clahe`, `integral` |
| 形态学运算 | `erode_3x3`, `dilate_3x3`, `erode_5x5`, `dilate_5x5`, `morphology_ex` |
| 边缘与角点检测 | `sobel_mag_3x3`, `canny`, `fast_corners` |
| 特征描述子、匹配与定点光流 | `brief_descriptors`, `orb_descriptors`, `orb_detect_and_compute`（多尺度金字塔 + Harris 排序 + QuadTree）, `match_hamming`, `optical_flow_bm`, `optical_flow_lk`, `optical_flow_pyr_lk`（多层 `f64` 金字塔 + `err` + `backward_check`）, `pyr_down`, `harris_response` |
| 图像编解码与统一文件读写 | `encode_pnm`, `decode_pnm`, `encode_bmp`, `decode_bmp`, `encode_qoi`, `decode_qoi`, `encode_png`, `decode_png`（RFC 2083/1951 DEFLATE）, `encode_jpeg`, `decode_jpeg`（ITU-T T.81 Baseline DCT，支持 4:4:4/4:2:2/4:2:0）, `imread`, `imwrite`, `imdecode`, `imencode`（魔数/扩展名统一文件与内存读写） |
| 像素级核心算术、色彩、统计与绘图 | `absdiff`, `add`, `subtract`, `pixel_min`, `pixel_max`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `in_range`, `lut`, `add_weighted`, `count_non_zero`, `min_max_loc`, `mean_std_dev`, `convert_scale_abs`, `normalize`（`MINMAX/L1/L2/INF`）, `find_non_zero`（其中 `add`、`subtract`、`pixel_min`、`pixel_max`、`absdiff`、`bitwise_*`、`mean_std_dev`、`min_max_loc`、`calc_hist`、`normalize` 支持 `mask`）, `cvt_color`, `rgb_to_lab`, `lab_to_rgb`, `rgb_to_ycrcb`, `ycrcb_to_rgb`, `apply_color_map`（`BONE/JET/HOT/PLASMA/INFERNO/VIRIDIS/TURBO`）, `draw_rect`, `draw_line`（线宽 `1..64` + `LINE_AA`）, `draw_circle`, `draw_ellipse`（实心与 `LINE_AA`）, `draw_text`（5×7 点阵 + `FONT_HERSHEY_SIMPLEX` 矢量字体 + `LINE_AA`）, `get_text_size`, `polylines`, `fill_poly` |
| 任意奇数核滤波、形态学与浮点增强 | `get_structuring_element`, `erode`, `dilate`, `morphology_ex`（`OPEN/CLOSE/GRADIENT/TOPHAT/BLACKHAT/HITMISS`）, `get_gaussian_kernel`, `gaussian_blur`, `box_blur`, `median_blur`, `filter_2d`（最大 31×31）, `pyr_up`, `sobel`, `scharr`, `laplacian`（`ksize=1/3/5/7`）, `bilateral_filter`（3D RGB 欧氏颜色距离）, `threshold`（5 模式 + `OTSU`/`TRIANGLE`）, `adaptive_threshold`（`MEAN_C`/`GAUSSIAN_C`）, `canny`（`aperture=3/5/7`、`L2`）, `connected_components`（4/8 连通）, `match_template`（全 6 模式，支持灰度/RGB + `mask`）, `good_features_to_track`（纯 Rattle + `mask`/Harris）, `corner_sub_pix`, `remap`（`f64` 亚像素）, `warp_affine`/`warp_perspective`/`undistort`（`INTER_NEAREST/LINEAR/CUBIC`、5 边界、`new_camera_matrix`；核心滤波/缩放/变换/阈值均支持 `float32`/`float64`） |
| 轮廓几何、霍夫变换、图像分割与 3D 视觉 | `find_contours`（Suzuki-Abe 含内孔洞、`RETR_EXTERNAL/LIST/CCOMP/TREE`、`CHAIN_APPROX_NONE/SIMPLE`）, `draw_contours`, `convex_hull`, `contour_area`, `arc_length`, `bounding_rect`, `min_area_rect`, `box_points`, `min_enclosing_circle`, `fit_line`（`L2/L1/HUBER`）, `moments`（24 个 0–3 阶空间/中心/归一化矩分量）, `hu_moments`（7 个 Hu 不变矩）, `point_polygon_test`（`measure_dist=True/False`）, `approx_poly_dp`, `distance_transform`（`DIST_L1`、Felzenszwalb 精确 `DIST_L2`、`DIST_C`）, `distance_transform_with_labels`（Voronoi 标签）, `hough_lines_p`, `hough_circles`, `watershed`, `flood_fill`, `grabcut`, `get_rotation_matrix_2d`, `get_affine_transform`, `get_perspective_transform`, `estimate_affine_2d`, `find_homography`（`RANSAC`/`LMEDS` + Hartley-LM）, `rodrigues`, `project_points`, `solve_pnp`, `solve_pnp_ransac`, `find_fundamental_mat`, `find_essential_mat`, `triangulate_points` |
| 现代进阶视觉与超越 OpenCV 算子 | `obb_iou`, `obb_nms`（精确旋转框 NMS）, `hungarian`（精确 $O(N^3)$ 二分图最优匹配）, `ciou`, `wbf`（加权框融合）, `bytetrack_associate`（ByteTrack 两阶段关联）, `guided_filter`（何恺明 $O(N)$ 导向滤波）, `ssim`（Wang et al. 11×11 高斯窗 + 热图）, `slic_superpixels`（5D LAB+XY 超像素）, `msrcr_retinex`（多尺度 Retinex 低光照增强）, `dehaze_dcp`（何恺明暗通道去雾）, `marching_squares`（亚像素等值线）, `laplacian_blend`（拉普拉斯金字塔多频段融合）, `kmeans_pp`, `quantize_colors`, `fft_2d`, `ifft_2d`, `phase_correlate`, `umap_embed`（2D UMAP 非线性降维） |
| 纯 Rattle 原生可视化与终端预览 | `named_window`, `imshow`（含 `inspect=True` 像素检查器、`history=N` QOI 历史帧回看与浮点归一化）, `resize_window`, `move_window`, `set_window_title`, `set_window_property`, `get_window_property`, `get_window_image_rect`, `save_window_parameters`, `load_window_parameters`, `create_trackbar`, `get_trackbar_pos`, `set_trackbar_pos`, `set_trackbar_min`, `set_trackbar_max`, `create_button`, `display_overlay`, `display_status_bar`, `set_mouse_callback`, `select_roi`, `select_rois`, `wait_key`, `wait_key_ex`, `poll_key`, `current_ui_framework`, `start_window_thread`, `destroy_window`, `destroy_all_windows`, `serve`, `enable_history`, `set_inspect`, `term_show` |
| 交互式视觉调试与验证套件 | `diff_heatmap`（已验证 `op 102`）, `compare`（MAE/RMSE/PSNR/热力图）, `inspect_detections`（NMS 抑制原因与 FP32/精确 IoU 偏差分析）, `tensor_view`（浮点/多维张量与 NaN/Inf 定位）, `capture_on`（QOI 异常帧前后录制）, `pipeline` / `PipelineInspector`（分步耗时与可视化流水线）, `export_case`, `verify_case`（可复现错误包导出与校验） |
| 批处理、常驻进程、共享内存与多核并行 | `Frame`, `run_batch`, `Worker`, `ExtraWorker`, `ExtraWorkerPool`, `command`, `encode` |

- `detect` 接收已有候选框。`soft_nms_score` 根据一个已保留框更新一个候选框的分数。GIoU 和 DIoU 判断使用的阈值为 `p/q - 1`，IoU 判断使用 `p/q`。
- 连通域支持 4/8 连通，`morphology_ex` 支持任意奇数自定义结构元及 `OPEN`/`CLOSE`/`GRADIENT`/`TOPHAT`/`BLACKHAT`/`HITMISS`；`fast_corners` 返回 FAST-9 角点掩码。
- `brief_descriptors` / `orb_descriptors` 输出 256-bit（32 字节）二进制描述子，`orb_detect_and_compute` 提供 1.2× 8 层金字塔 + QuadTree + 连续角；`match_hamming` 支持 `max_dist` 与纯整数 Lowe 比率检验；`optical_flow_bm`、`optical_flow_lk` 与 `optical_flow_pyr_lk` 提供整像素 SAD 块匹配、Q4 定点 Lucas-Kanade 与 `f64` 亚像素多层金字塔光流（含 `err` 与 `backward_check`）。
- 图像编解码支持 P5/P6 PNM（PGM/PPM）、24-bit 无压缩 BMP、RGB/RGBA QOI、RFC 2083/1951 PNG 与 ITU-T T.81 Baseline JPEG，提供统一 `imread`/`imwrite`/`imdecode`/`imencode`；所有解析器均为 `#[total]` 零越界实现，畸形或截断输入安全抛出 `ValueError`。
- `ExtraWorker(shm_bytes=...)` 支持基于 Linux `memfd` 的共享内存传输，`ExtraWorkerPool` 通过多常驻进程实现多帧批处理与单图条带并行（调度与内存映射位于形式化证明边界之外）。
- `threshold_binary`、`erode_3x3`、`dilate_3x3`、形态学梯度（`saturating_sub`）、`absdiff` 与 `bitwise_*` 均已接入 Rattle 原生 `std::simd`（`u8x32`）向量化内核（保留 `proved = True` 并生成 AVX2 `%ymm` 指令）。

**验证层级与边界划分如下：**
1. **算法语义正确性证明（AnTT）**：整数目标检测后处理 `pipeline` 的端到端规格（稳定排序、置信度过滤、精确同类 NMS）、核心 `resize`/滤波/色彩算子的逐像素规格、直方图计数守恒定理（`sum(hist) == n`），以及核心招牌算子的语义定理：`adaptive_bounds_u16`/`adaptive_classify_u16`/`adaptive_nms_f64`（区间上下界健全性 `i_lo ≤ i_hi`、`u_lo ≤ u_hi`，`AdaptiveKept` 合法下标/阈值达标/严格排序去重，`refines ≤ comps`）、`hungarian_f64`（合法列范围、一一对应单射匹配与 IEEE-754 代价门控 `cost[r, c] ≤ max_cost`）、`obb_iou_pair_f64`（IEEE-754 `0.0 ≤ result ≤ 1.0` 且非 NaN）、`obb_nms_f64`（合法且两两互异的输出下标）与 `wbf_fuse_f64`（非空融合簇不变量）。
2. **内存安全、边界安全、防溢出与必终止证明（`#[total]`）**：全部 Rattle 计算内核（含 72-limb 精确 IoU、图像编解码及 `op 33–190` 扩展算子）均通过形式化证明无越界、无整数溢出、无除零且必终止，并满足明确的输出长度/上界后置条件。
3. **编译与 x86-64 机器码验证**：三个独立可执行程序（`cvpipe`、`cvextra`、`cvgui`）均以 `proved = True` 编译、通过 `.verdict` 校验，并检验原生执行与 `x86-run` 模型执行的逐字节一致性。
4. **Python 接口、C 通信与差分测试（位于形式化证明边界之外）**：参数检查、IPC/SHM 通信、GUI 交互与进程管理、轻量适配计算（如连通域最终浮点质心除法、`moments` 的 `cx`/`cy` 质心与 `letterbox` 返回的浮点比例），以及面向 OpenCV、NumPy 与 `fractions.Fraction` 的数值差分测试。

**Rattle 层还提供**[矩阵乘法与转置、三维向量点积与叉积、针孔相机投影](vision/src/lib.rt)以及[一维卡尔曼滤波](tracker/src/lib.rt)。这些功能没有独立的 Python 顶层接口。

**功能边界**　RattleCV 的视觉计算内核（含常规 NMS、自适应精度 FP64 NMS 与精确 binary64 有理数 IoU、几何/滤波/形态学、Suzuki-Abe 轮廓拓扑、24 个 0–3 阶矩分量与 Hu 不变矩、Felzenszwalb 精确 L2 距离变换、Hartley+LM RANSAC 单应性估计、ORB/光流与纯 Rattle 编解码）使用 Rattle 实现，Python 和 C 负责接口绑定、参数量化、任务调度、数据传输及极少量接口适配计算（如连通域最终浮点质心除法与 Letterbox 返回的浮点比例）。RattleCV 内置纯 Rattle 图像编解码（P5/P6 PNM、24-bit 无压缩 BMP、RGB/RGBA QOI、RFC 2083/1951 PNG 与 ITU-T T.81 Baseline JPEG）以及纯 Rattle 原生 WebGUI / 实时推流与终端预览（`cvgui` + `imshow`、`compare`、`inspect_detections`、`tensor_view`、`create_trackbar`、`set_mouse_callback`、`select_roi`、`wait_key`、`term_show`），目前不提供视频采集与文件读写（`videoio`）、神经网络推理（`dnn`）或 GPU 加速。Rattle 上游已支持 C ABI 共享库（`extern "C"`），但外部调用路径需 `proved = False`，因此 RattleCV 采用独立的已验证可执行文件 + IPC 以保留完整可执行程序证明。

## 证明范围

```text
合法检测记录（矩形坐标、类别、置信度）
  → 稳定降序排序 → 置信度过滤 → 检测框重排
  → 同类贪心非极大值抑制 → 返回保留框的原始下标
```

对于坐标为 u16 的非退化矩形和满足 0 ≤ p ≤ q、q > 0 的有理阈值 p/q，[流水线实现](pipeline/src/lib.rt)满足 [AnTT 输出契约](pipeline/specs/Lib.antt)。输入可以是空列表。

| 阶段 | 已证明的性质 |
| --- | --- |
| [稳定排序](sort/specs/Lib.antt) | 每个输入下标恰好出现一次，同分时保持输入顺序。 |
| [过滤与重排](pipeline/specs/Lib.antt) | 前缀恰好包含所有达标记录，重排后的完整记录与原下标对应。 |
| [几何计算与抑制](rattlecv/specs/Lib.antt) | 每次抑制都有一个此前已保留的同类框作为依据，且交并比（IoU）严格超过阈值。相等时这对框不触发抑制。 |
| [下标输出](pipeline/proofs/Lib.antt) | 按排序结果依次输出保留掩码选中的原始下标。 |

整数内核直接比较 `交集面积 × q > 并集面积 × p`，避免浮点除法。机器证明覆盖合法检测记录到输出下标的过程。模型推理、坐标转换、二进制读写和 C 通信在证明范围之外。

### 四步验证覆盖（Contract → MIR → x86 bytes → x86 model）

| 验证层级 | RattleCV 中的覆盖范围 | 复现与校验方式 |
| --- | --- | --- |
| **1. Contract** | `rattlecv`、`sort`、`pipeline`、`metrics`、`vision`、`tracker`、`cli`、`extra_cli` 各模块中的 `requires`、`ensures` 与 `#[total]` 契约 | `scripts/verify.sh` 构建时自动校验 |
| **2. MIR** | 构建检查已声明的证明义务，脚本检查六个库的 `.typing` 文件是否非空。 | `scripts/verify.sh --negative` 另做 27 项反向测试。 |
| **3. x86 bytes** | 三个 CLI（`cvpipe`、`cvextra`、`cvgui`）均须为可执行的静态 PIE x86-64 ELF，且不能存在对应的 `.unproved` 文件。 | `scripts/verify.sh` 在对应的 `.verdict` 文件存在且非空时逐字节比对。 |
| **4. x86 model** | 对选定输入逐字节比较 `x86-run` 与原生执行的**机器码执行一致性**（覆盖 `cvpipe` 与 `cvextra` `op 33–88, 91–211`），另核对 `cvpipe` 的四帧解码结果及 `cvextra` 响应长度下限；算法数值正确性由独立的 Python 差分测试负责验证。 | [模型检查脚本](scripts/verify-x86-model.sh) |

## 自适应精度判定

即使量化网格很细，极小检测框的交并比误差也可能接近 1。[误差上界推导](docs/quantization.md)给出一种根据舍入后的端点估计真实交并比区间 [L, H] 的方法。

| 与阈值 τ 的关系 | 当前框对的处理方式 |
| --- | --- |
| L > τ | 抑制候选框。 |
| H ≤ τ | 继续检查其他已保留的框。 |
| L ≤ τ < H | 将保存的双精度坐标转成精确分数，用整数比较。 |

[自适应算法](metrics/src/lib.rt)在 Rattle 侧以 `#[total]` 整数与 72-limb 精确 binary64 大整数算术实现（经 `cvextra` `op 77/78` 与 [Python 封装](python/adaptive.py)调用，无需 Numba），只对判定不明确的框对提高精度，保持分数量化和同分排序规则不变。[有理数差分测试](python/test_adaptive.py)覆盖随机输入和阈值边界。

## 跟踪实验

<p align="center">
  <img src="https://raw.githubusercontent.com/Sakiel2025/RattleCV/main/docs/assets/rattlecv-pipeline.gif" alt="SoccerNet SNMOT-116 实拍：整像素 NMS 与自适应精确 NMS 对比" width="100%" />
</p>

**自适应方法在 36,750 帧上返回的有序下标全部与双精度基线一致。** 在 41,284,030 次实际框对比较中，只有 1,899 次（约 0.00460%）需要精确复算。

实验使用 SoccerNet 的 49 段序列，每段连续 750 帧，共 5,232,408 个抑制前候选框。各组共享分数、类别和严格大于 0.3 的交并比判定规则，仅改变抑制阶段的坐标精度。跟踪阶段始终使用入选框的原始坐标。

| 抑制阶段的坐标 | 与双精度基线不同的帧数 | HOTA | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: |
| 双精度基线 | 0 | 50.455988 | 81.653255 | 52.263626 |
| 整像素 | 1,119 | 50.475365 | 81.662466 | 52.281502 |
| 1/32 像素 | 33 | 50.456101 | 81.653963 | 52.263618 |
| 1/32 像素加自适应精算 | **0** | 50.455988 | 81.653255 | 52.263626 |

任一保留下标或其位置发生变化，就计为不同帧。[网格结果核对程序](benchmarks/check_grid.py)在 1/32 像素精度下与 Rattle 程序逐帧一致。跟踪采用相邻帧匈牙利匹配。这批序列曾用于开发，结果用于衡量数值敏感性。抑制决策变化可能使跟踪指标上升或下降。

[跟踪方案与复现](benchmarks/tracking.md) · [原始指标](benchmarks/results/tracking.json) · [单精度误差与阈值压力测试](benchmarks/README.md)

## 仓库结构

| 模块 | 主要内容 |
| --- | --- |
| [几何与抑制](rattlecv/) | 矩形运算、精确交并比与同类非极大值抑制 |
| [扩展度量与软抑制](metrics/) | GIoU、DIoU 阈值判断、线性 Soft-NMS 分数衰减与自适应区间判定 |
| [图像、预处理与三维投影](vision/) | 整图缩放/双线性/滤波/卷积、BT.601 灰度、框裁剪、Letterbox 逆映射、矩阵与针孔投影 |
| [目标跟踪与卡尔曼滤波](tracker/) | 一对一贪心 IoU 关联与定点卡尔曼滤波器（`Kalman1D` / `KalmanBox`） |
| [排序](sort/) | 稳定下标排序与置信度截断 |
| [流水线](pipeline/) | 从合法检测记录到保留下标的完整契约 |
| [原生接口](native/) | 通过 C 接口与 Linux 上的常驻进程通信 |
| [命令行](cli/) | 以二进制数据流调用已验证的流水线（`cvpipe`） |
| [扩展命令行](extra_cli/) | 以二进制数据流暴露度量、图像与跟踪核（`cvextra`） |
| [可选受限模块](nonfree/) | 默认关闭的独立受限后端（`cvnonfree`，需显式 `--//nonfree:enable_nonfree=true`） |
| [调用与测试](python/) | Python 接口、示例和 PyTorch 差分测试 |
| [实验](benchmarks/README.md) | 实验脚本与[结果记录](benchmarks/results/) |
| [构建脚本](scripts/) | 构建、证明检查和反例测试 |
| [文档](docs/) | [验证指南](docs/verification.md)和[入门教程](docs/tutorial/README.md) |

各库将执行代码放在 `src/`，数学契约放在 `specs/`，AnTT 证明放在 `proofs/`。

## 构建与验证

使用 [Rattle 指定版本](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) 的内层 `rattle/` 目录，确保 `build/rattle` 中有配套编译器，并将 Bazelisk 以 `bazel` 的名称放入可执行文件搜索路径。

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify.sh --negative
```

RattleCV 是独立的 Bazel 模块。脚本检查六个库及三个命令行程序（`cvpipe`、`cvextra`、`cvgui`，以 Rattle 官方 `o3 = True, whole_program = True` 构建并保留完整形式化证明），运行五个测试套共二十四项 Rattle 测试并确认二十七个故意改错的版本会被拒绝。只有反例会使用临时源码副本。详见[验证说明](docs/verification.md)。

## 调用示例

### NumPy 接口、常驻 `ExtraWorker` 与 `imgproc` 算子（0.6.0）

使用 `python3 -m pip install --upgrade --only-binary=rattlecv "rattlecv[numpy]"` 安装或升级，需 NumPy >=1.24。[CPU 对照实验](benchmarks/opencv-cpu.md) · [OpenCV 对标优化路线图](docs/opencv-cpu-roadmap.md) · [逐像素规格](vision/specs/Lib.antt)

`nms` 接收半开区间 xyxy 框、分数和可选类别，均为 0–65535 的整数（另提供 `rect32_iou_above` 支持 32 位坐标 `u128` 精确交并比比较）。视频逐帧调用时复用 `Worker`，避免每帧启动进程。浮点输入会被拒绝，以免隐式取整改变结果。

`resize` 接受最大 **8192×8192** 的 uint8 灰度图或 HWC 数组（1、3、4 通道）。其他算子的输入要求各异。例如，`canny`、`calc_hist`、`connected_components` 和 `fast_corners` 仅接受单通道 uint8 图像。`threshold_binary`、`resize("nearest")`、`crop_roi`、`flip`、`rotate` 支持 `uint16` 深度/HDR 图像。`resize` 支持 `nearest`（原生 HWC3/HWC4 零拆合核）、`bilinear`、`linear_opencv` / `bilinear_center`、`area`（宽度和高度均不得增大）及 `cubic`（OpenCV `a = -0.75`）。

`crop_roi` 支持带行步长的多通道视图。`gaussian_blur_3x3` 支持常量填充、边缘复制和 REFLECT_101 镜像填充。`undistort` 使用五个畸变系数（`k1, k2, p1, p2, k3`）。直方图守恒定理证明了输入包含 n 个像素时，`sum(hist) == n`。

对于 uint8 三通道 HWC 图像，`letterbox(..., swap_rb=True)` 在一次请求中完成通道交换、缩放和填充。灰度和四通道路径会忽略 `swap_rb`。

> **`0.6.0` 核心新增**：下列算子的核心数值内核均使用 Rattle 实现（`#[total]`、`proved = True`，保障内存/边界/溢出安全与必终止），辅以 Python 接口编排与 OpenCV/NumPy 差分测试：
> - **核心 SIMD、像素统计、掩码、伪彩色与浮点套件（`op 79–85, 103–108, 155–158, 187`）**：`add`、`subtract`、`pixel_min`、`pixel_max`、`absdiff`、`bitwise_and/or/xor/not`、`in_range`、`lut`、`add_weighted`、`count_non_zero`、`min_max_loc`、`mean_std_dev`、`convert_scale_abs`、`normalize`、`find_non_zero`、`apply_color_map`（其中 `add`、`subtract`、`pixel_min`、`pixel_max`、`absdiff`、`bitwise_*`、`mean_std_dev`、`min_max_loc`、`calc_hist`、`normalize` 支持 `mask` 参数），以及 `float32`/`float64` 滤波、缩放、变换、重映射与阈值。
> - **任意奇数核滤波、色彩、编解码与特征光流（`op 91–99, 109–114, 130–147, 159–161, 168`）**：`erode`/`dilate`/`morphology_ex`（含 `TOPHAT`/`BLACKHAT`/`HITMISS`）、`gaussian_blur`、`box_blur`、`median_blur`、`filter_2d`、`sobel`、`laplacian`（`ksize=1/3/5/7`）、`scharr`、`remap`（`f64`）、`bilateral_filter`（3D RGB）、`match_template`（全 6 模式 + RGB/mask）、`good_features_to_track`（支持 `mask`）、`corner_sub_pix`、`pyr_down`/`pyr_up`、`cvt_color`（`LAB`/`YCrCb`）、`orb_detect_and_compute`（1.2× 8 层 + QuadTree + 连续角）、`optical_flow_pyr_lk`（`f64` + `err` + `backward_check`）、`encode_png`/`decode_png`、`encode_jpeg`/`decode_jpeg`、`imread`/`imwrite`/`imdecode`/`imencode`。
> - **轮廓几何、绘图、霍夫变换、分割与 3D 标定（`op 86–88, 100, 115–129, 148–152, 162–172, 184, 188–190`）**：Suzuki-Abe `find_contours`、`moments`（24 个 0–3 阶空间/中心/归一化矩分量）+ 7 个 `hu_moments`、Felzenszwalb `DIST_L2` + Voronoi `distance_transform_with_labels`、`min_area_rect`、`box_points`、`min_enclosing_circle`、`fit_line`、`hough_lines_p`、`hough_circles`、`watershed`、`flood_fill`、`grabcut`、`draw_ellipse`、`get_text_size`、`LINE_AA` + `FONT_HERSHEY_SIMPLEX`、`estimate_affine_2d`、`find_homography`（`RANSAC`/`LMEDS` + Hartley-LM）、`rodrigues`、`project_points`、`solve_pnp`/`solve_pnp_ransac`、`find_fundamental_mat`、`find_essential_mat`、`triangulate_points`。
> - **现代进阶与超越 OpenCV 算子（`op 173–183, 185–186`）**：`obb_iou`/`obb_nms`、`hungarian`、`ciou`、`wbf`、`bytetrack_associate`、`guided_filter`、`ssim`、`slic_superpixels`、`msrcr_retinex`、`dehaze_dcp`、`marching_squares`、`laplacian_blend`、`kmeans_pp`/`quantize_colors`、`fft_2d`/`ifft_2d`/`phase_correlate`、`umap_embed`。
> - **原生交互式 GUI 与视觉调试套件（`cvgui`，`op 101–102`）**：`imshow`、`compare`（图像差异分析）、`inspect_detections`（检测决策追踪）、`tensor_view`、QOI 压缩历史帧与异常捕获 `capture_on`、`pipeline`、`serve`、`export_case` / `verify_case`、`term_show`。
>
> **未发布（`main` 分支，自 `v0.6.0` 起）** *（后续发版时并入正式版本说明并移除此标记）*：
> - **核心数学、线性代数、DFT/DCT、色彩与行为对齐（`op 191–197`）**：修复 `flip(-1)`、`uint16` 双线性/三次 `resize` 与 `fx`/`fy`、浮点 `canny` 阈值、5 点 `find_essential_mat` / 7 点 `find_fundamental_mat`（无放回抽样）；新增全 5 种边界模式 `copy_make_border`、浮点与标量 `add`/`subtract`/`absdiff`/`pixel_min`/`pixel_max`/`add_weighted`、`multiply`/`divide`/`scale_add`/`magnitude`/`phase`/`cart_to_polar`/`polar_to_cart`/`exp`/`log`/`pow`/`sqrt`/`patch_nans`/`check_range`/`compare_mask`/`mul_spectrums`、三通道 `lut`、全 22 种 `COLORMAP_*` 预设与自定义 LUT、`gemm`/`mul_transposed`/`solve`/`invert`/`determinant`/`eigen`/`svd`/`calc_covar_matrix`/`pca_compute`/`pca_project`/`mahalanobis`、任意尺寸 2D `dft`/`idft` 与 `dct`/`idct`、扩展 `cvt_color`（`HLS`/`XYZ`/`BGR2*`/`RGBA*`）、2D/3D `perspective_transform` 与 3D `fit_line`、`WARP_INVERSE_MAP`、`pyr_up(..., dstsize=...)`、`erode`/`dilate(..., iterations=...)`、`uint16` `threshold`，以及 `split`/`merge`/`mix_channels`/`hconcat`/`vconcat`/`repeat`/`transpose`/`sum_elems`/`mean`/`norm`/`reduce`/`sort`/`sort_idx`。
> - **`calib3d`、`imgproc`、`video/tracking` 与 `photo`（`op 198–201`）**：`decompose_essential_mat`、`recover_pose`、`compute_correspond_epilines`、`sampson_distance`、8 系数 `init_undistort_rectify_map`、`get_optimal_new_camera_matrix`、`estimate_affine_partial_2d`、`decompose_projection_matrix`、`compose_rt`、`calibration_matrix_values`、`find_chessboard_corners`、`draw_chessboard_corners`、`calibrate_camera`；标准 `(rho, theta)` `hough_lines`、`warp_polar`、`fit_ellipse`、整图 `corner_harris` / `corner_min_eigen_val`、`is_contour_convex`、`convexity_defects`、`match_shapes`、`invert_affine_transform`、`get_rect_sub_pix`、`sep_filter_2d`、`get_gabor_kernel`、`create_hanning_window`、`compare_hist`、`calc_back_project`、`accumulate*`、`arrowed_line`、`draw_marker`、`clip_line`、`ellipse2poly`、`fill_convex_poly`；稠密光流 `calc_optical_flow_farneback`、`build_optical_flow_pyramid`、`.flo` 读写、`mean_shift`、`cam_shift`、`compute_ecc`/`find_transform_ecc`、通用多维 `KalmanFilter`、`BackgroundSubtractorMOG2`/`KNN`；`inpaint`、`fast_nl_means_denoising` / `_colored`、泊松克隆 `seamless_clone`、`merge_mertens`、`edge_preserving_filter`、`detail_enhance`、`pencil_sketch`、`stylization`。
> - **双目、`features2d`/`flann`、`objdetect`/`dnn` 预处理、`ml` 与 `stitching`（`op 202–208`）**：`StereoBM`/`StereoSGBM`（真实半全局代价聚合，`op 206`）、`stereo_rectify`、`reproject_image_to_3d`、`filter_speckles`；多八度 DoG `SIFT`、`AKAZE`/`KAZE`/`BRISK`/`MSER`、`KeyPoint`、`DMatch`、`BFMatcher`、`FlannIndex`（KD-Tree & LSH）、`draw_keypoints`、`draw_matches`；`HOGDescriptor`、`group_rectangles`、`nms_boxes`、`blob_from_image`/`blob_from_images`/`images_from_blob`；线性 `SVM`、`KNearest`、`Stitcher`、`have_image_reader`/`have_image_writer`。
> - **经典 ML、视觉标定码、鱼眼/手眼标定与扩展编解码（`op 209–211`）**：`DTrees`、`RTrees`、`Boost`、`ANN_MLP`、`EM`；`CascadeClassifier`、`QRCodeDetector`、`ArUcoDetector`/`aruco_generate_marker`（`DICT_4X4_50`/`5X5_100`/`6X6_250`）、Kannala-Brandt `fisheye`、`calibrate_hand_eye`；纯 Rattle `encode_exr`/`decode_exr`（OpenEXR Float32）、`encode_tiff_multi`/`decode_tiff_multi`/`imreadmulti`/`imwritemulti`（无压缩与 PackBits）、`encode_webp_lossless`/`decode_webp_lossless`，统一接入 `imread`/`imwrite`/`imdecode`/`imencode` 并加固畸形输入校验。
> - **可选 Nonfree 隔离、算法登记表与 PEP 561 类型存根**：默认关闭的 `//nonfree:cvnonfree`、`NonFreeAlgorithmError`、`nonfree_enabled()`、`algorithm_info()`、`list_algorithms()`、机器可读登记表（[`algorithm_registry.json`](python/rattlecv/_assets/algorithm_registry.json)）、[`PATENTS.md`](PATENTS.md)，以及按领域拆分的 Python 子模块与 `py.typed` / `__init__.pyi` 类型存根（详见 [`docs/v0.7-audit.md`](docs/v0.7-audit.md)）。

配合 `ExtraWorker` 常驻缓冲与 `memfd` 共享内存复用（`taskset -c 2`，Linux 原生路径，5 轮预热 + 30 轮交错中位数，详见 [imgproc-cpu.json](benchmarks/results/imgproc-cpu.json)），1920×1080×3 → 640×640×3 `linear_opencv` 缩放单核为 **2.45 ms（~408 FPS）**，单次 IPC 融合 YOLO Letterbox（BGR→RGB + 缩放 + 填充）单核仅 **1.70 ms（~589 FPS）**；4-Worker `ExtraWorkerPool` 批处理均摊可达 **1.44 ms/帧（~694 FPS）**。

下表如实对比 RattleCV（跨进程 SHM + 已验证独立可执行文件）与 OpenCV 5.1（进程内 C++ SIMD）在 1080p 下的单核（`CPU 2`）与 4 核（`CPU 2,4,6,8`）中位耗时（ms，30 轮）：

| 1080p 算子 | OpenCV 单核 | RattleCV 单核 (`ExtraWorker`) | OpenCV 4 线程 | RattleCV 4 Worker (`Pool`) |
| --- | ---: | ---: | ---: | ---: |
| Resize `1080p→640` (`linear_opencv`) | 0.61 | 2.45 | 0.40 / 帧 | 1.59 / 帧 |
| Fused Letterbox `1080p→640` (`swap_rb`) | 0.44 | 1.70 | 0.61 / 帧 | 1.44 / 帧 |
| Gaussian Blur 3×3 (RGB) | 2.96 | 10.69 | 1.11 | 3.73 |
| Threshold Binary (Gray, SIMD) | 0.09 | 0.60 | 0.05 | 0.64 |
| Erode 3×3 (Gray, SIMD) | 0.17 | 0.71 | 0.14 | 0.68 |

```python
import numpy as np
import rattlecv as rcv  # 约定别名 `rcv`，与 OpenCV 的 `import cv2` 共存不冲突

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

196 帧 SoccerNet 真实候选框单线程 CPU NMS 对比（`taskset -c 2`，Linux 原生路径，5 轮预热 + 30 轮交错测试，共 32,707 个候选框、保留 3,000 个，0 差异；原始数据见 [opencv-cpu.json](benchmarks/results/opencv-cpu.json) 与 [worker.json](benchmarks/results/worker.json)，完整说明见 [CPU 对照实验](benchmarks/opencv-cpu.md)）：

**同输入格式的端到端比较（从相同 NumPy `xyxy` 数组出发，逐帧调用）**

| 实现与路径 | 196 帧中位数（ms） | P10 – P90（ms） | 说明 |
| --- | ---: | ---: | --- |
| **RattleCV `Worker`（NumPy `xyxy`）** | **6.33** | 6.08 – 6.85 | **较 OpenCV 列表路径快 1.23×，P10–P90 无重叠** |
| OpenCV 5.1（NumPy `xyxy` → `xywh` 列表） | 7.81 | 7.63 – 8.43 | OpenCV 从 NumPy `xyxy` 出发的最快路径 |
| OpenCV 5.1（NumPy `xyxy` → `xywh` 数组） | 24.31 | 18.59 – 34.40 | 直接传 NumPy 数组 |

**各自预处理完成后的调用比较**

| 实现与路径 | 调用方式 | 196 帧中位数（ms） | 说明 |
| --- | --- | ---: | --- |
| RattleCV `cvpipe`（预打包二进制流） | 整批一次调用 | **3.50** | 提前编码为协议流后整批送入 |
| OpenCV 5.1（预转换 `xywh` 列表） | 逐帧调用 | **5.24** | 已有 `xywh` 列表时的逐帧最优路径（P10–P90: 5.04–5.80 ms） |
| OpenCV 5.1（预转换 `xywh` 数组） | 逐帧调用 | 17.56 | 已有 `xywh` NumPy 数组 |
| RattleCV `Worker`（预构造行列表） | 逐帧调用 | 17.19 | 旧版 Python 元组列表接口 |

### PyPI 安装

可从 [PyPI](https://pypi.org/project/rattlecv/) 安装 Python 预编译包。[Wheel 构建脚本](scripts/build-wheel.sh)打包三个 Linux 可执行文件和一个 C 通信库（`cvpipe`、`cvextra`、`cvgui`、`librcv.so`），x86-64 Linux（AVX2）用户无需安装 Bazel 即可直接调用 `rattlecv.detect`、`rattlecv.giou_above`、`rattlecv.associate_greedy`、`rattlecv.imshow` 与 `rattlecv.Worker`：

```bash
python3 -m pip install --only-binary=rattlecv rattlecv
# 可选：安装 NumPy 以启用 NumPy 与自适应精度 NMS 接口（无需 Numba）
python3 -m pip install --only-binary=rattlecv "rattlecv[adaptive]"
```

在 Linux x86-64 环境中（包括符合要求的 WSL2 环境，通过 PyPI 安装或本地构建后）可直接运行：

```bash
PYTHONPATH=python python3 - <<'PYTHON'
import rattlecv as rcv
# 半开区间的 x1、y1、x2、y2、类别编号和置信度，均为 u16。
rows = [(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90), (5, 5, 7, 7, 1, 80)]
print(rcv.detect(rows, minimum=70, p=1, q=2))  # [1, 2]
PYTHON
```

[批处理接口](python/rattlecv/__init__.py)按置信度降序返回原始下标，同分保持输入顺序。置信度等于门槛时仍达标。只有同类框的交并比严格超过 p/q 时才发生抑制。底层 `nms` 函数要求输入已排序。

[稳定排序证明](sort/proofs/Lib.antt) · [命令行程序](cli/src/main.rt) · [差分测试](python/test_pipeline.py) · [真实数据实验](benchmarks/README.md)

## 常驻进程与自适应精度示例

[误差上界与自适应判定](docs/quantization.md) · [端到端定理](pipeline/specs/Lib.antt) · [跟踪与延迟实验](benchmarks/tracking.md) · [持续集成配置](.github/workflows/verify.yml)

自适应接口接收浮点矩形坐标、整数类别和归一化分数，仅需 NumPy（核心排序、区间判定与精确 binary64 有理数 IoU 均运行于已验证的 Rattle `cvextra` 内核）。原生接口通过常驻连接调用已验证的整数程序。先按上面的步骤构建 `cvpipe` 与 `cvextra`。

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

### 逐帧调用性能

在 Linux 或 WSL2（`taskset -c 2`，Linux 原生路径）中处理 196 帧，九次测量的总耗时中位数为：常驻进程（行列表）**17.39 毫秒**（NumPy 接口为 **6.33 毫秒**），每帧启动新进程 **324.80 毫秒**；整批提交耗时 **16.74 毫秒**，提前编码后为 **3.50 毫秒**。计时包含接口与处理开销，常驻方式不含首次启动。

逐帧输入可使用 `Worker`，已有全部数据时可用 `run_batch`。[原生通信桥接](native/bridge.c)通过本地套接字与独立的 Rattle 进程交换数据。详见[计时程序](benchmarks/native.py)和[计时样本](benchmarks/results/worker.json)。

## 持续集成

[自动验证工作流](.github/workflows/verify.yml)按改动路径自动规划四种检查模式：
- **`light`**：文档与轻量修改（快速计划与检查，跳过重型证明与构建）。
- **`automation`**：自动化配置与脚本检查。
- **`runtime`**：Python、原生 C 通信与 Wheel 打包验证（未改动 Rattle 源码或证明时跳过 `negative` 与 `verify-x86-model`）。
- **`full`**：完整形式化验证（`scripts/verify.sh`）、27 项 `negative` 反例测试、`verify-x86-model`、Python/原生测试与 Wheel 构建（也可随时在[工作流页面](https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml)手动触发）。

Bazel 会复用兼容的依赖和构建产物。[安装脚本](scripts/setup-ci.sh)固定上游源码版本，并校验[社区预编译器](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496)压缩包与二进制文件的 SHA-256。持续集成无需私有数据和模型权重。

## Rattle 零基础中文教程

本教程面向没有 Rust 或形式化验证基础的读者。可先阅读[教程总览](docs/tutorial/README.md)，也可直接选择下列章节。

| 章节 | 标题 | 核心内容 |
|---|---|---|
| 第 1 章 | [初识 Rattle 与工程结构](docs/tutorial/01_初识Rattle与工程结构.md) | Rattle 定位、Rust 方言与纯 Rattle、Crate 目录与 Bazel 规则 |
| 第 2 章 | [从零学 Rattle 基础语法](docs/tutorial/02_从零学基础语法.md) | 变量、基础类型、表达式函数、控制流、`struct`/`enum`/`impl`、泛型与 Trait |
| 第 3 章 | [所有权、借用与线性类型](docs/tutorial/03_所有权_借用与线性类型.md) | 所有权、`&`/`&mut` 借用、Rattle 默认线性类型 vs `Drop` 与 `Copy`、`Slot`/`Seen` |
| 第 4 章 | [为什么连 `a + b` 都要证明？](docs/tutorial/04_运算符的静态证明义务.md) | 溢出、除零、越界、转换与浮点 `NaN` 的静态证明义务及改写技巧 |
| 第 5 章 | [函数契约与类型不变量](docs/tutorial/05_函数契约与类型不变量.md) | `requires`/`ensures`、`#[total]`、`.now`/`.old`/`.new`、`ghost` 字段与 `Model` |
| 第 6 章 | [Rattle 用户的 AnTT 速成指南](docs/tutorial/06_AnTT速成_写懂规格与目标.md) | 契约与 `specs/` 最小 AnTT 语法、Unicode 符号输入技巧与 `proofs/` 填空 |
| 第 7 章 | [循环不变量、手写证明与信任边界](docs/tutorial/07_循环不变量_手写证明与安全边界.md) | 官方 `count_above` 循环证明、分离逻辑手写证明入口、`THREAT_MODEL` 边界 |
| 第 8 章 | [综合实战：从 `max` 到精确矩形面积与 IoU](docs/tutorial/08_综合实战_从max到精确矩形面积与IoU.md) | 官方 `max` 4 文件工程 + 无溢出面积与精确分数 IoU 示例设计 |

## 可选 Nonfree 隔离机制与专利说明

RattleCV 通过机器可读登记表（[`python/rattlecv/_assets/algorithm_registry.json`](python/rattlecv/_assets/algorithm_registry.json)）将算法**成熟度**（`main` / `contrib` / `experimental`）与**分发审查状态**（`unreviewed` / `review_pending` / `restricted`）分离管理。完整政策与 `review_pending` 清单见 [`PATENTS.md`](PATENTS.md)。

- **默认构建（`//nonfree:enable_nonfree=false`）**：不编译、不打包 `//nonfree:cvnonfree`。当前 `restricted` 集合为空（`[]`），不禁用任何未经确认存在授权限制的现有算子。
- **运行时查询接口**：
  ```python
  import rattlecv as rcv

  rcv.nonfree_enabled()                  # 默认构建返回 False（探测实际后端握手，不信任环境变量）
  rcv.algorithm_info("dehaze_dcp")       # 区分可用性、审查状态、成熟度与形式化证明范围
  rcv.list_algorithms(status="review_pending")
  ```
- **本地显式开启构建**（使用前需自行确认持有适用的第三方专利许可，请勿上传至默认公开 PyPI）：
  ```bash
  bazel build --//nonfree:enable_nonfree=true //nonfree:cvnonfree
  ```
- **免责声明**：Apache-2.0 许可与可选编译开关均不授予任何第三方专利许可，亦不作全球无专利或可任意商用承诺；内存安全/终止性证明不代表功能等价或专利清白。

## 许可证与声明

本项目采用 [Apache License 2.0](LICENSE) 开源许可。RattleCV 为独立社区项目，与 Anthropic 无关联，亦未获其背书。
