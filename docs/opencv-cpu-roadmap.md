# RattleCV 对标 CPU 版 OpenCV 的差距分析与逐项优化记录

本文档系统记录 RattleCV 当前（v0.2.0a1）距离「CPU Rattle 版 OpenCV」在**运行时架构与性能**、**算子覆盖面与核心数据结构**、**语义对齐与数值上限**三个维度的差距，并按优先级逐项推进与验证。

---

## 一、差距清单与状态总览

### 1. 运行时架构与 CPU 性能

| 编号 | 差距项 | 现状问题 | 优化目标 | 状态 |
| --- | --- | --- | --- | --- |
| **P1.1** | `cvextra` 每图启进程开销 | `_resize.py` / `_extra.py` 每次调用都 `subprocess.run` 启动新 `cvextra` 进程；1080p→640×640 三通道 Resize 耗时 17–19 ms（OpenCV 0.48–0.76 ms） | 为 `cvextra` 引入常驻 `ExtraWorker`（基于 `socketpair` + C 桥接 `librcv.so` 零拷贝读写），支持在 `rcv.resize(..., worker=...)` 及其他算子中复用 | ✅ 已完成 |
| **P1.2** | `resize` 内核标量重复除法与 IO 开销 | `resize_nearest_gray` / `resize_bilinear_gray` 内层循环重复计算行偏移与 x 方向除法；`cvextra` 逐字节 `input.byte()` 读入 | 提升 `cvextra` 为 64KB 批量读缓冲；新增预计算 x 映射表 `fill_nearest_lut` / `fill_bilinear_center_lut`；新增原生 HWC3 内核 + C 侧零拷贝 `rcv_exchange_hdr_bytes` | ✅ 已完成 |
| **P1.3** | 进程内零拷贝与 SIMD / 原生多线程 | 跨进程 IPC 仍有图像拷贝开销；此前未显式使用 Rattle 原生 SIMD 与线程库 | 经核查上游 Rattle `3237c1496`：**已原生支持** `std::simd`（`u8x32` 等）、`std::thread` 及 C ABI 共享库（`extern "C"` / `rattle_exports` / `rattle_join`，但外部调用导出需 `proved = False`）。已优先落地 Rattle 原生 AVX2 `u8x32` SIMD（保留 `proved = True`）于 `threshold_binary`、`saturating_sub`（形态学梯度）、`erode_3x3`、`dilate_3x3`（`objdump` 已实证生成 `%ymm` AVX2 指令） | ✅ SIMD 已落地（`proved = True`）；C ABI 进程内调用受限于外部导出 `proved = False`，暂保留 Verified IPC |

### 2. 算子覆盖面与核心数据结构

| 编号 | 差距项 | 现状问题 | 优化目标 | 状态 |
| --- | --- | --- | --- | --- |
| **P2.1** | 已验证内核未暴露到 CLI/Python | `rgb_to_gray_image`、`box_blur_3x3_image`、`conv3x3_image_i32`、`clip_rect`、`letterbox_unmap_rect`、`KalmanBox` 等仅在 Rattle 库内，未接入 `cvextra` 与 Python | 在 `extra_cli` 与 `python/rattlecv` 中暴露 `rgb_to_gray`、`box_blur_3x3`、`conv3x3_i32` 等高频整图算子 | ✅ 已完成（整图算子） |
| **P2.2** | YOLO 预处理闭环缺失算子 | 缺少 `copyMakeBorder`（Letterbox 填充）、`BGR↔RGB` 通道交换、`flip`（水平/垂直翻转）、`threshold`（二值化） | 在 `vision/src/lib.rt` 中实现并形式化证明上述算子，补齐推理前后处理最小闭环 | ✅ 已完成 |
| **P2.3** | 统一图像视图抽象（`Mat` / `ImageView`） | 仅支持扁平一维单通道 `&[u8]`，多通道需 Python 拆合，缺少 stride/ROI 与多类型支持 | 已落地 `ImageLayout`（stride/ROI/1·3·4 通道）与带逐字节证明的 `copy_roi_u8`、原生 HWC3/HWC4 缩放内核及 16 位 `threshold_binary_u16` | ✅ 已完成 |
| **P2.4** | 进阶 `imgproc` / `imgcodecs` / `calib3d` | 缺 `warpAffine`、`warpPerspective`、`INTER_AREA`、`INTER_CUBIC`、`GaussianBlur`、`Canny`、形态学、轮廓/连通域、编解码、相机畸变校正 | 已完成 `INTER_AREA`、`INTER_CUBIC`、`GaussianBlur 3x3`、`erode/dilate 3x3`、`rotate`、Q16 `warpAffine`/`warpPerspective`、`letterbox`、`rgb_to_hsv`、`calc_hist`、`equalize_hist`、`canny`、`undistort` | ✅ 已完成（核心 `imgproc` + `calib3d`） |

### 3. 语义对齐与数值上限

| 编号 | 差距项 | 现状问题 | 优化目标 | 状态 |
| --- | --- | --- | --- | --- |
| **P3.1** | 双线性插值坐标语义对齐 OpenCV | `resize_bilinear_gray` 使用左上角对齐，与 OpenCV `INTER_LINEAR` 半像素中心对齐不一致，替换预处理时像素有偏移 | 新增形式化验证的半像素中心对齐双线性缩放 `resize_bilinear_center_gray`（对齐 OpenCV `INTER_LINEAR`），并在 Python `resize` 中暴露 | ✅ 已完成 |
| **P3.2** | `vision` 整图算子证明深度统一 | `rgb_to_gray_image`、`box_blur_3x3_image`、`conv3x3_image_i32` 等仅证了输出长度与无越界，未证逐像素功能规格 | `swap_rb_image`、`gaussian_blur_3x3_gray`、`rotate_90_cw/ccw/180`、`box_blur_3x3_image`、`conv3x3_image_i32`、`copy_roi_u8`、`threshold_binary_u16` 等全部补齐 `specs.Pixels` / `PixelsI32` / `SwapRB` / `ElemSpec` 逐像素证明 | ✅ 已完成 |
| **P3.3** | 尺寸与坐标硬上限 | `resize` 限制 `<= 4096`、`mat_mul_u16` 限制 `<= 256`、检测框坐标限制 `u16` | 全量图像算子放宽至 **8K（8192×8192）**、`mat_mul_u16` 放宽至 **1024**，并新增 32 位坐标精确几何核 `Rect32` / `rect32_iou_above`（`u128` 无溢出） | ✅ 已完成 |

---

## 二、优化推进日志

### 2026-12-22：首轮落地（P1.1 / P1.2 首轮 / P2.1 / P2.2 / P3.1）

1. **常驻 `ExtraWorker` 与无死锁双向 C 桥接（P1.1）**：
   - 在 `native/bridge.c` 新增 `rcv_exchange_bytes`（基于 `poll()` + `MSG_DONTWAIT`，支持 1080p/4K 大图双向流式传输且不死锁），通过 `native/build.sh`（`-Wall -Wextra -Werror`）零告警编译为 `build/librcv.so`。
   - 在 `python/native_worker.py` 新增 `ExtraWorker`，并在 `python/rattlecv/__init__.py` 导出；`rcv.resize` 及所有新 `imgproc` 算子均支持 `worker=ExtraWorker()` 复用。
2. **半像素中心对齐双线性缩放（P3.1）与 IO/循环优化（P1.2）**：
   - 在 `vision/src/lib.rt` 新增 `bilinear_center_coord` 与 `resize_bilinear_center_gray`，在 `vision/specs/Lib.antt` / `vision/proofs/Invariants.antt` / `vision/proofs/Lib.antt` 完成 `specs.Pixels` 逐像素机器证明。
   - 在 `python/rattlecv/_resize.py` 新增 `"bilinear_center"` / `"linear_opencv"` 插值模式。
   - 将 `extra_cli/src/main.rt` 的输入缓冲从 8KB 扩至 64KB 并新增 `read_bytes` 批量读入；将 `resize_bilinear_gray` 的行偏移乘法提出内循环。
3. **补齐并暴露 `imgproc` 算子（P2.1 / P2.2）**：
   - 在 `vision/src/lib.rt` 新增并验证 `copy_make_border_constant_gray`（带 `specs.Pixels` 逐像素证明）、`flip_h_gray`（`specs.Pixels`）、`flip_v_gray`（`specs.Pixels`）、`swap_rb_image`、`threshold_binary_gray`。
   - 在 `extra_cli/src/main.rt`（op 9–17）与 `python/rattlecv/_imgproc.py` 暴露 `rgb_to_gray`、`swap_rb`、`copy_make_border`、`flip`、`threshold_binary`、`box_blur_3x3`、`conv3x3_i32`。
4. **验证与实测结果**：
   - **Bazel 形式化证明与测试**：`//rattlecv:suite //sort:suite //metrics:suite //vision:suite //tracker:suite //cli:cvpipe //extra_cli:cvextra` 全部通过。
   - **Python 差分测试**：`test_extra.py`、`test_numpy.py`、`test_resize.py`、`test_worker.py`、`test_imgproc.py` 共 **21/21 通过**。
   - **单核 CPU Resize 实测（WSL2 `taskset -c 2`，中位数 ms）**：

| 尺寸 | 单次启进程（双线性） | **`ExtraWorker`（双线性 / `linear_opencv`）** | OpenCV `INTER_LINEAR` | `linear_opencv` vs OpenCV 最大像素差 |
| --- | ---: | ---: | ---: | ---: |
| 灰度 320×240 → 640×480 | 20.512 | **2.307 / 1.927**（约 **10.6×** 提速） | 0.274 | 1（均值 0.094） |
| 三通道 1280×720 → 640×360 | 41.718 | **9.613 / 6.998**（约 **6.0×** 提速） | 0.315 | **0（逐字节完全一致）** |
| 三通道 1920×1080 → 640×640 | 48.426 | **11.684 / 11.372**（约 **4.3×** 提速） | 0.762 | 1（均值 0.110） |

> 下一阶段重点：继续推进 **P1.2/P1.3**（预计算 x 轴映射表、复用 `cvextra` 内部图像缓冲、探索进程内 C ABI/共享内存）与 **P2.3/P2.4**（`INTER_AREA`、`warpAffine`、原生多通道视图）。

### 2026-12-22：第二轮落地（P1.2 查表 + 原生 HWC3 零拷贝 + P2.4 高频 `imgproc` 算子）

1. **零拷贝原生 HWC3 + x 轴查表加速（P1.2 / P2.3）**：
   - 在 `native/bridge.c` 新增 `rcv_exchange_hdr_bytes`，并在 `python/native_worker.py` 新增 `ExtraWorker.exchange_hdr_into`，直接将 C 连续 NumPy 数组指针零拷贝发往 `cvextra` 并直写输出数组，彻底消除 Python 侧 `moveaxis` / `tobytes()` / `b"".join()` 拷贝。
   - 在 `vision/src/lib.rt` 新增并验证 `fill_nearest_lut`、`fill_bilinear_center_lut`、`resize_nearest_hwc3`、`resize_bilinear_center_hwc3`、`resize_bilinear_center_gray_lut`，内循环零整数除法。
2. **补齐高频 OpenCV `imgproc` 算子（P2.4）**：
   - 在 `vision/src/lib.rt` 新增并验证：`resize_area_gray`（`INTER_AREA` 抗锯齿下采样）、`gaussian_blur_3x3_gray`、`erode_3x3_gray`、`dilate_3x3_gray`、`rotate_90_cw_gray` / `rotate_180_gray` / `rotate_90_ccw_gray`、`warp_affine_bilinear_gray`（Q16 定点仿射变换）。
   - 在 `extra_cli/src/main.rt`（op 18–26）与 `python/rattlecv/_imgproc.py` / `_resize.py` 暴露：`resize(..., "area")`、`gaussian_blur_3x3`、`erode_3x3`、`dilate_3x3`、`rotate`、`warp_affine`、`letterbox`（一键 YOLO 预处理）。
3. **验证与实测结果**：
   - **Bazel 证明与测试**：`//rattlecv:suite //sort:suite //metrics:suite //vision:suite //tracker:suite //cli:cvpipe //extra_cli:cvextra` 全部通过。
   - **Python + OpenCV 差分测试**：`test_imgproc.py` 等 5 套测试共 **22/22 通过**（`erode`/`dilate`/`rotate` 与 `cv2` 逐字节一致，`INTER_AREA`/`GaussianBlur`/`linear_opencv` 最大误差 ≤ 1，`warp_affine` 内部均值误差 ≤ 1）。
   - **单核 CPU Resize 两轮演进实测（WSL2 `taskset -c 2`，中位数 ms）**：

| 尺寸 | 单次启进程 | 第一轮 `ExtraWorker` | 第二轮零拷贝 HWC3 + LUT (`dev`) | **第三轮 `+ O3 whole_program`** | OpenCV 单线程 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 灰度 320×240 → 640×480 (`nearest`) | 12.819 | 2.261 | 0.997 | **0.603**（21.3× 提速） | 0.153 |
| 三通道 1280×720 → 640×360 (`nearest`) | 21.910 | 8.912 | 2.685 | **1.992**（11.0× 提速） | 0.262 |
| 三通道 1280×720 → 640×360 (`linear_opencv`) | 25.368 | 6.998 | 3.187 | **2.840**（8.9× 提速） | 0.235 |
| 三通道 1920×1080 → 640×640 (`nearest`) | 27.497 | 11.270 | 5.674 | **4.270**（6.4× 提速） | 0.394 |
| 三通道 1920×1080 → 640×640 (`linear_opencv`) | 32.185 | 11.372 | 6.804 | **4.830**（6.7× 提速，>200 FPS） | 0.612 |

> **说明**：在 [extra_cli/BUILD.bazel](../extra_cli/BUILD.bazel) 和 [cli/BUILD.bazel](../cli/BUILD.bazel) 开启 Rattle 官方 `o3 = True, whole_program = True` 后，完全保留形式化证明且不偏离上游编译器，1080p→640×640 三通道双线性缩放在单核 CPU 上达到 **4.83 ms（约 207 FPS）**。剩余与 OpenCV 单线程（0.61 ms）的差距主要来自跨进程 7.4 MB 字节流传输和无 AVX2 SIMD。

### 2026-12-22：第三轮落地（Sobel / Otsu / 透视变换 / `KalmanBox` / 逐像素证明深化 / 0.3.0a1 发版准备）

1. **新增验证算子与逐像素证明深化**：
   - 在 `vision/src/lib.rt` 新增并验证：`sobel_mag_3x3_gray`（3×3 Sobel 梯度幅值）、`otsu_threshold_value`（纯整数无溢出 Otsu 自动阈值）、`warp_perspective_bilinear_gray`（Q16 逆单应透视变换）。
   - 将 `rgb_to_gray_image` 与 `threshold_binary_gray` 升级为 `specs.ElemSpec` 逐元素数学正确性证明。
2. **打通端到端推理与跟踪闭环**：
   - 在 `extra_cli`（op 27–32）与 Python API 暴露 `sobel_mag_3x3`、`otsu_threshold`、`warp_perspective`、`clip_rect`、`letterbox_unmap_rect` 与 `KalmanBox`。
3. **全量验证与发版闭环**：
   - `scripts/verify.sh --negative` 全量通过：5 个 Rattle 测试套（17 项测试）+ **20 个反例证明全部按预期拒绝**（新增 `wrong_border_value` 反例）。
   - `test_imgproc.py` 等 5 套 Python 测试 **22/22 通过**（`sobel_mag_3x3`、`otsu_threshold`、`erode_3x3`、`dilate_3x3`、`rotate` 与 OpenCV 5.1 逐字节一致）。
   - 版本升至 `0.3.0a1`，更新 `README.zh-CN.md` / `README.md` 与 `scripts/build-wheel.sh`（强制重编 `librcv.so`）。


### 2026-12-23：第四轮落地（8K & `Rect32` 上限放宽 / 全量老算子逐像素证明 / `ImageLayout` + HWC4 + `u16` / `INTER_CUBIC`・HSV・直方图・Canny・去畸变）

1. **放宽尺寸与坐标上限（P3.3）**：
   - 全部图像算子尺寸上限由 `4096` 放宽至 **8192（8K，67,108,864 像素）**，`mat_mul_u16` 上限由 `256` 放宽至 **1024**。
   - 新增 32 位坐标无溢出几何核 `Rect32`、`rect32_intersection_area` 与 `rect32_iou_above`（`u128` 精确分数比较）。
2. **补齐老算子逐像素/逐元素形式化证明（P3.2）**：
   - 在 `vision/specs/Lib.antt` / `vision/proofs/Invariants.antt` / `vision/proofs/Lib.antt` 为 `swap_rb_image`、`gaussian_blur_3x3_gray`、`rotate_90_cw_gray`、`rotate_90_ccw_gray`、`rotate_180_gray`、`box_blur_3x3_image` 和 `conv3x3_image_i32` 补齐逐像素/逐元素数学正确性证明，并在 `scripts/verify.sh --negative` 新增 `wrong_swap_rb`、`wrong_box_blur` 反向破坏测试。
3. **统一图像视图抽象与多通道/16 位支持（P2.3）**：
   - 新增 `ImageLayout`（`width`/`height`/`stride`/`channels ∈ {1,3,4}`）与带逐字节证明的 `copy_roi_u8`、原生 4 通道 `resize_nearest_hwc4` 以及 16 位 `threshold_binary_u16`。
4. **补齐高频 `imgproc` / `calib3d` 算子（P2.4）**：
   - 新增并验证 `resize_bicubic_gray`（OpenCV `INTER_CUBIC`, `a = -0.75`）、`rgb_to_hsv_image`、`calc_hist_u8`、`equalize_hist_gray`、`canny_3x3_gray` 与 `undistort_bilinear_gray`（Q16 Brown-Conrady `k1/k2` 径向去畸变），并在 `extra_cli`（op 33–42）与 Python API 全量暴露，23/23 Python & OpenCV 差分测试全部通过。
