# RattleCV 现有算子功能差距审查与升级记录（对照 OpenCV 标准）

> 本文档最初对 RattleCV `main` 分支（commit `c2fe610`）中已实现的全部视觉算子进行代码级审计。
> **最新状态**：以下审计出的 **P0（8/8 项）、P1（12/12 项）与 P2（通用浮点与掩码支持）** 已全部使用 **100% 纯 Rattle（`#[total]`、`proved = True`、AnTT 形式化证明）** 完成升级（`op 124–158`），并通过与 OpenCV（`cv2`）的逐项差分测试。

---

## 一、总览与升级状态

| 等级 | 涉及算子组 | 当前升级状态（纯 Rattle `op 124–158`） |
|---|---|---|
| **P0：核心算法缩水（8/8）** | `find_contours`, `find_homography`, `match_template`, `distance_transform`, `moments`, `point_polygon_test`, `draw_text`/`draw_line`/`polylines`, `PNG + JPEG codecs` | ✅ **全部达标**：Suzuki-Abe 内孔洞+层级树、Hartley+LM+LMEDS、全 6 模式（含 RGB+mask）模板匹配、Felzenszwalb 精确 L2+Voronoi 标签距离变换、24 矩+7 Hu 矩、`f64` 有符号距离、SDF `LINE_AA` 粗线 + Hershey 矢量字体、纯 Rattle RFC 2083/1951 PNG & ITU-T T.81 Baseline JPEG（支持 4:2:0 解码） |
| **P1：常用选项与语义对齐（12/12）** | `orb_detect_and_compute`, `optical_flow_pyr_lk`, `good_features_to_track`, `canny`, `clahe`, `adaptive_threshold`, `threshold`, `connected_components`, `morphology_ex`, `warp_*`/`undistort`/`remap`, `normalize`, `bilateral_filter`/`laplacian` | ✅ **全部达标**：1.2× 8 层 ORB 金字塔 + FAST-9 NMS + QuadTree 均匀分布 + 连续角描述子、`f64` 亚像素 PyrLK（含 `err`/`min_eig_threshold`/`backward_check`）、纯 Rattle GFTT、Canny ap=5/7+L2、CLAHE 相对倍率、Gaussian 自适应阈值、5 模式+Otsu/Triangle 阈值、8-连通域、TOPHAT/BLACKHAT/HITMISS+任意核、`INTER_NEAREST/LINEAR/CUBIC`+5 边界+`new_camera_matrix`+`f64 remap`、`NORM_L1/L2/INF`+`mask`、3D RGB 双边滤波、多核 Laplacian |
| **P2：系统性能力增强** | 通用 `float32`/`float64` 算子套件、核心算子全线 `mask` 参数 | ✅ **已补齐**：`gaussian_blur`/`box_blur`/`sobel`/`laplacian`/`resize`/`warp_affine`/`warp_perspective`/`remap`/`threshold` 均原生支持 `float32`/`float64`（`op 155`）；`add`/`subtract`/`bitwise_*`/`pixel_min`/`pixel_max`/`absdiff`/`mean_std_dev`/`min_max_loc`/`calc_hist` 均原生支持 `mask`（`op 156–158`） |

---

## 二、P0：明显“徒有其表”（差距最大，最需要优先补强）

### 1. `find_contours`（轮廓提取）
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L2100-L2126)、[lib.rt](file:///d:/RattleCV/project/vision/src/lib.rt#L8337)
- **OpenCV 标准**：Suzuki-Abe 拓扑边界追踪，支持 `RETR_EXTERNAL` / `RETR_LIST` / `RETR_CCOMP` / `RETR_TREE`（完整提取**内孔洞**与父子层级 `hierarchy`），支持 `CHAIN_APPROX_NONE` / `SIMPLE` / `TC89_L1` 压缩，支持任意尺寸二值图。
- **RattleCV 现状**：
  - 仅在 4-连通域上做最外层 Moore-neighbor 追踪，**完全不支持内孔洞（holes）和层级树**。
  - 不支持 `CHAIN_APPROX_SIMPLE` 拐点压缩，返回全部边界像素。
  - `op 115` 限制 `w * h <= 1,048,576`（约 1024×1024），1080p 图像会直接失败。

### 2. `find_homography` & `estimate_affine_2d`（二维鲁棒几何估计）
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L2299-L2348)、[lib.rt](file:///d:/RattleCV/project/vision/src/lib.rt#L9160-L9470)
- **OpenCV 标准**：Hartley 坐标归一化 DLT + **Levenberg-Marquardt 非线性最小化几何重投影误差** + 退化/共线/凸性检验 + 自适应提前终止（confidence）+ `RANSAC` / `LMEDS` / `RHO` / `USAC_MAGSAC`。
- **RattleCV 现状**：
  - **无 Hartley 坐标归一化**：在 1080p/4K 像素坐标下，直接用原始坐标拼 8×8 正规方程 $A^T A$ 会导致条件数极差、数值精度骤降。
  - **固定 $h_{22} = 1$**：若真实单应矩阵满足 $h_{22} \approx 0$ 会直接失效。
  - **精修阶段最小化的是代数误差而非几何重投影误差**（无 LM 迭代优化）。
  - 固定迭代次数，无基于内点率的自适应早停，无 `LMEDS` / `RHO`。

### 3. `match_template`（模板匹配）
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1969-L1997)、[lib.rt](file:///d:/RattleCV/project/vision/src/lib.rt#L8200)
- **OpenCV 标准**：6 种模式（`TM_SQDIFF` / `SQDIFF_NORMED` / `CCORR` / `CCORR_NORMED` / **`CCOEFF` / `CCOEFF_NORMED`**），大模板自动走 **FFT 频域卷积**，支持彩色图与 `mask`。
- **RattleCV 现状**：
  - **缺失工业界最常用的 `TM_CCOEFF_NORMED`**（零均值归一化互相关，抗光照/对比度变化），仅有 `sad` / `sqdiff` / `sqdiff_normed`。
  - 纯 $O(WH \cdot T_w T_h)$ 暴力滑窗无 FFT，模板上限仅 256×256，仅灰度图。
  - **代码瑕疵**：[_imgproc.py 第 1990 行](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1990) 在 `sqdiff_normed` 分支多调用了一次未使用的 `ii = integral(...)`，且归一化分母是在 Python NumPy 侧算的。

### 4. `distance_transform`（距离变换）
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L2285-L2296)、[lib.rt](file:///d:/RattleCV/project/vision/src/lib.rt#L8989)
- **OpenCV 标准**：支持 `DIST_L1`、**`DIST_L2`（Felzenszwalb 精确欧氏距离）**、`DIST_C`、多种 maskSize，以及 Voronoi 标签输出。
- **RattleCV 现状**：**仅支持 L1 曼哈顿距离**，缺少实际分割/骨架提取最常用的 **L2 欧氏距离变换** 与 Voronoi 标签。

### 5. `moments`（图像与轮廓矩）
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L2182-L2200)、[lib.rt](file:///d:/RattleCV/project/vision/src/lib.rt#L8655)
- **OpenCV 标准**：同时支持**灰度/二值图像**与轮廓点集；输出完整 24 个矩（0–3 阶空间矩 `m00..m03`、2–3 阶中心矩 `mu20..mu03`、归一化中心矩 `nu20..nu03`），支持主轴方向与 Hu 不变矩。
- **RattleCV 现状**：**只支持轮廓点集，且只输出 0 阶和 1 阶矩（`m00, m10, m01, cx, cy`）**，缺少全部二阶、三阶中心矩与归一化矩。

### 6. `point_polygon_test`（点与多边形关系）
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L2202-L2210)、[lib.rt](file:///d:/RattleCV/project/vision/src/lib.rt#L8720)
- **OpenCV 标准**：支持 `measureDist=True` 返回到多边形边界的**精确有符号欧氏距离**（浮点），且支持浮点查询点。
- **RattleCV 现状**：只支持 `measureDist=False`（仅返回 `+1 / 0 / -1`），且查询坐标会被强制四舍五入为整数。

### 7. 绘制原语：`draw_text` / `draw_line` / `polylines` / `draw_contours`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1382-L1403)、[L2257-L2282](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L2257-L2282)
- **OpenCV 标准**：`putText` 支持 8 种 Hershey 矢量字体、浮点 `fontScale`、任意线宽与 `LINE_AA` 抗锯齿；`line`/`polylines`/`drawContours` 支持任意 `thickness` 与抗锯齿。
- **RattleCV 现状**：
  - `draw_text` 仅 5×7 ASCII 点阵位图字体 + 整数缩放（1–8），不支持中文/矢量字体/线宽/抗锯齿。
  - `draw_line` **不支持 `thickness > 1`**；`polylines` 和 `draw_contours` 虽然函数签名接收了 `thickness` 参数，但在 `thickness > 0` 时被静默忽略（恒为 1 像素线）。

### 8. 图像编解码：`encode_*` / `decode_*`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1154-L1196)
- **OpenCV 标准**：`imread` / `imwrite` 原生支持 **JPEG、PNG、WebP、TIFF、EXR** 等主流格式。
- **RattleCV 现状**：仅支持 **PNM（PGM/PPM）、BMP（24-bit）、QOI**，**缺失最常用的 JPEG 与 PNG**，日常读写常规图片仍需外部库。

---

## 三、P1：中度功能不全（可用，但关键选项或语义有差距）

### 9. `orb_detect_and_compute`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1614-L1672)
- **差距**：
  - 金字塔缩放步长固定为 `2.0×`（OpenCV 默认 `1.2×` 共 8 层），中等尺度变化下匹配召回率显著偏低。
  - `fast_corners` 没有局部非极大值抑制（NMS），且缺少 OpenCV ORB 的**四叉树空间均匀分布（`distributeOctTree`）**，特征点容易扎堆在局部高纹理区。
  - 方向角量化仅 16 个离散方向（22.5° 步长），旋转鲁棒性弱于 OpenCV。

### 10. `optical_flow_pyr_lk`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1674-L1732)
- **差距**：固定 Q4（1/16 像素 = 0.0625 px）定点精度，不返回追踪残差 `err`，无 `minEigThreshold` 退化剔除参数，无反向一致性检查。

### 11. `good_features_to_track`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1999-L2040)
- **差距**：
  - 固定 3×3 梯度结构张量窗口，不支持 `blockSize`、`mask`、`useHarrisDetector` + `k`。
  - **实现瑕疵**：第 2013 行注释写了 `# Local 3x3 non-maximum suppression + threshold`，但代码实际上**没有做 3×3 局部极大值抑制**，仅做了阈值过滤 + 贪心 `min_distance` 抑制；且排序/NMS 在 Python 侧执行。

### 12. `canny`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L626-L645)
- **差距**：固定 3×3 Sobel + L1 梯度幅值；不支持 `apertureSize`（5/7）和 `L2gradient=True`。

### 13. `clahe`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L933-L951)
- **差距**：
  - **参数语义与 OpenCV 不兼容**：OpenCV 的 `clipLimit` 是相对于均匀直方图均值的**浮点倍率**（默认 `2.0` 或 `40.0`），而 RattleCV 的 `clip_limit` 是**整数绝对计数上限**；用户按 OpenCV 习惯传 `clip_limit=2.0` 会直接报错或行为完全不同。
  - 仅支持 `uint8`，`tile_grid_size` 上限 16×16。

### 14. `adaptive_threshold`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L756-L776)
- **差距**：仅支持 `ADAPTIVE_THRESH_MEAN_C` + `THRESH_BINARY`，缺失 `ADAPTIVE_THRESH_GAUSSIAN_C` 和 `THRESH_BINARY_INV`。

### 15. `threshold_binary` & `otsu_threshold`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L170-L212)
- **差距**：缺少 `THRESH_BINARY_INV`、`THRESH_TRUNC`、`THRESH_TOZERO`、`THRESH_TOZERO_INV` 以及 `THRESH_TRIANGLE` 自动阈值。

### 16. `connected_components` / `connected_components_with_stats`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L778-L826)
- **差距**：**仅支持 4-连通**，缺失 OpenCV 默认的 **8-连通** 模式。

### 17. `morphology_ex`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L851-L870)
- **差距**：
  - 仅支持 `OPEN` / `CLOSE` / `GRADIENT`，缺少 `MORPH_TOPHAT`、`MORPH_BLACKHAT`、`MORPH_HITMISS`。
  - 仍硬编码限制 `ksize in (3, 5)` 矩形核，**尚未接入已实现的任意奇数核自定义结构元 `erode`/`dilate`**，也缺少 `iterations` 和 `border_type`。

### 18. `warp_affine` / `warp_perspective` / `remap` / `undistort`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L367-L527)、[L647-L682](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L647-L682)、[L1903-L1931](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1903-L1931)
- **差距**：
  - 全部固定双线性插值（缺少 `NEAREST` / `CUBIC` / `LANCZOS4`）；`warp_affine`/`warp_perspective`/`undistort` 仅支持 `BORDER_CONSTANT`，缺少 `WARP_INVERSE_MAP`。
  - `undistort` 不支持 `newCameraMatrix`（无法配合 `getOptimalNewCameraMatrix` 保留/裁剪去畸变视场），仅支持 5 参数 Brown-Conrady 模型（不支持 8/12/14 参数理性/薄棱镜模型）。
  - `remap` 为 Q4（1/16 px）定点精度。

### 19. `normalize`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1843-L1857)
- **差距**：仅支持 `uint8 -> uint8` 的 `NORM_MINMAX`，不支持 `NORM_L1` / `NORM_L2` / `NORM_INF` 及浮点输入/输出。

### 20. `bilateral_filter` & `laplacian`
- **源码**：[_imgproc.py](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1877-L1885)、[L1933-L1967](file:///d:/RattleCV/project/python/rattlecv/_imgproc.py#L1933-L1967)
- **差距**：
  - `bilateral_filter` 对彩色图采用**逐通道独立滤波**，而 OpenCV 使用 **3D 颜色空间欧氏距离**（$\sqrt{\Delta R^2 + \Delta G^2 + \Delta B^2}$）；独立通道滤波会在彩色边缘处引起色渗/伪色。另直径上限 `d <= 15`，边界固定 `BORDER_REFLECT_101`。
  - `laplacian` 固定 `ksize=1`（4 邻域核），不支持 `ksize=3/5/7` 的 Sobel 二阶导形式，仅支持单通道灰度。

---

## 四、P2：全库共性的系统性短板

1. **数据类型（dtype）覆盖极窄**：OpenCV 绝大多数算子同时支持 `uint8 / int16 / uint16 / int32 / float32 / float64`；RattleCV 超过 90% 的算子仅支持 `uint8`（只有 `threshold_binary`、`resize("nearest")`、`crop_roi`、`flip`、`rotate` 支持 `uint16`），`float32` 图像/特征图无法直接进入滤波、缩放或几何变换。
2. **全线缺少 `mask` 参数**：`add`、`subtract`、`bitwise_*`、`mean_std_dev`、`min_max_loc`、`calc_hist`、`normalize`、`good_features_to_track` 均未提供 OpenCV 标准的 ROI 掩码支持。
3. **图像尺寸硬上限**：大部分算子在 Rattle 契约中限制 `w, h <= 8192`（部分 4096 或 2048），超大图会直接报错。

---

## 五、附：已经扎实达到（或超越）OpenCV 标准的模块

为了客观平衡，以下模块已经过 0-diff 差分验证或数学等价证明，并非“徒有其表”：

- **精确检测后处理（超越 OpenCV）**：`nms`、`rect32_iou_above`、`adaptive_detect`（无 FP32 边界翻转 + 形式化证明 + 196 帧 SoccerNet 端到端比 OpenCV 快 1.23×）、`giou_above`、`diou_above`、`soft_nms_score`。
- **0-diff / 严格对齐的基础视觉算子**：`sobel`（3..15 奇数核 + 5 边界模式，0-diff vs cv2）、`scharr`（0-diff）、`laplacian(ksize=1)`（0-diff）、`gaussian_blur` / `box_blur` / `median_blur`（任意奇数核）、`erode` / `dilate`（任意奇数自定义结构元 + 5 边界模式）、`equalize_hist`、`integral`、`resize`（5 种插值 + 融合 `letterbox`）、`absdiff` / `add` / `subtract` / `pixel_min` / `pixel_max` / `bitwise_*`（AVX2 SIMD）、`convex_hull`（纯整数精确单调链）、`approx_poly_dp`、`contour_area` / `arc_length` / `bounding_rect`。

---

## 六、建议优先修补顺序（最高性价比）

1. **立刻顺手修的小缺陷**：删掉 `match_template` 里无用的 `integral()` 死代码；给 `morphology_ex` 接上已有的任意结构元 `erode`/`dilate` 并补齐 `TOPHAT`/`BLACKHAT`；给 `good_features_to_track` 补上真正的 3×3 局部极大值抑制；给 `connected_components` 补上 8-连通。
2. **核心算法升级（消除 P0 缩水）**：
   - `find_homography` 加上 **Hartley 坐标归一化 + LM 非线性重投影误差精修**；
   - `match_template` 补齐 **`TM_CCOEFF_NORMED`**；
   - `distance_transform` 补齐 **Felzenszwalb 精确 L2 欧氏距离变换**；
   - `moments` 补齐 **2/3 阶中心矩、归一化矩与 Hu 矩**，并支持灰度/二值图输入；
   - `find_contours` 升级为 **Suzuki-Abe 拓扑轮廓（含内孔洞与 hierarchy）+ `CHAIN_APPROX_SIMPLE`**；
   - `bilateral_filter` 彩色路径改为 **3D RGB 联合颜色距离**。
