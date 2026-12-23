# 验证 RattleCV

[<kbd>🌐 English</kbd>](verification.en.md) &nbsp; <kbd><strong>简体中文</strong></kbd> · [项目首页](../README.zh-CN.md)

## 环境与复现

在支持 AVX2 的 x86-64 Linux 上，按 [Rattle 构建说明](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md) 准备完整源码、可执行的 `build/rattle`、GCC 和以 `bazel` 命名的 Bazelisk。本项目有独立的 MODULE.bazel。通过 --override_module 指向上游源码，不向上游目录写入实验包。将下面路径换成上游仓库内层的 `rattle/`，然后在 RattleCV 根目录执行：

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify.sh
bash scripts/verify.sh --negative
```

`scripts/verify.sh` 同时覆盖 **Contract**、**MIR**（校验所有模块经 AnTT 生成的 `.theorem` 产物）以及 **x86 bytes**（`cli:cvpipe` 与 `extra_cli:cvextra` 使用 `rattle_binary` 默认 `proved = True` 构建，校验发布的静态 PIE x86-64 Linux 二进制与 `.verdict` 产物逐字节一致）。若在 Linux ≥ 6.7 且安装了 Lean（`elan`/`lake`）的 x86-64 环境上，还可进一步运行 **x86 model** 验证：

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify-x86-model.sh
```

该脚本会在上游 `x86-model/x86-run` 中直接执行 `bazel-bin/cli/cvpipe` 与 `bazel-bin/extra_cli/cvextra`，并校验其输出与原生运行及精确参考实现逐字节一致（已在 `.github/workflows/verify.yml` 中配置自动运行）。

两条命令均执行证明检查和十六项运行时测试（覆盖五个测试套及两个命令行程序）。第二条额外运行十九个反例，单独运行它即可完成全部检查。反例只在本仓库的临时包中运行，退出时清理。首次运行需要网络获取依赖。默认 Bazel 并行任务数为 2，可通过 `JOBS` 调整。测试结果缓存关闭，构建缓存可复用。

本次验证环境为 Ubuntu 24.04 (WSL2)、Bazel 9.3.1 和 [Rattle 3237c1496](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56)。使用[社区预编译器](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496)，解压后的编译器 SHA-256 为 `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`。本仓库不分发编译器。证明的适用范围受[上游信任模型](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md)限制。

## 接口与契约

1. `Rect::try_new` 只接受严格有序的 u16 端点。矩形采用半开区间。构造成功时四个坐标保持不变。
2. `area` 和 `intersection` 使用 u64 运算。交集面积不超过任一输入面积，边缘接触的交集为零。
3. `ratio` 返回未约分的 (交集面积, 并集面积)。分母严格为正。`above` 以交叉乘法比较 IoU 与 p/q，相等时返回假。调用者须证明 0 ≤ p ≤ q 且 q > 0，两个参数均为 u16。
4. `nms` 要求输入和输出切片等长，阈值满足上述前提。分数与类别均为 u16。函数按输入次序处理，分数必须非递增，同分时位置靠前者优先。乱序返回 false，此时掩码可能已部分写入，必须弃用。按原下标读取成功结果中为真的位置即可得到保留框。

## 证明如何对应代码

[规格](../rattlecv/specs/Lib.antt)中的 Decision 同时约束保留和抑制。保留框不能与更早保留的同类框发生超过阈值的重叠。每个被抑制框必须能找到一个更早保留的同类框，其 IoU 严格超过阈值。只证明第一条会允许删除全部检测框。

[循环不变量](../rattlecv/proofs/Invariants.antt)中的 Clear 描述内层已扫描范围，Prefix 描述外层已完成决策的前缀。两个终止度量分别是 i−j 和 n−i。[手写证明](../rattlecv/proofs/Lib.antt)中的 extend 证明写入一个新决策后，此前位置的决策仍成立。成功返回当且仅当输入满足分数顺序要求。

例如三个同类框的水平区间依次为 [0,4)、[2,6)、[4,8)，纵向相同，分数依次为 9、8、7。阈值取 1/4 时，第二个框被第一个抑制，不能再抑制第三个框。预期掩码为 `[true, false, true]`。见[运行时测试](../rattlecv/src/tests.rt)。

## 排序和置信度过滤

[排序库](../sort/src/lib.rt)先产生原始下标的稳定排列，再用 cutoff 找到分数大于等于 minimum 的前缀长度。给定统一阈值，这和先过滤再稳定排序得到的下标相同。当前实现会对低分框也排序，最坏排序开销为平方级。

[Sorted](../sort/specs/Lib.antt) 具有三项要求。每个下标在范围内；任意两个按位置先后排列的元素，前者分数更高或同分且原下标更小；每个输入下标都有输出位置。第二项排除了重复下标。插入时 [Gap](../sort/proofs/Invariants.antt) 描述空位两侧的元素及已右移元素的分数。[finish 引理](../sort/proofs/Lib.antt) 将新下标填入空位，重新建立有序性和覆盖性。外层度量为剩余元素数，内层为当前空位下标。Split 同时约束保留前缀和排除后缀。

[pipeline::detect](../pipeline/src/lib.rt) 的 [Output 定理](../pipeline/specs/Lib.antt) 从合法 Detection 序列出发。Scores 对应每个输入分数，Sorted 给出稳定排列，Split 确定恰好达标的前缀，Gather 证明重排后的完整记录与原下标对应，Ordered 满足 NMS 的有序条件。Prefix 要求每个被保留的框与此前所有保留框无冲突，且每次删除都有此前保留框作为证据。emit 按掩码依次输出原始下标，compact 的循环不变量证明已生成序列等于已扫描前缀的 emit。CLI 调用该函数。字节解码、编码、进程通信、浮点转整数以及 Python 自适应分支在定理范围外。

## 调用与限制

在项目根目录执行 `python python/test_pipeline.py -v`。接口本身只依赖 Python 标准库，差分测试需要 PyTorch 和 torchvision。Windows 默认经 WSL Ubuntu-24.04 执行，可设置 RATTLECV_WSL 或用 RATTLECV_BIN 指定 Linux 可执行路径。Linux 默认直接执行 bazel-bin/cli/cvpipe。也可执行 `bazel build --override_module=rattle="$RATTLE_ROOT" //cli:cvpipe`。

每帧最多 65535 个候选，拒绝越界字段、退化框和非法阈值。大批次自动拆分，每批最多处理 65535 帧，常驻进程可连续读取多批。协议按小端 u16 编码，先写帧数，每帧写候选数、最低分、p、q，然后写每行的 x1、y1、x2、y2、类别、分数。每帧输出按序保留的原始下标，以 65535 结束。传入浮点坐标前须显式选择量化规则。

## 扩展验证库（metrics、vision、tracker）

- [metrics](../metrics/src/lib.rt) 与 [规格](../metrics/specs/Lib.antt)：验证 `enclosing_area`、`giou_shifted_ratio` / `giou_above`（精确 `u128` 分数等式）、`diou_above`（无溢出交叉乘法）、线性 `soft_nms_decay` / `soft_nms_score`（精确降分公式与单调不增）以及 `adaptive_classify`（`u16` 网格 `[L, H]` 保守区间三态判定）。
- [vision](../vision/src/lib.rt)：验证 `nearest_index`、`resize_nearest_gray`、`bilinear_q8`、`resize_bilinear_gray`（整图 Q8 双线性缩放）、`rgb_to_gray_pixel` / `rgb_to_gray_image`（BT.601 定点灰度）、`clip_rect`（安全裁框）、`letterbox_unmap_rect`（YOLO 逆映射）、`box_blur_3x3_pixel` / `box_blur_3x3_image`、`conv3x3_pixel_i32` / `conv3x3_image_i32`、`mat_transpose_u16`、`mat_mul_u16`、`project_pinhole`（`z > 0` 防除零）及 `dot3_i32` / `cross3_i32`。
- [tracker](../tracker/src/lib.rt) 与 [规格](../tracker/specs/Lib.antt)：验证 `associate_greedy` 满足 `Sound`、`Unique`（一对一唯一性）与 `#[total]` 终止性；验证 Q8 定点常速卡尔曼滤波器 `Kalman1D` / `KalmanBox`（`kalman_gain_q16 ≤ 65536`、正定方差不变量、预测方差不减、更新方差不增、零除零）。
- [extra_cli](../extra_cli/src/main.rt) 与 [rattlecv_extra.py](../python/rattlecv_extra.py)：通过二进制小端接口向 Python 暴露上述扩展核，[test_extra.py](../python/test_extra.py) 使用 `Fraction` 参考实现执行差分测试。

## 反例与边界

[验证脚本](../scripts/verify.sh)检查构建退出码和诊断，覆盖零宽构造、错误面积公式、无符号下溢、错误 IoU 等号、忽略类别、拒绝同分、循环停滞、掩码取反、破坏稳定性、排除恰好达标的分数、将输出下标替换为零、错误 GIoU 等号、错误 Soft-NMS 降分、错误双线性权重、错误 RGB 灰度权重、重复分配同一跟踪轨迹及卡尔曼方差更新增大。诊断格式依赖工具链版本。检查不保证目标检测精度、量化误差界或机器运行速度。教程是早期学习记录，复现以本页为准。

## Resize 的证明边界

单通道输入与输出均按行排列，宽高各为 1 至 4096。对目标坐标 i、源长度 S 和目标长度 D，最近邻取 floor(iS/D)。双线性先计算 t = floor(256iS/D)，左邻点为 floor(t/256)，右邻点为左邻点加一并截断到 S−1，余数 t mod 256 为右邻点的权重。两轴加权后统一加 32768 再整除 65536。此处没有 OpenCV INTER_LINEAR 的半像素偏移。

[像素规格](../vision/specs/Lib.antt)中的 Pixels 对输出前缀内的所有坐标量化。[循环不变量](../vision/proofs/Invariants.antt)记录此前已写入的像素，[归纳证明](../vision/proofs/Lib.antt)说明每次写入保留先前像素并增加一个符合规格的像素。退出时前缀覆盖整个目标平面。将最近邻固定读取首像素、交换双线性上方的两个采样点都会使验证失败。

Python 层把 HW 或 HWC 的 uint8 图像拆为单通道平面，每个平面经 cvextra 的 7 或 8 号操作传输。通道拆合、进程通信和 NumPy 封装不在证明内。构建后运行 python3 python/test_resize.py 和 python3 python/test_numpy.py 检查这些边界，需要 NumPy。
