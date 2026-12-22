# SoccerNet 真实候选框实验

[<kbd>🌐 English</kbd>](README.en.md) &nbsp; <kbd><strong>简体中文</strong></kbd> · [项目首页](../README.zh-CN.md)

[连续 36,750 帧的跟踪实验与原生接口计时](tracking.md) · [OpenCV CPU 多类别 NMS 对照实验](opencv-cpu.md)

从本地 SoccerNet Tracking test 的 49 条序列各取第 1、151、301、451 帧，共 196 帧。用本地 YOLOv8m 两类权重（人和球）重新推理，取 NMS 前候选。输入图像直接缩放至 960×544，框映射回原图并裁边。每个候选取最高分类分数，预筛分数 ≥ 0.05。样本含 32,004 个人体候选和 703 个球候选。此实验评估后处理一致性，未使用标签评价模型精度。

## 固定阈值

将坐标乘以 32、置信度乘以 65535，分别舍入到最近整数，恰好半整数取偶。当前样本的最大坐标为 1920，量化后可放进 u16。置信度门槛为 16384，32,707 个原始候选中有 28,470 个达标。同分按原始下标排列。PyTorch 先做稳定排序，再按类别调用 torchvision.ops.nms，用唯一排名分数消除同分歧义。Python 整数参考用任意精度交叉乘法。

| IoU 阈值 | 保留下标总数 | 同网格 FP32 差异帧 | 同网格 FP64 差异帧 | 未量化坐标 FP64 差异帧 |
|---|---:|---:|---:|---:|
| 0.3 | 2899 | 0 | 0 | 1 |
| 0.4 | 2963 | 0 | 0 | 0 |
| 0.5 | 3000 | 0 | 0 | 0 |
| 0.6 | 3046 | 0 | 0 | 0 |
| 0.7 | 3127 | 0 | 0 | 0 |

五档 Rattle 输出都与 Python 整数参考逐帧逐下标相同。未量化组保留相同的整数置信度与排序规则，仅改变框坐标。SNMOT-188 第 151 帧中，候选 43 与 39 的 IoU 从 0.3002228148 变为 0.2995599980，39 从被抑制变为保留。整帧的保留下标集合有两项变化（39、36，均从零编号）。见[追踪结果](results/trace.json)。

## 数值误差与压力测试

在达标候选的 2,202,667 个同类无序对上，torchvision.ops.box_iou 的 FP32 输出与整数交并面积转双精度相除的参考相比，有 193,744 项非零误差。平均绝对误差 1.3643×10⁻⁹，最大绝对误差 2.9822×10⁻⁷。这里只统计框对，NMS 实际不会访问所有这些框对。

另对 193,746 个满足 0 < I < U 的同类框对，逐对用 Fraction(I,U).limit_denominator(65535) 选择接近实际 IoU 的阈值，单独运行两框 NMS。Rattle 与整数参考全部一致，FP32 有 90,607 对输出不同。该组故意把阈值放在决策边界，包含阈值浮点表示的影响，不能用于估计常规 NMS 差错率。具体示例见 [results.json](results/results.json)。

## CPU 计时

i9-14900HX，Windows Python 3.9.4，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124，PyTorch CPU 单线程。抽取候选使用 RTX 4060 Laptop GPU、Ultralytics 8.4.106。后处理计时不含 GPU 推理和 JSON 读取。阈值 0.5，每次整批 196 帧，预热一次，测量九次取中位数。各路径复核输出。

| 路径 | 整批中位数 |
|---|---:|
| Windows Python → WSL → Rattle（含编码） | 123.53 ms |
| Windows Python → torchvision CPU（含张量构造、排序、分组） | 45.31 ms |
| WSL Python → Rattle（含编码） | 34.19 ms |
| WSL 预编码 → Rattle（含启动、管道、程序处理、输出读取） | 7.16 ms |

[Windows 明细](results/results.json) 与 [WSL 明细](results/native-results.json) 的数据和输入包 SHA-256 一致。跨系统启动、序列化和运行环境各异，不能由此断言某个 NMS 内核更快。没有逐帧实时延迟或 GPU NMS 基准。

## 复现

先按[验证说明](../docs/verification.md)构建 CLI。以下命令在仓库根目录执行，路径参数须换为有权限使用的序列目录及可信权重。数据、权重及候选缓存不随代码分发。抽取需要 PyTorch、Ultralytics、NumPy、OpenCV。差分需要 PyTorch、torchvision 和 NumPy。

```bash
python benchmarks/extract.py /path/to/test/test /path/to/weights.pt ../candidates.json
python benchmarks/evaluate.py ../candidates.json
python benchmarks/trace.py ../candidates.json
# 在 Linux 或 WSL 中运行
bash native/build.sh
python3 benchmarks/native.py ../candidates.json
```

精确复现抽取结果还取决于原始帧、权重、软件和 GPU 环境。用已保存的候选文件重放更适合核对后处理。该测试样本曾用于其他研究，不能视为独立盲测。
