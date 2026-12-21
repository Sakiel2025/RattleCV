# 坐标量化如何影响跟踪

[![English](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-English-0969da?style=for-the-badge)](tracking.en.md) · [项目首页](../README.zh-CN.md)

## 配对实验

使用 SoccerNet MOT test 的 49 段序列，每段连续 750 帧，合计 36,750 帧和 5,232,408 个候选。使用本地足球 YOLOv8m 两类模型，输入 RGB 960×544，直接缩放，CUDA FP32，批量 8。取 NMS 前最大类别分数 ≥ 0.25 的候选，映射回原图后裁边并去掉空框。模型摘要、序列名和完整小数见[汇总文件](results/tracking.json)。

所有方法共享候选、类别、按最近偶数舍入的 u16 分数、稳定降序及严格 IoU > 3/10 的同类抑制规则。唯一变化是 NMS 计算所用坐标。跟踪始终读取入选框的原始浮点坐标。逐帧比较有序原下标，哪怕只替换了一个下标也计为不同帧。

| NMS 坐标 | 不同帧数 | 保留框 | HOTA | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP64 交叉乘法 | 0 | 535966 | 50.455988 | 81.653255 | 52.263626 |
| 整像素 | 1119 | 536022 | 50.475365 | 81.662466 | 52.281502 |
| 1/32 像素 | 33 | 535970 | 50.456101 | 81.653963 | 52.263618 |
| 1/32 像素加自适应精算 | 0 | 535966 | 50.455988 | 81.653255 | 52.263626 |

自适应路径实际访问 41,284,030 对，精算 1,899 对，比例约 0.00460%。FP64 是实验对照，独立的有理数测试见 [test_adaptive.py](../python/test_adaptive.py)。[check_grid.py](check_grid.py) 在全部 49 段上逐帧核对了 1/32 网格实现与 Rattle 的索引，全部一致。整数像素对照采用零面积交集不抑制的规则。自适应实现和跟踪器运行于 Python。

相邻帧按同类且 IoU ≥ 0.3 建边，匈牙利算法最大化有效边的 IoU 总和，未匹配检测分配新 ID，不跨空帧恢复。按 MOT 文件原始 xywh 数值转 xyxy，保留第七列为 1 的标注，评价时合并类别。使用 TrackEval 的 combine_sequences 聚合，HOTA 取各阈值均值，均乘以 100。若整个序列下标相同，复用其基线跟踪结果。整像素使 HOTA 增加约 0.0194 个百分点，说明决策差异不一定使指标下降。这批序列曾参与项目调试，结果用于数值敏感性分析，不代表独立盲测、官方排名或其他跟踪器的效果。

## 复现

从项目根目录执行，DATA 指向包含 SNMOT-*/img1 和 gt 的目录，WEIGHTS 指向可信的两类模型，CACHE 使用独立的空目录。已有同权重、同帧数的缓存会复用，改变提取逻辑或数据后须更换目录。测试环境使用 Python 3.9、PyTorch 2.6.0+cu124、Ultralytics 8.4.106、OpenCV、NumPy 1.26.4、Numba 0.60.0、SciPy 1.13.1、TrackEval 1.0.dev1。数据、权重及候选缓存不随源码分发。

```bash
python benchmarks/extract_sequences.py "$DATA" "$WEIGHTS" "$CACHE"
python benchmarks/tracking.py "$CACHE" "$DATA" tracking-local.json
python benchmarks/check_grid.py "$CACHE"
```

## 常驻原生接口

在 Linux/WSL 内构建 cvpipe 并执行下列命令，使用[前期实验](README.md)的 196 帧输入。每条路径预热后计时 9 次，核对输出，记录整组中位数。详见[原始计时](results/worker.json)。

```bash
bash native/build.sh
python3 python/test_worker.py -v
python3 benchmarks/native.py ../candidates.json
```

逐帧启动进程共 2580.05 ms，常驻进程逐帧共 28.56 ms，一次性批量 API 共 24.78 ms，预打包后整批执行共 6.01 ms。常驻方式在本机逐帧场景约快 90 倍，计时不含常驻进程的一次性初始化。输入已齐备时整批 API 更快。C 共享库通过 ctypes 和 Unix socket 与独立的 Rattle 进程交换小端数据，保留了进程边界与编码成本。该测量不能推算 NMS 算法自身的加速比。
