# OpenCV 与 RattleCV 的 CPU 多类别 NMS

在这批足球候选上（受控协议：`taskset -c 2`、Linux 原生路径、5 轮预热 + 30 轮交错测试），从相同 NumPy `xyxy` 数组出发，RattleCV 常驻 Worker（NumPy 接口）196 帧中位耗时 **6.33 ms**（P10–P90: `6.08–6.85 ms`），较 OpenCV 从相同 `xyxy` 数组出发的最快列表路径（**7.81 ms**，P10–P90: `7.63–8.43 ms`）快 **1.23×**。若调用方已有预转换的 `xywh` 列表，OpenCV 逐帧耗时 **5.24 ms**；若数据已预打包为协议流，RattleCV 整批提交为 **3.50 ms**。逐帧启动 Rattle 进程的开销（**346.66 ms**）明显高于复用 Worker。以上结论限于这组输入及运行环境。

## 实测结果

Intel Core i9-14900HX，WSL2 Linux 6.6.87.2，进程及子进程绑定逻辑 CPU 2，可执行文件解析为 Linux 原生绝对路径（`readlink -f`）。Python 3.12.3、NumPy 2.5.5、OpenCV 5.1.0，OpenCV 单线程、禁用 OpenCL。5 轮预热 + 30 轮交错测试。共保留 3,000 个框，所有方法、所有轮次的逐帧索引及顺序均匹配。[原始样本与输入哈希](results/opencv-cpu.json)

| 逐帧调用路径 | 196 帧中位数（ms） | P10 – P90（ms） | 30 轮最小至最大（ms） |
|---|---:|---:|---:|
| RattleCV 复用 Worker，NumPy xyxy | **6.33** | 6.08–6.85 | 5.90–7.65 |
| OpenCV NumPy xyxy 转 xywh 列表 | 7.81 | 7.63–8.43 | 7.42–9.51 |
| OpenCV NumPy xyxy 转 xywh 数组 | 24.31 | 18.59–34.40 | 17.93–44.29 |
| OpenCV 预先准备 xywh 列表 | 5.24 | 5.04–5.80 | 4.83–6.02 |
| OpenCV 预先准备 xywh 数组 | 17.56 | 17.01–22.31 | 16.89–23.09 |
| RattleCV 复用 Worker，预先准备行列表 | 17.19 | 16.75–17.72 | 16.66–18.83 |
| RattleCV NumPy xyxy，每帧启动进程 | 346.66 | 334.73–361.59 | 308.09–378.27 |

另一次不计入上表的 Python 分析运行显示，旧接口在这批数据上调用了 198,006 次标量校验函数 `_word`。NumPy 接口进行整数组校验并批量写入协议缓冲区。速度差异包含打包和返回值处理，不能归因于 NMS 算法变化。

## 计时口径

从[原有 SoccerNet 实验](README.md)的同一份候选文件重放 49 条序列的 196 帧。每帧 13 至 405 个候选，共 32,707 个。坐标乘 32、置信度乘 65,535，使用最近偶数舍入后转为 uint16。已提前完成 JSON 读取、量化及模型推理。每条路径逐帧运行，方法名中的 Batched 指多类别处理。

所有路径都按类别抑制，IoU 严格大于 0.5 才抑制。RattleCV 保留分数 ≥ 16,384 的框。[OpenCV 的候选筛选](https://github.com/opencv/opencv/blob/5.x/modules/dnn/src/nms.inl.hpp)使用严格大于，因此传入阈值 16,383。脚本先测试分数相等、IoU 恰好等于阈值、跨类重叠及同分顺序，再用整数内核 run_batch 的完整有序索引作为本批参考。任何一次输出不符都会中止。这个检查只针对当前输入和阈值，无法保证任意浮点边界都一致。

- 从相同的 NumPy xyxy 输入开始时，OpenCV 路径包含复制坐标并转换为 xywh 的时间，列表路径还包含 tolist。另测预备好的 xywh 数组、列表，便于已有 OpenCV 输入的程序参考。
- RattleCV 的 Worker 在计时前创建，逐帧包含打包、进程间通信、计算和解码。旧接口从已准备好的 Python 行列表开始。单次接口每帧启动一次 cvpipe。
- 运行时间覆盖整批 196 次 Python 调用及收集返回值，输出校验在计时外进行。预热一轮，随后轮换各方法的执行顺序测九轮。所有时间都包含 Python 接口开销，不能据此推断纯 C++ 与 Rattle 内核的速度。

## 复现

在仓库根目录按[验证说明](../docs/verification.md)构建 cvpipe。需 Linux x86-64、AVX2 和支持 NMSBoxesBatched 的 OpenCV。若 CPU 2 不在允许的 CPU 集合内，请换成可用编号。

```bash
bash native/build.sh
python3 -m pip install numpy==2.5.5 opencv-python-headless==5.1.0.95
export PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# 预先解析 Linux 路径，避免每次调用都经过 WSL 挂载目录查找程序
export RATTLECV_BIN="$(readlink -f bazel-bin/cli/cvpipe)"
taskset -c 2 python3 benchmarks/opencv_cpu.py /path/to/candidates.json
# 无需真实数据的合成测试，规模与分布不同
taskset -c 2 python3 benchmarks/opencv_cpu.py
```

原始候选文件不随仓库分发，抽取方式见[现有实验说明](README.md)。请用结果 JSON 中的 input_sha256 和 packet_sha256 分别核对原始文件及量化后的协议数据。

## 整图 Resize

使用同一台 i9-14900HX 机器和相同 CPU 绑定，安装本地 Linux wheel 0.2.0.dev0 后测试。数据为种子 3237 的随机 uint8 数组。每个方法预热一次，轮换顺序运行 12 次。下表给出单图调用中位耗时（毫秒），包括 RattleCV 每张图的进程启动、通道拆合和通信，输入生成和结果验证不计时。原始记录见 [resize-cpu.json](results/resize-cpu.json)。

| 输入 → 输出（宽 × 高） | Rattle 最近邻 | OpenCV 最近邻 | Rattle Q8 双线性 | OpenCV INTER_LINEAR |
|---|---:|---:|---:|---:|
| 灰度 320×240 → 640×480 | 1.558 | 0.086 | 1.865 | 0.108 |
| 三通道 1280×720 → 640×360 | 8.253 | 0.256 | 9.194 | 0.314 |
| 三通道 1920×1080 → 640×640 | 17.179 | 0.484 | 18.981 | 0.758 |

三组最近邻结果与 OpenCV 逐字节相同。Q8 双线性与独立 NumPy 整数参考逐字节相同。OpenCV INTER_LINEAR 使用半像素坐标，RattleCV 使用左上角对齐坐标。两者耗时可供选型参考，输出不可直接替换。OpenCV 在三组整图测试中均更快。

在已安装开发版 wheel、NumPy 和 opencv-python-headless 的 Linux 环境下，从仓库根目录运行以下命令。尽量把 wheel 安装在 Linux 文件系统，WSL 跨盘访问可显著增加子进程启动时间。

```bash
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 python3 benchmarks/resize_cpu.py
```


## 0.6.0 受控协议：1080p 图像处理单核与 4 核对照（对比 OpenCV 5.1）

在同一台 i9-14900HX（WSL2，单核 `taskset -c 2`、4 核 `taskset -c 2,4,6,8`，Linux 原生路径 `readlink -f`，禁用 OpenCL，5 轮预热 + 30 轮交错测试，原始数据见 [imgproc-cpu.json](results/imgproc-cpu.json)，脚本见 [imgproc_cpu.py](imgproc_cpu.py)）：

| 1080p 算子 | OpenCV 单核 (ms) | RattleCV 单核 `ExtraWorker` (ms) | OpenCV 4 线程 (ms) | RattleCV 4 Worker `Pool` (ms) |
| --- | ---: | ---: | ---: | ---: |
| Resize `1080p→640` (`linear_opencv`) | 0.61 | **2.45 (~408 FPS)** | 0.40 / 帧 | **1.59 / 帧 (~629 FPS)** |
| Fused Letterbox `1080p→640` (`swap_rb`) | 0.44 | **1.70 (~589 FPS)** | 0.61 / 帧 | **1.44 / 帧 (~694 FPS)** |
| Gaussian Blur 3×3 (RGB) | 2.96 | **10.69** | 1.11 | **3.73** |
| Threshold Binary (Gray, SIMD) | 0.09 | **0.60** | 0.05 | **0.64** |
| Erode 3×3 (Gray, SIMD) | 0.17 | **0.71** | 0.14 | **0.68** |

说明：RattleCV 运行在独立已验证可执行进程 + `memfd` 共享内存边界之上以保留完整 `proved = True` 证明路径，因此对于亚毫秒级轻量算子（如 `threshold_binary`、`erode_3x3`），SHM 内存复制与 IPC 调度开销占比高于内核计算本身；而在单次 IPC 融合 Letterbox（BGR→RGB + 缩放 + 填充）与大卷积/多帧批处理场景下，单核可达 **589 FPS**、4 核可达 **694 FPS**。
