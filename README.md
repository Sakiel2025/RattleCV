# RattleCV

[![Verify RattleCV](https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/Sakiel2025/RattleCV/actions/workflows/verify.yml)

**Verified object detection post-processing in Rattle.** Given candidate boxes, class IDs and confidence scores, RattleCV returns the original indices of the detections that survive filtering and class-aware non-maximum suppression (NMS).

RattleCV 用 Rattle 和 AnTT 验证目标检测后处理的正确性，并研究坐标量化何时会改变 NMS 决策。仓库包含整数算法与证明、Python 调用接口、自适应精度实验、SoccerNet 跟踪评估和八章中文教程。

[Quick start](#verification) · [Python](#python) · [Proofs](#what-is-verified) · [Results](#soccernet-experiments) · [中文教程](docs/tutorial/README.md) · [验证指南](docs/verification.md)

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

The integer kernel compares `intersection × q > union × p` without floating-point division. The proof starts with typed detections and ends with indices. It excludes model inference, coordinate conversion, binary I/O, the C transport and the adaptive Python implementation.

## Adaptive precision NMS

Rounding the coordinates of tiny boxes can change IoU by almost 1, even with a fine grid. The [error analysis](docs/quantization.md) derives a conservative interval [L, H] for each pair from its rounded endpoints.

| Condition for threshold τ | Decision for the current pair |
| --- | --- |
| L > τ | Suppress the candidate. |
| H ≤ τ | Continue checking other kept boxes. |
| L ≤ τ < H | Compare the stored binary64 coordinates exactly using integer arithmetic. |

The [Python implementation](python/adaptive.py) refines only ambiguous comparisons. This preserves the chosen score quantization and tie rules. The [independent Fraction tests](python/test_adaptive.py) cover boundary cases and randomized inputs.

## SoccerNet experiments

**自适应方法在 36,750 帧上返回的有序下标全部与 FP64 基线一致。** 在 41,284,030 次实际框对比较中，只有 1,899 次（约 0.00460%）需要精确复算。

The paired experiment used 5,232,408 pre-NMS candidates from 49 sequences, with 750 consecutive frames each. All variants used the same scores, class labels and strict IoU threshold of 0.3. Only the coordinates used for NMS changed. Tracking used the original coordinates of the selected detections.

| NMS coordinates | Frames differing from FP64 | HOTA | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: |
| FP64 baseline | 0 | 50.455988 | 81.653255 | 52.263626 |
| Whole pixels | 1,119 | 50.475365 | 81.662466 | 52.281502 |
| 1/32 pixel | 33 | 50.456101 | 81.653963 | 52.263618 |
| 1/32 pixel + adaptive refinement | **0** | 50.455988 | 81.653255 | 52.263626 |

A frame counts as different if any retained index or its position changes. The [grid cross-check](benchmarks/check_grid.py) matched the Rattle executable on all frames at 1/32-pixel precision. The tracker used adjacent-frame Hungarian matching. These sequences were used during development, so the results measure numerical sensitivity under this protocol. Changes in selected boxes can move tracking metrics in either direction.

[Tracking protocol and reproduction](benchmarks/tracking.md) · [Raw metrics](benchmarks/results/tracking.json) · [FP32 and threshold stress tests](benchmarks/README.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| [rattlecv/](rattlecv/) | Rectangle geometry, exact IoU and class-aware NMS |
| [sort/](sort/) | Stable index sorting and confidence cutoff |
| [pipeline/](pipeline/) | End-to-end contract from typed detections to retained input indices |
| [native/](native/) | Linux C transport for a persistent Rattle process |
| [cli/](cli/) | Binary stream processor calling the verified pipeline |
| [python/](python/) | Python interface, example and PyTorch differential tests |
| [benchmarks/](benchmarks/) | Experiment scripts and [recorded results](benchmarks/results/) |
| [scripts/](scripts/) | Build, proof checks and negative controls |
| [docs/](docs/) | Verification guide and Chinese tutorials |

The libraries keep implementation in `src/`, mathematical contracts in `specs/` and AnTT proofs in `proofs/`.

## Verification

Use the inner `rattle/` directory of [Rattle 3237c1496](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) with a matching compiler at `build/rattle` and Bazelisk on PATH as `bazel`.

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify.sh --negative
```

RattleCV is an independent Bazel module. The script checks all three libraries and the CLI, runs eight Rattle tests and checks eleven deliberate errors. Only the negative controls use temporary source copies. See [verification notes](docs/verification.md).

## Python

After building, run from the repository root on Linux or WSL:

```bash
PYTHONPATH=python python3 - <<'PYTHON'
from rattlecv import detect
# Half-open x1, y1, x2, y2, class ID, confidence. All fields are u16.
rows = [(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90), (5, 5, 7, 7, 1, 80)]
print(detect(rows, minimum=70, p=1, q=2))  # [1, 2]
PYTHON
```

The [batch interface](python/rattlecv.py) returns original indices in descending score order. Ties preserve input order. Confidence uses an inclusive cutoff. Only same-class overlaps strictly above p/q suppress a box. The lower-level `nms` function expects sorted input.

[Stable sort proof](sort/proofs/Lib.antt) · [CLI](cli/src/main.rt) · [Differential tests](python/test_pipeline.py) · [SoccerNet experiments](benchmarks/README.md)

## Streaming and adaptive Python examples

[IoU 误差上界与自适应判定](docs/quantization.md) · [端到端定理](pipeline/specs/Lib.antt) · [跟踪与延迟实验](benchmarks/tracking.md) · [CI](.github/workflows/verify.yml)

The adaptive Python path accepts floating-point xyxy coordinates, integer classes and normalized scores. It needs NumPy and Numba. The Linux native transport uses the verified integer executable and a persistent socket. Build cvpipe first using the verification instructions above.

```bash
bash native/build.sh
PYTHONPATH=python python3 - <<'PYTHON'
from adaptive import detect
from native_worker import Worker
from rattlecv import Frame
ids, counts = detect([[0,0,1,1,0,1], [0,0,0.5,1,0,0.9]], scale=1, p=1, q=2)
print(ids.tolist(), counts.tolist())  # [0, 1] [1, 1]
with Worker() as worker:
    print(worker.detect(Frame([(0,0,32,32,0,65535)])))  # [0]
PYTHON
```

### Streaming performance

On 196 frames in Linux/WSL, the median total time over nine measured runs was **28.56 ms** for a persistent worker versus **2,580.05 ms** for launching one process per frame. A single batch took **24.78 ms**, or **6.01 ms** with pre-encoded input. These timings measure interface overhead and processing together. The persistent measurement excludes worker startup.

Use `Worker` for frames arriving one at a time and `run_batch` when the full input is ready. The [C bridge](native/bridge.c) passes data over a Unix socket to a separate Rattle process. See the [benchmark](benchmarks/native.py) and [timing samples](benchmarks/results/worker.json).

## Continuous integration

[GitHub Actions](.github/workflows/verify.yml) checks proofs, negative controls, native streaming and Python tests on pushes and pull requests that change files other than Markdown. Markdown-only changes skip the workflow. Use **Run workflow** on the Actions page to request a full check at any time. Bazel reuses cached dependencies and build outputs across compatible runs. Runtime tests and negative controls still run on every verification. The [setup script](scripts/setup-ci.sh) uses pinned upstream sources and a [third-party prebuilt compiler](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496) with archive and binary SHA-256 checks. Private datasets and weights are not required by CI.

## Rattle 零基础中文教程

面向没有 Rust 与形式化验证背景的读者，基于 [anthropics/rattle @ 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) 官方文档编写：👉 **[教程总览](docs/tutorial/README.md)**

| 章节 | 标题 | 核心内容 |
|---|---|---|
| 第 1 章 | [初识 Rattle 与工程结构](docs/tutorial/01_初识Rattle与工程结构.md) | Rattle 定位、Rust 方言 vs 纯 Rattle、Crate 目录与 Bazel 规则 |
| 第 2 章 | [从零学 Rattle 基础语法](docs/tutorial/02_从零学基础语法.md) | 变量、基础类型、表达式函数、控制流、`struct`/`enum`/`impl`、泛型与 Trait |
| 第 3 章 | [所有权、借用与线性类型](docs/tutorial/03_所有权_借用与线性类型.md) | 所有权、`&`/`&mut` 借用、Rattle 默认线性类型 vs `Drop` vs `Copy`、`Slot`/`Seen` |
| 第 4 章 | [为什么连 `a + b` 都要证明？](docs/tutorial/04_运算符的静态证明义务.md) | 溢出、除零、越界、转换与浮点 `NaN` 的静态证明义务及改写技巧 |
| 第 5 章 | [函数契约与类型不变量](docs/tutorial/05_函数契约与类型不变量.md) | `requires`/`ensures`、`#[total]`、`.now`/`.old`/`.new`、`ghost` 字段与 `Model` |
| 第 6 章 | [Rattle 用户的 AnTT 速成指南](docs/tutorial/06_AnTT速成_写懂规格与目标.md) | 契约与 `specs/` 最小 AnTT 语法、Unicode 符号输入技巧与 `proofs/` 填空 |
| 第 7 章 | [循环不变量、手写证明与信任边界](docs/tutorial/07_循环不变量_手写证明与安全边界.md) | 官方 `count_above` 循环证明、分离逻辑手写证明入口、`THREAT_MODEL` 边界 |
| 第 8 章 | [综合实战：从 `max` 到精确矩形面积与 IoU](docs/tutorial/08_综合实战_从max到精确矩形面积与IoU.md) | 官方 `max` 4 文件工程 + 无溢出面积与精确分数 IoU 示例设计 |
