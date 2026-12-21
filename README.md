# RattleCV

Detection post-processing in Rattle with checked contracts for stable sorting, confidence filtering, exact IoU and class-aware greedy non-maximum suppression.

[Implementation](rattlecv/src/lib.rt) · [Specifications](rattlecv/specs/Lib.antt) · [Proofs](rattlecv/proofs/Lib.antt) · [Tests](rattlecv/src/tests.rt) · [验证指南](docs/verification.md)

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

## Precision, streaming and tracking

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

CI checks proofs, negative controls, native streaming and Python tests on pushes and pull requests. The [setup script](scripts/setup-ci.sh) uses pinned upstream sources and a [third-party prebuilt compiler](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496) with archive and binary SHA-256 checks. Private datasets and weights are not required by CI.
