# RattleCV

Computer vision primitives in Rattle with checked contracts for half-open bounding boxes, exact IoU comparisons and class-aware greedy non-maximum suppression.

[Implementation](rattlecv/src/lib.rt) · [Specifications](rattlecv/specs/Lib.antt) · [Proofs](rattlecv/proofs/Lib.antt) · [Tests](rattlecv/src/tests.rt) · [验证指南](docs/verification.md)

## Verification

Use the inner `rattle/` directory of [Rattle 3237c1496](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) with a matching compiler at `build/rattle` and Bazelisk on PATH as `bazel`.

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify.sh --negative
```

This checks the library proofs, runs seven tests and checks eight deliberate errors in temporary copies. NMS takes detections in descending score order, preserves input order for ties and suppresses only when IoU strictly exceeds the threshold. See [verification notes](docs/verification.md) for preconditions and limitations.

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
