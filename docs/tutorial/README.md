# Rattle 编程语言零基础系统教程

[![English](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-English-0969da?style=for-the-badge)](en/README.md) · [项目首页](../../README.zh-CN.md)

> 面向**没有 Rust 基础、也没有形式化验证（Formal Verification）背景**的读者，从零开始系统掌握 Rattle 编程语言。
>
> **参考基线**：[anthropics/rattle @ 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56)，严格对照官方 [GUIDE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md)、[REFERENCE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md)、[BY_HAND.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md)、[MACROS.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/MACROS.md) 与 [THREAT_MODEL.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) 编写。

---

## 本教程的特点与边界

1. **零门槛起手**：不假设你会 Rust 的所有权/生命周期，也不假设你学过 Lean、Agda、Coq 或数理逻辑。每个新概念都会先用直觉和日常类比讲清，再落到 Rattle 语法。
2. **代码与证明双线并行**：Rattle 的精髓不只是“像 Rust 一样写系统代码”，而是“让编译器用数学证明你的代码既安全又算得对”。本教程会带你一步步看懂 `src/`、`specs/`、`proofs/` 三者如何配合。
3. **零编造与当前验证状态说明**：
   - 教程中引用的语法、关键字、标准库接口、契约写法与 AnTT 符号，全部与上述官方提交核对一致。
   - **重要提示**：本教程中的扩展设计示例（尤其是第 8 章的 RattleCV 矩形/IoU 方案）目前为**对照官方文档静态核对的设计蓝图**，尚未经过实机 `bazel build` 验证（自举 Rattle 需 x86-64 Linux 与约 32 GiB 内存）；环境就绪后可直接按第 8 章末尾的检查清单逐项实跑。

---

## 目录与学习路线

建议按顺序阅读，每章约 15–25 分钟：

| 章节 | 标题 | 你将学到什么 |
|---|---|---|
| 第 1 章 | [初识 Rattle 与工程结构](01_初识Rattle与工程结构.md) | Rattle 是什么、与 Python/C/Rust 的直觉对比、Rust 方言 vs 纯 Rattle、Crate 目录与 Bazel 构建 |
| 第 2 章 | [从零学 Rattle 基础语法](02_从零学基础语法.md) | 变量与可变性、基础类型、函数、控制流、`struct`/`enum`/`impl`、泛型与 Trait（零 Rust 基础友好） |
| 第 3 章 | [所有权、借用与线性类型](03_所有权_借用与线性类型.md) | 所有权与移动、`&` 与 `&mut` 借用、Rattle 独有的**默认线性类型** vs `Drop` vs `Copy`、`Slot` 与 `Seen` |
| 第 4 章 | [为什么连 `a + b` 都要证明？（运算符的静态证明义务）](04_运算符的静态证明义务.md) | 溢出、除零、越界、类型转换与浮点 NaN 的静态证明要求；如何通过改写代码消除证明障碍 |
| 第 5 章 | [函数契约与类型不变量](05_函数契约与类型不变量.md) | `requires` / `ensures`、`#[total]` / `#[never_panics]` / `#[unconfined]`、`.now`/`.old`/`.new`、`ghost` 字段与 `Model` |
| 第 6 章 | [Rattle 用户的 AnTT 速成指南](06_AnTT速成_写懂规格与目标.md) | 看懂并编写契约与 `specs/` 所需的最小 AnTT 语法：逻辑符号、`ℕ`/`ℤ`/列表、`abbrev`、导入规则与 `proofs/` 填空 |
| 第 7 章 | [循环不变量、手写证明与信任边界](07_循环不变量_手写证明与安全边界.md) | 循环不变量与终止度量（拆解官方 `count_above`）、分离逻辑手写证明入门（`BY_HAND.md`）、Rattle 的信任边界与已知坑 |
| 第 8 章 | [综合实战：从 `max` 到精确矩形面积与 IoU](08_综合实战_从max到精确矩形面积与IoU.md) | 走通官方最小工程 `max`，再亲手设计 RattleCV 的无溢出矩形面积与精确分数 IoU，附环境就绪后的实测清单 |

---

## 官方延伸资料（GitHub 直链）

- **Rattle 官方仓库基线**：[anthropics/rattle @ 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56)
- **官方核心文档**：[GUIDE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md) · [REFERENCE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md) · [BY_HAND.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md) · [MACROS.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/MACROS.md) · [THREAT_MODEL.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md)
- **AnTT 证明语言入门**：[antt/docs/primer.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/docs/primer.md)
- **外部 Bazel 模块接入样例**：[rattle/tests/outside](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside)
