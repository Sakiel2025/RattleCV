# RattleCV — Awesome Rattle for Computer Vision

> 面向计算机视觉（CV）领域的 **Rattle 编程语言与形式化验证精选资源、中文零基础教程及可验证 CV 核心算法蓝图**。
>
> **官方参考基线**：[anthropics/rattle @ 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56)（Research Preview）

---

## 项目定位与当前状态

[Rattle](https://github.com/anthropics/rattle) 是 Anthropic 发布的类 Rust 依赖类型系统级编程语言，通过 **AnTT** 证明助手与经验证的 x86-64 优化后端，实现从源码契约到可执行机器码的端到端形式化验证。

**RattleCV** 聚焦于 **CV 与几何计算中最容易出现溢出、越界和边界差一错误的微核算法**（检测框面积、精确分数 IoU、NMS 等），包含三部分内容：
1. **中文零基础 Rattle 系统教程**：面向无 Rust 基础、无形式化验证背景的读者，完整覆盖语法、线性类型、证明义务、契约、AnTT 速成与实战蓝图。
2. **Rattle 与形式化验证精选导航**：整理官方文档、代表性视觉/数值样例，以及更广泛的 Rust / Lean 形式化验证生态。
3. **Verified CV 微核规格与路线图**：以透明的状态标签追踪从数学推导到实机 `bazel build` 验证的进展。

> **透明声明**：Rattle 官方目前为研究预览版（仅支持 x86-64 Linux，源码自举约需 32 GiB 内存）。本仓库中的教程与算法设计已严格对照官方 `3237c149` 提交文档与源码静态核对，**尚未完成实机 `bazel build` 证明检查**；后续在 Linux 环境跑通正反例验证后，将逐项更新状态并附带构建日志。

---

## 一、原创中文零基础 Rattle 教程

从零开始系统掌握 Rattle（共 8 章，可直接在线顺序阅读）：👉 **[教程总览与学习路线](docs/tutorial/README.md)**

| 章节 | 标题 | 核心内容 |
|---|---|---|
| 第 1 章 | [初识 Rattle 与工程结构](docs/tutorial/01_初识Rattle与工程结构.md) | Rattle 定位、Rust 方言 vs 纯 Rattle、Crate 目录与 Bazel 规则 |
| 第 2 章 | [从零学 Rattle 基础语法](docs/tutorial/02_从零学基础语法.md) | 变量、基础类型、表达式函数、控制流、`struct`/`enum`/`impl`、泛型与 Trait |
| 第 3 章 | [所有权、借用与线性类型](docs/tutorial/03_所有权_借用与线性类型.md) | 所有权、`&`/`&mut` 借用、Rattle 默认线性类型 vs `Drop` vs `Copy`、`Slot`/`Seen` |
| 第 4 章 | [为什么连 `a + b` 都要证明？](docs/tutorial/04_运算符的静态证明义务.md) | 溢出、除零、越界、转换与浮点 `NaN` 的静态证明义务及改写技巧 |
| 第 5 章 | [函数契约与类型不变量](docs/tutorial/05_函数契约与类型不变量.md) | `requires`/`ensures`、`#[total]`、`.now`/`.old`/`.new`、`ghost` 字段与 `Model` |
| 第 6 章 | [Rattle 用户的 AnTT 速成指南](docs/tutorial/06_AnTT速成_写懂规格与目标.md) | 契约与 `specs/` 最小 AnTT 语法、Unicode 符号输入技巧与 `proofs/` 填空 |
| 第 7 章 | [循环不变量、手写证明与信任边界](docs/tutorial/07_循环不变量_手写证明与安全边界.md) | 官方 `count_above` 循环证明、分离逻辑手写证明入口、`THREAT_MODEL` 边界 |
| 第 8 章 | [综合实战：从 `max` 到精确矩形面积与 IoU](docs/tutorial/08_综合实战_从max到精确矩形面积与IoU.md) | 官方 `max` 4 文件工程 + RattleCV 无溢出面积与精确分数 IoU 蓝图 |

---

## 二、Rattle 官方核心资料精选

### 文档与规范
- [GUIDE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md) — Rattle 官方入门指南
- [REFERENCE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md) — 完整语言、契约、运算符证明义务与 Bazel 规则参考
- [BY_HAND.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md) — 裸指针与分离逻辑手写证明指南
- [MACROS.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/MACROS.md) — 在宏中编写契约的规则与限制
- [THREAT_MODEL.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) — 信任基、保证范围与已知漏洞（必读）
- [antt/docs/primer.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/docs/primer.md) — AnTT 证明助手入门手册

### 与 CV / 数值 / 高性能计算最相关的官方样例
- [rattle/examples/ray_tracer](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer) — 经验证的光线追踪器（从实数物理方程到浮点、SIMD 与多线程，最接近 CV/图形学）
- [rattle/examples/zlib](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/zlib) — 经验证的高性能 zlib 解压库（含经验证的内联 AVX-512 汇编，参考其高性能验证思路）
- [rattle/examples/exprc](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/exprc) — 端到端验证的小型表达式编译器
- [rattle/tests/outside](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside) — 在外部独立 Bazel 模块中引入 Rattle 的最小模板

---

## 三、Verified CV 核心算法路线图（Benchmarks）

本仓库计划以“**小而精、可证正例 + 可拒反例**”为标准，逐步推进以下 CV 基础原语的形式化规格与实现：

| 模块 | 核心验证目标 | 状态 | 说明 |
|---|---|---|---|
| **半开矩形 `Rect` 与 `area`** | `x1 < x2 × y1 < y2` 类型不变量；`u64` 扩宽无溢出面积；故意改错 `*` 为 `+` 被拒绝 | `[静态蓝图]` | 见 [第 8 章 8.2 节](docs/tutorial/08_综合实战_从max到精确矩形面积与IoU.md) |
| **精确分数 IoU** | 交集上界 `0 ≤ I ≤ min(A, B)`、并集严格为正 `U > 0`、无截断交叉乘积阈值比较 `I·q > U·p` | `[静态蓝图]` | 见 [第 8 章 8.2 节](docs/tutorial/08_综合实战_从max到精确矩形面积与IoU.md) |
| **精确 NMS（非极大值抑制）** | 输出有序、无重复、保留框两两满足 IoU 阈值、每个被抑制框存在合法保留框依据 | `[规划中]` | 需结合 `proofs/Invariants.antt` 循环不变量 |
| **ROI 裁剪与二维像素索引** | 图像边界裁剪后恒满足 `0 ≤ x < W × 0 ≤ y < H`，消除二维数组下标越界 | `[规划中]` | 结合 `usize` 与切片长度契约 |
| **定点数 / 非 NaN 浮点算子** | 卷积/滤波的位宽防溢出或 `f32`/`f64` 非 `NaN` 传播证明 | `[规划中]` | 参考官方 `ray_tracer` 与 `quadratic/roots` |

---

## 四、更广泛的形式化验证生态（横向参考）

Rattle 本身标为不维护的研究预览；若希望在活跃生态中实践类似的高可靠系统代码与算法验证，推荐关注：

- **[Verus](https://github.com/verus-lang/verus)** — 基于 Rust + SMT（Z3）的高性能系统代码形式化验证工具，支持低开销验证、活跃维护且跨平台易安装
- **[Kani](https://github.com/model-checking/kani)** — AWS 推出的 Rust 模型检验器，擅长自动抓出溢出、越界和 Panic 路径
- **[Creusot](https://github.com/creusot-rs/creusot)** — 面向 Rust 的演绎验证工具（基于 Why3）
- **[Aeneas](https://github.com/AeneasVerif/aeneas)** — 将安全 Rust 函数式翻译到 Lean / Coq / F* / HOL4 进行证明的工具链
- **[Lean 4](https://github.com/leanprover/lean4)** — 活跃的现代依赖类型定理证明器与数学库（Mathlib）生态

---

## 环境避坑提示（Windows / WSL）

- **Windows 原生无法完整检出官方仓库**：`anthropics/rattle` 中包含 `con.rs` 等 Windows 保留文件名，请在 Linux 或 WSL2 文件系统（如 `/home/...`）中克隆和构建。
- **内存与架构要求**：仅支持 `x86_64`（含 AVX2）Linux；官方估算常规验证约需 16 GiB 内存，源码完整自举约需 32 GiB 内存与 4–6 小时。

---

## 欢迎贡献

如果你在 Linux 环境跑通了 Rattle 自举、验证了上述任意 CV 微核的正反例，或者发现了值得收录的 Rattle / Verified CV 资料，欢迎提 Issue 或 PR！
