# 第 8 章：综合实战：从 `max` 到精确矩形面积与 IoU

[![English](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-English-0969da?style=for-the-badge)](en/08-geometry.md) · [项目首页](../../README.zh-CN.md)

> [← 上一章：循环不变量、手写证明与信任边界](07_循环不变量_手写证明与安全边界.md) | [返回目录](README.md)

> **本章目标**：把前 7 章的语法、所有权、运算符证明义务、契约、类型不变量、`Model` 和 AnTT 全部串起来：
> 1. 先完整拼出一个**可直接对照官方仓库的最小工程 `max`**；
> 2. 再结合计算机视觉（RattleCV）场景，一步步设计**无溢出半开矩形面积与精确分数 IoU** 的 Rattle 方案与正反例验证实验。

---

## 8.1 实战一：麻雀虽小五脏俱全的官方 `max` 工程

一个完整的 Rattle 验证库只需要 4 个文件：

```text
a/
├── BUILD.bazel
├── src/
│   └── lib.rt
├── specs/
│   └── Lib.antt
└── proofs/
    └── Lib.antt
```

### 1. `BUILD.bazel`
```python
load("@rattle//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "a",
    deps = ["@rattle//library/std"],
)
```

### 2. `specs/Lib.antt`（定义“什么是较大值”）
```antt
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
```

### 3. `src/lib.rt`（执行代码 + 契约）
```rust
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { y } else { x }
}
```

### 4. `proofs/Lib.antt`（交卷给证明检查器）
```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

use Rattle.a.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
```

> **动手思维小练习**：如果你把 `src/lib.rt` 里的 `if x < y { y } else { x }` 故意改成 `if x < y { x } else { y }`（算成了最小值），但保持 `ensures` 不变，会发生什么？
> 编译器在验证 `proofs/Lib.antt` 时，`grind_qf` 会立刻失败并报错，因为 `x ≡ larger x y` 在 `x < y` 的分支里不成立！这就是形式化验证抓 Bug 的威力。

---

## 8.2 实战二：为 RattleCV 设计无溢出矩形面积与精确 IoU

> **状态声明**：以下设计基于 `anthropics/rattle @ 3237c149` 官方语法与契约规范静态推导而成，**尚未经过实机 `bazel build` 验证**。请将其作为规范设计蓝图，待 Linux 工具链就绪后按 8.3 节清单逐项上机检验。

在目标检测（计算机视觉）里，**IoU（交并比，Intersection over Union）**是最基础也最容易踩坑的几何计算：
- 两个框不相交时，减法容易下溢；
- 坐标较大时，面积相乘或相加容易溢出；
- 用浮点数算 `I / U` 会有舍入误差，导致阈值边界（如刚好等于 `1/3`）判断出错。

下面我们用 Rattle 的思维方式，从头设计一个**编译期证明零溢出、零除零、且数学精确**的第一版模块！

### 第一步：选定数学表示与位宽（先算清楚再写代码！）
1. **半开矩形 `[x1, x2) × [y1, y2)`**，端点用 `u16`（0 ~ 65,535），并要求 `x1 < x2` 且 `y1 < y2`：
   - 好处 1：两个矩形仅边缘接触时（如 `[0, 4)` 和 `[4, 8)`），交集面积自然是 0；
   - 好处 2：任何合法矩形的宽和高都严格大于 0，因此单个面积 $A > 0$、$B > 0$，绝不会出现 `0 / 0` 的退化框！
2. **精确位宽推导**（对应第 4 章原则）：
   - 单边最大长度：$65535 < 2^{16}$；
   - 单个矩形最大面积：$65535^2 = 4,294,836,225 < 2^{32}$（虽然勉强装进 `u32`，但**两个最大面积相加会超过 `u32`**！）；
   - 所以**在乘法前就扩宽到 `u64`**：交集 $I < 2^{32}$，并集 $U = A + B - I < 2^{33}$；
   - 如果要判断 $\text{IoU} > p / q$（其中 $0 \le p \le q \le 65535$ 且 $q > 0$），我们**不做截断整数除法，也不做浮点除法**，而是交叉相乘比较 $I \cdot q > U \cdot p$！
   - 交叉乘积上界：$U \cdot p < 2^{33} \cdot 2^{16} = 2^{49} \ll 2^{64}$，**`u64` 绰绰有余，绝不溢出**！

### 第二步：用 `ghost` 字段把“合法矩形”锁死在类型上
```rust
#[derive(Drop)]
pub struct Rect {
    pub x1: u16,
    pub y1: u16,
    pub x2: u16,
    pub y2: u16,
    // 类型不变量：只要手里拿着一个 Rect，就免费知道它宽、高严格为正！
    ghost valid: { x1 < x2 × y1 < y2 },
}
```
外部不可信输入（比如从文件读入的坐标）在构造 `Rect` 时，必须经过显式校验：
```rust
impl Rect {
    #[total]
    pub fn try_new(x1: u16, y1: u16, x2: u16, y2: u16) -> Option<Rect> {
        if x1 < x2 && y1 < y2 {
            Some(Rect { x1, y1, x2, y2 })
        } else {
            None
        }
    }
}
```
看这里多干净：`if x1 < x2 && y1 < y2` 分支里，证明器自动知道 `valid` 不变量成立，于是允许构造 `Rect`；非法坐标直接返回 `None` 被拒之门外。

### 第三步：无溢出面积计算（以及“故意写错”的反例实验）
```rust
impl Rect {
    #[total]
    pub fn area(&self) -> u64
        ensures {
            result ≡ (self.now.x2 - self.now.x1) * (self.now.y2 - self.now.y1)
        }
    {
        // 因为有 ghost valid，证明器已知 x1 < x2 且 y1 < y2，减法不溢出！
        // 先扩宽为 u64 再相乘，乘法也绝不溢出！
        let w: u64 = (self.x2 - self.x1) as u64;
        let h: u64 = (self.y2 - self.y1) as u64;
        w * h
    }
}
```
> **关键反例实验（验收验证器是否真的在干活）**：
> 把 `w * h` 故意改成 `w + h`，保持 `ensures` 不变再跑 `bazel build`。
> 必须确认构建失败且报错指向**后置条件无法证明**（而不是语法错或依赖错），这才算真正跑通了你的第一个 Rattle 验证闭环！

### 第四步：交集、并集与精确分数 IoU 阈值判断
利用第 4 章学过的“先比较再减法”：
```rust
#[total]
pub fn intersection_area(a: &Rect, b: &Rect) -> u64
    ensures { result ≡ specs.inter_area a.now b.now }
{
    let ix1: u16 = if a.x1 > b.x1 { a.x1 } else { b.x1 };
    let iy1: u16 = if a.y1 > b.y1 { a.y1 } else { b.y1 };
    let ix2: u16 = if a.x2 < b.x2 { a.x2 } else { b.x2 };
    let iy2: u16 = if a.y2 < b.y2 { a.y2 } else { b.y2 };

    if ix1 < ix2 && iy1 < iy2 {
        let w: u64 = (ix2 - ix1) as u64;
        let h: u64 = (iy2 - iy1) as u64;
        w * h
    } else {
        0
    }
}

#[total]
pub fn iou_gt_ratio(a: &Rect, b: &Rect, p: u16, q: u16) -> bool
    requires { q > 0 × p ≤ q }
    ensures {
        result ≡ specs.iou_gt a.now b.now p q
    }
{
    let area_a: u64 = a.area();
    let area_b: u64 = b.area();
    let inter: u64 = intersection_area(a, b);
    // 数学上可证 0 ≤ inter ≤ min(area_a, area_b)，因此 union ≥ max(area_a, area_b) > 0 且不溢出
    let union: u64 = area_a + area_b - inter;
    inter * (q as u64) > union * (p as u64)
}
```

### 第五步：可手算的边界验收用例（一定要写进 `#[test]`！）
- **正常重叠 + 阈值刚好相等**：
  $A = [0, 4) \times [0, 4)$（面积 16），$B = [2, 6) \times [0, 4)$（面积 16）。
  交集 $I = 8$，并集 $U = 24$，精确 IoU = $8/24 = 1/3$。
  当阈值 $p=1, q=3$ 时，$I \cdot q = 24$，$U \cdot p = 24$。因为是**严格大于** `>`，应返回 `false`（不抑制）！如果代码误写成 `>=`，结果立刻翻转。
- **边缘接触（不相交）**：$A = [0, 4) \times [0, 4)$，$B = [4, 8) \times [0, 4)$ → 交集为 0。
- **极限坐标防溢出**：$A = B = [0, 65535) \times [0, 65535)$ → 面积 $4,294,836,225$，并集与交叉乘积均不溢出。
- **退化输入拒绝**：`Rect::try_new(5, 0, 5, 10)` 返回 `None`。

---

## 8.3 环境就绪后的上机实操清单

等你准备好拥有足够内存（建议 ≥ 32 GiB 用于自举，或获取预构建二进制）的 x86-64 Linux 环境后，按以下 4 步落地：

1. **准备工具链并复现官方样例**：
   - 安装 Bazelisk（命名为 `bazel`）、`gcc`、`rustup`（配合 `antt/rust-toolchain.toml` 指定的工具链和 `x86_64-unknown-linux-musl` 目标）。
   - 在仓库内层 `rattle/` 执行 `./bootstrap.sh` 完成自举。
   - 跑通官方两条基线命令，记录退出码为 0：
     ```bash
     echo hello | bazel run //tests/programs/cat
     bazel test //tests/runner/stack:stack_test
     ```
2. **搭建独立外部模块**：参考官方 [rattle/tests/outside](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside) 建立 `MODULE.bazel` 和 `.bazelrc`。
3. **跑通正例 + 反例**：
   - 先实现 `Rect::area`，配好 `specs/Lib.antt` 和 `proofs/Lib.antt`（先挂 `default_tactic`），确认 `bazel build` 退出码为 0；
   - 故意把 `w * h` 改成 `w + h`，确认检查器拒绝且报错指向后置条件。
4. **逐步扩展**：补齐 `intersection_area`、精确分数 IoU，再向 NMS（非极大值抑制，结合第 7 章的循环不变量）推进！

---

---

[← 上一章：循环不变量、手写证明与信任边界](07_循环不变量_手写证明与安全边界.md) | [返回目录](README.md)
