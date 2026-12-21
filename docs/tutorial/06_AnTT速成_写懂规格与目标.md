# 第 6 章：Rattle 用户的 AnTT 速成指南

[![English](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-English-0969da?style=for-the-badge)](en/06-antt.md) · [项目首页](../../README.zh-CN.md)

> [← 上一章：函数契约与类型不变量](05_函数契约与类型不变量.md) | [返回目录](README.md) | [下一章：循环不变量、手写证明与信任边界 →](07_循环不变量_手写证明与安全边界.md)

> **本章目标**：你完全不需要先成为类型论专家才能用 Rattle！本章只聚焦 **Rattle 用户日常写契约（`{ ... }`）、写规格（`specs/`）和填证明（`proofs/`）真正用到的最小 AnTT 语法**，帮你扫清所有“看不懂符号”的障碍。

---

## 6.1 什么是 AnTT？

**AnTT** 是 Rattle 仓库自带的依赖类型理论证明助手（风格类似 Agda / Lean）。
在 Rattle 里，AnTT 扮演两个角色：
1. **规格语言**：在 `.rt` 的契约大括号 `{ ... }` 和 `specs/*.antt` 里，用精确的数学语言描述“应该算出什么”。
2. **证明语言**：在 `proofs/*.antt` 里，告诉编译器“为什么你的代码确实满足那些数学目标”。

好消息是：**对于绝大多数安全代码，Rattle 编译器会自动完成繁琐的内存安全推理，并把剩下的数学目标列成一张清单**；很多时候，调用一行内置自动策略（`default_tactic` / `grind_qf`）就能直接证完！

---

## 6.2 契约大括号 `{ ... }` 里最常用的符号速查

### 1. 函数调用不加括号，用空格分隔！
这是函数式/证明语言和 C/Python/Rust 最大的书写习惯差异：
- 代码里写：`larger(x, y)`
- AnTT 里写：`larger x y`
- 如果参数本身是个复杂表达式，才用括号把参数括起来：`larger (x + 1) y`

### 2. 逻辑连接词速查表
| AnTT 符号 | 读法 / 含义 | 日常类比 |
|---|---|---|
| `a ≡ b` | 相等（等于） | 数学里的 `=` |
| `P × Q` | **且（And）** | `P && Q`（对，乘号 `×` 在类型论里表示“同时成立”） |
| `P ⊎ Q` | **或（Or）** | `P \|\| Q` |
| `P → Q` | **蕴含（如果 P 则 Q）** | `if P then Q`；也是函数类型 `输入类型 → 输出类型` |
| `⊤` | 永真（True） | 总是成立 |
| `⊥` | 永假（False / 矛盾） | 绝不可能发生（如 `panics_only_if { ⊥ }` 表示绝不 Panic） |
| `λ x. expr` | 匿名函数（Lambda） | 类似 Rust 的 `\|x\| expr` 或 Python 的 `lambda x: expr` |

> **输入小贴士**：AnTT 强制使用这些 Unicode 符号（不支持写成 `==`、`->`）。在 VS Code 中安装 `Unicode Latex` 等插件后，输入 `\equiv`（`≡`）、`\times`（`×`）、`\uplus`（`⊎`）、`\to`（`→`）、`\lambda`（`λ`）、`\le`（`≤`）、`\top`（`⊤`）、`\bot`（`⊥`）再按 `Tab` 即可一键转换。

### 3. Rattle 类型在数学世界里的对应物
当你把一个 Rattle 变量放进 `{ ... }` 里时，AnTT 看到的不是底层字节，而是它的**数学模型**：

| Rattle 代码类型 | AnTT 数学类型 | 常用运算符与写法 |
|---|---|---|
| `u8`, `u16`, `u32`, `u64`, `usize` | 自然数 `ℕ`（`0, 1, 2, ...`） | `+`, `-`, `*`, `<`, `≤`, `%`（注意：自然数减法通常截断到 0） |
| `i8`, `i16`, `i32`, `i64`, `isize` | 整数 `ℤ`（含负数） | **有专属符号！** `<ℤ`、`+ℤ`、`-ℤ`，正数写 `pos 100`，`-5` 写成 `pos 0 -ℤ pos 5` |
| `bool` | `Bool` | `true`, `false` |
| `Vec<T>`, `&[T]`, `[T; N]` | 列表 `List T` | 空列表 `[]`，单元素 `[ x ]`，头部拼接 `x ∷ rest`，列表拼接 `xs ++ ys`，长度 `length xs` |
| 元组 `(A, B)` | 积类型 `A × B` | 访问分量用 `t.0`、`t.1` |

### 4. 契约大括号里默认可见的名字
在任意函数的 `requires` / `ensures` 大括号里，编译器自动为你准备了 5 组名字：
1. **函数参数名**：如 `x`、`y`（注意：如果参数名恰好撞了 AnTT 的保留字，如 `data`、`record`、`open` 等，在契约里要加书名号写成 `«data»`）。
2. **`result`**：仅在 `ensures` 里可用，代表函数返回值。
3. **`specs`**：指向你当前 Crate 的 `specs/Lib.antt` 导出的数学定义（如 `specs.larger`）。
4. **`types`**：编译器为你当前 Crate 的类型和常量自动生成的 AnTT 名字（如 `types.LIMIT`）。
5. **Prelude 预置库**：常见的 `ℕ`、`List`、`length`、`⊤`、`⊥`、`≡` 等默认直接可用；如果需要更多，可以在 `.rt` 文件里写：
   ```rust
   ghost { from std.List use map };
   ```

---

## 6.3 写一份自己的规格文件：`specs/Lib.antt`

契约大括号里**不能直接调用 Rattle 函数**，所以凡是需要复用的数学定义，都要写在 `specs/Lib.antt` 里。

看官方 `max` 配套的 `specs/Lib.antt`：

```antt
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
```

逐行拆解：
1. **顶部 `from ... use ...`**：`specs/` 文件不像契约大括号那样自带所有预置名，用到什么就导入什么。
   - **重要踩坑点**：一定要导入 `RattleGenerated.Prelude`（或 `Prim.Native.Nat` 的 `ℕ`、`native.List` 的 `length`）！千万不要导入 AnTT 教程里的 `std.Nat` 或 `std.List.length`，它们和 Rattle 契约里的类型不匹配！
   - 导入运算符时，用 `◌` 占住操作数的位置，例如：`from RattleGenerated.Prelude use ℕ, ◌+◌, ◌≤◌, ◌≡◌`。
2. **`abbrev pub larger : ℕ → ℕ → ℕ`**：
   - 声明一个公开的（`pub`）函数 `larger`，接收两个自然数 `ℕ`，返回一个自然数 `ℕ`。
   - **为什么加 `abbrev`？**：`abbrev` 意思是“透明缩写”，允许后面的证明器自动展开 `larger` 的定义体去化简计算；如果不加 `abbrev`，外部证明就看不到它里面是怎么定义的！
3. **`larger x y = cond (ltb x y) y x`**：
   - `ltb x y` 判断 `x < y`（返回布尔值），`cond` 就是 `if ... then ... else ...`。

再看一个带**模式匹配递归**的规格定义（官方 `count_above` 的 `specs`）：
```antt
abbrev pub above : ℕ → List ℕ → ℕ
above _ [] = 0
above limit (x ∷ rest) = cond (ltb limit x) 1 0 + above limit rest
```
是不是非常像数学教材里的分段定义？
- 空列表 `[]` 里大于 `limit` 的元素个数是 `0`；
- 非空列表（表头 `x` 拼上剩余部分 `rest`）里，如果 `limit < x` 就加 `1` 否则加 `0`，再加上 `rest` 里的个数。

---

## 6.4 写一份最简单的证明文件：`proofs/Lib.antt`

当你在 `src/lib.rt` 里写了带契约的函数后，编译器会自动生成一个目标记录类型 `needs.<函数名>-needs`，里面每一项都是一个待证明的数学目标。**写证明就像填一张结构体表格！**

看官方 `max` 的 `proofs/Lib.antt`（假设 Crate 名叫 `a`）：

```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

use Rattle.a.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
```

新手只要看懂这 4 块结构就够了：
1. **固定模板头（直接照抄即可）**：前两行声明当前模块接收目标平台参数 `ThisTarget`；每个函数签名带上 `{𝓁}`（宇宙层级参数）并透传给 `needs.xxx-needs {𝓁}`。
2. **`record { returns = ... }`**：`returns` 是编译器给“`ensures` 后置条件”起的目标字段名。
3. **`λ known. ...`**：`known` 是编译器在这个代码点为你收集好的**所有已知事实**（包括 `requires` 前提、`if` 分支走了哪边、前面调用的函数的 `ensures` 等）。
4. **`elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ]`**：
   - `elim` 就像 `match`，把 `if x < y` 的两种分支（`inl` 为真分支，`inr` 为假分支）拆开；
   - `grind_qf` 是内置自动证明策略，专门处理等式和算术推理，直接秒杀两个分支！

---

## 6.5 日常写证明的三大效率神器

写证明绝对不是纯靠人肉手敲，善用下面三个工具能省掉 80% 的力气：

### 神器 1：一行开启默认自动策略（`default_tactic`）
在 `proofs/Lib.antt` 里加上这一行：
```antt
pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
```
加完后，**凡是你没手写答案的目标，编译器都会自动尝试用 `auto` 策略帮你证！** 像前面第 5 章的 `Even::new()`，加上这一行后甚至不需要你写任何手写证明。

### 神器 2：用 `?` 占位符让编译器告诉你“缺什么”
写证明卡壳时，直接把不会填的地方写成 `?`（或用 `{! 你的尝试表达式 !}` 探测），然后跑增量检查：
```bash
bazel run //my_pkg:my_lib.dev -- --only max
```
编译器会清楚打印出：
- 在这个 `?` 的位置，你需要证明的**目标类型**是什么；
- `known` 里目前有哪些**已知事实**可以用。

### 神器 3：在源码里用 `prove!` 搭“中间台阶”
如果函数里后面好几行运算都需要用到同一个中间数学结论，不要在 `proofs/` 里重复证明三次，可以直接在 `.rt` 代码里写一句 `prove!`：
```rust
let (left, right) = (a / 2, b / 2);
prove! { left + right < 256 };
left + right
```
- `prove!` **绝不会在运行时执行**，也不改变函数对外契约；
- 它会生成一个名叫 `prove` 的独立目标，证完这一次后，后面的加法目标就能直接从 `known.prove` 里白嫖这个结论！

---

## 本章小结

- AnTT 函数调用不加括号（`larger x y`）；牢记 `≡`（等于）、`×`（且）、`⊎`（或）、`→`（蕴含）、`ℕ`（自然数）、`ℤ`（带 `pos` 和 `+ℤ` 的有符号整数）。
- `specs/Lib.antt` 用 `abbrev pub` 定义透明数学规格，记得从 `RattleGenerated.Prelude`（或 `Prim.Native.Nat` / `native.List`）导入，别用 `std.Nat`。
- `proofs/Lib.antt` 像填结构体一样填 `record { ... }`；日常开发先挂上 `default_tactic`，遇到卡点用 `?` 看目标、用 `prove!` 拆台阶。

---

[← 上一章：函数契约与类型不变量](05_函数契约与类型不变量.md) | [返回目录](README.md) | [下一章：循环不变量、手写证明与信任边界 →](07_循环不变量_手写证明与安全边界.md)
