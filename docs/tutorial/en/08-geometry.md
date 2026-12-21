# Chapter 8. From maximum to exact rectangle IoU

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../08_综合实战_从max到精确矩形面积与IoU.md) · [Project home](../../../README.md)

[← Loop invariants, manual proofs and trust](07-loops.md) · [Course index](README.md)

## 8.1 Build the four-file maximum example

Start with a small crate in which every file has one clear job.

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

### Declare the target

```python
load("@rattle//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "a",
    deps = ["@rattle//library/std"],
)
```

The name `a` determines the generated namespace used in the proof.

### Define the mathematical result

```antt
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
```

The conditional selects y when x is smaller. If the arguments are equal, selecting x still gives the maximum.

### Implement the contract

```rust
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { y } else { x }
}
```

The mathematical function operates on natural numbers. The executable function takes bytes. Since the result is one of the inputs, no wider representation is necessary.

### Check both branches

```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

use Rattle.a.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
```

The generated branch record lets the proof consider each return path separately. Try reversing the returned operands while keeping the postcondition fixed. The checker should reject the implementation.

## 8.2 Design rectangle area and exact IoU

The snippets below illustrate a design. For complete buildable definitions, compare the [geometry source](../../../rattlecv/src/lib.rt), [specification](../../../rattlecv/specs/Lib.antt) and [proofs](../../../rattlecv/proofs/Lib.antt).

### Choose coordinates and bound the intermediates

Use half-open intervals [x₁, x₂) and [y₁, y₂). Each endpoint fits in `u16`. A side is at most 65,535 and an area at most 4,294,836,225. The sum of two areas is below 2³³. Multiplying this bound by a 16-bit threshold component gives less than 2⁴⁹. A `u64` is sufficient throughout.

### Establish validity once

```rust
#[derive(Drop)]
pub struct Rect {
    pub x1: u16,
    pub y1: u16,
    pub x2: u16,
    pub y2: u16,
    // The invariant guarantees positive width and height.
    ghost valid: { x1 < x2 × y1 < y2 },
}
```

Strict ordering rules out empty rectangles. A fallible constructor lets callers handle invalid input explicitly.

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

### Compute area and test the contract

```rust
impl Rect {
    #[total]
    pub fn area(&self) -> u64
        ensures {
            result ≡ (self.now.x2 - self.now.x1) * (self.now.y2 - self.now.y1)
        }
    {
        // Both subtractions are safe by the rectangle invariant.
        // Widen the operands before multiplying.
        let w: u64 = (self.x2 - self.x1) as u64;
        let h: u64 = (self.y2 - self.y1) as u64;
        w * h
    }
}
```

The invariant justifies the unsigned differences. Widen the side lengths before multiplication. As a negative control in a temporary copy, replace multiplication by addition without changing the contract. Check that verification fails at the result equation. A syntax error alone would not test that equation.

### Compute the intersection, union and threshold comparison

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
    // Intersection is bounded by both areas, so the union is positive and fits.
    let union: u64 = area_a + area_b - inter;
    inter * (q as u64) > union * (p as u64)
}
```

For each axis take the larger lower bound and smaller upper bound. If either span is nonpositive, the intersection is zero. Otherwise both differences are safe. The intersection I cannot exceed either area, so U = A + B − I is at least the larger area and is positive. With q positive we may compare Iq and Up directly.

### Check four boundary cases

| Case | Expected result |
| --- | --- |
| Two 4 × 4 squares starting at (0, 0) and (2, 0) | I = 8, U = 24. At 1/3 the products are both 24. Strict comparison returns false. |
| The second square starts at (4, 0) | Only edges touch. Intersection is zero. |
| Both boxes span [0, 65535) on both axes | Each area is 4,294,836,225. IoU is exactly one. |
| `Rect::try_new(5, 0, 5, 10)` | Zero width gives `None`. |

## 8.3 Run the checks

1. On x86-64 Linux use a matching prebuilt compiler or bootstrap upstream. For a source build, prepare Bazelisk as `bazel`, GCC and the Rust toolchain from `antt/rust-toolchain.toml` with the `x86_64-unknown-linux-musl` target. Run `./bootstrap.sh` in the inner `rattle/` directory. The original course recommends at least 32 GiB for bootstrapping. Check both upstream commands for a zero exit status.

```bash
echo hello | bazel run //tests/programs/cat
bazel test //tests/runner/stack:stack_test
```

2. Study the upstream external module example for `MODULE.bazel` and `.bazelrc`.
3. Build the correct area implementation. Run the deliberate error check separately, or follow the [verification guide](../../verification.en.md) to run the repository's negative controls safely.
4. Extend the argument to intersection and threshold comparison. Then revisit Chapter 7 to understand why greedy NMS compares each candidate only with earlier retained boxes.

**Checkpoint.** Explain why a strict threshold of 1/3 keeps the second square eligible and why changing `>` to `>=` would reverse that decision.

Further reading · [Outside](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside)

---

[← Loop invariants, manual proofs and trust](07-loops.md) · [Course index](README.md)
