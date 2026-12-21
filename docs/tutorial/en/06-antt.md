# Chapter 6. AnTT for Rattle programmers

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../06_AnTT速成_写懂规格与目标.md) · [Project home](../../../README.md)

[← Contracts and type invariants](05-contracts.md) · [Course index](README.md) · [Loop invariants, manual proofs and trust →](07-loops.md)

## 6.1 What is AnTT?

Rattle runs the program. AnTT expresses mathematical definitions, propositions and their proofs. You encounter it inside contracts, in `specs/` and in `proofs/`. For ordinary safe code, the compiler handles much of the memory reasoning and presents the remaining obligations as goals.

## 6.2 Read a contract

Function application uses spaces. `larger x y` applies `larger` to two arguments. Parentheses group nested calls, as in `cond (ltb x y) y x`.

| Notation | Meaning |
| --- | --- |
| `a ≡ b` | Equality |
| `P × Q` | Both propositions hold |
| `P ⊎ Q` | A proof of either side, tagged by the chosen side |
| `P → Q` | Implication, or a function from P to Q |
| `⊤` and `⊥` | Truth and contradiction |
| `λ x. expr` | A function with argument x |

AnTT distinguishes `≡` and `→` from the executable syntax `==` and `->`. A Unicode input extension can expand shortcuts such as `\equiv`, `\times`, `\uplus`, `\to` and `\lambda`.

### Map executable types to mathematical values

| Source representation | Mathematical view | Example |
| --- | --- | --- |
| Unsigned integers and `usize` | `ℕ` | Subtraction truncates at zero. The executable subtraction still needs a range proof. |
| Signed integers and `isize` | `ℤ` | Use `pos 100`, `pos 0 -ℤ pos 5`, `+ℤ` and `<ℤ`. |
| `bool` | `Bool` | `true` or `false` |
| Vectors, slices and arrays | `List T` | `[]`, `[ x ]`, `x ∷ rest`, `xs ++ ys`, `length xs` |
| Tuples | `A × B` | `t.0` and `t.1` |

### Names in scope

Argument names are available in contracts. Quote reserved names such as `«data»`. The name `result` denotes the return value in a postcondition. Use `specs` for definitions exported by the crate and `types` for generated names such as `types.LIMIT`. Common mathematical symbols come from the prelude. Import additional names in a ghost declaration.

```rust
ghost { from std.List use map };
```

## 6.3 Write a specification in `specs/Lib.antt`

Define the mathematical operation independently of the executable function. Here is the specification for maximum.

```antt
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
```

The imports supply natural numbers, a Boolean less-than test and a conditional. `pub` exports the name. `abbrev` lets the checker unfold the definition. Read `ℕ → ℕ → ℕ` as taking two natural numbers and returning a natural number. If x is smaller, the conditional selects y.

A list specification can use structural recursion.

```antt
abbrev pub above : ℕ → List ℕ → ℕ
above _ [] = 0
above limit (x ∷ rest) = cond (ltb limit x) 1 0 + above limit rest
```

The empty list contributes zero. For a head and tail, add one exactly when the head exceeds the limit and recurse on the shorter tail. Equality contributes zero.

## 6.4 Answer generated goals in `proofs/Lib.antt`

The compiler generates a record type of obligations. In crate `a`, the maximum function supplies the following proof.

```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

use Rattle.a.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
```

1. `ThisTarget` carries target assumptions. Pass the universe parameter `𝓁` to the generated type.
2. The `returns` field corresponds to the postcondition.
3. `known` contains preconditions, branch facts and earlier call results available at that point.
4. `elim` splits on the branch taken. The `inl` and `inr` cases expose different comparison facts. The tactic `grind_qf` uses those facts to prove the same result equation on each path.

## 6.5 Three ways to work on a proof

### Supply a default tactic

Put this import near the top of the proof module, before declarations.

```antt
pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
```

The checker tries the tactic for outstanding goals. You can still write an explicit proof where automation fails.

### Inspect an unfinished goal

While developing, put `?` where a proof is missing and run the development target for the function. Substitute your own target label.

```bash
bazel run //my_pkg:my_lib.dev -- --only max
```

Read the expected type and available facts before choosing a tactic. Resolve all placeholders before accepting the build.

### State an intermediate fact

```rust
let (left, right) = (a / 2, b / 2);
prove! { left + right < 256 };
left + right
```

For two byte inputs each half is at most 127. Their sum is at most 254. The intermediate assertion makes this local bound a separate obligation and gives the subsequent addition a usable fact.

**Checkpoint.** Read a generated goal as a question about the current program state. Find the definition in `specs/`, the branch facts in `known` and the obligation in `needs`.

---

[← Contracts and type invariants](05-contracts.md) · [Course index](README.md) · [Loop invariants, manual proofs and trust →](07-loops.md)
