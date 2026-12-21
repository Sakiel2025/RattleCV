# Chapter 7. Loop invariants, manual proofs and trust

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../07_循环不变量_手写证明与安全边界.md) · [Project home](../../../README.md)

[← AnTT for Rattle programmers](06-antt.md) · [Course index](README.md) · [From maximum to exact rectangle IoU →](08-geometry.md)

## 7.1 What must survive an iteration?

A proof cannot assume a fixed number of iterations for an arbitrary input. Instead, establish a proposition before the loop, prove that one iteration preserves it and combine it with the exit condition to obtain the result. A termination measure answers a separate question. It must decrease on every step and have a lower bound.

## 7.2 Work through `count_above`

### Define the answer

The reference definition counts readings strictly greater than a threshold.

```antt
abbrev pub above : ℕ → List ℕ → ℕ
above _ [] = 0
above limit (x ∷ rest) = cond (ltb limit x) 1 0 + above limit rest
```

### Write the loop

```rust
#[total]
fn count_above(readings: &[u32], limit: u32) -> usize
    ensures { result ≡ specs.above limit readings.now }
{
    let mut count = 0;
    for &x in readings {
        if x > limit {
            count += 1;
        }
    }
    count
}
```

There are two obligations hiding in the increment. The count must continue to represent the processed prefix, and adding one must fit in `usize`.

### State the invariant in `proofs/Invariants.antt`

```antt
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.spikes.crate.given use count_above-given
from Rattle.spikes.specs use above
from Prim.Native.Nat use ℕ, ◌+◌, ◌-◌, ◌≤◌
from native.List use length, take
from std.Path use ◌≡◌

abbrev pub count_above {𝓁} : count_above-given {𝓁, _}
count_above = record {
  loop-x = λ now.
    (now.count + above now.limit now.x-iterator ≡ above now.limit now.readings.now)
    × (now.count + length now.x-iterator ≤ length now.readings.now);
}
```

The compiler exposes the unvisited suffix as `now.x-iterator`. The two conjuncts serve different purposes.

**Functional correctness.** The current count plus the number of qualifying elements in the suffix equals the number in the entire input. Initially the count is zero and the suffix is the whole input. If a reading qualifies, removing it decreases the suffix contribution by one and the loop increments the count. Otherwise both contributions stay unchanged. At exit the empty suffix contributes zero.

**Arithmetic safety.** The count plus the length of the suffix never exceeds the input length. At the start of any iteration the suffix contains at least one item. Thus the count is strictly smaller than the slice length, which fits in `usize`. The increment is safe even at the largest representable length.

For readings [7, 2, 9] and limit 5, the count progresses through 0, 1, 1, 2. The remaining qualifying counts are 2, 1, 1, 0. Their sum stays at 2.

A finite slice iterator supplies a termination argument. For a manually indexed `while` loop, prove the index stays within the input and use the remaining length as a decreasing measure. See the [pipeline invariants](../../../pipeline/proofs/Invariants.antt) for concrete field names.

## 7.3 When do you need a manual memory proof?

Safe references let the compiler track access rights. Raw pointers can require an explicit proof about the memory a program owns. Separation logic lets you describe disjoint pieces of memory, update one and retain facts about the rest.

```rust
fn main() -> u8
    ensures { result ≡ 7 }
{
    let mut byte: u8 = 0;
    let start = &raw mut byte;
    unsafe {
        let address = addr(start);
        store(with_addr(start, address), 7);
        load(start)
    }
}
```

In this example the pointer starts at a local byte. To justify the store, trace the address back to the live allocation, establish write permission and account for the updated byte. Only then can the final read establish a result of seven. Reconstructing an address alone does not supply ownership.

Stay with safe operations for rectangle geometry and NMS. Read the manual proof guide before implementing a custom low-level container.

## 7.4 Review the trust boundary

A checked executable is covered by its stated contract under the target model and admitted assumptions. A total entry point promises termination given scheduling progress. Inspect the actual contract before inferring what the program does.

| Boundary | What to check |
| --- | --- |
| Resources | Test stack depth, heap use and thread limits. The model allows resource failure, including stack exhaustion at a call. |
| Performance | Correctness alone gives no latency, memory budget or timing side-channel guarantee. |
| Build configuration | `proved = False` disables the proof guarantee. Examine the linked program and `NAME.verdict.axioms`. |
| External calls | An external C contract is trusted. A false promise can invalidate a downstream argument. |
| Trusted components | Review the AnTT checker, source-to-MIR frontend, machine and Linux syscall models and build system. |

The upstream trust notes discuss stale proof caches after library changes. Use a clean rebuild for a release audit. Review specifications for accidentally vacuous claims, such as a pattern that binds a fresh variable where a constant was intended. Check the final program's exit status as well as individual library builds.

**Checkpoint.** Explain why the count equation alone is less convenient for proving arithmetic safety. Identify one resource failure that remains possible after a proof succeeds.

Further reading · [Reference#L338](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md#L338) · [By Hand#L7](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md#L7) · [By Hand](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md) · [Threat Model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md)

---

[← AnTT for Rattle programmers](06-antt.md) · [Course index](README.md) · [From maximum to exact rectangle IoU →](08-geometry.md)
