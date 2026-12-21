# Chapter 5. Contracts and type invariants

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../05_函数契约与类型不变量.md) · [Project home](../../../README.md)

[← Proof obligations for operators](04-operators.md) · [Course index](README.md) · [AnTT for Rattle programmers →](06-antt.md)

## 5.1 Who proves the contract?

```rust
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { y } else { x }
}
```

A precondition (`requires`) specifies what each caller must establish. A postcondition (`ensures`) specifies what the implementation must establish on return. The maximum function accepts all byte pairs. Its result must equal the mathematical function `specs.larger` on those inputs. The caller can use that equality without opening the function body.

## 5.2 Panic, termination and I/O

| Annotation | Commitment |
| --- | --- |
| Default | Safe execution under the model, no unrestricted I/O. Panic and divergence remain possible. |
| `#[never_panics]` | Excludes panic but allows indefinite work, such as reading an endless stream. |
| `#[total]` | Excludes panic and proves termination given scheduling progress. Blocking I/O is incompatible with this promise. |
| `#[unconfined]` | Allows process exit and unrestricted I/O. An unconfined entry point cannot also be total or promise a normal result with `ensures`. |
| `#[partial]` | Opts a function out of a crate-wide totality default. |

Place the following at the crate root to make totality the default.

```rust
#![total]
```

Named clauses such as `ensures sum { ... }` make facts easier to cite. Use `total_if` for conditional termination and `panics_only_if` to bound the circumstances of a panic. A condition of `⊥` excludes every panic. A ghost argument such as `ghost limit: { ℕ }` exists only in proofs.

I/O clauses (`requires io`, `always io` and `ensures io`) describe system-call traces. A copying program can relate bytes written to bytes read. Starred clauses such as `requires*` and `ensures*` describe memory ownership for manual proofs.

## 5.3 Which value does a reference denote?

A shared reference has a current view, `.now`. In this signature, the caller proves the index valid. The result points to the element at that index.

```rust
#[total]
pub fn at(&self, index: usize) -> &T
    requires { index < length self.now }
    ensures { specs.IsAt self.now index result.now }
```

For an exclusive borrow, `.old` denotes the value at the call and `.new` the value when the borrow ends. For a method returning no borrow, that usually means when the method returns.

```rust
pub fn push(&mut self, value: T)
    ensures { self.new ≡ self.old ++ [ value ] }
```

The append equation preserves the old sequence and adds one value at its end. A length-only guarantee would also permit changing every previous element.

## 5.4 Invariants and mathematical models

A ghost field records a proposition. A constructor has to establish it. Code receiving a valid instance may rely on it. `Model` lets contracts speak about an abstract value instead of the representation.

```rust
use std::marker::Model;

#[derive(Drop)]
pub struct Even {
    n: u8,
    ghost even: { n % 2 ≡ 0 },
}

impl Model for Even {
    ghost Value = { ℕ };        // The model of Even is a natural number.
    ghost Even = { λ n. n };    // The identity function exposes the underlying field.
}

impl Even {
    #[total]
    pub fn new() -> Even
        ensures { result ≡ 0 }  // Model lets the contract compare the result directly with zero.
    {
        Even { n: 0 }
    }
}
```

The invariant requires an even byte. The model maps that byte to a natural number. Zero satisfies the invariant and gives the constructor a simple postcondition.

Now consider a stack with eight storage slots.

```rust
pub struct Stack<T> {
    slots: [Slot<T>; 8],
    len: usize,
    // At most eight slots, all occupied up to len.
    ghost packed: { len ≤ 8 × specs.AreFullIn slots 0 len },
}

impl<T> Model for Stack<T> {
    ghost Value = { List T };
    // Model the occupied prefix as a list.
    ghost Stack = { λ slots len. specs.contents (specs.take len slots) };
}

impl<T> Stack<T> {
    pub fn pop(&mut self) -> T
        requires { 0 < length self.old }
        ensures { self.old ≡ self.new ++ [ result ] }
    {
        self.len -= 1;
        self.slots[self.len].take()
    }
}
```

The length cannot exceed eight and every slot before the length must be full. The model reads just those slots into a mathematical list. Push and pop can be specified using list operations without exposing unused storage to clients.

## 5.5 Ghost members and closures

A trait can declare a mathematical operation. Each implementation supplies its own interpretation and proves that the executable method agrees with it.

```rust
pub trait Score {
    ghost value: { Self → ℕ };

    fn score(&self) -> u8
        ensures { result ≡ value self.now };
}

impl Score for Card {
    ghost value = { λ it. it.rank };

    fn score(&self) -> u8 {
        self.rank
    }
}
```

A closure can also require and promise facts.

```rust
let next = |n: u8| -> u8
    requires { n < 9 }
    ensures { result ≡ n + 1 }
{ n + 1 };
```

Here the bound is stronger than the minimum needed to avoid byte overflow. It states which calls the author intends to support.

**Checkpoint.** Identify the caller's obligation, the callee's promise and the invariant every constructor must establish. For a mutation, name the two observation times.

Further reading · [Guide#L54](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md#L54) · [Guide#L114](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md#L114) · [Reference#L261](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md#L261)

---

[← Proof obligations for operators](04-operators.md) · [Course index](README.md) · [AnTT for Rattle programmers →](06-antt.md)
