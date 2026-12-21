# Chapter 3. Ownership, borrowing and linear types

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../03_所有权_借用与线性类型.md) · [Project home](../../../README.md)

[← Syntax from the ground up](02-syntax.md) · [Course index](README.md) · [Proof obligations for operators →](04-operators.md)

## 3.1 Who owns a value?

A garbage collector can reclaim unreachable objects at runtime. Manual allocation puts responsibility for release on the programmer, with risks such as double frees and use after free. Ownership tracks responsibility during compilation.

1. An owned value has one owner at a time.
2. Assignment and passing by value normally transfer ownership. A `Copy` value can instead be duplicated.
3. A droppable value is cleaned up when its owner leaves scope.

```rust
let v1: Vec<u8> = Vec::new();
let v2 = v1; // Ownership moves to v2.
// Using v1 again would be a compile-time error.
```

The allocation stays where it was. The name authorized to use it changes. Try reading `v1` after the assignment and identify the move that invalidated it.

## 3.2 Borrow without taking ownership

A reference gives temporary access. Several readers may share a value, or one writer may have exclusive access.

### Shared access with `&T`

Pass `&x` to a reader. The slice remains with its owner. The precondition below establishes that element zero exists.

```rust
fn first_elem(slice: &[u8]) -> u8
    requires { 0 < length slice.now }
{
    slice[0]
}
```

### Exclusive access with `&mut T`

Declare the binding with `let mut` and pass `&mut x`. Other accesses that conflict with this borrow are forbidden while it is active.

```rust
fn increment(n: &mut u8)
    requires { n.old < 255 }
    ensures { n.new ≡ n.old + 1 }
{
    *n = *n + 1; // Dereference n to access its value.
}
```

Why require the old value to be less than 255? The update must fit in a byte. Exclusive access also lets the proof relate the new value to the old one without another writer changing it between the read and the write.

## 3.3 Linear, droppable and copyable values

| Kind | What happens at scope exit? | Assignment |
| --- | --- | --- |
| Linear, the pure Rattle default | An unused value is an error. Consume it exactly once. | Move |
| `Drop` | Automatic destruction, possibly with custom cleanup | Move unless copyable |
| `Copy` | No cleanup needed | Copy |

A transaction token can require an explicit commit or rollback. Ordinary records usually need less discipline.

### Give a record ordinary cleanup

```rust
#[derive(Drop)]
struct Pause {
    is_over: bool,
}
```

Derived bounds can require generic parameters to implement `Drop`. Check those bounds even if a parameter only appears in a marker.

### Discard a generic argument

An unconstrained `T` might be linear. The bound below gives the function permission to let the argument go out of scope.

```rust
fn ignore<T: Drop>(x: T) {}
```

### Consume a linear record

Destructuring moves the responsibility to its fields. Each linear field must then be consumed.

```rust
let MyLinear { a, b } = val;
```

For an enum, account for the fields in every match arm, including paths claimed to be unreachable. A `for` loop may have to drop its iterator when it exits. With linear elements, use explicit iteration and account for any remaining values.

### Implement cleanup

A custom `fn drop(&mut self)` runs before the fields are destroyed. This requires droppable fields. A linear field cannot be silently discarded by the enclosing destructor. Linearity alone cannot rule out every leak, for example through reference cycles or storage that persists for the life of the process.

## 3.4 Two proof-aware standard types

### `std::slot::Slot<T>`

A slot uses space for a value without a separate occupancy tag. Its mathematical model records absence or presence, like an option. Before reading or removing an element, establish that the slot is full. Follow the preconditions on `put`, `get`, `get_mut`, `take` and `clear`. Chapter 5 uses a full-prefix invariant to justify access in a fixed-capacity stack.

### `std::cell::Seen<T>`

A countdown needs a current value at runtime. Only its proof needs the starting value. Capture a snapshot with `let before = Seen::of(&x);`. The snapshot takes zero runtime bytes.

```rust
#[derive(Drop)]
pub struct Countdown {
    start: Seen<u32>,
    left: u32,
    ghost within: { left ≤ start.1 },
}
```

The invariant compares `left` with the recorded start. Every update has to preserve that inequality.

**Checkpoint.** Explain why the reader needs a nonempty slice, why the writer needs a bound on the old value and why an unused generic parameter needs a destruction bound.

---

[← Syntax from the ground up](02-syntax.md) · [Course index](README.md) · [Proof obligations for operators →](04-operators.md)
