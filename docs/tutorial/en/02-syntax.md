# Chapter 2. Syntax from the ground up

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../02_从零学基础语法.md) · [Project home](../../../README.md)

[← Rattle and project structure](01-project.md) · [Course index](README.md) · [Ownership, borrowing and linear types →](03-ownership.md)

## 2.1 Bind values

Read this example as the contents of `src/main.rt`.

```rust
#[unconfined]
fn main() {
    let x: u8 = 10;
    let mut y: u8 = 20;
    y = y + 5;
    println!("x = {}, y = {}", x, y);
}
```

A `let` binding is immutable unless declared with `mut`. The annotation in `x: u8` specifies an unsigned eight-bit integer. Types can often be inferred. A semicolon ends a statement. A final expression without one supplies the block's value. Printing performs I/O, which explains `#[unconfined]` on the entry point.

## 2.2 Choose a representation

| Width | Unsigned | Signed |
| --- | --- | --- |
| 8 bits | `u8` (0–255) | `i8` (−128–127) |
| 16 bits | `u16` | `i16` |
| 32 bits | `u32` | `i32` |
| 64 bits | `u64` | `i64` |
| Pointer width | `usize` for lengths and indices | `isize` |

An unsigned n-bit value ranges from 0 through 2ⁿ−1. A signed one ranges from −2ⁿ⁻¹ through 2ⁿ⁻¹−1. Without a target restriction, proofs may need to cover both 32-bit and 64-bit pointer widths. `#![targets("x86_64-linux")]` fixes the latter.

Use `bool` for truth values, `f32` and `f64` for floating point, and `()` when there is no useful return value. Ordinary floating-point operations have proof obligations concerning NaN.

A tuple groups values of potentially different types. Read them by position or destructure them.

```rust
let pair: (u16, u16) = (10, 20);
let first = pair.0;  // 10
let second = pair.1; // 20
```

An array stores a fixed number of elements of one type. Indexing starts at zero.

```rust
let scores: [u8; 3] = [90, 85, 100];
let first = scores[0];
```

A `Vec<T>` can grow. A shared slice `&[T]` lets a function inspect contiguous elements of either an array or a vector without taking ownership.

## 2.3 Functions return expressions

```rust
pub fn max(x: u8, y: u8) -> u8 {
    if x < y { y } else { x }
}
```

`pub` exposes a function. Each parameter has a name and type, and `->` introduces the return type. Both branches yield a value of that type. Adding a semicolon after the final expression would discard it. Use `return` when you need an early exit.

## 2.4 Branch, repeat and match

An `if` condition must be a Boolean. An `if` used as a value needs a compatible alternative.

```rust
if x > 10 {
    // ...
} else if x == 10 {
    // ...
} else {
    // ...
}
```

`loop` repeats until control leaves it, `while` checks a condition before each pass and `for` consumes an iterator. Use `break` to exit and `continue` to skip to the next iteration.

```rust
let mut count: usize = 0;
for &x in readings {
    if x > limit {
        count += 1;
    }
}
```

Here `&x` extracts a copy of the element from a shared reference. Chapter 7 shows how to justify the increment.

A `match` handles every possible variant. A pattern can bind the value carried by a variant.

```rust
match opt {
    Some(val) => val,
    None => 0,
}
```

## 2.5 Define data and behavior

A structure gives names to fields. The derive attribute allows ordinary cleanup.

```rust
#[derive(Drop)]
pub struct Rect {
    pub x1: u16,
    pub y1: u16,
    pub x2: u16,
    pub y2: u16,
}
```

Construct a value by naming its fields and read them with a dot.

```rust
let r = Rect { x1: 0, y1: 0, x2: 10, y2: 20 };
let left = r.x1;
```

An enumeration represents alternatives. These sketches explain two standard types. Use `Option<T>` for presence or absence.

```rust
enum Option<T> {
    Some(T),
    None,
}
```

Use `Result<T, E>` when the caller needs the reason for failure.

```rust
enum Result<T, E> {
    Ok(T),
    Err(E),
}
```

An `impl` block groups operations on a type. A constructor has no receiver. A method can read `&self`, change `&mut self` or consume `self`.

```rust
impl Rect {
    // Call the associated function as Rect::new(...).
    pub fn new(x1: u16, y1: u16, x2: u16, y2: u16) -> Rect {
        Rect { x1, y1, x2, y2 }
    }

    // Call r.width() with a shared borrow of r.
    pub fn width(&self) -> u16 {
        self.x2 - self.x1
    }
}
```

The width expression needs an ordering guarantee for the endpoints. Chapter 8 adds one to the type.

## 2.6 Generics and traits

A type parameter lets a single definition describe stacks of different element types.

```rust
pub struct Stack<T> {
    // Elements may have any type T.
}
```

Rattle can share generic code across instantiations. A trait specifies behavior that different types can implement.

```rust
pub trait Score {
    fn score(&self) -> u8;
}

impl Score for Card {
    fn score(&self) -> u8 {
        self.rank
    }
}
```

A bound such as `T: Score` permits calls to the trait's methods. Implementations of traits such as `PartialEq` and `Ord` have mathematical laws to satisfy. Named implementations such as `impl Ord for Point as ByX` allow distinct orderings for a type.

**Checkpoint.** Choose a type for a variable-length list of boxes, a read-only view of that list and a constructor that can reject invalid endpoints.

---

[← Rattle and project structure](01-project.md) · [Course index](README.md) · [Ownership, borrowing and linear types →](03-ownership.md)
