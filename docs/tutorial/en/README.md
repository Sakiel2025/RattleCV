# Learn Rattle from scratch

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../README.md) · [Project home](../../../README.md)

This course assumes no prior Rust or formal verification experience. Read Chapters 1–3 to learn the language, then work through Chapters 4–7 to understand what the checker asks you to prove. Chapter 8 connects the examples to computer vision.

| Chapter | Topic | What you will learn |
| --- | --- | --- |
| 1 | [Rattle and project structure](01-project.md) | Dialects, crates, Bazel targets and build checks |
| 2 | [Syntax from the ground up](02-syntax.md) | Bindings, data types, control flow, generics and traits |
| 3 | [Ownership, borrowing and linear types](03-ownership.md) | Moves, exclusive access, Drop, Copy, Slot and Seen |
| 4 | [Proof obligations for operators](04-operators.md) | Overflow, indexing, conversions, shifts and NaN |
| 5 | [Contracts and type invariants](05-contracts.md) | Preconditions, postconditions, borrow states and models |
| 6 | [AnTT for Rattle programmers](06-antt.md) | Unicode notation, specifications, generated goals and tactics |
| 7 | [Loop invariants, manual proofs and trust](07-loops.md) | A counting loop, termination, separation logic and the trust model |
| 8 | [From maximum to exact rectangle IoU](08-geometry.md) | A four-file example, area bounds, intersection and threshold tests |

## How to work through the examples

Keep the program, contract and proof open together. Predict which inputs might cause a failure before reading the proof. Some snippets illustrate syntax or deliberately violate a contract. They are not all standalone programs. For the tested build, follow the [verification guide](../../verification.en.md).

## Reference material

The examples follow [upstream Rattle at revision 3237c1496](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).

[Guide](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md) · [Language reference](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md) · [Manual proofs](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md) · [Macros](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/MACROS.md) · [Trust model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) · [AnTT primer](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/docs/primer.md) · [External Bazel module](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside)
