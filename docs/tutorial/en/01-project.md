# Chapter 1. Rattle and project structure

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](../01_初识Rattle与工程结构.md) · [Project home](../../../README.md)

[Course index](README.md) · [Syntax from the ground up →](02-syntax.md)

## 1.1 What does Rattle check?

Imagine testing a rectangle function on ten pairs. An eleventh pair has touching edges, or a coordinate is so large that an intermediate product overflows. How can we say something about every valid pair?

Rattle combines Rust-like systems programming with mathematical contracts. A caller establishes a function's `requires` clause. The implementation must establish its `ensures` clause. The compiler generates obligations for operations such as integer addition and array indexing. AnTT checks proofs of those obligations.

The verified backend connects the program to an x86-64 execution model. The scope of a guarantee depends on the contract, build settings and trusted components. Treat this revision as a research preview. Chapter 7 explains what still needs testing.

## 1.2 Choose a dialect

| Feature | Rust dialect | Pure Rattle |
| --- | --- | --- |
| Selection | `.rs` or `#![dialect(Rust)]` in `.rt` | Default in `.rt` |
| Bounds and overflow | Runtime checks can panic | Ordinary operations require static proofs |
| Floating point | NaN allowed | Prove ordinary results exclude NaN |
| User types | Droppable by default | Linear by default |
| Contracts | Available in dialect-marked `.rt` files only | Available in source |
| Guarantees | Memory safety still permits panic, divergence and wrong answers | Specify behavior and prove stronger properties, including termination |

The dialects can call each other. Start with a working interface and move a critical calculation into pure Rattle. The remaining chapters use pure Rattle.

## 1.3 Read a crate

A crate is a build unit. A library exposes `src/lib.rt`. A binary starts at `src/main.rt`.

```text
my_crate/
├── BUILD.bazel       # Build rule and dependencies
├── src/              # Executable code and contracts
│   └── lib.rt        # Library entry point, or main.rt for a binary
├── specs/            # Mathematical definitions in AnTT
│   └── Lib.antt
├── proofs/           # Proofs checked by AnTT
│   ├── Lib.antt      # Proofs for individual functions
│   └── Invariants.antt # Optional invariants and termination measures
└── lemmas/           # Optional reusable lemmas
```

When evaluating a dependency, read its public contracts in `src/`, follow their definitions in `specs/` and inspect the build rule for disabled checks or extra axioms. This tells you what the checked proof establishes without having to reconstruct every proof step.

## 1.4 Define a Bazel target

A binary uses the following rule.

```python
load("@rattle//bazel:rules.bzl", "rattle_binary")

rattle_binary(
    name = "program",
    deps = ["@rattle//library/std"],
)
```

A reusable library uses a different rule.

```python
load("@rattle//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "geometry",
    deps = ["@rattle//library/std"],
)
```

1. The target name supplies the crate name in source and proof namespaces.
2. Keep binary and library targets in separate directories. The default file patterns collect the crate's sources and proofs together.
3. An external repository can depend on Rattle through `MODULE.bazel` and `.bazelrc`. RattleCV uses this layout.
4. Review optional attributes. `o3 = True` enables verified optimizations. `proved = False` disables proof checking. The `axioms` list permits explicit assumptions such as `Prim.Axiom.lem`. Review every addition.

## 1.5 Build and verify

With the toolchain available on x86-64 Linux or WSL, use the target labels for your own crate.

```bash
# Build, verify and run a binary
bazel run //my_pkg:program

# Check the crate and run its tests
bazel test //my_pkg:my_lib_test

# Recheck a selected function during development
bazel run //my_pkg:my_lib.dev -- --only my_func_prefix
```

Successful checks can be quiet. Inspect the exit status and any reported axioms. An old file in `bazel-bin/` can survive a failed build.

**Checkpoint.** Locate the program, its mathematical specification, the proof and the build rule. Which file tells you whether proof checking was enabled?

Further reading · [Outside](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside)

---

[Course index](README.md) · [Syntax from the ground up →](02-syntax.md)
