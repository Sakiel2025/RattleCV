# RattleCV Trusted Computing Base (TCB) & Verification Boundary

This document explicitly records what is inside vs. outside the formal proof boundary so coverage claims never overstate guarantees.

## 1. Formally Checked Components
- **Rattle & AnTT Proof Obligations**: All `rattle_library` and `rattle_binary` targets (`//rattlecv`, `//sort`, `//pipeline`, `//metrics`, `//vision`, `//tracker`, `//cli:cvpipe`, `//extra_cli:cvextra`, `//gui_cli:cvgui`) are built with `proved = True` against pinned Rattle commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`.
- **MIR & x86-64 Verdict Artifacts**: `scripts/verify.sh` verifies non-empty `.typing` artifacts for all 6 libraries and executable static-PIE x86-64 ELFs matching `.verdict` files with no `.unproved` markers.
- **Negative Controls**: `scripts/verify.sh --negative` mutates production `.rt` kernels and requires Bazel/AnTT to fail on the targeted proof obligation (never syntax/dependency errors).

## 2. Trusted Computing Base (Assumed Sound)
1. Upstream Rattle compiler, MIR verifier, AnTT type checker, and x86-64 code generator (`3237c1496`).
2. Bazel build system, Linux x86-64 kernel, glibc (`>= 2.28`), and CPU AVX2 hardware execution.
3. `x86-run` reference model (used for bounded execution equivalence checks in `scripts/verify-x86-model.sh`, tracked separately as L5 spot-check evidence, not universal machine-code refinement).

## 3. Outside the Current Rattle/AnTT Proof Boundary (Tracked as Public-API Gaps)
- **Python bindings & wrappers** (`python/rattlecv/*.py`, `python/native_worker.py`, `python/adaptive.py`): parameter validation, NumPy array layout conversions, opcode packing/unpacking, and multi-op orchestration.
- **C IPC / SHM transport** (`native/bridge.c` / `librcv.so`): Unix `socketpair`, `memfd` shared memory, and `poll()` streaming.
- **OS / Browser / Terminal I/O**: filesystem I/O, GUI HTTP/WebSocket transport, and terminal preview rendering.

Therefore, `verification/coverage.json` strictly separates:
- **`kernel_L4`**: Complete functional correctness proved in Rattle/AnTT for the production kernel.
- **`public_complete`**: End-to-end public Python API contract verified (including bindings, IPC framing, and error behavior).
## 4. Reproducing the public refinement gap

Run this from the checkout with PYTHONPATH=python. No binary is required.

```python
import rattlecv as cv

class IncorrectWorker:
    def exchange(self, payload, size):
        return bytes([1])

r = (0, 0, 1, 1)
assert cv.rect32_iou_above(r, r, 1, 1, worker=IncorrectWorker()) is True
```

The exact mathematical answer is false. A well-formed reply can still encode the wrong answer. This example supplies a deliberately incorrect transport. It shows why a theorem quantified over arbitrary workers is false. It does not demonstrate a defect in the shipped worker.

For op 42 the Python preconditions now reject invalid shapes, coordinates and fractions before transport. Both paths require a single 0 or 1 byte. The tests check one independent 38-byte frame and malformed responses. The production CLI still reads the words inside an unconfined handle function in extra_cli/src/main.rt. Neither the Python call nor that dispatch is part of the Rect32 return theorem.

A public proof needs a relation between each valid input tuple and its little-endian byte frame, a checked decoder and dispatch theorem, and a correspondence between responses and Python values or exceptions. Prove the relation for the shipped worker and the subprocess path. State the same relation as an explicit precondition for third-party workers. Do not count the conditional result for a custom worker as a proof of the shipped transports.

## 5. Evidence recorded on the verification branch

- [Full run 121](https://github.com/Sakiel2025/RattleCV/actions/runs/52063491709) checked the grid decision and six ByteTrack cases. The audited kernel evidence covers 49 controls.
- [Full run 122](https://github.com/Sakiel2025/RattleCV/actions/runs/52066552212) checked the class inventory and coverage checker. The [inventory](class_inventory.json) enumerates project methods and declared fields. Built-in runtime methods and dynamically assigned instance attributes are outside this inventory.
- [Incremental run 123](https://github.com/Sakiel2025/RattleCV/actions/runs/52067191156) checked both op 42 wire tests. Negative controls and the x86 model were skipped for the Python-only change.

## 6. Symbolic frame lemma for op 42

Run `python verification/wire_proof.py`. The coverage check invokes the same proof on every CI run that checks the inventory. The checker models a validated pair of four-coordinate u32 tuples and two u16 integers at the pack statement. It represents each input bit by its own variable and uses the little-endian pack and word rules to normalize the CLI constructor arguments. The equality check on the 288 free bits proves field preservation for every input in this domain. It also checks the literal opcode and the mapping of the two possible kernel Booleans. Three in-memory negative controls target coordinate order, fraction order and response coding.

The checker trusts Python AST parsing, its restricted translation of the CLI fragment, standard pack semantics and the interpreter. It assumes that the op 42 block is reached with the frame unchanged and that the returned byte is delivered unchanged. It does not verify name resolution, the input validation prefix, the surrounding dispatch, I/O, failures or worker behavior. The result is conditional and contributes zero public-complete symbols.

## 7. Constant bindings

The restricted evaluator in `verification/constant_bindings.py` derives the type and value of each literal, follows explicit imports in dependency order, and requires exactly one matching public export. It rejects renamed constants even when their values agree. The version is specified by project metadata so a release candidate must agree with the candidate version. Assumptions include Python import semantics and absence of unrelated import-time side effects. The derivations do not establish consumer behavior. See the ByteTrack contract for the separate rank proof and its assumptions.
