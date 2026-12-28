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

Run `python verification/wire_proof.py` or the coverage checker. A restricted Python AST translation checks the input normalization sequence and derives the accepted integer inequalities from the exception guards. It assumes finite ordinary iterables and standard integer coercion. The 288 free bits in the two rectangles and fraction are preserved by little-endian packing and decoding. The handler scan rules out earlier opcode matches, checks the constructor arguments and maps both possible kernel answers to their reply bytes.

The one-shot model includes the terminating zero opcode. A finite state exploration checks every partition into positive reads of 38 bytes (isolated worker request) or 40 bytes (one-shot request). It assumes successful ordered I/O, a clean input buffer at the frame boundary and the intended binary. For the C bridge the checker fixes the reviewed loop structure and extracts the send and receive offset and length expressions. All 78 pairs of counters are examined, including impossible readiness schedules. Positive transfers preserve the prefix, retries leave it unchanged and errors do not imply success. This is a safety result with no liveness guarantee.

Twelve mutations exercise guard bounds, dispatch and field mapping, reply coding, framing, read progress and C buffer slices. The checker trusts Python AST parsing, the restricted source templates, standard packing semantics and the interpreter. It does not prove arbitrary C or Rattle parsing, external name resolution, ctypes implementation semantics, process selection, cleanup failures or the behavior of custom workers. The public contract remains open.

## 7. Constant bindings

The restricted evaluator in `verification/constant_bindings.py` derives the type and value of each literal, follows explicit imports in dependency order, and requires exactly one matching public export. It rejects renamed constants even when their values agree. The version is specified by project metadata so a release candidate must agree with the candidate version. Assumptions include Python import semantics and absence of unrelated import-time side effects. The derivations do not establish consumer behavior. See the ByteTrack contract for the separate rank proof and its assumptions.

## 8. Rectangle geometry

Each axis has four endpoints. Compress ties to the same rank and preserve the two strict lower-to-upper inequalities. This gives 13 orders per axis. Each consecutive gap has arbitrary positive length. Half-open cells are disjoint and their areas are formal monomials in the two gap lengths. The checker compares the coefficients of each monomial, including negative coefficients, across all 169 order pairs. This gives the geometric meanings of the two AnTT area expressions and proves the union contains the nonempty first rectangle.

For union area U and denominator q, U and q are positive. Multiplication by Uq therefore preserves strict order, so I/U > p/q exactly when U p < I q. This last step uses the ordered-field law. The checker verifies the corresponding strict comparator in the specification and the worst-case integer bounds. The production implementation is connected by the separately audited AnTT return theorem. Three source mutations exercise the specification link, not the AnTT compiler.

## 9. Worker request and response provenance

For a nonempty bytes request and positive reply length, the Python wrapper allocates a fresh bytearray. The restricted AST checker fixes the selected bytes branch, the writable output branch and the lock scope. It checks the address/extent pairs at the call against their separate input and output owners. The names in_arr and out_arr remain bound across the synchronous call. Embedded zero bytes do not truncate the request because the C function receives an explicit length. A closed descriptor raises RuntimeError. A negative return attempts cleanup before raising OSError, so a cleanup exception can take precedence. Seven mutations check wrong pointers, lengths, ABI binding, output ownership, swallowed errors, peer selection and timeout cleanup.

Assumptions include standard CPython ctypes and memoryview behavior, the declared ABI, an initialized worker on an exclusive synchronized socket, no concurrent external mutation and the matching library and executable. The complete initialization and close syntax is checked. OS startup and cleanup success remain external conditions. The separate Linux test runs both routes for each order type at four thresholds using exact rational arithmetic. Its 1,352 concrete calls are regression evidence only.

## 10. Transport selection

The selector checker interprets explicit overrides, package presence and platform guards. It covers eight executable choices and four Linux library choices. Pairing the four Linux executable cases with the four library cases distinguishes external overrides, mixed wheel/checkout pairs and common-source pairs. Even a common-source pair can be stale. Selection does not authenticate the files. A Windows invocation assumes a drive-letter checkout and its corresponding WSL mount. No claim is made about arbitrary replacement binaries or third-party workers.

The full-run auditor requires distinct log lines for selectors, worker provenance, geometry, wire obligations and real Linux calls. These lines establish that the checks ran. They do not promote the public contract automatically.
