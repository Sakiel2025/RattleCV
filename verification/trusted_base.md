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
