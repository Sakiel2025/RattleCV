# Verifying RattleCV

<kbd><strong>🌐 English</strong></kbd> &nbsp; [<kbd>简体中文</kbd>](verification.md) · [Project home](../README.md)

## Environment and reproduction

On AVX2-capable x86-64 Linux, follow the [upstream build instructions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md). Prepare the full source tree, a matching executable at `build/rattle`, GCC and Bazelisk on PATH as `bazel`. RattleCV declares its own Bazel module. The script uses `--override_module` to reference the inner upstream directory. Run from the RattleCV root.

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify.sh
bash scripts/verify.sh --negative
```

`scripts/verify.sh` checks **Contract**, **MIR** (all crate `.theorem` files verified by AnTT) and **x86 bytes** (`cli:cvpipe` and `extra_cli:cvextra` built with `rattle_binary` default `proved = True`, verifying that published static-PIE x86-64 Linux binaries match their `.verdict` outputs byte-for-byte). To also run **x86 model** verification on a Linux ≥ 6.7 x86-64 host with Lean (`elan`/`lake`) installed:

```bash
export RATTLE_ROOT=/path/to/rattle/rattle
bash scripts/verify-x86-model.sh
```

This executes `bazel-bin/cli/cvpipe` and `bazel-bin/extra_cli/cvextra` directly inside upstream `x86-model/x86-run` and asserts byte-for-byte agreement with native execution and exact references (also automated in `.github/workflows/verify.yml`).

Both commands check proofs and run sixteen runtime tests across five suites plus both CLI binaries. The second also checks nineteen deliberate errors, so it suffices by itself. Mutations are confined to temporary packages cleaned up on exit. The first build downloads dependencies. Set `JOBS` to change the default parallelism of two. Build outputs can be reused, while runtime test results are never taken from cache.

The recorded environment used Ubuntu 24.04 on WSL2, Bazel 9.3.1 and [Rattle 3237c1496](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56). The [third-party compiler](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496) has extracted SHA-256 `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. It is distributed separately. Read the [upstream trust model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) before interpreting a successful build.

## Geometry and NMS contracts

1. `Rect::try_new` accepts strictly ordered u16 endpoints, preserving all four coordinates. Intervals are half-open.
2. `area` and `intersection` use u64. Intersection is bounded by each area. Merely touching edges give zero.
3. `ratio` returns unreduced intersection and union areas with a positive denominator. `above` compares cross products, returning false at equality. The caller supplies u16 values with 0 ≤ p ≤ q and q > 0.
4. `nms` takes equally long detection and mask slices. Class IDs and scores are u16. Scores must be nonincreasing, with earlier positions winning ties. On invalid order the function returns false and the partially written mask must be discarded. On success read the true positions in input order.

## Reading the proof

The [decision specification](../rattlecv/specs/Lib.antt) rules out a conflict with any earlier kept box for a retained candidate. For each suppressed candidate it requires an earlier kept same-class witness above the threshold. The first condition alone would allow an empty output for every input.

The [loop invariants](../rattlecv/proofs/Invariants.antt) use `Clear` for the inner scan and `Prefix` for completed decisions. Their decreasing measures are i−j and n−i. The [extension lemma](../rattlecv/proofs/Lib.antt) preserves earlier decisions when a new one is written. The return flag characterizes valid score order.

Consider same-class boxes with identical vertical spans, horizontal intervals [0,4), [2,6), [4,8) and scores 9, 8, 7. At threshold 1/4 the first box suppresses the second. The second can no longer suppress the third. The [runtime tests](../rattlecv/src/tests.rt) expect `[true, false, true]`.

## Ranking and filtering

The [ranking library](../sort/src/lib.rt) stably sorts original indices and finds the prefix scoring at least the minimum. With a uniform cutoff this agrees with filtering first. The implementation sorts low-scoring boxes too and has quadratic worst-case cost.

[Sorted](../sort/specs/Lib.antt) requires valid indices, strictly ordered score/index pairs and coverage of every input index. The strict ordering excludes duplicates. During insertion, [Gap](../sort/proofs/Invariants.antt) describes the hole and shifted elements. The [finish lemma](../sort/proofs/Lib.antt) fills the hole and restores ordering and coverage. The outer measure counts remaining elements and the inner one tracks the hole's index. `Split` constrains both sides of the cutoff.

The [pipeline implementation](../pipeline/src/lib.rt) establishes the [Output theorem](../pipeline/specs/Lib.antt). `Scores` relates scores to input records. `Sorted` and `Split` identify the eligible prefix. `Gather` preserves complete records through reordering. `Ordered` supplies the NMS ordering condition. `Prefix` accounts for every decision. The invariant of `compact` equates the emitted indices with `emit` on the scanned prefix. The CLI calls this function. Serialization, process communication, floating-point conversion and adaptive Python logic lie outside this theorem.

## Invocation and limits

Run `python python/test_pipeline.py -v` with PyTorch and torchvision. The basic batch API uses only the standard library. Windows defaults to Ubuntu-24.04 via WSL. Override `RATTLECV_WSL` or set `RATTLECV_BIN` to a Linux executable path. Linux defaults to `bazel-bin/cli/cvpipe`. To build only that target use `bazel build --override_module=rattle="$RATTLE_ROOT" //cli:cvpipe`.

Each frame holds up to 65,535 candidates. Invalid fields, degenerate boxes and invalid thresholds are rejected. Large batches split at 65,535 frames. A persistent worker accepts consecutive batches. The little-endian u16 stream starts with a frame count. Each frame contains count, minimum, p and q, then rows of x1, y1, x2, y2, class and score. Each output frame ends with sentinel 65,535 after the ordered indices. Choose a quantization rule before using floating coordinates.

## Extended verified crates (metrics, vision, tracker)

- [metrics](../metrics/src/lib.rt) and [specs](../metrics/specs/Lib.antt): verifies `enclosing_area`, exact `u128` equations for `giou_shifted_ratio` / `giou_above`, overflow-free `diou_above`, monotone linear `soft_nms_decay` / `soft_nms_score` and the `adaptive_classify` conservative `[L, H]` three-way interval classifier.
- [vision](../vision/src/lib.rt): verifies `nearest_index`, `resize_nearest_gray`, `bilinear_q8`, whole-image `resize_bilinear_gray`, BT.601 `rgb_to_gray_pixel` / `rgb_to_gray_image`, `clip_rect`, `letterbox_unmap_rect`, whole-image `box_blur_3x3_image` and `conv3x3_image_i32`, `mat_transpose_u16`, `mat_mul_u16`, `project_pinhole` (`z > 0`) and `dot3_i32` / `cross3_i32`.
- [tracker](../tracker/src/lib.rt) and [specs](../tracker/specs/Lib.antt): verifies `associate_greedy` for `Sound`, `Unique` (one-to-one injectivity) and `#[total]` termination, plus the fixed-point constant-velocity Kalman filter `Kalman1D` / `KalmanBox` (bounded gain `≤ 65536`, positive variance invariant, non-decreasing predict variance and non-increasing update variance).
- [extra_cli](../extra_cli/src/main.rt) and [rattlecv_extra.py](../python/rattlecv_extra.py): expose these verified kernels to Python over a binary stream, tested against exact `Fraction` references in [test_extra.py](../python/test_extra.py).

## Negative controls

The [verification script](../scripts/verify.sh) checks the build exit code and intended diagnostic for zero width, wrong area, subtraction underflow, inclusive IoU comparison, ignored class, rejected ties, stalled loops, inverted masks, unstable sorting, exclusion at the score cutoff, replacing an output index by zero, inclusive GIoU comparison, missing Soft-NMS decay, dropped bilinear weight, wrong RGB-to-gray weight, duplicate track assignment and growing Kalman update variance. Diagnostic wording depends on the toolchain. These checks make no claim about detector accuracy, floating-point error or speed.

## Resize proof boundary

Each grayscale plane is row-major with dimensions in 1..4096. For destination index i and lengths S and D, nearest samples floor(iS/D). Bilinear computes t = floor(256iS/D), takes floor(t/256) and its successor clamped at S−1, and weights the latter by t mod 256. The kernel adds 32768 and divides by 65536 once after combining both axes. This origin differs from the half-pixel convention of OpenCV INTER_LINEAR.

[Pixels](../vision/specs/Lib.antt) quantifies over every coordinate in the written prefix. The [loop invariants](../vision/proofs/Invariants.antt) track this prefix. The [inductive proof](../vision/proofs/Lib.antt) preserves earlier pixels while extending it by one correct value, covering the full output at loop exit. Negative controls substitute the first source pixel for nearest and swap the two upper neighbors for bilinear.

Python splits uint8 HW or HWC images into planes and sends one cvextra operation per plane (7 or 8). The proof excludes channel packing, process I/O and the NumPy adapters. After building, run python3 python/test_resize.py and python3 python/test_numpy.py with NumPy installed to check these boundaries.
