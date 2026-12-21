# Coordinate quantization and tracking

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](tracking.md) · [Project home](../README.md)

## Paired experiment

The SoccerNet MOT test sample comprises 49 sequences of 750 consecutive frames, or 36,750 frames and 5,232,408 candidates. The two-class YOLOv8m model used RGB images resized to 960 × 544, CUDA FP32 and batches of eight. We retained pre-NMS candidates with maximum class confidence ≥ 0.25, mapped boxes back to source resolution, clipped them and discarded empty boxes. See the [weight digest, sequence list and full results](results/tracking.json).

All variants share candidates, classes, u16 scores rounded to nearest with ties to even, stable descending ranking and same-class suppression at strict IoU > 3/10. Only the NMS coordinate representation changes. The tracker reads the original coordinates of selected boxes. A single change in the ordered index list counts as a different frame.

| NMS coordinates | Changed frames | Kept boxes | HOTA | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP64 cross products | 0 | 535966 | 50.455988 | 81.653255 | 52.263626 |
| Whole pixels | 1119 | 536022 | 50.475365 | 81.662466 | 52.281502 |
| 1/32 pixel | 33 | 535970 | 50.456101 | 81.653963 | 52.263618 |
| 1/32 pixel with adaptive refinement | 0 | 535966 | 50.455988 | 81.653255 | 52.263626 |

Adaptive NMS visited 41,284,030 pairs and refined 1,899 (0.00460%). FP64 serves as the experimental baseline. See the [independent rational tests](../python/test_adaptive.py). The [grid cross-check](check_grid.py) matched the Rattle executable on every frame at 1/32-pixel resolution. In the whole-pixel control a zero-area intersection does not suppress. The adaptive algorithm and tracker run in Python.

For each adjacent pair of frames, allow same-class matches with IoU ≥ 0.3. Hungarian assignment maximizes the sum of eligible IoUs. Unmatched detections get fresh IDs, with no gap recovery. Convert MOT xywh coordinates directly to xyxy. Retain annotations with column seven equal to one and pool classes for evaluation. TrackEval aggregates with `combine_sequences`. We average HOTA across thresholds and multiply all metrics by 100. When all indices match for an entire sequence, we reuse its baseline tracking result.

Whole-pixel rounding increased HOTA by about 0.0194 percentage points here. Changed decisions can move tracking scores in either direction. These development sequences measure numerical sensitivity for this tracker. They do not establish an official ranking or blind-test performance.

## Reproduction

From the repository root set `DATA` to the directory containing the SNMOT sequence folders, `WEIGHTS` to a trusted two-class model and `CACHE` to an empty external directory. Existing files with matching weights and frame counts are reused. Change the cache directory when changing data or extraction code. The recorded environment used Python 3.9, PyTorch 2.6.0+cu124, Ultralytics 8.4.106, OpenCV, NumPy 1.26.4, Numba 0.60.0, SciPy 1.13.1 and TrackEval 1.0.dev1. Supply the dataset and weights separately.

```bash
python benchmarks/extract_sequences.py "$DATA" "$WEIGHTS" "$CACHE"
python benchmarks/tracking.py "$CACHE" "$DATA" tracking-local.json
python benchmarks/check_grid.py "$CACHE"
```

## Persistent native interface

Build `cvpipe` on Linux or WSL. Use the 196 frames from the [earlier experiment](README.en.md). Each path is warmed up, checked for output agreement and timed nine times. See [raw samples](results/worker.json).

```bash
bash native/build.sh
python3 python/test_worker.py -v
python3 benchmarks/native.py ../candidates.json
```

Median totals were 2,580.05 ms for a new process per frame, 28.56 ms for a persistent worker, 24.78 ms for one batch and 6.01 ms for pre-encoded batch input. The persistent worker was about 90 times faster than launching each frame separately on this system, excluding initial worker startup. Batching was faster when all inputs were available. The C library uses ctypes and a Unix socket to exchange little-endian data with a separate Rattle process. The timings include communication and cannot isolate NMS kernel speed.
