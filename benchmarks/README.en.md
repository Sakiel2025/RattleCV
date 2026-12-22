# SoccerNet detection experiments

<kbd><strong>🌐 English</strong></kbd> &nbsp; [<kbd>简体中文</kbd>](README.md) · [Project home](../README.md)

[Full-sequence tracking and streaming latency](tracking.en.md) · [OpenCV CPU NMS benchmark](opencv-cpu.md)

We sampled frames 1, 151, 301 and 451 from each of 49 SoccerNet Tracking test sequences, for 196 frames. A local two-class YOLOv8m model produced pre-NMS detections for people and balls. Images were resized to 960 × 544. We mapped boxes back to the original image, clipped them and retained the highest-scoring class at confidence ≥ 0.05. The sample contained 32,004 person candidates and 703 ball candidates. This study evaluates post-processing consistency without using labels to score the detector.

## Fixed thresholds

Multiply coordinates by 32 and scores by 65,535, then round to nearest with ties to even. The largest coordinate was 1,920, so the grid fit in u16. Of 32,707 candidates, 28,470 met the integer score cutoff of 16,384. Break ties by original index. The PyTorch reference stably sorts first, then runs `torchvision.ops.nms` per class with distinct ranks to remove tie ambiguity. The Python integer reference uses arbitrary-precision cross products.

| IoU threshold | Kept indices | Different frames, grid FP32 | Grid FP64 | Original FP64 coordinates |
| --- | ---: | ---: | ---: | ---: |
| 0.3 | 2899 | 0 | 0 | 1 |
| 0.4 | 2963 | 0 | 0 | 0 |
| 0.5 | 3000 | 0 | 0 | 0 |
| 0.6 | 3046 | 0 | 0 | 0 |
| 0.7 | 3127 | 0 | 0 | 0 |

All five Rattle outputs matched the integer reference exactly. The original-coordinate comparison kept the same integer scores and ranking. In frame 151 of SNMOT-188, IoU for candidates 43 and 39 moved from 0.3002228148 to 0.2995599980, allowing 39 to survive. Two zero-based indices changed membership, 39 and 36. See the [decision trace](results/trace.json).

## Numerical error and threshold stress test

Among 2,202,667 eligible unordered same-class pairs, FP32 `torchvision.ops.box_iou` differed from the double-precision quotient of integer areas on 193,744 pairs. The mean absolute error was 1.3643 × 10⁻⁹ and the maximum was 2.9822 × 10⁻⁷. Greedy NMS visits only a subset of these pairs.

For 193,746 pairs with 0 < I < U, we selected a near-boundary threshold using `Fraction(I,U).limit_denominator(65535)` and ran two-box NMS separately. Rattle matched the integer reference throughout. FP32 differed on 90,607 pairs. These [stress results](results/results.json) include threshold representation effects and deliberately concentrate on borderline decisions. They cannot estimate everyday disagreement rates.

## CPU timings

The system used an i9-14900HX, Windows Python 3.9.4, PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124 with one PyTorch CPU thread. Extraction used an RTX 4060 Laptop GPU and Ultralytics 8.4.106. Timings exclude GPU inference and JSON loading. At threshold 0.5, each path processed 196 frames, warmed up once and ran nine measured repetitions with output checks.

| Path | Median per batch |
| --- | ---: |
| Windows Python to WSL to Rattle, including encoding | 123.53 ms |
| Windows Python to torchvision CPU, including tensor creation, sorting and grouping | 45.31 ms |
| WSL Python to Rattle, including encoding | 34.19 ms |
| WSL pre-encoded input, including startup, pipes, execution and reading output | 7.16 ms |

The [Windows record](results/results.json) and [WSL record](results/native-results.json) share data and packet hashes. Different startup and serialization costs preclude a kernel speed comparison. These measurements cover neither GPU NMS nor live frame latency.

## Reproduction

Build the CLI using the [verification guide](../docs/verification.en.md). Run from the project root with authorized sequences and trusted weights. Extraction requires PyTorch, Ultralytics, NumPy and OpenCV. Differential testing uses PyTorch, torchvision and NumPy. Build the native bridge before the streaming benchmark.

```bash
python benchmarks/extract.py /path/to/test/test /path/to/weights.pt ../candidates.json
python benchmarks/evaluate.py ../candidates.json
python benchmarks/trace.py ../candidates.json
# On Linux or WSL
bash native/build.sh
python3 benchmarks/native.py ../candidates.json
```

Frames, weights and cached candidates are distributed separately. Extraction depends on the exact software and GPU environment. Replay saved candidates to isolate post-processing. The sequences were used in earlier research and are not an independent blind test.
