"""Single-threaded Linux CPU replay. See opencv-cpu.md for timing boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
from time import perf_counter_ns

import cv2
import numpy as np
import rattlecv as rcv

MINIMUM = 16384


def synthetic():
    """A small reproducible public fixture with clustered, multi-class detections."""
    rng = np.random.default_rng(3237)
    for n in (32, 160, 512):
        for _ in range(16):
            origin = rng.integers(50, 850, (n // 8, 2)).repeat(8, axis=0)
            xy = origin + rng.integers(-10, 11, (n, 2))
            wh = rng.integers(50, 120, (n, 2))
            yield (np.column_stack((xy, xy + wh)).astype(np.uint16),
                   rng.integers(0, 65536, n, dtype=np.uint16),
                   rng.integers(0, 2, n, dtype=np.uint16))


def from_json(raw):
    for frame in json.loads(raw)["frames"]:
        boxes = np.rint(np.asarray(frame["boxes"]).reshape(-1, 4) * 32)
        scores = np.rint(np.asarray(frame["scores"]) * 65535)
        labels = np.asarray(frame["labels"])
        arrays = (boxes, scores, labels)
        if any(not np.all((0 <= a) & (a <= 65535) & (a == np.floor(a))) for a in arrays):
            raise ValueError("expected u16 grid values")
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError("misaligned candidate arrays")
        yield tuple(a.astype(np.uint16) for a in arrays)


def xywh_arrays(boxes, scores, labels):
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    return xywh, scores, labels


def for_opencv(*args):
    xywh, scores, labels = xywh_arrays(*args)
    return xywh.tolist(), scores.tolist(), labels.tolist()


def opencv(boxes, scores, labels):
    # OpenCV keeps score > threshold. Integer scores are exact in float32.
    return cv2.dnn.NMSBoxesBatched(boxes, scores, labels, MINIMUM - 1, 0.5)


def measure(methods, expected, rounds, warmup=5):
    samples = {name: [] for name in methods}
    names = list(methods)
    for repeat in range(rounds + warmup):
        # Rotate the first method across warmup and formal rounds.
        start = repeat % len(names)
        for name in names[start:] + names[:start]:
            fn = methods[name]
            before = perf_counter_ns()
            result = fn()
            elapsed = (perf_counter_ns() - before) / 1e6
            if len(result) != len(expected):
                raise RuntimeError(f"{name}: missing frames")
            for i, (actual, wanted) in enumerate(zip(result, expected)):
                if list(actual) != wanted:
                    raise RuntimeError(f"{name}: ordered indices differ at frame {i}")
            if repeat >= warmup:
                samples[name].append(elapsed)
    out = {}
    for name, times in samples.items():
        arr = np.asarray(times, dtype=np.float64)
        out[name] = dict(
            median_ms=float(np.median(arr)),
            p10_ms=float(np.percentile(arr, 10)),
            p90_ms=float(np.percentile(arr, 90)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
            samples_ms=times,
        )
    return out


def benchmark(path, rounds, warmup=5):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    # Equal scores, equality at IoU 0.5, same/cross-class duplicates and cutoff.
    probe = (np.array([[0, 0, 3, 4], [1, 0, 4, 4], [0, 0, 3, 4],
                       [0, 0, 3, 4], [7, 7, 11, 11]], dtype=np.uint16),
             np.array([MINIMUM] * 4 + [MINIMUM - 1], dtype=np.uint16),
             np.array([0, 0, 0, 1, 0], dtype=np.uint16))
    for result in (opencv(*xywh_arrays(*probe)), opencv(*for_opencv(*probe)),
                   rcv.nms(*probe, minimum=MINIMUM, p=1, q=2)):
        if list(result) != [0, 1, 3]:
            raise RuntimeError("incompatible score, tie, class or IoU handling")
    raw = path.read_bytes() if path else None
    inputs = list(from_json(raw) if path else synthetic())
    if not inputs:
        raise ValueError("empty replay")
    frames = [rcv.Frame(np.column_stack((b, c, s)).tolist(), MINIMUM, 1, 2)
              for b, s, c in inputs]
    expected = rcv.run_batch(frames)
    packet_hash = hashlib.sha256(rcv.encode(frames)).hexdigest()
    arrays = [xywh_arrays(*a) for a in inputs]
    formatted = [for_opencv(*a) for a in inputs]
    with rcv.Worker() as worker:
        methods = {
            "opencv_arrays_xyxy": lambda: [opencv(*xywh_arrays(*a)) for a in inputs],
            "opencv_arrays_xywh": lambda: [opencv(*a) for a in arrays],
            "opencv_lists_xyxy": lambda: [opencv(*for_opencv(*a)) for a in inputs],
            "opencv_lists_xywh": lambda: [opencv(*a) for a in formatted],
            "worker_rows": lambda: [worker.detect(f) for f in frames],
            "worker_numpy": lambda: [rcv.nms(*a, minimum=MINIMUM, p=1, q=2,
                                             worker=worker) for a in inputs],
            "oneshot_numpy": lambda: [rcv.nms(*a, minimum=MINIMUM, p=1, q=2)
                                       for a in inputs],
        }
        results = measure(methods, expected, rounds, warmup=warmup)
    model = next(line.split(":", 1)[1].strip() for line in
                 Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    return dict(cpu=model, affinity=sorted(os.sched_getaffinity(0)), os=platform.release(),
                python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                opencv_threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL(),
                cvpipe_sha256=hashlib.sha256(Path(rcv.command()[0]).read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(raw).hexdigest() if path else "synthetic-3237",
                packet_sha256=packet_hash, frames=len(inputs),
                candidates=sum(len(f.rows) for f in frames),
                minimum=MINIMUM, iou="1/2", kept=sum(map(len, expected)),
                ordered_index_mismatches=0, rounds=rounds, timings=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, help="extract.py JSON, default synthetic")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 1:
        parser.error("rounds and warmup must be positive")
    print(json.dumps(benchmark(args.data, args.rounds, args.warmup), indent=2))
