"""Measure Python-to-image latency. Run on one CPU with taskset."""
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

import rattlecv
from rattlecv._extra import _cmd


def q8_reference(image, size):
    """Independent separable uint32 reference with one final rounding."""
    def axis(n, m):
        lo, rem = np.divmod(np.arange(m, dtype=np.int64) * n, m)
        return lo, np.minimum(lo + 1, n - 1), (rem * 256 // m).astype(np.uint32)

    x, u, fx = axis(image.shape[1], size[0])
    y, v, fy = axis(image.shape[0], size[1])
    if image.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    fy = fy[:, None]
    h = image[:, x] * (256-fx) + image[:, u] * fx
    return ((h[y] * (256-fy) + h[v] * fy + 32768) >> 16).astype(np.uint8)


def measure(image, size):
    calls = {
        "nearest": lambda: rattlecv.resize(image, size, "nearest"),
        "cv_nearest": lambda: cv2.resize(image, size, interpolation=cv2.INTER_NEAREST),
        "bilinear": lambda: rattlecv.resize(image, size),
        "cv_linear": lambda: cv2.resize(image, size, interpolation=cv2.INTER_LINEAR),
    }
    # Warm up all paths. OpenCV linear uses a different coordinate convention.
    results = {name: fn() for name, fn in calls.items()}
    np.testing.assert_array_equal(results["bilinear"], q8_reference(image, size))
    np.testing.assert_array_equal(results["nearest"], results["cv_nearest"])
    samples = {name: [] for name in calls}
    names = list(calls)
    for repeat in range(12):
        first = repeat % len(names)
        for name in names[first:] + names[:first]:
            fn = calls[name]
            t = perf_counter_ns()
            out = fn()
            elapsed = (perf_counter_ns()-t) / 1e6
            samples[name].append(elapsed)
            np.testing.assert_array_equal(out, results[name])
            del out
    return dict(shape=image.shape, dsize=size,
                median_ms={k: median(v) for k, v in samples.items()}, samples_ms=samples,
                linear_different_bytes=int(np.count_nonzero(results["bilinear"] != results["cv_linear"])))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rng = np.random.default_rng(3237)
    cases = [((240, 320), (640, 480)), ((720, 1280, 3), (640, 360)),
             ((1080, 1920, 3), (640, 640))]
    print(json.dumps(dict(
        platform=platform.release(), affinity=sorted(os.sched_getaffinity(0)),
        python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
        threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL(),
        binary_sha256=hashlib.sha256(Path(_cmd()[0]).read_bytes()).hexdigest(),
        results=[measure(rng.integers(256, size=shape, dtype=np.uint8), size)
                 for shape, size in cases]), indent=2))
