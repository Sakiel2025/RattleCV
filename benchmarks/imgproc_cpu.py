"""Controlled 1-core and 4-core CPU imgproc benchmark: RattleCV vs OpenCV.

Follows the RattleCV official benchmark protocol:
- Resolved Linux-native binary path for cvextra
- Interleaved execution order with 5 warmup rounds and 30 formal rounds
- Reports Median, P10, P90, Min, Max (ms)
- Single-core section pins OpenCV to 1 thread (and caller pins process via taskset -c 2)
- Multi-core section compares OpenCV (4 threads) vs RattleCV ExtraWorkerPool (4 workers, memfd SHM)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import cv2
import numpy as np
import rattlecv as rcv
from rattlecv._extra import _cmd


def _stats(times: list[float]) -> dict:
    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p10_ms": round(float(np.percentile(arr, 10)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _interleaved(methods: dict, warmup: int, rounds: int, divisor: float = 1.0) -> dict:
    samples = {k: [] for k in methods}
    names = list(methods)
    for r in range(warmup + rounds):
        start = r % len(names)
        for name in names[start:] + names[:start]:
            t0 = perf_counter_ns()
            _ = methods[name]()
            dt = (perf_counter_ns() - t0) / 1e6 / divisor
            if r >= warmup:
                samples[name].append(dt)
    return {k: _stats(v) for k, v in samples.items()}


def _cv2_letterbox(img_bgr: np.ndarray, dsize=(640, 640), color=(114, 114, 114)) -> np.ndarray:
    sh, sw = img_bgr.shape[:2]
    dw, dh = dsize
    scale = min(dw / sw, dh / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    left = (dw - nw) // 2
    top = (dh - nh) // 2
    right = dw - nw - left
    bottom = dh - nh - top
    return cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def run_benchmark(warmup: int = 5, rounds: int = 30, mode: str = "both") -> dict:
    rng = np.random.default_rng(3237)
    img_rgb = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    img_gray = rng.integers(0, 256, (1080, 1920), dtype=np.uint8)
    kernel3 = np.ones((3, 3), dtype=np.uint8)
    batch4 = [img_rgb] * 4

    cvextra_bin = os.path.realpath(_cmd()[0])
    git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    cpu_model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )

    result = {
        "git_commit": git_rev,
        "cpu": cpu_model,
        "affinity": sorted(os.sched_getaffinity(0)),
        "os": platform.release(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencl": False,
        "cvextra_path": cvextra_bin,
        "cvextra_sha256": hashlib.sha256(Path(cvextra_bin).read_bytes()).hexdigest(),
        "warmup": warmup,
        "rounds": rounds,
        "shape_rgb": [1080, 1920, 3],
        "shape_gray": [1080, 1920],
        "target_size": [640, 640],
    }

    cv2.ocl.setUseOpenCL(False)

    if mode in ("single", "both"):
        cv2.setNumThreads(1)
        with rcv.ExtraWorker(shm_bytes=16 * 1024 * 1024) as ew:
            # Sanity / parity check before timing
            assert rcv.threshold_binary(img_gray, 128, 255, worker=ew).shape == img_gray.shape
            assert np.array_equal(
                rcv.threshold_binary(img_gray, 128, 255, worker=ew),
                cv2.threshold(img_gray, 128, 255, cv2.THRESH_BINARY)[1],
            )
            assert np.array_equal(
                rcv.erode_3x3(img_gray, worker=ew),
                cv2.erode(img_gray, kernel3, borderType=cv2.BORDER_REPLICATE),
            )
            result["single_core"] = {
                "resize_1080_to_640_linear": _interleaved(
                    {
                        "opencv_1t": lambda: cv2.resize(img_rgb, (640, 640), interpolation=cv2.INTER_LINEAR),
                        "rattlecv_1w_shm": lambda: rcv.resize(img_rgb, (640, 640), "linear_opencv", worker=ew),
                    },
                    warmup,
                    rounds,
                ),
                "letterbox_1080_to_640_swap_rb": _interleaved(
                    {
                        "opencv_1t": lambda: _cv2_letterbox(img_rgb, (640, 640)),
                        "rattlecv_1w_shm": lambda: rcv.letterbox(img_rgb, (640, 640), swap_rb=True, worker=ew),
                    },
                    warmup,
                    rounds,
                ),
                "gaussian_blur_3x3_1080_rgb": _interleaved(
                    {
                        "opencv_1t": lambda: cv2.GaussianBlur(img_rgb, (3, 3), 0, borderType=cv2.BORDER_REPLICATE),
                        "rattlecv_1w_shm": lambda: rcv.gaussian_blur_3x3(img_rgb, worker=ew),
                    },
                    warmup,
                    rounds,
                ),
                "threshold_binary_1080_gray": _interleaved(
                    {
                        "opencv_1t": lambda: cv2.threshold(img_gray, 128, 255, cv2.THRESH_BINARY)[1],
                        "rattlecv_1w_shm_simd": lambda: rcv.threshold_binary(img_gray, 128, 255, worker=ew),
                    },
                    warmup,
                    rounds,
                ),
                "erode_3x3_1080_gray": _interleaved(
                    {
                        "opencv_1t": lambda: cv2.erode(img_gray, kernel3, borderType=cv2.BORDER_REPLICATE),
                        "rattlecv_1w_shm_simd": lambda: rcv.erode_3x3(img_gray, worker=ew),
                    },
                    warmup,
                    rounds,
                ),
            }

    if mode in ("multi", "both"):
        cv2.setNumThreads(4)
        with rcv.ExtraWorkerPool(4, shm_bytes=16 * 1024 * 1024) as pool:
            result["multi_core_4"] = {
                "resize_1080_to_640_linear_per_frame": _interleaved(
                    {
                        "opencv_4t": lambda: [cv2.resize(im, (640, 640), interpolation=cv2.INTER_LINEAR) for im in batch4],
                        "rattlecv_4w_pool_shm": lambda: pool.resize_batch(batch4, (640, 640), "linear_opencv"),
                    },
                    warmup,
                    rounds,
                    divisor=4.0,
                ),
                "letterbox_1080_to_640_swap_rb_per_frame": _interleaved(
                    {
                        "opencv_4t": lambda: [_cv2_letterbox(im, (640, 640)) for im in batch4],
                        "rattlecv_4w_pool_shm": lambda: pool.letterbox_batch(batch4, (640, 640), swap_rb=True),
                    },
                    warmup,
                    rounds,
                    divisor=4.0,
                ),
                "gaussian_blur_3x3_1080_rgb": _interleaved(
                    {
                        "opencv_4t": lambda: cv2.GaussianBlur(img_rgb, (3, 3), 0, borderType=cv2.BORDER_REPLICATE),
                        "rattlecv_4w_pool_shm": lambda: pool.gaussian_blur_3x3(img_rgb),
                    },
                    warmup,
                    rounds,
                ),
                "threshold_binary_1080_gray": _interleaved(
                    {
                        "opencv_4t": lambda: cv2.threshold(img_gray, 128, 255, cv2.THRESH_BINARY)[1],
                        "rattlecv_4w_pool_shm_simd": lambda: pool.threshold_binary(img_gray, 128, 255),
                    },
                    warmup,
                    rounds,
                ),
                "erode_3x3_1080_gray": _interleaved(
                    {
                        "opencv_4t": lambda: cv2.erode(img_gray, kernel3, borderType=cv2.BORDER_REPLICATE),
                        "rattlecv_4w_pool_shm_simd": lambda: pool.erode_3x3(img_gray),
                    },
                    warmup,
                    rounds,
                ),
            }

    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--mode", choices=("single", "multi", "both"), default="both")
    args = p.parse_args()
    print(json.dumps(run_benchmark(args.warmup, args.rounds, args.mode), indent=2))
