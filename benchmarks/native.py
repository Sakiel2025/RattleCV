"""Linux-side timings with pre-encoded packets. Run inside WSL/Linux."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rattlecv import Frame, command, encode, run_batch
from native_worker import Worker


def measure(fn):
    expected = fn()
    times = []
    for _ in range(9):
        start = perf_counter()
        out = fn()
        times.append(1000*(perf_counter()-start))
        assert out == expected
    return dict(median_ms=statistics.median(times), samples_ms=times)


def benchmark(path):
    frames = []
    for f in json.loads(path.read_text())['frames']:
        rows = [tuple(round(z*32) for z in box) + (label,round(score*65535))
                for box,label,score in zip(f["boxes"], f["labels"], f["scores"])]
        frames.append(Frame(rows,16384,1,2))
    payload = encode(frames)
    cmd = command()
    expected = run_batch(frames)
    with Worker() as worker:
        stream = lambda: [worker.detect(f) for f in frames]
        assert stream() == expected
        persistent = measure(stream)
    def individual():
        return [run_batch([f])[0] for f in frames]
    assert individual() == expected
    return dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frames=len(frames), persistent=persistent, individual=measure(individual),
                packet_sha256=hashlib.sha256(payload).hexdigest(),
                linux_api=measure(lambda: run_batch(frames)),
                linux_prepacked=measure(lambda: subprocess.check_output(cmd, input=payload)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    print(json.dumps(benchmark(p.parse_args().data),indent=2))
