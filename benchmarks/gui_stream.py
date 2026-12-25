"""Time imshow through receipt of the matching multipart BMP on loopback."""

import argparse
import http.client
import json
import platform
import struct
import time
import urllib.parse

import numpy as np

import rattlecv as rcv


def receive(response, buf, width, height, marker):
    if response.readline(128) != b"--rattleframe\r\n":
        raise RuntimeError("missing multipart boundary")
    headers = http.client.parse_headers(response)
    if headers.get_content_type() != "image/bmp" or int(headers["Content-Length"]) != len(buf):
        raise RuntimeError(f"unexpected stream headers: {headers}")
    if response.readinto(buf) != len(buf) or response.read(2) != b"\r\n":
        raise RuntimeError("truncated BMP")
    # Both sizes have a four-byte aligned row stride. BMP stores bottom-up BGR.
    if (buf[:2] != b"BM" or struct.unpack_from("<Iii", buf, 14) != (40, width, height)
            or buf[54:57] != marker):
        raise RuntimeError("unexpected BMP layout or stale frame")


def measure(width, height, count, warmup):
    image = np.random.default_rng(42).integers(256, size=(height, width, 3), dtype=np.uint8)
    buf = bytearray(54 + image.nbytes)
    image[-1, 0] = 0
    url = urllib.parse.urlsplit(rcv.imshow("bench", image))
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=20)
    try:
        # The pipe write can finish before the server publishes the initial BMP.
        deadline = time.monotonic() + 20
        while True:
            conn.request("GET", "/api/state")
            with conn.getresponse() as state:
                if "bench" in json.load(state)["windows"]:
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError("first frame was not published")
            time.sleep(0.01)
        conn.request("GET", "/stream/bench")
        with conn.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "multipart/x-mixed-replace":
                raise RuntimeError(f"stream unavailable: HTTP {response.status}")
            receive(response, buf, width, height, bytes(3))
            samples = []
            for i in range(1, warmup + count + 1):
                marker = i.to_bytes(3, "little")
                image[-1, 0] = tuple(reversed(marker))
                start = time.perf_counter_ns()
                rcv.imshow("bench", image)
                sent = time.perf_counter_ns()
                receive(response, buf, width, height, marker)
                end = time.perf_counter_ns()
                if i > warmup:
                    samples.append((sent - start, end - start))
    finally:
        conn.close()
        rcv.destroy_all_windows()
    submit, total = np.asarray(samples).T / 1e6
    print(f"{width}x{height}  imshow p50={np.median(submit):.2f} ms  "
          f"round trip p50={np.median(total):.2f} ms p95={np.percentile(total, 95):.2f} ms  "
          f"sequential={1000 / total.mean():.2f} fps  BMP={len(buf) / total.mean() / 1000:.1f} MB/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.frames < 1 or args.warmup < 0 or args.frames + args.warmup >= 2**24:
        parser.error("need positive frames, nonnegative warmup and fewer than 2^24 total frames")
    print(f"{platform.release()}  Python {platform.python_version()}  NumPy {np.__version__}  "
          f"frames={args.frames} warmup={args.warmup}")
    for w, h in ((1920, 1080), (3840, 2160)):
        measure(w, h, args.frames, args.warmup)
