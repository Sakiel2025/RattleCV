# Native GUI stream benchmark

From the repository root on Linux or WSL, use a Python environment with NumPy
and the project's Rattle toolchain. Build the server for the revision under test.

```bash
bazel build //gui_cli:cvgui
RATTLECV_GUI_BIN="$PWD/bazel-bin/gui_cli/cvgui" PYTHONPATH=python \
  python benchmarks/gui_stream.py --frames 30 --warmup 5
```

Each size uses a fresh native server, a fixed random RGB uint8 image and one
loopback HTTP client. A changing pixel identifies each frame. The client reads
the complete multipart BMP and checks its size, dimensions and frame identifier
before submitting another frame. Startup and warmup are excluded.

- **imshow p50** measures Python submission, including pipe backpressure.
- **Round trip** runs from the start of submission through receipt and checks.
- **Sequential fps** is the inverse of mean round-trip time. MB/s counts BMP
  payload bytes only, in decimal megabytes.

These numbers exclude browser decoding, painting, history capture and remote
network latency. They measure one frame in flight, so they do not establish
display FPS or maximum pipelined throughput.
