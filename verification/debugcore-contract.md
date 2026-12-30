# Reproducible case bundle, pipeline inspector and rolling capture contracts

These 5 contracts cover four `C_debug` functions (`pipeline`, `export_case`,
`verify_case`, `capture_on`) and one `C_class` (`PipelineInspector`) in
`python/rattlecv/_debug.py`.

## Pipeline profiling (`pipeline`, `PipelineInspector`)
- `PipelineInspector(name, *, show=True, port=0)` initializes `self.name`,
  `self.show`, `self.port`, empty `self.steps: list[dict]`, and `self.url = None`.
- Context manager protocol: `__enter__` returns `self`; `__exit__` returns
  `False` (never suppresses exceptions).
- `step(step_name, fn, *args, proved=False, **kwargs)` times `fn(*args, **kwargs)`,
  appends `{name, ms, shape, dtype, nbytes, proved}` to `self.steps`, displays
  2D/HWC3 non-empty outputs via `imshow` only when `self.show` is true, and
  returns `out`. `summary()` returns a defensive shallow copy `list(self.steps)`.
- `pipeline(name, *, show=True, port=0)` constructs and returns
  `PipelineInspector(name, show=show, port=port)`.

## Reproducible case bundle (`export_case`, `verify_case`)
- `export_case(out_dir, *, name, inputs, output=None, reference=None, params=None, worker=None)`
  rejects any input key that is not a non-empty filename component matching no
  path separator, colon, or NUL (`r"[/\\:\x00]"`). It writes `input_<k>.npy`
  (with `allow_pickle=False`), optional `output.npy`, optional `preview.bmp`
  (for uint8 HW/HWC3 output), optional `reference.npy`, `parameters.json`,
  `environment.json`, `metadata.json`, `reproduce.py`, and computes exact
  SHA-256 digests of every written file into `checksums.json`.
- `verify_case(case_dir)` returns `True` iff `checksums.json` is a dict
  containing at least `{metadata.json, parameters.json, environment.json, reproduce.py}`,
  every listed filename is a clean single filename component (no `/`, `\`, `:`,
  `\x00`), not a symlink, is a regular file whose SHA-256 matches `checksums.json`,
  and every `input_<k>.npy` / `output.npy` / `reference.npy` declared in
  `metadata.json` is present in `checksums.json`. Any `OSError`/`ValueError`/`KeyError`/`TypeError`
  returns `False`.

## Rolling anomaly capture (`capture_on`)
- `capture_on(winname, frame, condition, *, out_dir="rattlecv_captures", before=30, after=30, worker=None)`
  delegates to `_CAPTURER.step(winname, frame, bool(condition), ...)`.
- `_AnomalyCapturer.step` converts `frame` to `uint8` RGB, encodes lossless QOI
  via `encode_qoi`, maintains a bounded `deque(maxlen=max(0, int(before)))` per
  window, starts a capture on `condition` with `list(buf) + [qoi]` and
  `trigger_index = len(buf)`, flushes immediately when `after == 0` or after
  `remaining` post-trigger frames, and writes `frame_XXXX.qoi` + `metadata.json`
  with sanitized directory prefix.
