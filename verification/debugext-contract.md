# Image diff heatmap, interactive comparison, tensor viewer and NMS inspector contracts

These 4 contracts complete 100% (`8/8`) of the frozen `C_debug` public debug
interface set in `python/rattlecv/_debug.py`:

1. **`diff_heatmap(reference, result, *, threshold=1, gain=8, worker=None)`**:
   - Validates matching `uint8` HW or HWC3 shapes within `[1, 8192]`, clamping
     `threshold` to `[0, 255]` and `gain` to `[1, 64]`.
   - Packs `<5H` `(102, w, h, th, gn)` + `a.tobytes() + b.tobytes()` and
     dispatches `extra_cli` `op 102` (`diff_stats_and_heatmap_rgb`).
   - Unpacks `<BQQQII` `(max_d, changed, sum_abs, sum_sq, max_x, max_y)` and
     `(h, w, 3)` `uint8` heatmap. Computes `mae`, `rmse`, `psnr = inf` iff
     `mse == 0`, and slider-independent `exact_match_pct` (recounting exact
     pixel differences when `th > 1 and max_d > 0`).

2. **`compare(name, reference, result, *, threshold=1, gain=8, port=0, open_browser=False, worker=None)`**:
   - Opens three windows (`Ref`, `Result`, `Diff`), renders `diff_heatmap`
     under a `threading.Lock`, highlights `max_loc` with `draw_circle` when
     `max_error > 0`, attaches `err_thresh` (`0..255`) and `gain` (`1..64`)
     trackbars, and returns a dict containing the exact stats plus `url`.

3. **`tensor_view(name, tensor, *, colormap="turbo", max_channels=16, port=0, open_browser=False)`**:
   - Rejects empty arrays (`not arr.size`) and unsupported ranks (`not in 2..4`).
   - Counts exact `nan_count`, `pos_inf_count`, `neg_inf_count`, and finite
     `min`, `max`, `mean` (defaulting to `0.0` if no finite elements exist).
   - Maps 2D directly, `(H, W, 2)` flow to `hypot(u, v)`, `(H, W, 3)` RGB
     directly, and CHW/NCHW tensors to a `ceil(sqrt(k))` tiled canvas; registers
     an `EVENT_MOUSEMOVE` hover callback and returns the full stats dict.

4. **`inspect_detections(name, image, boxes, scores, classes, *, iou_threshold=0.5, confidence=0.25, ...)`**:
   - Rejects mismatched `boxes`/`scores`/`classes` lengths (`ValueError`).
   - Invokes `adaptive_detect` with stable u16 score ordering, classifies every
     detection into `filtered`, `kept`, or `suppressed`, compares exact
     rational `Fraction` IoU (`_exact_iou_fraction`) against `float32` IoU
     (`_fp32_iou`) to flag `divergence`, renders filtered→suppressed→kept
     boxes, attaches `EVENT_LBUTTONDOWN` inspector + `conf_%`/`iou_%` trackbars,
     and returns the structured `report` dict.
