# GUI property, button, drawing and GrabCut constant selector contracts

These 14 constants define finite integer selectors consumed by `_gui.py` and
`_imgproc.py`:

1. **Window property selectors (`WND_PROP_FULLSCREEN=0`, `WND_PROP_AUTOSIZE=1`,
   `WND_PROP_ASPECT_RATIO=2`, `WND_PROP_VISIBLE=4`)**:
   `get_window_property` dispatches all 4 distinct property codes under `_GUI.lock`
   (`fullscreen`, `flags`, `w / h` or `0.0`, `1.0`), and `set_window_property`
   updates `fullscreen` and `flags` for `WND_PROP_FULLSCREEN` and `WND_PROP_AUTOSIZE`.

2. **Toolbar button kinds (`QT_PUSH_BUTTON=0`, `QT_CHECKBOX=1`)**:
   `create_button` defaults to `button_type=QT_PUSH_BUTTON`, maps
   `int(button_type) == QT_CHECKBOX` to wire kind `1` (else `0`), and sends
   `cvgui` command `15`.

3. **Drawing line & font selectors (`LINE_8=8`, `LINE_AA=16`, `FONT_BITMAP=0`,
   `FONT_HERSHEY_SIMPLEX=1`)**:
   - `draw_line`, `draw_ellipse`, `draw_text`, `polylines`, and `draw_contours`
     distinguish `int(line_type) == LINE_AA` (anti-aliased SDF path) vs `LINE_8`.
   - `draw_text` and `get_text_size` distinguish `FONT_BITMAP` (5x7 bitmap) vs
     `FONT_HERSHEY_SIMPLEX` (Hershey vector strokes).

4. **GrabCut mask classes (`GC_BGD=0`, `GC_FGD=1`, `GC_PR_BGD=2`, `GC_PR_FGD=3`)**:
   `grabcut` initializes rect masks with `GC_BGD` outside and `GC_PR_FGD` inside,
   and forwards the 4-state mask to `extra_cli` `op 184` (`grabcut_mincut_hwc3`).
