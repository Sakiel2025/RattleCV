# Remaining ArUco, Mouse Event, Photo, and Window Flag Constant Contracts

These 16 constants complete the 163/163 Group C constant contracts and define
finite integer selectors consumed by `_markers.py`, `_video_photo.py`, `_gui.py`,
and `_debug.py`:

1. **ArUco 4x4 dictionary selector (`DICT_4X4_50=0`)**:
   `_aruco_dict_codes` maps `dict_id == DICT_4X4_50` to a `4x4` grid (`gn = 4`)
   with `50` codes (`n_codes = 50`), and `ArUcoDetector.__init__` defaults to
   `dict_id=DICT_4X4_50`.

2. **Mouse event codes (`EVENT_MOUSEMOVE=0`, `EVENT_LBUTTONDOWN=1`,
   `EVENT_RBUTTONDOWN=2`, `EVENT_LBUTTONUP=4`, `EVENT_RBUTTONUP=5`,
   `EVENT_LBUTTONDBLCLK=7`, `EVENT_MOUSEWHEEL=10`)**:
   All 7 OpenCV-compatible event codes are exported with distinct non-negative
   integers; `_debug.py` dispatches `EVENT_LBUTTONDOWN` (click selection) and
   `EVENT_MOUSEMOVE` (pixel inspector hover) on `_gui.py` mouse callbacks.

3. **Photo inpainting & seamless cloning mode flags (`INPAINT_NS=0`,
   `INPAINT_TELEA=1`, `NORMAL_CLONE=1`, `MIXED_CLONE=2`)**:
   - `inpaint` defaults to `flags=INPAINT_TELEA` and dispatches to `extra_cli`
     `op 201` sub `0` (`INPAINT_NS != INPAINT_TELEA`).
   - `seamless_clone` defaults to `flags=NORMAL_CLONE` and dispatches to
     `extra_cli` `op 201` sub `2` (`NORMAL_CLONE != MIXED_CLONE`).

4. **Window creation flags & topmost property (`WINDOW_NORMAL=0`,
   `WINDOW_AUTOSIZE=1`, `WINDOW_FULLSCREEN=1`, `WND_PROP_TOPMOST=5`)**:
   `named_window` defaults to `flags=WINDOW_AUTOSIZE` (`WINDOW_NORMAL !=
   WINDOW_AUTOSIZE`), `imshow` initializes window metadata with
   `"flags": WINDOW_AUTOSIZE`, `WINDOW_FULLSCREEN == 1` matches OpenCV
   fullscreen property value semantics, and `WND_PROP_TOPMOST == 5` is distinct
   from `WND_PROP_FULLSCREEN (0)`, `WND_PROP_AUTOSIZE (1)`,
   `WND_PROP_ASPECT_RATIO (2)`, and `WND_PROP_VISIBLE (4)`.
