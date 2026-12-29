# Image I/O, interpolation, norm, thresholding and distance selector contracts

These 23 constants define finite integer and bitmask selectors consumed by
`imread`/`imdecode`, `resize`, `norm`/`normalize`, `threshold`,
`adaptive_threshold`, `distance_transform`, and `fit_line`.

## Families and consumer dispatch

1. **Image decode flags (`IMREAD_GRAYSCALE=0`, `IMREAD_COLOR=1`, `IMREAD_UNCHANGED=-1`)**:
   `imread` forwards `flags` to `imdecode`. `imdecode` branches on
   `IMREAD_GRAYSCALE` (converting 3+ channel images to grayscale via
   `rgb_to_gray` or BT.601 luma), `IMREAD_COLOR` (expanding 2D to 3-channel
   RGB or stripping alpha from 4-channel RGBA), and falls through on
   `IMREAD_UNCHANGED` returning the decoded image verbatim.

2. **Resize interpolation (`INTER_NEAREST=0`, `INTER_LINEAR=1`, `INTER_CUBIC=2`)**:
   `rattlecv._resize.resize` maps integer flags via
   `{0: "nearest", 1: "linear_opencv", 2: "cubic", 3: "area"}` before
   selecting the verified Rattle interpolation kernel.

3. **Norm selectors (`NORM_MINMAX=0`, `NORM_L1=1`, `NORM_L2=2`, `NORM_INF=3`)**:
   `_linalg_core.norm` dispatches `NORM_INF`, `NORM_L1`, and `NORM_L2`.
   `_imgproc.normalize` validates membership in `(NORM_MINMAX, NORM_L1, NORM_L2, NORM_INF)`,
   routes unmasked `uint8` `NORM_MINMAX` to `op 107`, and forwards all 4 modes
   in `nt` to `extra_cli` `op 137` (`normalize_f64`).

4. **Threshold modes and auto-threshold bitflags
   (`THRESH_BINARY=0`, `THRESH_BINARY_INV=1`, `THRESH_TRUNC=2`,
   `THRESH_TOZERO=3`, `THRESH_TOZERO_INV=4`, `THRESH_OTSU=8`, `THRESH_TRIANGLE=16`)**:
   `_imgproc.threshold` extracts `base_mode = flags & 7` (requiring `<= 4`),
   rejects `THRESH_OTSU | THRESH_TRIANGLE` on non-`uint8` inputs, encodes
   `auto_m = 1` for `THRESH_OTSU`, `2` for `THRESH_TRIANGLE`, `0` otherwise,
   and forwards `(base_mode, auto_m)` to `extra_cli` `op 133` (`threshold_modes_u8`,
   guarding `mode <= 4` and `auto_m <= 2`) and `op 155` sub 4 for float/u16.

5. **Adaptive threshold methods (`ADAPTIVE_THRESH_MEAN_C=0`, `ADAPTIVE_THRESH_GAUSSIAN_C=1`)**:
   `_imgproc.adaptive_threshold` validates membership in the pair, routes
   `MEAN_C + THRESH_BINARY` to `op 50` and general combinations to `extra_cli`
   `op 134` with `method = am` (`method <= 1`).

6. **Distance metrics (`DIST_L1=0`, `DIST_L2=1`, `DIST_C=2`, `DIST_HUBER=4`)**:
   `_imgproc.distance_transform` validates `(DIST_L1, DIST_L2, DIST_C)` and
   forwards `dt` (`dt <= 2`) to `extra_cli` `op 126` (`distance_transform_ext_gray`).
   `_imgproc.fit_line` maps `{DIST_L2: 0, DIST_L1: 1, DIST_HUBER: 2}` to `dm`
   (`dist_type <= 2`) for `extra_cli` `op 164` (`fit_line_f64`) and `op 197` sub 2.
