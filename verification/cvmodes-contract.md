# Border, template-matching, contour, warp, robust-estimator and version constant contracts

These 23 constants define finite integer/bitmask selectors and package metadata
consumed by `copy_make_border`, `match_template`, `find_contours`, `warp_polar`,
`find_homography`, and package version metadata.

## Families and consumer dispatch

1. **Border modes (`BORDER_CONSTANT=0`, `BORDER_REPLICATE=1`, `BORDER_REFLECT_101=2`,
   `BORDER_REFLECT=3`, `BORDER_WRAP=4`)**:
   `_imgproc.copy_make_border` validates membership in the 5-tuple, routes
   `BORDER_CONSTANT` to `op 12`/`op 44`, and forwards non-constant `bt` to
   `extra_cli` `op 191` (`copy_make_border_ext_u8`).

2. **Template matching modes (`TM_SQDIFF=0`, `TM_SQDIFF_NORMED=1`, `TM_CCORR=2`,
   `TM_CCORR_NORMED=3`, `TM_CCOEFF=4`, `TM_CCOEFF_NORMED=5`)**:
   `_imgproc.match_template` maps string aliases via `_TM_NAME_MAP` and validates
   integer `0 <= mode <= 5`, forwarding `mode` to `extra_cli` `op 128`
   (`match_template_all_f64_gray`) and `op 151` (`match_template_rgb_mask_f64`),
   both guarding `mode > 5`.

3. **Contour retrieval and approximation (`RETR_EXTERNAL=0`, `RETR_LIST=1`,
   `RETR_CCOMP=2`, `RETR_TREE=3`, `CHAIN_APPROX_NONE=1`, `CHAIN_APPROX_SIMPLE=2`)**:
   `_imgproc.find_contours` validates `mode` in `(RETR_EXTERNAL, RETR_LIST, RETR_CCOMP, RETR_TREE)`,
   maps `CHAIN_APPROX_SIMPLE` to `approx = 1` and `CHAIN_APPROX_NONE` to `approx = 0`,
   and forwards `(m, approx)` to `extra_cli` `op 124` (guarding `mode > 3`).

4. **Polar and inverse warp flags (`WARP_POLAR_LINEAR=0`, `WARP_INVERSE_MAP=16`,
   `WARP_POLAR_LOG=256`)**:
   `_imgproc.warp_polar` encodes `f_bits = (1 if flags & WARP_POLAR_LOG else 0) | (2 if flags & WARP_INVERSE_MAP else 0)`
   (with `WARP_POLAR_LINEAR == 0` leaving bit 0 clear) and forwards `f_bits` to
   `extra_cli` `op 199` sub 1.

5. **Robust homography estimators (`LMEDS=4`, `RANSAC=8`)**:
   `_imgproc.find_homography` defaults to `method=RANSAC` and branches on
   `int(method) == LMEDS` to `extra_cli` `op 148` versus the RANSAC homography route.

6. **Package version (`__version__`)**:
   `rattlecv.__version__` is exported in `rattlecv.__all__` and equals the
   canonical `project.version` declared in `pyproject.toml`.
