# Public IPC Contract: `draw_circle`, `brief_descriptors`, `median_blur` (`circbriefmed`)

## Scope

End-to-end public Python API, binary IPC framing, `extra_cli` dispatch, and L4 Rattle kernel refinement for three Set A operators:

1. `rattlecv.draw_circle` (`python/rattlecv/_imgproc.py`, op `88` → `vision/src/lib.rt::draw_circle_hwc3`, spec `vision/specs/Lib.antt::on_circle_pixel`)
2. `rattlecv.brief_descriptors` (`python/rattlecv/_imgproc.py`, op `61` → `vision/src/lib.rt::brief_descriptors_gray`, spec `vision/specs/Lib.antt::brief_desc_byte`)
3. `rattlecv.median_blur` (`python/rattlecv/_imgproc.py`, `ksize == 3` grayscale → `median_blur_3x3`; general odd `ksize ∈ [3, 31]` op `93` → `vision/src/lib.rt::median_blur_hist_gray`, spec `vision/specs/Lib.antt::median_hist_pixel`)

## Contract Obligations

- **Export uniqueness**: All 3 symbols are re-exported identically from `rattlecv` and listed exactly once in `rattlecv.__all__`.
- **Wire framing & guards**:
  - `draw_circle`: validates uint8 HWC3, `0 <= rad <= 8192`, color in `[0, 255]`, `abs(cx) <= 16384`, `abs(cy) <= 16384`, packs `<3H2i5H` `(88, sw, sh, cx, cy, rad, r, g, b, 1 if filled else 0)`, dispatches in `extra_cli` op 88 to `draw_circle_hwc3`.
  - `brief_descriptors`: validates uint8 HW/HWC1, integer `(N, 2)` keypoints with `N <= 16384` (empty returns `(0, 32)` uint8), packs `<5H` `(61, sw, sh, num_kp, 1 if oriented else 0)` + `<u2` keypoints + plane, dispatches in `extra_cli` op 61 to `brief_descriptors_gray`.
  - `median_blur`: validates odd `ksize ∈ [3, 31]`, uint8 HW or HWC(1/3/4), routes 2D `ksize == 3` to verified `median_blur_3x3` and general cases via `<4H` `(93, sw, sh, k)` per plane, dispatches in `extra_cli` op 93 to `median_blur_hist_gray`.
- **Mutation controls**: 3 AST opcode mutations (`draw_circle_op88`, `brief_descriptors_op61`, `median_blur_op93`) rejected by `circbriefmed_proof.py`.
- **Linux differential fixtures**: 12 live-IPC cases in `circbriefmed_linux.py` (`CIRCBRIEFMED_LINUX 12`) verified against independent scalar midpoint-circle, BRIEF/ORB, and odd-kernel median references.
