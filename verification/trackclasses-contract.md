# Tracking, Background Subtraction, Stereo, and Marker Class Contracts

Covers all 9 stateful vision/tracking/marker classes across `python/rattlecv/_video_photo.py`, `python/rattlecv/_markers.py`, and `python/rattlecv/_imgproc.py`:

- `KalmanFilter`: initializes `(dp, 1)` state vectors and `(dp, dp)`/`(mp, mp)` identity covariances; `predict` and `correct` compose verified `gemm` and `invert` and return copied state arrays.
- `BackgroundSubtractorMOG2`: clamps `history >= 1`; initializes `_mean`/`_var` on first frame or shape change and returns zero foreground mask; updates via `op 200 sub 2`; `get_background_image` returns `None` before first frame and rounded uint8 mean thereafter.
- `BackgroundSubtractorKNN`: clamps `history >= 1`, `dist2_threshold >= 1`, `n_samples in [1, 32]`, `knn_samples in [1, n_samples]`; initializes sample history on first frame; updates via `op 200 sub 3` (freezing samples when `learning_rate == 0.0`); `get_background_image` returns `None` before first frame and uint8 median thereafter.
- `StereoBM`: clamps `num_disparities in [1, 128]`, `block_r in [1, 7]`; rejects mismatched left/right dimensions with `ValueError`; dispatches `op 202` returning `(H, W)` int16 Q4 disparity.
- `StereoSGBM`: clamps `num_disparities in [1, 64]`, derives bounded `p1`/`p2` defaults; rejects mismatched left/right dimensions with `ValueError`; dispatches `op 206` returning `(H, W)` int16 disparity.
- `CascadeClassifier`: initializes default 2-rect Haar feature when `features is None`; dispatches `op 210 sub 0` over integral image and returns `(N, 4)` int32 rectangles.
- `QRCodeDetector`: dispatches `op 210 sub 1` on Otsu-thresholded image; returns `(False, None)` when fewer than 3 finder clusters exist; `detectAndDecode` returns `("", None, None)` when not detected and warps a `64x64` straight patch otherwise.
- `ArUcoDetector`: stores `dict_id` and `worker`; samples candidate quads via `op 210 sub 2`, checks all 4 rotations against `_aruco_dict_codes(self.dict_id)`, and returns `([], None)` if no marker matches within Hamming distance 2.
- `KalmanBox`: rejects invalid bounding boxes (`not (x1 < x2 and y1 < y2)`) with `ValueError`; stores 4 Q8 state tuples; `step` dispatches `op 32` (`137`-byte response), updates `self.state`, and returns `None` when `raw[128] == 0` or `(x1, y1, x2, y2)` otherwise.

## Verification

- Static AST & inventory proof + 18 mutations: `verification/trackclasses_proof.py`
- Linux native runtime round-trip & guard suite: `verification/trackclasses_linux.py`
