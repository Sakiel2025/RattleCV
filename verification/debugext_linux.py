"""Independent runtime differential checks for diff_heatmap and exact-IoU / guard contracts."""
import math
import numpy as np
import rattlecv as cv


def run():
    count = 0

    # 1. diff_heatmap: identical image -> PSNR=inf, exact_match_pct=100, changed=0
    a = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    hm0, st0 = cv.diff_heatmap(a, a)
    assert hm0.shape == (2, 3, 3) and hm0.dtype == np.uint8
    assert st0["max_error"] == 0 and st0["changed_pixels"] == 0 and st0["exact_match_pct"] == 100.0
    assert math.isinf(st0["psnr"]) and st0["mae"] == 0.0 and st0["rmse"] == 0.0
    count += 1

    # 2. diff_heatmap: single-pixel delta=10 with high threshold=50 -> changed=0, exact_match_pct < 100
    b = a.copy()
    b[1, 2] = 70  # +10 on all 3 replicated RGB channels
    hm1, st1 = cv.diff_heatmap(a, b, threshold=50, gain=4)
    assert st1["max_error"] == 10 and st1["max_loc"] == (2, 1)
    assert st1["changed_pixels"] == 0
    assert abs(st1["exact_match_pct"] - round(100.0 * (5.0 / 6.0), 4)) < 1e-6
    want_mae = (3 * 10) / (3 * 6)
    want_rmse = math.sqrt((3 * 100) / (3 * 6))
    assert abs(st1["mae"] - round(want_mae, 6)) < 1e-6
    assert abs(st1["rmse"] - round(want_rmse, 6)) < 1e-6
    count += 1

    # 3. diff_heatmap: shape mismatch raises ValueError
    try:
        cv.diff_heatmap(a, np.zeros((3, 3), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on shape mismatch")

    # 4. tensor_view: empty tensor and 5D tensor raise ValueError before launching GUI
    try:
        cv.tensor_view("empty", np.empty((0, 2), dtype=np.float32))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on empty tensor")

    try:
        cv.tensor_view("rank5", np.zeros((1, 1, 1, 2, 2), dtype=np.float32))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on rank-5 tensor")

    # 5. inspect_detections: length mismatch raises ValueError before launching GUI
    try:
        cv.inspect_detections("bad", np.zeros((8, 8, 3), dtype=np.uint8), [[0, 0, 4, 4]], [0.9, 0.8], [0])
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on mismatched boxes/scores lengths")

    print("DEBUGEXT_LINUX", count)


if __name__ == "__main__":
    run()
