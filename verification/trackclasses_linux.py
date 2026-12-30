"""Runtime construction, guard, state-transition, and native checks for 9 tracking/stereo/marker classes."""
import numpy as np
import rattlecv as cv


def run():
    count = 0

    # 1. KalmanFilter: predict + correct state transitions
    kf = cv.KalmanFilter(2, 1)
    kf.transition_matrix = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    kf.measurement_matrix = np.array([[1.0, 0.0]], dtype=np.float64)
    pred = kf.predict()
    assert pred.shape == (2, 1) and np.all(np.isfinite(pred))
    post = kf.correct(np.array([[5.0]], dtype=np.float64))
    assert post.shape == (2, 1) and float(post[0, 0]) > 0.0
    count += 1

    # 2. BackgroundSubtractorMOG2: None before first frame, zero mask on init, foreground on change
    mog = cv.BackgroundSubtractorMOG2(history=10, var_threshold=16.0)
    assert mog.get_background_image() is None
    bg = np.full((16, 16), 100, dtype=np.uint8)
    fg0 = mog.apply(bg)
    assert fg0.shape == (16, 16) and int(fg0.max()) == 0
    assert mog.get_background_image().shape == (16, 16)
    fg1 = mog.apply(np.full((16, 16), 240, dtype=np.uint8))
    assert fg1.shape == (16, 16) and int(fg1.max()) == 255
    count += 1

    # 3. BackgroundSubtractorKNN: None before first frame, zero mask on init, frozen samples when lr=0
    knn = cv.BackgroundSubtractorKNN(history=10, dist2_threshold=100.0, n_samples=4, knn_samples=2)
    assert knn.get_background_image() is None
    kf0 = knn.apply(bg)
    assert kf0.shape == (16, 16) and int(kf0.max()) == 0
    bimg0 = knn.get_background_image().copy()
    kf1 = knn.apply(np.full((16, 16), 240, dtype=np.uint8), learning_rate=0.0)
    assert int(kf1.max()) == 255 and np.array_equal(knn.get_background_image(), bimg0)
    count += 1

    # 4. StereoBM: dimension mismatch ValueError + valid compute
    sbm = cv.StereoBM(num_disparities=8, block_size=5)
    try:
        sbm.compute(np.zeros((16, 16), dtype=np.uint8), np.zeros((16, 20), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on StereoBM shape mismatch")
    disp_bm = sbm.compute(bg, bg)
    assert disp_bm.shape == (16, 16) and disp_bm.dtype == np.int16
    count += 1

    # 5. StereoSGBM: dimension mismatch ValueError + valid compute
    sgbm = cv.StereoSGBM(num_disparities=8, block_size=5)
    try:
        sgbm.compute(np.zeros((16, 16), dtype=np.uint8), np.zeros((12, 16), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on StereoSGBM shape mismatch")
    disp_sg = sgbm.compute(bg, bg)
    assert disp_sg.shape == (16, 16) and disp_sg.dtype == np.int16
    count += 1

    # 6. CascadeClassifier: default feature + detectMultiScale shape/dtype
    cc = cv.CascadeClassifier(win_size=(16, 16))
    rects = cc.detectMultiScale(np.zeros((24, 24), dtype=np.uint8))
    assert rects.ndim == 2 and rects.shape[1] == 4 and rects.dtype == np.int32
    count += 1

    # 7. QRCodeDetector: blank image -> (False, None) and ("", None, None)
    qr = cv.QRCodeDetector()
    ok, quad = qr.detect(np.zeros((32, 32), dtype=np.uint8))
    assert ok is False and quad is None
    txt, q2, straight = qr.detectAndDecode(np.zeros((32, 32), dtype=np.uint8))
    assert txt == "" and q2 is None and straight is None
    count += 1

    # 8. ArUcoDetector: detects generated DICT_5X5_100 marker id 7
    marker = cv.aruco_generate_marker(cv.DICT_5X5_100, 7, side_pixels=64)
    ar = cv.ArUcoDetector(cv.DICT_5X5_100)
    corners, ids = ar.detectMarkers(marker)
    assert ids is not None and 7 in ids.ravel().tolist() and len(corners) == len(ids)
    count += 1

    # 9. KalmanBox: invalid rect ValueError + valid step predict/update
    try:
        cv.KalmanBox((50, 10, 10, 50))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on invalid KalmanBox rect")
    kb = cv.KalmanBox((10, 10, 50, 50))
    est1 = kb.step((12, 12, 52, 52))
    assert est1 is not None and len(est1) == 4 and est1[0] < est1[2] and est1[1] < est1[3]
    est2 = kb.step(None)
    assert est2 is not None and len(est2) == 4
    count += 1

    print("TRACKCLASSES_LINUX", count)


if __name__ == "__main__":
    run()
