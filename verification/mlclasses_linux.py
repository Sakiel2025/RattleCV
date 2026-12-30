"""Runtime construction, untrained-guard, and train/predict round-trip checks for all 7 ML classes."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    X = np.array([[-2.0, -1.0], [-1.5, -2.0], [-1.0, -1.5], [1.5, 2.0], [2.0, 1.5], [2.5, 2.5]], dtype=np.float64)
    y_bin = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    y_pm = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    # 1. Construction clamping & untrained ValueError guards for all 7 classes
    for obj, method, args in [
        (cv.SVM(epochs=999), "predict", (X,)),
        (cv.KNearest(), "findNearest", (X, 1)),
        (cv.DTrees(max_depth=99), "predict", (X,)),
        (cv.RTrees(n_trees=0, max_depth=99), "predict", (X,)),
        (cv.Boost(weak_count=0, max_depth=99), "predict", (X,)),
        (cv.ANN_MLP(layer_sizes=(2, 4, 1), epochs=999), "predict", (X,)),
        (cv.EM(n_clusters=99, max_iters=999), "predict", (X,)),
    ]:
        try:
            getattr(obj, method)(*args)
        except ValueError:
            count += 1
        else:
            raise AssertionError(f"expected untrained ValueError for {type(obj).__name__}")

    # ANN_MLP invalid layer_sizes length guard
    try:
        cv.ANN_MLP(layer_sizes=(2, 1))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for 2-tuple layer_sizes")

    # 2. Trained round-trip checks on Linux native Rattle kernels (ops 203, 205, 209)
    svm = cv.SVM(epochs=60)
    assert svm.train(X, y_pm) is True
    p_svm = svm.predict(X)
    assert p_svm.dtype == np.float32 and p_svm.shape == (6,)
    assert np.array_equal(p_svm, y_pm.astype(np.float32))
    count += 1

    knn = cv.KNearest()
    assert knn.train(X, y_bin) is True
    p_knn, nbr, dist = knn.findNearest(X, k=1)
    assert p_knn.dtype == np.float32 and np.array_equal(p_knn, y_bin.astype(np.float32))
    count += 1

    dt = cv.DTrees(max_depth=3)
    assert dt.train(X, y_bin) is True
    p_dt = dt.predict(X)
    assert p_dt.dtype == np.float32 and np.array_equal(p_dt, y_bin.astype(np.float32))
    count += 1

    rt = cv.RTrees(n_trees=5, max_depth=3, seed=42)
    assert rt.train(X, y_bin) is True
    p_rt = rt.predict(X)
    assert p_rt.dtype == np.float32 and p_rt.shape == (6,)
    count += 1

    bst = cv.Boost(weak_count=5, max_depth=2)
    assert bst.train(X, y_pm) is True
    p_bst = bst.predict(X)
    assert p_bst.dtype == np.float32 and np.array_equal(p_bst, y_pm.astype(np.float32))
    count += 1

    mlp = cv.ANN_MLP(layer_sizes=(2, 4, 1), epochs=40, seed=42)
    assert mlp.train(X, y_bin.reshape(-1, 1)) is True
    p_mlp = mlp.predict(X)
    assert p_mlp.dtype == np.float32 and p_mlp.shape == (6, 1) and np.all(np.isfinite(p_mlp))
    count += 1

    em = cv.EM(n_clusters=2, max_iters=20)
    ok_em, lbl = em.trainEM(X)
    assert ok_em is True and lbl.dtype == np.int32 and lbl.shape == (6,)
    p_em = em.predict(X)
    assert p_em.dtype == np.int32 and p_em.shape == (6,)
    count += 1

    print("MLCLASSES_LINUX", count)


if __name__ == "__main__":
    run()
