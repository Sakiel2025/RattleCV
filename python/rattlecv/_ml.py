"""Verified classical machine learning models: SVM, KNearest, DTrees, RTrees, Boost, ANN_MLP, EM (op 203, 205, 209)."""
from __future__ import annotations
import struct

from ._imgproc import (
    _exec,
    _import_numpy,
)
from ._features_ext import (
    _knn_l2_exec,
)


class SVM:
    """Verified Linear SVM classifier trained by pure-Rattle Pegasos/SGD solver (op 205)."""

    def __init__(self, c_reg=0.01, lr=0.05, epochs=100, *, worker=None):
        self.c_reg = float(c_reg)
        self.lr = float(lr)
        self.epochs = max(1, min(200, int(epochs)))
        self.worker = worker
        self.weights = None
        self.bias = 0.0

    def train(self, samples, responses):
        np = _import_numpy()
        x = np.ascontiguousarray(np.asarray(samples, dtype=np.float64), dtype="<f8")
        y = np.ascontiguousarray(np.where(np.asarray(responses).ravel() > 0, 1.0, -1.0), dtype="<f8")
        n, dim = x.shape
        out = np.empty(dim + 1, dtype="<f8")
        _exec(struct.pack("<4H2d", 205, n, dim, self.epochs, self.c_reg, self.lr) + x.tobytes() + y.tobytes(), out, self.worker)
        self.weights = out[:dim].copy()
        self.bias = float(out[dim])
        return True

    def predict(self, samples):
        if self.weights is None:
            raise ValueError("SVM must be trained before calling predict()")
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        scores = x @ self.weights + self.bias
        return np.where(scores >= 0.0, 1.0, -1.0).astype(np.float32)


class KNearest:
    """Verified k-Nearest Neighbors classifier/regressor backed by pure-Rattle knn_l2_f64 (op 203 sub 1)."""

    def __init__(self, *, worker=None):
        self.worker = worker
        self._x = None
        self._y = None

    def train(self, samples, responses):
        np = _import_numpy()
        self._x = np.ascontiguousarray(samples, dtype=np.float64)
        self._y = np.asarray(responses).ravel()
        return True

    def findNearest(self, samples, k=3):
        if self._x is None or self._y is None:
            raise ValueError("KNearest must be trained before calling findNearest()")
        np = _import_numpy()
        idx, dist = _knn_l2_exec(samples, self._x, k, self.worker)
        nbr_y = self._y[idx]
        preds = np.array([float(np.bincount(row.astype(np.int64)).argmax()) if np.all(row >= 0) else float(np.median(row)) for row in nbr_y], dtype=np.float32)
        return preds, nbr_y, dist


def _dtree_fit_one(x, y, sw, max_depth, is_reg, worker):
    np = _import_numpy()
    xa = np.ascontiguousarray(x, dtype="<f8")
    ya = np.ascontiguousarray(y, dtype="<f8").reshape(-1)
    swa = np.ascontiguousarray(sw, dtype="<f8").reshape(-1)
    n, dim = xa.shape
    md = max(1, min(5, int(max_depth)))
    out = np.empty(4 + 63 * 28, dtype=np.uint8)
    hdr = struct.pack("<6H", 209, 0, n, dim, md, 1 if is_reg else 0)
    _exec(hdr + xa.tobytes() + ya.tobytes() + swa.tobytes(), out, worker)
    raw = out.tobytes()
    off = 4
    nf = np.frombuffer(raw[off : off + 63 * 4], dtype="<u4").copy(); off += 63 * 4
    nt = np.frombuffer(raw[off : off + 63 * 8], dtype="<f8").copy(); off += 63 * 8
    nl = np.frombuffer(raw[off : off + 63 * 4], dtype="<u4").copy(); off += 63 * 4
    nr = np.frombuffer(raw[off : off + 63 * 4], dtype="<u4").copy(); off += 63 * 4
    nv = np.frombuffer(raw[off : off + 63 * 8], dtype="<f8").copy()
    return (nf, nt, nl, nr, nv)


def _dtree_predict_one(tree, x):
    np = _import_numpy()
    nf, nt, nl, nr, nv = tree
    xa = np.asarray(x, dtype=np.float64)
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    preds = np.empty(len(xa), dtype=np.float64)
    for i, row in enumerate(xa):
        cur = 0
        for _ in range(16):
            f = int(nf[cur])
            if f == 0xFFFFFFFF:
                break
            nxt = int(nl[cur]) if row[f] <= nt[cur] else int(nr[cur])
            if nxt == 0xFFFFFFFF or nxt >= 63:
                break
            cur = nxt
        preds[i] = nv[cur]
    return preds


class DTrees:
    """Verified CART Decision Tree classifier/regressor (op 209 sub 0)."""

    def __init__(self, max_depth=4, is_regression=False, *, worker=None):
        self.max_depth = max(1, min(5, int(max_depth)))
        self.is_regression = bool(is_regression)
        self.worker = worker
        self._tree = None

    def train(self, samples, responses, sample_weights=None):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        y = np.asarray(responses, dtype=np.float64).reshape(-1)
        sw = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        self._tree = _dtree_fit_one(x, y, sw, self.max_depth, self.is_regression, self.worker)
        return True

    def predict(self, samples):
        if self._tree is None:
            raise ValueError("DTrees must be trained before calling predict()")
        np = _import_numpy()
        return _dtree_predict_one(self._tree, samples).astype(np.float32)


class RTrees:
    """Verified Random Forest ensemble backed by pure-Rattle CART trees (op 209 sub 0)."""

    def __init__(self, n_trees=15, max_depth=4, is_regression=False, seed=42, *, worker=None):
        self.n_trees = max(1, int(n_trees))
        self.max_depth = max(1, min(5, int(max_depth)))
        self.is_regression = bool(is_regression)
        self.seed = int(seed)
        self.worker = worker
        self._trees = []

    def train(self, samples, responses):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        y = np.asarray(responses, dtype=np.float64).reshape(-1)
        n = len(y)
        rng = np.random.default_rng(self.seed)
        self._trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n)
            self._trees.append(_dtree_fit_one(x[idx], y[idx], np.ones(n, dtype=np.float64), self.max_depth, self.is_regression, self.worker))
        return True

    def predict(self, samples):
        if not self._trees:
            raise ValueError("RTrees must be trained before calling predict()")
        np = _import_numpy()
        all_p = np.stack([_dtree_predict_one(t, samples) for t in self._trees], axis=0)
        if self.is_regression:
            return all_p.mean(axis=0).astype(np.float32)
        out = np.array([float(np.bincount(np.maximum(0, np.rint(all_p[:, i]).astype(np.int64))).argmax()) for i in range(all_p.shape[1])], dtype=np.float32)
        return out


class Boost:
    """Verified AdaBoost binary classifier backed by pure-Rattle weighted CART stumps/trees (op 209 sub 0)."""

    def __init__(self, weak_count=15, max_depth=2, *, worker=None):
        self.weak_count = max(1, int(weak_count))
        self.max_depth = max(1, min(5, int(max_depth)))
        self.worker = worker
        self._learners = []

    def train(self, samples, responses):
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        y_raw = np.asarray(responses, dtype=np.float64).reshape(-1)
        y_bin = np.where(y_raw > 0, 1.0, 0.0)
        y_pm = np.where(y_raw > 0, 1.0, -1.0)
        n = len(y_bin)
        w = np.full(n, 1.0 / n, dtype=np.float64)
        self._learners = []
        for _ in range(self.weak_count):
            tree = _dtree_fit_one(x, y_bin, w, self.max_depth, False, self.worker)
            pred = np.where(_dtree_predict_one(tree, x) > 0.5, 1.0, -1.0)
            err = float(np.sum(w[pred != y_pm]))
            err = max(1e-6, min(1.0 - 1e-6, err))
            alpha = 0.5 * float(np.log((1.0 - err) / err))
            self._learners.append((tree, alpha))
            w = w * np.exp(-alpha * y_pm * pred)
            w_sum = float(np.sum(w))
            if w_sum > 0:
                w /= w_sum
        return True

    def predict(self, samples):
        if not self._learners:
            raise ValueError("Boost must be trained before calling predict()")
        np = _import_numpy()
        score = np.zeros(len(np.asarray(samples).reshape(-1, np.asarray(samples).shape[-1])), dtype=np.float64)
        for tree, alpha in self._learners:
            pred = np.where(_dtree_predict_one(tree, samples) > 0.5, 1.0, -1.0)
            score += alpha * pred
        return np.where(score >= 0.0, 1.0, -1.0).astype(np.float32)


class ANN_MLP:
    """Verified 2-layer Feedforward Neural Network (tanh hidden + linear output) trained via pure-Rattle backprop SGD (op 209 sub 1)."""

    def __init__(self, layer_sizes=(2, 8, 1), lr=0.05, epochs=100, seed=42, *, worker=None):
        self.layer_sizes = tuple(int(s) for s in layer_sizes)
        if len(self.layer_sizes) != 3:
            raise ValueError("ANN_MLP requires 3-tuple layer_sizes=(in, hidden, out)")
        self.lr = float(lr)
        self.epochs = max(1, min(200, int(epochs)))
        self.seed = int(seed)
        self.worker = worker
        self._w1 = self._b1 = self._w2 = self._b2 = None

    def train(self, samples, responses):
        np = _import_numpy()
        di, dh, do = self.layer_sizes
        x = np.ascontiguousarray(samples, dtype="<f8").reshape(-1, di)
        y = np.ascontiguousarray(responses, dtype="<f8").reshape(-1, do)
        rng = np.random.default_rng(self.seed)
        w1 = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(di, dh)), dtype="<f8")
        b1 = np.zeros(dh, dtype="<f8")
        w2 = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(dh, do)), dtype="<f8")
        b2 = np.zeros(do, dtype="<f8")
        out = np.empty(di * dh + dh + dh * do + do, dtype="<f8")
        hdr = struct.pack("<7Hd", 209, 1, len(x), di, dh, do, self.epochs, self.lr)
        _exec(hdr + x.tobytes() + y.tobytes() + w1.tobytes() + b1.tobytes() + w2.tobytes() + b2.tobytes(), out, self.worker)
        p = 0
        self._w1 = out[p : p + di * dh].reshape(di, dh).copy(); p += di * dh
        self._b1 = out[p : p + dh].copy(); p += dh
        self._w2 = out[p : p + dh * do].reshape(dh, do).copy(); p += dh * do
        self._b2 = out[p : p + do].copy()
        return True

    def predict(self, samples):
        if self._w1 is None or self._b1 is None or self._w2 is None or self._b2 is None:
            raise ValueError("ANN_MLP must be trained before calling predict()")
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64).reshape(-1, self.layer_sizes[0])
        h = np.tanh(x @ self._w1 + self._b1)
        return (h @ self._w2 + self._b2).astype(np.float32)


class EM:
    """Verified Expectation-Maximization Gaussian Mixture Model (op 209 sub 2)."""

    def __init__(self, n_clusters=2, max_iters=30, *, worker=None):
        self.n_clusters = max(1, min(16, int(n_clusters)))
        self.max_iters = max(1, min(100, int(max_iters)))
        self.worker = worker
        self.means_ = None
        self.vars_ = None
        self.weights_ = None

    def trainEM(self, samples):
        np = _import_numpy()
        x = np.ascontiguousarray(samples, dtype="<f8")
        n, dim = x.shape
        k = min(self.n_clusters, n)
        idx = np.linspace(0, n - 1, k, dtype=int)
        means = np.ascontiguousarray(x[idx], dtype="<f8")
        vars_ = np.full((k, dim), max(1.0, float(np.var(x))), dtype="<f8")
        wts = np.full(k, 1.0 / k, dtype="<f8")
        out = np.empty((k * dim * 2 + k) * 8 + n * 4, dtype=np.uint8)
        hdr = struct.pack("<6H", 209, 2, n, dim, k, self.max_iters)
        _exec(hdr + x.tobytes() + means.tobytes() + vars_.tobytes() + wts.tobytes(), out, self.worker)
        raw = out.tobytes()
        off = 0
        self.means_ = np.frombuffer(raw[off : off + k * dim * 8], dtype="<f8").reshape(k, dim).copy(); off += k * dim * 8
        self.vars_ = np.frombuffer(raw[off : off + k * dim * 8], dtype="<f8").reshape(k, dim).copy(); off += k * dim * 8
        self.weights_ = np.frombuffer(raw[off : off + k * 8], dtype="<f8").copy(); off += k * 8
        labels = np.frombuffer(raw[off : off + n * 4], dtype="<u4").astype(np.int32).copy()
        return True, labels

    def predict(self, samples):
        if self.weights_ is None or self.means_ is None or self.vars_ is None:
            raise ValueError("EM must be trained before calling predict()")
        np = _import_numpy()
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        k = len(self.weights_)
        logp = np.zeros((len(x), k), dtype=np.float64)
        for c in range(k):
            v = np.maximum(self.vars_[c], 1e-4)
            logp[:, c] = np.log(max(float(self.weights_[c]), 1e-12)) - 0.5 * np.sum(np.log(v) + ((x - self.means_[c]) ** 2) / v, axis=1)
        return np.argmax(logp, axis=1).astype(np.int32)

