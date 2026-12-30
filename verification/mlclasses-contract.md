# Classical machine-learning estimator class contracts (SVM, KNearest, DTrees, RTrees, Boost, ANN_MLP, EM)

These 7 `C_class` contracts verify construction bounds, initial untrained
invariants, failure-state `ValueError` guards, method inventories, and Rattle
`extra_cli` wire-protocol dispatch (`op 203`, `op 205`, `op 209`) in
`python/rattlecv/_ml.py`:

1. **`SVM(c_reg=0.01, lr=0.05, epochs=100, *, worker=None)`**:
   - Clamps `epochs` to `[1, 200]`, initializes `weights = None`, `bias = 0.0`.
   - `predict()` raises `ValueError` if `self.weights is None`.
   - `train()` maps responses `> 0` to `+1.0` else `-1.0`, packs `<4H2d` `op 205`,
     stores `(weights, bias)`, returns `True`. `predict()` returns `float32` `±1.0`.

2. **`KNearest(*, worker=None)`**:
   - Initializes `_x = None`, `_y = None`.
   - `findNearest()` raises `ValueError` if `_x is None or _y is None`.
   - `train()` stores contiguous float64 `_x` and flattened `_y`, returns `True`.
   - `findNearest(samples, k=3)` calls `_knn_l2_exec` (`op 203 sub 1`) and returns `(preds, nbr_y, dist)`.

3. **`DTrees(max_depth=4, is_regression=False, *, worker=None)`**:
   - Clamps `max_depth` to `[1, 5]`, initializes `_tree = None`.
   - `predict()` raises `ValueError` if `_tree is None`.
   - `train()` calls `_dtree_fit_one` (`op 209 sub 0`) and `predict()` traverses `_dtree_predict_one` returning `float32`.

4. **`RTrees(n_trees=15, max_depth=4, is_regression=False, seed=42, *, worker=None)`**:
   - Clamps `n_trees >= 1` and `max_depth in [1, 5]`, initializes `_trees = []`.
   - `predict()` raises `ValueError` if `not self._trees`.
   - `train()` fits `n_trees` seeded bootstrap CART trees (`op 209 sub 0`);
     `predict()` averages for regression or majority-votes for classification.

5. **`Boost(weak_count=15, max_depth=2, *, worker=None)`**:
   - Clamps `weak_count >= 1` and `max_depth in [1, 5]`, initializes `_learners = []`.
   - `predict()` raises `ValueError` if `not self._learners`.
   - `train()` runs AdaBoost with clamped error `err in [1e-6, 1 - 1e-6]` and
     `alpha = 0.5 * log((1 - err) / err)`; `predict()` returns `float32` `±1.0`.

6. **`ANN_MLP(layer_sizes=(2, 8, 1), lr=0.05, epochs=100, seed=42, *, worker=None)`**:
   - Requires `len(layer_sizes) == 3` (`ValueError` otherwise), clamps `epochs in [1, 200]`, initializes `_w1/_b1/_w2/_b2 = None`.
   - `predict()` raises `ValueError` if any weight/bias is `None`.
   - `train()` dispatches `op 209 sub 1` (`<7Hd`); `predict()` computes `tanh(x @ W1 + b1) @ W2 + b2` as `float32`.

7. **`EM(n_clusters=2, max_iters=30, *, worker=None)`**:
   - Clamps `n_clusters in [1, 16]` and `max_iters in [1, 100]`, initializes `means_/vars_/weights_ = None`.
   - `predict()` raises `ValueError` if untrained (`means_/vars_/weights_ is None`).
   - `trainEM()` dispatches `op 209 sub 2` (`<6H`) and returns `(True, labels)`; `predict()` returns `int32` argmax log-likelihood cluster indices.
