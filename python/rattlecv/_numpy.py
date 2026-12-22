"""Vectorized adapter for the same u16 protocol as Frame and detect."""
from ._core import _run_packet, _threshold, _word


def _check_words(a, name):
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if a.size and ((a.dtype.kind == "i" and a.min() < 0)
                   or (a.itemsize > 2 and a.max() > 65535)):
        raise ValueError(f"{name} must be in [0, 65535]")


def nms(boxes, scores, class_ids=None, *, minimum=0, p=1, q=2, worker=None):
    """Return a 1-D NumPy intp array of retained original indices.

    boxes is (N, 4) half-open xyxy, scores and optional class_ids are (N,).
    All inputs are integers in [0, 65535], with at most 65535 boxes. Omitted
    class_ids means a single class. Scores >= minimum are processed in stable
    descending order. Only same-class IoU strictly above p/q suppresses a box.
    Pass an open rattlecv.Worker to amortize process startup across frames.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("nms requires rattlecv[numpy]") from exc

    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    n = _word(len(boxes))
    minimum = _word(minimum)
    p, q = _threshold(p, q)
    if scores.shape != (n,):
        raise ValueError("scores must have shape (N,)")
    _check_words(boxes, "boxes")
    _check_words(scores, "scores")
    if class_ids is not None:
        class_ids = np.asarray(class_ids)
        if class_ids.shape != (n,):
            raise ValueError("class_ids must have shape (N,)")
        _check_words(class_ids, "class_ids")
    if (boxes[:, :2] >= boxes[:, 2:]).any():
        raise ValueError("empty or reversed rectangle")

    # One contiguous allocation. Strided and big-endian inputs are converted
    # directly into their final little-endian columns without Python row loops.
    words = np.empty(5 + 6*n, dtype="<u2")
    words[:5] = (1, n, minimum, p, q)
    rows = words[5:].reshape(n, 6)
    rows[:, :4] = boxes
    rows[:, 4] = 0 if class_ids is None else class_ids
    rows[:, 5] = scores
    packet = memoryview(words).cast("B")
    if worker is None:
        raw = _run_packet(packet)
        if len(raw) < 2 or len(raw) % 2 or raw[-2:] != b"\xff\xff":
            raise RuntimeError("invalid cvpipe response")
        indices = np.frombuffer(raw, dtype="<u2")[:-1]
    else:
        raw, count = worker._exchange(packet, n)
        indices = np.frombuffer(raw, dtype="<u2", count=count)
    if len(indices) > n or (indices.size and indices.max() >= n):
        raise RuntimeError("invalid output index")
    return indices.astype(np.intp)
