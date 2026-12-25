"""Backward-compatible shim; prefer `import rattlecv as rcv`."""

from rattlecv._extra import (
    ROOT,
    adaptive_classify,
    associate_greedy,
    bilinear_q8,
    diou_above,
    giou_above,
    soft_nms_score,
)

__all__ = [
    "ROOT",
    "giou_above",
    "diou_above",
    "soft_nms_score",
    "adaptive_classify",
    "associate_greedy",
    "bilinear_q8",
]
