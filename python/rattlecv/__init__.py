"""Unified Python entry point for RattleCV verified computer vision kernels."""

from ._core import Frame, command, detect, encode, run_batch
from ._extra import (
    adaptive_classify,
    associate_greedy,
    bilinear_q8,
    diou_above,
    giou_above,
    soft_nms_score,
)

__version__ = "0.1.0a2"

__all__ = [
    "__version__",
    "Frame",
    "command",
    "encode",
    "run_batch",
    "detect",
    "giou_above",
    "diou_above",
    "soft_nms_score",
    "adaptive_classify",
    "associate_greedy",
    "bilinear_q8",
    "Worker",
    "adaptive_detect",
]


def __getattr__(name: str):
    if name == "Worker":
        from native_worker import Worker
        return Worker
    if name == "adaptive_detect":
        from adaptive import detect as adaptive_detect
        return adaptive_detect
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
