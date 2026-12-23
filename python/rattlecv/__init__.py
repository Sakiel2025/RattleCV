"""Unified Python entry point for RattleCV verified computer vision kernels."""

from ._numpy import nms
from ._resize import resize
from ._imgproc import (
    KalmanBox,
    ROTATE_180,
    ROTATE_90_CLOCKWISE,
    ROTATE_90_COUNTERCLOCKWISE,
    box_blur_3x3,
    calc_hist,
    canny,
    clip_rect,
    conv3x3_i32,
    copy_make_border,
    crop_roi,
    dilate_3x3,
    equalize_hist,
    erode_3x3,
    flip,
    gaussian_blur_3x3,
    letterbox,
    letterbox_unmap_rect,
    otsu_threshold,
    rect32_iou_above,
    rgb_to_gray,
    rgb_to_hsv,
    rotate,
    sobel_mag_3x3,
    swap_rb,
    threshold_binary,
    undistort,
    warp_affine,
    warp_perspective,
)
from ._core import Frame, command, detect, encode, run_batch
from ._extra import (
    adaptive_classify,
    associate_greedy,
    bilinear_q8,
    diou_above,
    giou_above,
    soft_nms_score,
)

__version__ = "0.4.0a1"

__all__ = [
    "__version__",
    "nms",
    "resize",
    "rgb_to_gray",
    "swap_rb",
    "copy_make_border",
    "flip",
    "threshold_binary",
    "box_blur_3x3",
    "calc_hist",
    "canny",
    "conv3x3_i32",
    "crop_roi",
    "equalize_hist",
    "gaussian_blur_3x3",
    "erode_3x3",
    "dilate_3x3",
    "rotate",
    "ROTATE_90_CLOCKWISE",
    "ROTATE_180",
    "ROTATE_90_COUNTERCLOCKWISE",
    "warp_affine",
    "warp_perspective",
    "sobel_mag_3x3",
    "otsu_threshold",
    "rect32_iou_above",
    "rgb_to_hsv",
    "undistort",
    "clip_rect",
    "letterbox_unmap_rect",
    "KalmanBox",
    "letterbox",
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
    "ExtraWorker",
    "adaptive_detect",
]


def __getattr__(name: str):
    if name == "Worker":
        from native_worker import Worker
        return Worker
    if name == "ExtraWorker":
        from native_worker import ExtraWorker
        return ExtraWorker
    if name == "adaptive_detect":
        from adaptive import detect as adaptive_detect
        return adaptive_detect
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
