"""Generate or verify python/rattlecv/_assets/algorithm_registry.json from live exports."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

REGISTRY_PATH = ROOT / "python" / "rattlecv" / "_assets" / "algorithm_registry.json"

REVIEW_PENDING = {
    "dehaze_dcp": (
        "Patent screening review_pending (refs: US9754356B2, CN117541502B, US12597227B2). "
        "Standalone implementation uses global atmospheric light and scalar omega without "
        "per-pixel fog-strength weighting; combined pipelines with guided filtering warrant "
        "jurisdiction-specific FTO review. Not disabled by default."
    ),
    "guided_filter": (
        "Patent screening review_pending (ref: US9754356B2). Standalone implementation uses "
        "box-mean cov/(var+eps) linear regression; combined usage inside dark-channel dehazing "
        "pipelines warrants claim-level review. Not disabled by default."
    ),
    "bytetrack_associate": (
        "Patent screening review_pending (ref: CN119444800B). Standalone function performs "
        "stateless two-stage IoU/Hungarian matching without maintaining track history or "
        "post-association overlap arbitration; downstream full tracker pipelines should be "
        "reviewed separately. Not disabled by default."
    ),
    "optical_flow_bm": (
        "Patent screening review_pending (refs: CN108352074B, US10268901B2). Standalone block "
        "matching is independent; chaining BM integer initialization directly into pyramidal LK "
        "refinement warrants combined-pipeline review. Not disabled by default."
    ),
    "optical_flow_pyr_lk": (
        "Patent screening review_pending (refs: CN108352074B, US10268901B2). Standalone "
        "pyramidal LK initializes from zero displacement; chaining external BM initialization "
        "into pyramidal LK warrants combined-pipeline review. Not disabled by default."
    ),
    "laplacian_blend": (
        "Patent screening review_pending (ref: US10497094B2). Standalone multi-band blending "
        "uses caller-specified pyramid levels without overlap-adaptive band modification or "
        "final-band bandwidth derivation; custom overlap workflows warrant review. Not disabled by default."
    ),
}

FUNCTIONAL_AND_SAFETY = {
    "detect", "nms", "run_batch", "giou_above", "diou_above", "soft_nms_score",
    "adaptive_classify", "adaptive_detect", "associate_greedy", "bilinear_q8",
    "resize", "rgb_to_gray", "swap_rb", "flip", "rotate", "copy_make_border",
    "threshold_binary", "otsu_threshold", "gaussian_blur_3x3", "erode_3x3",
    "dilate_3x3", "sobel_mag_3x3", "box_blur_3x3", "calc_hist", "equalize_hist",
    "hungarian", "obb_iou", "obb_nms", "wbf",
}

CONTRIB_NAMES = {
    "dehaze_dcp", "retinex_msrcr", "slic", "umap_embed", "guided_filter", "ssim",
    "wbf", "obb_iou", "obb_nms", "bytetrack_associate", "marching_squares",
    "laplacian_blend", "ciou", "SVM", "KNearest", "Stitcher",
}

EXPERIMENTAL_NAMES = {
    "PipelineInspector", "pipeline", "tensor_view", "export_case",
    "verify_case", "inspect_detections", "capture_on", "compare", "diff_heatmap",
}

PURE_PYTHON_HELPERS = {
    "split", "merge", "extract_channel", "insert_channel", "mix_channels",
    "hconcat", "vconcat", "repeat", "transpose", "sum_elems", "mean", "norm",
    "reduce", "reduce_arg_min", "reduce_arg_max", "sort", "sort_idx",
    "check_range", "get_optimal_dft_size", "compute_correspond_epilines",
    "sampson_distance", "get_optimal_new_camera_matrix", "estimate_affine_partial_2d",
    "decompose_projection_matrix", "calibration_matrix_values", "is_contour_convex",
    "convexity_defects", "invert_affine_transform", "get_gabor_kernel",
    "create_hanning_window", "compare_hist", "calc_back_project", "clip_line",
    "ellipse2poly", "compute_ecc", "write_optical_flow", "read_optical_flow",
    "reproject_image_to_3d", "stereo_rectify", "group_rectangles", "images_from_blob",
    "have_image_reader", "have_image_writer", "aruco_generate_marker", "encode", "command",
}


def build_registry() -> dict:
    import rattlecv as rcv

    lazy_names = ("Worker", "ExtraWorker", "ExtraWorkerPool", "adaptive_detect")
    all_names = list(rcv.__all__) + [n for n in lazy_names if n not in rcv.__all__]

    entries = {}
    for name in sorted(set(all_names)):
        obj = getattr(rcv, name)
        mod = getattr(obj, "__module__", "") or ""
        if isinstance(obj, (int, float, str)):
            kind = "constant"
            backend = "none"
            vscope = "unknown"
            mod = "rattlecv"
        elif inspect.isclass(obj):
            kind = "class"
            if mod.endswith("._debug"):
                backend = "python"
                vscope = "python_composition"
            elif mod.endswith("._nonfree"):
                backend = "python"
                vscope = "unknown"
            elif name in ("Worker", "Frame"):
                backend = "cvpipe"
                vscope = "safety_and_termination"
            elif name in ("ExtraWorker", "ExtraWorkerPool"):
                backend = "cvextra"
                vscope = "safety_and_termination"
            elif name in ("KeyPoint", "DMatch"):
                backend = "python"
                vscope = "unknown"
            else:
                backend = "cvextra"
                vscope = "safety_and_termination"
        elif mod.endswith("._gui"):
            kind = "gui"
            backend = "cvgui"
            vscope = "safety_and_termination"
        elif mod.endswith("._debug"):
            kind = "debug"
            backend = "python"
            vscope = "python_composition"
        elif mod.endswith("._nonfree"):
            kind = "nonfree_api"
            backend = "cvnonfree" if name == "nonfree_enabled" else "python"
            vscope = "unknown"
        else:
            kind = "operator"
            if name in ("detect", "run_batch", "nms"):
                backend = "cvpipe"
            elif name in PURE_PYTHON_HELPERS:
                backend = "python"
            else:
                backend = "cvextra"
            if name in FUNCTIONAL_AND_SAFETY:
                vscope = "functional_and_safety"
            elif name in PURE_PYTHON_HELPERS:
                vscope = "python_composition"
            else:
                vscope = "safety_and_termination"

        maturity = (
            "experimental" if name in EXPERIMENTAL_NAMES
            else "contrib" if name in CONTRIB_NAMES
            else "main"
        )
        dist_status = "review_pending" if name in REVIEW_PENDING else "unreviewed"
        entries[name] = {
            "kind": kind,
            "module": mod,
            "backend": backend,
            "maturity": maturity,
            "distribution_status": dist_status,
            "requires_nonfree": False,
            "verification_scope": vscope,
            "review_notes": REVIEW_PENDING.get(name, ""),
            "restriction_details": None,
        }

    return {
        "schema_version": 1,
        "default_nonfree_enabled": False,
        "restricted_algorithms": [],
        "entries": entries,
    }


def main() -> int:
    reg = build_registry()
    rendered = json.dumps(reg, indent=2, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        if not REGISTRY_PATH.is_file():
            print(f"Missing registry: {REGISTRY_PATH}", file=sys.stderr)
            return 1
        current = REGISTRY_PATH.read_text(encoding="utf-8")
        if current != rendered:
            print("algorithm_registry.json is out of sync with public exports; run `python3 scripts/sync_registry.py`.", file=sys.stderr)
            return 1
        print(f"Registry OK ({len(reg['entries'])} symbols, 0 restricted).")
        return 0
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(rendered, encoding="utf-8")
    kinds = {}
    statuses = {}
    for e in reg["entries"].values():
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        statuses[e["distribution_status"]] = statuses.get(e["distribution_status"], 0) + 1
    print(f"Wrote {REGISTRY_PATH}: {len(reg['entries'])} symbols | kinds={kinds} | statuses={statuses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
