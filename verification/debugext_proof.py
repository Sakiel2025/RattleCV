"""Contracts for diff_heatmap, compare, tensor_view and inspect_detections (completing C_debug 8/8)."""
import ast
import hashlib
from fractions import Fraction
from pathlib import Path
from registry_proof import ROOT, PKG

HERE = Path(__file__).resolve().parent

SPECS = {
    "diff_heatmap": ("struct.pack('<5H', 102, w, h, th, gn)", "struct.unpack('<BQQQII', raw[:33])"),
    "compare": ("create_trackbar('err_thresh'", "create_trackbar('gain'"),
    "tensor_view": ("if not arr.size:", "np.hypot(f[:, :, 0], f[:, :, 1])"),
    "inspect_detections": ("div = (best_fp32 > iou_t) != (best_exact > iou_frac)", "if len(scores_arr) != n or len(classes_arr) != n:"),
}

CONTROLS = {k: ["wrong_" + k + "_contract"] for k in SPECS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def find_fn(tree, name):
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(len(matches) == 1, "missing " + name)
    return matches[0]


def check_one(node, name, cli):
    src = ast.unparse(node)
    p1, p2 = SPECS[name]
    need(p1 in src and p2 in src, name)
    if name == "diff_heatmap":
        need("float('inf') if mse == 0.0" in src and "if th > 1 and max_d:" in src, "diff_psnr_exact")
        blk102 = cli.split("if op == 102 {")[1].split("\n    }", 1)[0]
        need("diff_stats_and_heatmap_rgb(" in blk102, "op102")
    if name == "tensor_view":
        need("np.isnan(f).sum()" in src and "np.isposinf(f).sum()" in src and "np.isneginf(f).sum()" in src, "tensor_anom")
    if name == "inspect_detections":
        need("adaptive_detect(" in src and "_exact_iou_fraction(prev, bx)" in src and "_fp32_iou(np, prev, bx)" in src, "inspect_iou")


def verify():
    import rattlecv as cv
    from rattlecv import _debug
    path = PKG / "_debug.py"
    cli_path = ROOT / "extra_cli/src/main.rt"
    tree = ast.parse(path.read_bytes())
    cli = cli_path.read_text(encoding="utf8")

    # Verify exact rational IoU law on disjoint, identical, and 1/3-overlap boxes
    need(_debug._exact_iou_fraction((0, 0, 10, 10), (20, 20, 30, 30)) == Fraction(0), "iou_disjoint")
    need(_debug._exact_iou_fraction((0, 0, 10, 10), (0, 0, 10, 10)) == Fraction(1), "iou_identical")
    need(_debug._exact_iou_fraction((0, 0, 2, 2), (1, 0, 3, 2)) == Fraction(1, 3), "iou_third")

    mut_pairs = {
        "diff_heatmap": ("struct.pack('<5H', 102, w, h, th, gn)", "struct.pack('<5H', 103, w, h, th, gn)"),
        "compare": ("create_trackbar('gain'", "create_trackbar('other'"),
        "tensor_view": ("if not arr.size:", "if arr.size < 0:"),
        "inspect_detections": ("(best_fp32 > iou_t) != (best_exact > iou_frac)", "False"),
    }

    for name in SPECS:
        need(getattr(cv, name) is getattr(_debug, name) and cv.__all__.count(name) == 1, name)
        fn = find_fn(tree, name)
        check_one(fn, name, cli)
        src = ast.unparse(fn)
        old, new = mut_pairs[name]
        need(src.count(old) == 1, "mut_target " + name)
        mutated = ast.parse(src.replace(old, new)).body[0]
        try:
            check_one(mutated, name, cli)
        except ValueError:
            pass
        else:
            raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [path, cli_path, Path(__file__), HERE / "debugext-contract.md", HERE / "debugext_linux.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
