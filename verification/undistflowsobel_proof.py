"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for undistort_points, optical_flow_bm and sobel."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "undistort_points": ["wrong_undistort_point_q16"],
    "optical_flow_bm": ["wrong_optical_flow_bm"],
    "sobel": ["wrong_sobel_sep_i32"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "undistort_points_op54": (
        "undistort_points",
        "struct.pack('<2H9i', 54, n_pts, *q16)",
        "struct.pack('<2H9i', 55, n_pts, *q16)",
    ),
    "optical_flow_bm_op63": (
        "optical_flow_bm",
        "struct.pack('<6H', 63, w, h, n_pts, wr, md)",
        "struct.pack('<6H', 64, w, h, n_pts, wr, md)",
    ),
    "sobel_op96": (
        "sobel",
        "struct.pack('<8H', 96, sw, sh, dx_i, dy_i, k, bm, bv)",
        "struct.pack('<8H', 97, sw, sh, dx_i, dy_i, k, bm, bv)",
    ),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_und = ast.unparse(fns["undistort_points"])
    require(
        "n_pts > 65535" in s_und
        and "K.shape != (3, 3)" in s_und
        and "struct.pack('<2H9i', 54, n_pts, *q16)" in s_und,
        "undistort_points",
    )

    s_bm = ast.unparse(fns["optical_flow_bm"])
    require(
        "allow_channels=(1,)" in s_bm
        and "n_pts > 16384" in s_bm
        and "struct.pack('<6H', 63, w, h, n_pts, wr, md)" in s_bm,
        "optical_flow_bm",
    )

    s_sob = ast.unparse(fns["sobel"])
    require(
        "3 <= k <= 15" in s_sob
        and "k % 2 == 1" in s_sob
        and "struct.pack('<8H', 96, sw, sh, dx_i, dy_i, k, bm, bv)" in s_sob,
        "sobel",
    )

    for op, kernel in [
        (54, "undistort_point_q16("),
        (63, "optical_flow_bm_gray("),
        (96, "sobel_sep_i32_gray("),
    ]:
        blk = cli.split(f"if op == {op} {{")[1].split("\n    }", 1)[0]
        require(kernel in blk, f"op{op}:{kernel}")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc as m
    for name in CONTROLS:
        require(getattr(cv, name) is getattr(m, name) and cv.__all__.count(name) == 1, name)
    path = ROOT / "python/rattlecv/_imgproc.py"
    cli_path = ROOT / "extra_cli/src/main.rt"
    py_src = path.read_text(encoding="utf8")
    cli = cli_path.read_text(encoding="utf8")
    tree = ast.parse(py_src)
    check_wrappers(tree, cli)

    for mname, (fn_name, old, new) in MUTANTS.items():
        f_src = ast.unparse([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name][0])
        require(f_src.count(old) == 1, mname + ":" + old)
        mut_py = py_src.replace(old, new) if py_src.count(old) == 1 else py_src.replace(old.replace("'", '"'), new.replace("'", '"'))
        require(mut_py != py_src, "mut_no_change " + mname)
        try:
            check_wrappers(ast.parse(mut_py), cli)
        except Exception:
            pass
        else:
            raise ValueError("missed " + mname)

    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [path, cli_path, Path(__file__), HERE / "undistflowsobel-contract.md", HERE / "undistflowsobel_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
