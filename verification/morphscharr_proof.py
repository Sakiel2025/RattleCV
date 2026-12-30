"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for erode_5x5, dilate_5x5 and scharr."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "erode_5x5": ["wrong_erode_5x5"],
    "dilate_5x5": ["wrong_dilate_5x5"],
    "scharr": ["wrong_scharr_3x3"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "erode_5x5_op52_mode0": ("erode_5x5", "struct.pack('<4H', 52, sw, sh, 0)", "struct.pack('<4H', 52, sw, sh, 1)"),
    "dilate_5x5_op52_mode1": ("dilate_5x5", "struct.pack('<4H', 52, sw, sh, 1)", "struct.pack('<4H', 52, sw, sh, 0)"),
    "scharr_op110": ("scharr", "struct.pack('<6H', 110, sw, sh, 1 if dx == 1 else 0, int(border_type), int(border_value))", "struct.pack('<6H', 111, sw, sh, 1 if dx == 1 else 0, int(border_type), int(border_value))"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_er = ast.unparse(fns["erode_5x5"])
    require(
        "struct.pack('<4H', 52, sw, sh, 0)" in s_er
        and "_exec(payload, out_planes, worker)" in s_er,
        "erode_5x5",
    )

    s_di = ast.unparse(fns["dilate_5x5"])
    require(
        "struct.pack('<4H', 52, sw, sh, 1)" in s_di
        and "_exec(payload, out_planes, worker)" in s_di,
        "dilate_5x5",
    )

    s_sc = ast.unparse(fns["scharr"])
    require(
        "if (int(dx), int(dy)) not in ((1, 0), (0, 1)):" in s_sc
        and "struct.pack('<6H', 110, sw, sh, 1 if dx == 1 else 0, int(border_type), int(border_value))" in s_sc
        and "out = np.empty((sh, sw), dtype='<i4')" in s_sc,
        "scharr",
    )

    blk52 = cli.split("if op == 52 {")[1].split("\n    }", 1)[0]
    require("erode_5x5_gray(" in blk52 and "dilate_5x5_gray(" in blk52, "op52")

    blk110 = cli.split("if op == 110 {")[1].split("\n    }", 1)[0]
    require("scharr_3x3_i32_gray(" in blk110, "op110")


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
    for p in [path, cli_path, Path(__file__), HERE / "morphscharr-contract.md", HERE / "morphscharr_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
