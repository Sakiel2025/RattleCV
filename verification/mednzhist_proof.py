"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for median_blur_3x3, find_non_zero and equalize_hist."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "median_blur_3x3": ["wrong_median_blur_3x3"],
    "find_non_zero": ["wrong_find_non_zero"],
    "equalize_hist": ["wrong_equalize_hist"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "median_blur_3x3_op48": ("median_blur_3x3", "return _planar_op(image, 48, worker)", "return _planar_op(image, 49, worker)"),
    "find_non_zero_op108": ("find_non_zero", "struct.pack('<3HI', 108, sw, sh, mp)", "struct.pack('<3HI', 109, sw, sh, mp)"),
    "equalize_hist_op36": ("equalize_hist", "struct.pack('<3H', 36, sw, sh)", "struct.pack('<3H', 37, sw, sh)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_med = ast.unparse(fns["median_blur_3x3"])
    require("return _planar_op(image, 48, worker)" in s_med, "median_blur_3x3")

    s_fnz = ast.unparse(fns["find_non_zero"])
    require(
        "mp = min(int(max_pts), 262144)" in s_fnz
        and "struct.pack('<3HI', 108, sw, sh, mp)" in s_fnz
        and "_exec_var_raw(" in s_fnz
        and "np.empty((0, 2), dtype=np.int32)" in s_fnz,
        "find_non_zero",
    )

    s_eq = ast.unparse(fns["equalize_hist"])
    require(
        "struct.pack('<3H', 36, sw, sh)" in s_eq
        and "worker.exchange_hdr_into(header, plane, out)" in s_eq
        and "_exec(header + plane.tobytes(), out, None)" in s_eq,
        "equalize_hist",
    )

    for op, kernel in [
        (48, "median_blur_3x3_gray("),
        (108, "find_non_zero_gray("),
        (36, "equalize_hist_gray("),
    ]:
        blk = cli.split(f"if op == {op} {{")[1].split("\n    }", 1)[0]
        require(kernel in blk, f"op{op}")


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
    for p in [path, cli_path, Path(__file__), HERE / "mednzhist-contract.md", HERE / "mednzhist_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
