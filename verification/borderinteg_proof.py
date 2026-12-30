"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for copy_make_border and integral."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "copy_make_border": ["wrong_border_value", "wrong_copy_make_border_hwc3", "wrong_copy_make_border_ext"],
    "integral": ["wrong_integral_image_u64"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "copy_make_border_op12": ("copy_make_border", "struct.pack('<8H', 12, sw, sh, top, bottom, left, right, v)", "struct.pack('<8H', 13, sw, sh, top, bottom, left, right, v)"),
    "copy_make_border_op44": ("copy_make_border", "struct.pack('<10H', 44, sw, sh, top, bottom, left, right, vals[0], vals[1], vals[2])", "struct.pack('<10H', 45, sw, sh, top, bottom, left, right, vals[0], vals[1], vals[2])"),
    "copy_make_border_op191": ("copy_make_border", "struct.pack('<9H', 191, sw, sh, top, bottom, left, right, bt, v)", "struct.pack('<9H', 192, sw, sh, top, bottom, left, right, bt, v)"),
    "integral_op49": ("integral", "struct.pack('<3H', 49, sw, sh)", "struct.pack('<3H', 50, sw, sh)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_cmb = ast.unparse(fns["copy_make_border"])
    require(
        "struct.pack('<8H', 12, sw, sh, top, bottom, left, right, v)" in s_cmb
        and "struct.pack('<10H', 44, sw, sh, top, bottom, left, right, vals[0], vals[1], vals[2])" in s_cmb
        and "struct.pack('<9H', 191, sw, sh, top, bottom, left, right, bt, v)" in s_cmb
        and "if dw > 8192 or dh > 8192:" in s_cmb,
        "copy_make_border",
    )

    s_int = ast.unparse(fns["integral"])
    require(
        "struct.pack('<3H', 49, sw, sh)" in s_int
        and "out = np.empty((sh + 1, sw + 1), dtype='<u8')" in s_int
        and "worker.exchange_hdr_into(header, plane, out)" in s_int,
        "integral",
    )

    for op, kernel in [
        (12, "copy_make_border_constant_gray("),
        (44, "copy_make_border_hwc3("),
        (49, "integral_image_u64("),
        (191, "copy_make_border_ext_u8("),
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
    for p in [path, cli_path, Path(__file__), HERE / "borderinteg-contract.md", HERE / "borderinteg_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
