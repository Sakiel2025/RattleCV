"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for decode_pnm, decode_bmp and fast_corners."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "decode_pnm": ["wrong_decode_pnm"],
    "decode_bmp": ["wrong_decode_bmp"],
    "fast_corners": ["wrong_fast_corners"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "decode_pnm_op66": ("decode_pnm", "_exec_var_decode(66, data, worker)", "_exec_var_decode(67, data, worker)"),
    "decode_bmp_op68": ("decode_bmp", "_exec_var_decode(68, data, worker)", "_exec_var_decode(69, data, worker)"),
    "fast_corners_op58": ("fast_corners", "struct.pack('<4H', 58, sw, sh, thresh)", "struct.pack('<4H', 59, sw, sh, thresh)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in (set(CONTROLS) | {"_exec_var_decode"})}
    require(set(CONTROLS) <= set(fns) and "_exec_var_decode" in fns, "missing wrapper")

    s_dec = ast.unparse(fns["_exec_var_decode"])
    require(
        "struct.pack('<HI', op, len(raw_in))" in s_dec
        and "struct.unpack('<BHHB', rh)" in s_dec
        and "raise ValueError('invalid or malformed image data')" in s_dec,
        "_exec_var_decode",
    )

    s_pnm = ast.unparse(fns["decode_pnm"])
    require("_exec_var_decode(66, data, worker)" in s_pnm, "decode_pnm")

    s_bmp = ast.unparse(fns["decode_bmp"])
    require("_exec_var_decode(68, data, worker)" in s_bmp, "decode_bmp")

    s_fast = ast.unparse(fns["fast_corners"])
    require(
        "allow_channels=(1,)" in s_fast
        and "0 <= thresh <= 255" in s_fast
        and "struct.pack('<4H', 58, sw, sh, thresh)" in s_fast,
        "fast_corners",
    )

    for op, kernels in [
        (58, ["fast9_detect_gray("]),
        (66, ["decode_pnm_header(", "decode_pnm("]),
        (68, ["decode_bmp_header(", "decode_bmp_rgb24("]),
    ]:
        blk = cli.split(f"if op == {op} {{")[1].split("\n    }", 1)[0]
        for kernel in kernels:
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
    for p in [path, cli_path, Path(__file__), HERE / "decfast-contract.md", HERE / "decfast_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
