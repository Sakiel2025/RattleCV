"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for rgb_to_hsv, hsv_to_rgb and nv12_to_rgb."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "rgb_to_hsv": ["wrong_rgb_to_hsv"],
    "hsv_to_rgb": ["wrong_hsv_to_rgb"],
    "nv12_to_rgb": ["wrong_nv12_to_rgb"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "rgb_to_hsv_op34": ("rgb_to_hsv", "struct.pack('<3H', 34, sw, sh)", "struct.pack('<3H', 35, sw, sh)"),
    "hsv_to_rgb_op55": ("hsv_to_rgb", "struct.pack('<3H', 55, sw, sh)", "struct.pack('<3H', 56, sw, sh)"),
    "nv12_to_rgb_op56": ("nv12_to_rgb", "struct.pack('<3H', 56, sw, sh)", "struct.pack('<3H', 57, sw, sh)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_r2h = ast.unparse(fns["rgb_to_hsv"])
    require(
        "struct.pack('<3H', 34, sw, sh)" in s_r2h
        and "worker.exchange_hdr_into(header, src, out)" in s_r2h
        and "_exec(header + src.tobytes(), out, None)" in s_r2h,
        "rgb_to_hsv",
    )

    s_h2r = ast.unparse(fns["hsv_to_rgb"])
    require(
        "struct.pack('<3H', 55, sw, sh)" in s_h2r
        and "worker.exchange_hdr_into(header, src, out)" in s_h2r
        and "_exec(header + src.tobytes(), out, None)" in s_h2r,
        "hsv_to_rgb",
    )

    s_nv = ast.unparse(fns["nv12_to_rgb"])
    require(
        "struct.pack('<3H', 56, sw, sh)" in s_nv
        and "uv.size != sh // 2 * sw" in s_nv
        and "_exec(payload, out, worker)" in s_nv,
        "nv12_to_rgb",
    )

    for op, kernel in [
        (34, "rgb_to_hsv_image("),
        (55, "hsv_to_rgb_image("),
        (56, "nv12_to_rgb_image("),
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
    for p in [path, cli_path, Path(__file__), HERE / "colorspace-contract.md", HERE / "colorspace_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
