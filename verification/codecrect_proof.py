"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for encode_pnm, encode_bmp and draw_rect."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "encode_pnm": ["wrong_encode_pnm"],
    "encode_bmp": ["wrong_encode_bmp"],
    "draw_rect": ["wrong_draw_rect"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "encode_pnm_op65": ("encode_pnm", "struct.pack('<4H', 65, sw, sh, ch)", "struct.pack('<4H', 66, sw, sh, ch)"),
    "encode_bmp_op67": ("encode_bmp", "struct.pack('<3H', 67, sw, sh)", "struct.pack('<3H', 68, sw, sh)"),
    "draw_rect_op86": ("draw_rect", "struct.pack('<3H4i4H', 86, sw, sh, int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]), r, g, b, t)", "struct.pack('<3H4i4H', 87, sw, sh, int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]), r, g, b, t)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_pnm = ast.unparse(fns["encode_pnm"])
    require(
        "struct.pack('<4H', 65, sw, sh, ch)" in s_pnm
        and "allow_channels=(1, 3)" in s_pnm
        and "_exec_var_encode(header," in s_pnm,
        "encode_pnm",
    )

    s_bmp = ast.unparse(fns["encode_bmp"])
    require(
        "struct.pack('<3H', 67, sw, sh)" in s_bmp
        and "allow_channels=(3,)" in s_bmp
        and "_exec_var_encode(header," in s_bmp,
        "encode_bmp",
    )

    s_rect = ast.unparse(fns["draw_rect"])
    require(
        "struct.pack('<3H4i4H', 86, sw, sh, int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]), r, g, b, t)" in s_rect
        and "0 <= r <= 255 and 0 <= g <= 255 and (0 <= b <= 255) and (t <= 1024)" in s_rect or (
            "struct.pack('<3H4i4H', 86, sw, sh, int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]), r, g, b, t)" in s_rect
            and "t <= 1024" in s_rect
            and "_exec(payload, out, worker)" in s_rect
        ),
        "draw_rect",
    )

    for op, kernel in [
        (65, "encode_pnm("),
        (67, "encode_bmp_rgb24("),
        (86, "draw_rect_hwc3("),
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
    for p in [path, cli_path, Path(__file__), HERE / "codecrect-contract.md", HERE / "codecrect_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
