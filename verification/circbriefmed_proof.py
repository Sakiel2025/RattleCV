"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for draw_circle, brief_descriptors and median_blur."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "draw_circle": ["wrong_draw_circle"],
    "brief_descriptors": ["wrong_brief_descriptors"],
    "median_blur": ["wrong_median_blur_hist"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "draw_circle_op88": (
        "draw_circle",
        "struct.pack('<3H2i5H', 88, sw, sh, cx, cy, rad, r, g, b, 1 if filled else 0)",
        "struct.pack('<3H2i5H', 89, sw, sh, cx, cy, rad, r, g, b, 1 if filled else 0)",
    ),
    "brief_descriptors_op61": (
        "brief_descriptors",
        "struct.pack('<5H', 61, sw, sh, num_kp, 1 if oriented else 0)",
        "struct.pack('<5H', 62, sw, sh, num_kp, 1 if oriented else 0)",
    ),
    "median_blur_op93": (
        "median_blur",
        "struct.pack('<4H', 93, sw, sh, k)",
        "struct.pack('<4H', 94, sw, sh, k)",
    ),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_circ = ast.unparse(fns["draw_circle"])
    require(
        "allow_channels=(3,)" in s_circ
        and "0 <= rad <= 8192" in s_circ
        and "struct.pack('<3H2i5H', 88, sw, sh, cx, cy, rad, r, g, b, 1 if filled else 0)" in s_circ,
        "draw_circle",
    )

    s_brief = ast.unparse(fns["brief_descriptors"])
    require(
        "allow_channels=(1,)" in s_brief
        and "num_kp > 16384" in s_brief
        and "struct.pack('<5H', 61, sw, sh, num_kp, 1 if oriented else 0)" in s_brief,
        "brief_descriptors",
    )

    s_med = ast.unparse(fns["median_blur"])
    require(
        "3 <= k <= 31 and k % 2 == 1" in s_med
        and "median_blur_3x3(src, worker=worker)" in s_med
        and "struct.pack('<4H', 93, sw, sh, k)" in s_med,
        "median_blur",
    )

    for op, kernel in [
        (61, "brief_descriptors_gray("),
        (88, "draw_circle_hwc3("),
        (93, "median_blur_hist_gray("),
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
    for p in [path, cli_path, Path(__file__), HERE / "circbriefmed-contract.md", HERE / "circbriefmed_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
