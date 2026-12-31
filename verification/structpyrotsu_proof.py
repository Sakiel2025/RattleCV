"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for get_structuring_element, pyr_down and otsu_threshold."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "get_structuring_element": ["wrong_structuring_elem"],
    "pyr_down": ["wrong_pyr_down"],
    "otsu_threshold": ["wrong_otsu_score"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "get_structuring_element_op94": ("get_structuring_element", "struct.pack('<4H', 94, sh, kw, kh)", "struct.pack('<4H', 95, sh, kw, kh)"),
    "pyr_down_op97": ("pyr_down", "struct.pack('<3H', 97, sw, sh)", "struct.pack('<3H', 98, sw, sh)"),
    "otsu_threshold_op28": ("otsu_threshold", "struct.pack('<4H', 28, sw, sh, maxval)", "struct.pack('<4H', 29, sw, sh, maxval)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_gse = ast.unparse(fns["get_structuring_element"])
    require(
        "struct.pack('<4H', 94, sh, kw, kh)" in s_gse
        and "0 <= sh <= 2 and 1 <= kw <= 63 and (1 <= kh <= 63)" in s_gse
        and "_exec(payload, out, worker)" in s_gse,
        "get_structuring_element",
    )

    s_pyr = ast.unparse(fns["pyr_down"])
    require(
        "struct.pack('<3H', 97, sw, sh)" in s_pyr
        and "min_side=2" in s_pyr
        and "_exec(hdr + p.tobytes(), o, worker)" in s_pyr,
        "pyr_down",
    )

    s_otsu = ast.unparse(fns["otsu_threshold"])
    require(
        "struct.pack('<4H', 28, sw, sh, maxval)" in s_otsu
        and "worker.exchange_hdr_into(header, plane, out)" in s_otsu
        and "_exec(header + plane.tobytes(), out, None)" in s_otsu,
        "otsu_threshold",
    )

    for op, kernels in [
        (94, ("make_structuring_element_u8(",)),
        (97, ("pyr_down_2x_gray(",)),
        (28, ("otsu_threshold_value(", "threshold_binary_gray(")),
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
    for p in [path, cli_path, Path(__file__), HERE / "structpyrotsu-contract.md", HERE / "structpyrotsu_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
