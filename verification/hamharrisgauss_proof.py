"""End-to-end IPC, wire-format and L4 kernel-dispatch contracts for match_hamming, harris_response and get_gaussian_kernel."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "match_hamming": ["wrong_match_hamming"],
    "harris_response": ["wrong_harris_response"],
    "get_gaussian_kernel": ["wrong_gaussian_kernel"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "match_hamming_op62": ("match_hamming", "struct.pack('<6H', 62, n1, n2, md, r_num, r_den)", "struct.pack('<6H', 63, n1, n2, md, r_num, r_den)"),
    "harris_response_op98": ("harris_response", "struct.pack('<4H', 98, sw, sh, n_pts)", "struct.pack('<4H', 99, sw, sh, n_pts)"),
    "get_gaussian_kernel_op95": ("get_gaussian_kernel", "struct.pack('<HHI', 95, k, sig_q8)", "struct.pack('<HHI', 96, k, sig_q8)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    s_mh = ast.unparse(fns["match_hamming"])
    require(
        "struct.pack('<6H', 62, n1, n2, md, r_num, r_den)" in s_mh
        and "0 <= md <= 256" in s_mh
        and "_exec(payload, raw_out, worker)" in s_mh,
        "match_hamming",
    )

    s_hr = ast.unparse(fns["harris_response"])
    require(
        "struct.pack('<4H', 98, sw, sh, n_pts)" in s_hr
        and "n_pts > 65535" in s_hr
        and "_exec(payload, out, worker)" in s_hr,
        "harris_response",
    )

    s_gk = ast.unparse(fns["get_gaussian_kernel"])
    require(
        "struct.pack('<HHI', 95, k, sig_q8)" in s_gk
        and "1 <= k <= 63 and k % 2 == 1" in s_gk
        and "_exec(payload, out, worker)" in s_gk,
        "get_gaussian_kernel",
    )

    for op, kernel in [
        (62, "match_hamming_256("),
        (98, "harris_response_pts_gray("),
        (95, "gaussian_kernel_1d_q15("),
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
    for p in [path, cli_path, Path(__file__), HERE / "hamharrisgauss-contract.md", HERE / "hamharrisgauss_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
