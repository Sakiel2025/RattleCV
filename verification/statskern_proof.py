"""End-to-end IPC, wire-format and kernel-dispatch contracts for min_max_loc, mean_std_dev and calc_hist."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {
    "min_max_loc": ["wrong_min_max_loc", "wrong_masked_stats"],
    "mean_std_dev": ["wrong_mean_std_dev", "wrong_masked_stats"],
    "calc_hist": ["wrong_hist", "wrong_calc_hist_bin", "wrong_masked_calc_hist"],
}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt")

MUTANTS = {
    "min_max_loc": ("wrong_op85", "struct.pack('<3H', 85, sw, sh)", "struct.pack('<3H', 86, sw, sh)"),
    "mean_std_dev": ("wrong_op105", "struct.pack('<HI', 105, n)", "struct.pack('<HI', 106, n)"),
    "calc_hist": ("wrong_op158", "struct.pack('<HI', 158, sw * sh)", "struct.pack('<HI', 159, sw * sh)"),
}


def check_wrappers(tree, cli):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CONTROLS}
    require(set(fns) == set(CONTROLS), "missing wrapper")

    # 1. min_max_loc: op 85 (unmasked) + op 157 (masked)
    s_mml = ast.unparse(fns["min_max_loc"])
    require("struct.pack('<3H', 157, sw, sh)" in s_mml
            and "return (int(buf[3]), int(buf[4]), (int(buf[5]), int(buf[6])), (int(buf[7]), int(buf[8])))" in s_mml
            and "struct.pack('<3H', 85, sw, sh)" in s_mml
            and "struct.unpack('<BB4I', out.tobytes())" in s_mml, "min_max_loc")

    # 2. mean_std_dev: op 105 (unmasked) + op 157 (masked)
    s_msd = ast.unparse(fns["mean_std_dev"])
    require("struct.pack('<3H', 157, sw, sh)" in s_msd
            and "cnt, s, s2 = (int(buf9[0]), int(buf9[1]), int(buf9[2]))" in s_msd
            and "struct.pack('<HI', 105, n)" in s_msd
            and "s, s2 = struct.unpack('<2Q', buf.tobytes())" in s_msd, "mean_std_dev")

    # 3. calc_hist: op 35 (unmasked) + op 158 (masked)
    s_ch = ast.unparse(fns["calc_hist"])
    require("struct.pack('<HI', 158, sw * sh)" in s_ch
            and "header = struct.pack('<3H', 35, sw, sh)" in s_ch
            and "worker.exchange_hdr_into(header, plane, out)" in s_ch, "calc_hist")

    # 4. extra_cli opcode -> L4 kernel dispatch alignment
    for op, kernel in [
        (35, "calc_hist_u8(src.as_slice(), n, &mut hist);"),
        (85, "min_max_loc_gray(scratch.src.as_slice(), w, h);"),
        (105, "mean_std_dev_u8(scratch.src.as_slice(), n);"),
        (157, "masked_stats_gray(scratch.src.as_slice(), m_in.as_slice(), w, h, &mut st);"),
        (158, "masked_calc_hist_u8(scratch.src.as_slice(), m_in.as_slice(), n, &mut hist);"),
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

    # Dedicated mutation checks: mutating each wrapper's opcode must fail check_wrappers.
    for name, (_, old, new) in MUTANTS.items():
        f_src = ast.unparse([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name][0])
        require(f_src.count(old) == 1, old)
        mut_py = py_src.replace(old, new) if py_src.count(old) == 1 else py_src.replace(old.replace("'", '"'), new.replace("'", '"'))
        require(mut_py != py_src, "mut_no_change " + name)
        try:
            check_wrappers(ast.parse(mut_py), cli)
        except Exception:
            pass
        else:
            raise ValueError("missed " + name)

    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [path, cli_path, Path(__file__), HERE / "statskern-contract.md", HERE / "statskern_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
