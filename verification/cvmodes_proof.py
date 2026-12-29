"""Derive consumer dispatch contracts for 23 border, template, contour, warp, estimator and version constants."""
import ast
import hashlib
from pathlib import Path
import tomllib
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

BORDER = {
    "BORDER_CONSTANT": 0,
    "BORDER_REPLICATE": 1,
    "BORDER_REFLECT_101": 2,
    "BORDER_REFLECT": 3,
    "BORDER_WRAP": 4,
}
TM = {
    "TM_SQDIFF": 0,
    "TM_SQDIFF_NORMED": 1,
    "TM_CCORR": 2,
    "TM_CCORR_NORMED": 3,
    "TM_CCOEFF": 4,
    "TM_CCOEFF_NORMED": 5,
}
CONTOUR_RETR = {"RETR_EXTERNAL": 0, "RETR_LIST": 1, "RETR_CCOMP": 2, "RETR_TREE": 3}
CONTOUR_CHAIN = {"CHAIN_APPROX_NONE": 1, "CHAIN_APPROX_SIMPLE": 2}
WARP = {"WARP_POLAR_LINEAR": 0, "WARP_INVERSE_MAP": 16, "WARP_POLAR_LOG": 256}
ROBUST = {"LMEDS": 4, "RANSAC": 8}

ALL_KEYS = (*BORDER, *TM, *CONTOUR_RETR, *CONTOUR_CHAIN, *WARP, *ROBUST, "__version__")
CONTROLS = {k: ["misroute_" + k.lower().strip("_")] for k in ALL_KEYS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fn_node(tree, name):
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(not fn.decorator_list, "wrapper " + name)
    return fn


def check_border(imgproc_tree, cli, env):
    f = fn_node(imgproc_tree, "copy_make_border")
    src = ast.unparse(f)
    need("bt not in (BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101, BORDER_WRAP)" in src,
         "border_guard")
    need("if bt != BORDER_CONSTANT:" in src and "struct.pack('<9H', 191," in src, "border_pack")
    blk191 = cli.split("if op == 191 {")[1].split("\n    }", 1)[0]
    need("let btype = input.word()? as usize;" in blk191 and "copy_make_border_ext_u8(" in blk191, "op191")
    for k, want in BORDER.items():
        need(env[k] == want, k)


def check_tm(imgproc_tree, cli, env):
    f = fn_node(imgproc_tree, "match_template")
    src = ast.unparse(f)
    need("if not 0 <= mode <= 5:" in src and "struct.pack('<6H', 128," in src and "struct.pack('<8H', 151," in src,
         "tm_pack")
    blk128 = cli.split("if op == 128 {")[1].split("\n    }", 1)[0]
    blk151 = cli.split("if op == 151 {")[1].split("\n    }", 1)[0]
    need("mode > 5" in blk128 and "match_template_all_f64_gray(" in blk128, "op128")
    need("mode > 5" in blk151 and "match_template_rgb_mask_f64(" in blk151, "op151")
    for k, want in TM.items():
        need(env[k] == want, k)


def check_contours(imgproc_tree, cli, env):
    f = fn_node(imgproc_tree, "find_contours")
    src = ast.unparse(f)
    need("m not in (RETR_EXTERNAL, RETR_LIST, RETR_CCOMP, RETR_TREE)" in src, "retr_guard")
    need("CHAIN_APPROX_SIMPLE" in src and "struct.pack('<5H2I', 124, sw, sh, m, approx," in src, "contour_pack")
    blk124 = cli.split("if op == 124 {")[1].split("\n    }", 1)[0]
    need("let mode = input.word()?;" in blk124 and "let approx = input.word()?;" in blk124 and "mode > 3" in blk124,
         "op124")
    for k, want in CONTOUR_RETR.items():
        need(env[k] == want, k)
    for k, want in CONTOUR_CHAIN.items():
        need(env[k] == want, k)
    need(env["CHAIN_APPROX_NONE"] != env["CHAIN_APPROX_SIMPLE"], "chain_distinct")


def check_warp(imgproc_tree, cli, env):
    f = fn_node(imgproc_tree, "warp_polar")
    src = ast.unparse(f)
    need("flags=WARP_POLAR_LINEAR" in ast.unparse(f.args), "warp_default")
    need("int(flags) & WARP_POLAR_LOG" in src and "int(flags) & WARP_INVERSE_MAP" in src
         and "struct.pack('<7H3d', 199, 1," in src, "warp_bits")
    blk199 = cli.split("if op == 199 {")[1].split("\n    }", 1)[0]
    need("let sub = input.word()? as usize;" in blk199, "op199")
    for k, want in WARP.items():
        need(env[k] == want, k)
    need((env["WARP_POLAR_LINEAR"] & env["WARP_POLAR_LOG"]) == 0
         and (env["WARP_INVERSE_MAP"] & env["WARP_POLAR_LOG"]) == 0, "warp_disjoint")


def check_robust(imgproc_tree, cli, env):
    f = fn_node(imgproc_tree, "find_homography")
    src = ast.unparse(f)
    need("method=RANSAC" in ast.unparse(f.args) and "if int(method) == LMEDS:" in src, "robust_branch")
    blk148 = cli.split("if op == 148 {")[1].split("\n    }", 1)[0]
    need("homography" in blk148 or "lmeds" in blk148 or "ransac" in blk148, "op148")
    for k, want in ROBUST.items():
        need(env[k] == want, k)
    need(env["RANSAC"] != env["LMEDS"], "robust_distinct")


def check_version(pyproject_ver, env):
    need(isinstance(env["__version__"], str) and env["__version__"] == pyproject_ver, "__version__")


def verify():
    import rattlecv as cv
    spec = load_spec(HERE / "constants_spec.json")
    trees = {m: ast.parse((PACKAGE / (m + ".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, spec)
    env = {k: values[k][1] for k in ALL_KEYS}
    for k, v in env.items():
        need(getattr(cv, k) == v and cv.__all__.count(k) == 1, k)
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    pyproject_ver = pyproject["project"]["version"]

    check_border(trees["_imgproc"], cli, env)
    check_tm(trees["_imgproc"], cli, env)
    check_contours(trees["_imgproc"], cli, env)
    check_warp(trees["_imgproc"], cli, env)
    check_robust(trees["_imgproc"], cli, env)
    check_version(pyproject_ver, env)

    family_checks = [
        (BORDER, lambda e: check_border(trees["_imgproc"], cli, e)),
        (TM, lambda e: check_tm(trees["_imgproc"], cli, e)),
        (CONTOUR_RETR, lambda e: check_contours(trees["_imgproc"], cli, e)),
        (CONTOUR_CHAIN, lambda e: check_contours(trees["_imgproc"], cli, e)),
        (WARP, lambda e: check_warp(trees["_imgproc"], cli, e)),
        (ROBUST, lambda e: check_robust(trees["_imgproc"], cli, e)),
        ({"__version__": pyproject_ver}, lambda e: check_version(pyproject_ver, e)),
    ]
    for fam, checker in family_checks:
        for k in fam:
            mut = dict(env)
            mut[k] = (env[k] + ".mut") if isinstance(env[k], str) else (env[k] + 1 if env[k] != 0 else 99)
            try:
                checker(mut)
            except ValueError:
                pass
            else:
                raise ValueError("undetected misroute " + k)

    h = hashlib.sha256()
    for p in [Path(__file__), HERE / "cvmodes-contract.md", HERE / "constants_spec.json",
              HERE / "constant_bindings.py", *(PACKAGE / (m + ".py") for m in MODULES),
              ROOT / "extra_cli/src/main.rt", ROOT / "pyproject.toml",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
