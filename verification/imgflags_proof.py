"""Derive consumer dispatch contracts for 23 image I/O, resize, norm, threshold and distance constants."""
import ast
import hashlib
from pathlib import Path
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

IMREAD = {"IMREAD_GRAYSCALE": 0, "IMREAD_COLOR": 1, "IMREAD_UNCHANGED": -1}
INTER = {"INTER_NEAREST": "nearest", "INTER_LINEAR": "linear_opencv", "INTER_CUBIC": "cubic"}
NORM = {"NORM_MINMAX": 0, "NORM_L1": 1, "NORM_L2": 2, "NORM_INF": 3}
THRESH_BASE = {
    "THRESH_BINARY": 0,
    "THRESH_BINARY_INV": 1,
    "THRESH_TRUNC": 2,
    "THRESH_TOZERO": 3,
    "THRESH_TOZERO_INV": 4,
}
THRESH_AUTO = {"THRESH_OTSU": (8, 1), "THRESH_TRIANGLE": (16, 2)}
ADAPTIVE = {"ADAPTIVE_THRESH_MEAN_C": 0, "ADAPTIVE_THRESH_GAUSSIAN_C": 1}
DIST = {"DIST_L1": 0, "DIST_L2": 1, "DIST_C": 2, "DIST_HUBER": 4}

ALL_KEYS = (*IMREAD, *INTER, *NORM, *THRESH_BASE, *THRESH_AUTO, *ADAPTIVE, *DIST)
CONTROLS = {k: ["misroute_" + k.lower()] for k in ALL_KEYS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fn_node(tree, name):
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(not fn.decorator_list, "wrapper " + name)
    return fn


def check_imread(imgproc_tree, env):
    f_read = fn_node(imgproc_tree, "imread")
    need("flags=IMREAD_COLOR" in ast.unparse(f_read.args) and "imdecode(data, flags=flags" in ast.unparse(f_read), "imread")
    f_dec = fn_node(imgproc_tree, "imdecode")
    src = ast.unparse(f_dec)
    need("if flags == IMREAD_GRAYSCALE:" in src and "if flags == IMREAD_COLOR:" in src
         and src.strip().endswith("return img"), "imdecode")
    # Distinctness across the 3 values
    vals = [env[k] for k in IMREAD]
    need(len(set(vals)) == 3 and vals == [0, 1, -1], "imread_values")


def check_inter(resize_tree, env):
    f_res = fn_node(resize_tree, "resize")
    src = ast.unparse(f_res)
    need("_int_to_str = {0: 'nearest', 1: 'linear_opencv', 2: 'cubic', 3: 'area'}" in src, "inter_map")
    mapping = {0: "nearest", 1: "linear_opencv", 2: "cubic", 3: "area"}
    for k, want in INTER.items():
        need(mapping.get(env[k]) == want, k)


def check_norm(imgproc_tree, linalg_tree, cli, env):
    f_norm = fn_node(linalg_tree, "norm")
    src_n = ast.unparse(f_norm)
    need("if norm_type == NORM_INF:" in src_n and "if norm_type == NORM_L1:" in src_n, "norm_fn")
    f_nrm = fn_node(imgproc_tree, "normalize")
    src = ast.unparse(f_nrm)
    need("nt not in (NORM_MINMAX, NORM_L1, NORM_L2, NORM_INF)" in src, "normalize_guard")
    need("nt == NORM_MINMAX" in src and "struct.pack('<HIHH', 107," in src
         and "struct.pack('<HI2H2d', 137, n, nt," in src, "normalize_pack")
    blk137 = cli.split("if op == 137 {")[1].split("\n    }", 1)[0]
    need("let nt = input.word()?;" in blk137 and "normalize_f64" in blk137, "op137")
    for k, want in NORM.items():
        need(env[k] == want, k)


def check_thresh(imgproc_tree, cli, env):
    f_th = fn_node(imgproc_tree, "threshold")
    src = ast.unparse(f_th)
    need("base_mode = flags & 7" in src and "if base_mode > 4:" in src, "thresh_base")
    need("if flags & (THRESH_OTSU | THRESH_TRIANGLE):" in src, "thresh_auto_guard")
    need("if flags & THRESH_OTSU:\n        auto_m = 1\n    elif flags & THRESH_TRIANGLE:\n        auto_m = 2" in src,
         "thresh_auto_branch")
    need("struct.pack('<HI4H', 133, n, t_val, mv, base_mode, auto_m)" in src, "thresh_pack")
    blk133 = cli.split("if op == 133 {")[1].split("\n    }", 1)[0]
    need("mode > 4 || auto_m > 2" in blk133 and "threshold_modes_u8(" in blk133, "op133")
    for k, want in THRESH_BASE.items():
        need((env[k] & 7) == want and (env[k] & (env["THRESH_OTSU"] | env["THRESH_TRIANGLE"])) == 0, k)
    for k, (bit, _) in THRESH_AUTO.items():
        need(env[k] == bit and (env[k] & 7) == 0, k)


def check_adaptive(imgproc_tree, cli, env):
    f_at = fn_node(imgproc_tree, "adaptive_threshold")
    src = ast.unparse(f_at)
    need("am not in (ADAPTIVE_THRESH_MEAN_C, ADAPTIVE_THRESH_GAUSSIAN_C)" in src, "adaptive_guard")
    need("am == ADAPTIVE_THRESH_MEAN_C and tt == THRESH_BINARY" in src
         and "struct.pack('<7Hi', 134, sw, sh, block_size, maxval, am, inv, c_bias)" in src, "adaptive_pack")
    blk134 = cli.split("if op == 134 {")[1].split("\n    }", 1)[0]
    need("let method = input.word()?;" in blk134 and "method > 1" in blk134, "op134")
    for k, want in ADAPTIVE.items():
        need(env[k] == want, k)


def check_dist(imgproc_tree, cli, env):
    f_dt = fn_node(imgproc_tree, "distance_transform")
    src_dt = ast.unparse(f_dt)
    need("dt not in (DIST_L1, DIST_L2, DIST_C)" in src_dt
         and "struct.pack('<4H', 126, sw, sh, dt)" in src_dt, "dist_transform")
    blk126 = cli.split("if op == 126 {")[1].split("\n    }", 1)[0]
    need("let dt = input.word()?;" in blk126 and "dt > 2" in blk126 and "distance_transform_ext_gray(" in blk126, "op126")
    f_fl = fn_node(imgproc_tree, "fit_line")
    src_fl = ast.unparse(f_fl)
    need("dt_map = {DIST_L2: 0, DIST_L1: 1, DIST_HUBER: 2}" in src_fl
         and "struct.pack('<3H', 164, n, dm)" in src_fl, "fit_line")
    blk164 = cli.split("if op == 164 {")[1].split("\n    }", 1)[0]
    need("let dist_type = input.word()?;" in blk164 and "dist_type > 2" in blk164 and "fit_line_f64(" in blk164, "op164")
    for k, want in DIST.items():
        need(env[k] == want, k)


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc, _linalg_core, _resize
    spec = load_spec(HERE / "constants_spec.json")
    trees = {m: ast.parse((PACKAGE / (m + ".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, spec)
    env = {k: values[k][1] for k in ALL_KEYS}
    for k, v in env.items():
        need(getattr(cv, k) == v and cv.__all__.count(k) == 1, k)
    resize_tree = ast.parse((PACKAGE / "_resize.py").read_bytes())
    linalg_tree = ast.parse((PACKAGE / "_linalg_core.py").read_bytes())
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")

    check_imread(trees["_imgproc"], env)
    check_inter(resize_tree, env)
    check_norm(trees["_imgproc"], linalg_tree, cli, env)
    check_thresh(trees["_imgproc"], cli, env)
    check_adaptive(trees["_imgproc"], cli, env)
    check_dist(trees["_imgproc"], cli, env)

    # Dedicated mutation control for every single constant: perturbing its value must fail its family check.
    family_checks = [
        (IMREAD, lambda e: check_imread(trees["_imgproc"], e)),
        (INTER, lambda e: check_inter(resize_tree, e)),
        (NORM, lambda e: check_norm(trees["_imgproc"], linalg_tree, cli, e)),
        (THRESH_BASE, lambda e: check_thresh(trees["_imgproc"], cli, e)),
        (THRESH_AUTO, lambda e: check_thresh(trees["_imgproc"], cli, e)),
        (ADAPTIVE, lambda e: check_adaptive(trees["_imgproc"], cli, e)),
        (DIST, lambda e: check_dist(trees["_imgproc"], cli, e)),
    ]
    for fam, checker in family_checks:
        for k in fam:
            mut = dict(env)
            mut[k] = env[k] + 1 if env[k] != 0 else 99
            try:
                checker(mut)
            except ValueError:
                pass
            else:
                raise ValueError("undetected misroute " + k)

    h = hashlib.sha256()
    for p in [Path(__file__), HERE / "imgflags-contract.md", HERE / "constants_spec.json",
              HERE / "constant_bindings.py", *(PACKAGE / (m + ".py") for m in MODULES),
              PACKAGE / "_resize.py", PACKAGE / "_linalg_core.py",
              ROOT / "extra_cli/src/main.rt", ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
