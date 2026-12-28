"""Derive the finite numerical option maps from their consumers."""
import ast
import hashlib
from pathlib import Path
import re
import struct
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REDUCE = {"REDUCE_SUM": "sum", "REDUCE_AVG": "mean", "REDUCE_MAX": "max", "REDUCE_MIN": "min"}
CMP = {"CMP_EQ": "eq x y", "CMP_GT": "lt y x", "CMP_GE": "le y x",
       "CMP_LT": "lt x y", "CMP_LE": "le x y", "CMP_NE": "ne x y"}
ROT = {"ROTATE_90_CLOCKWISE": "90_cw", "ROTATE_180": "180",
       "ROTATE_90_COUNTERCLOCKWISE": "90_ccw"}
CONTROLS = {k: ["wrong_" + k.lower() + "_dispatch"] for k in (*REDUCE, *CMP, *ROT)}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def function(tree, name):
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(not fn.decorator_list, "wrapper")
    return fn


def reduction(tree, env):
    fn = function(tree, "reduce")
    need(ast.unparse(fn.args) == "src, dim, rtype=REDUCE_SUM", "reduce default")
    node = fn.body[4]
    branches = {}
    while isinstance(node, ast.If):
        m = re.fullmatch(r"rtype == (REDUCE_\w+)", ast.unparse(node.test))
        call = re.fullmatch(r"out = arr\.(\w+)\(axis=axis, keepdims=True\)", ast.unparse(node.body))
        need(m and call and len(node.orelse) == 1, "reduction branch")
        key = env[m[1]]
        need(key not in branches, "duplicate option")
        branches[key] = call[1]
        node = node.orelse[0]
    need(isinstance(node, ast.Raise) and len(fn.body) == 6
         and ast.unparse(fn.body[-1]) == "return np.ascontiguousarray(out)", "reduction exit")
    for name, method in REDUCE.items():
        need(branches.get(env[name]) == method, name)


def comparison(tree, env, cli, spec, vision):
    fn = function(tree, "compare_mask")
    need(ast.unparse(fn.args) == "src1, src2, cmpop=CMP_EQ, *, worker=None", "comparison default")
    need(ast.unparse(fn.body[1:]) == """np = _import_numpy()
op_idx = 18 + max(0, min(5, int(cmpop)))
return _elemwise_f64_exec(op_idx, src1, src2, worker=worker).astype(np.uint8)""", "comparison offset")
    helper = function(tree, "_elemwise_f64_exec")
    need(ast.unparse(helper.body[-2]).startswith("_exec(struct.pack('<2HI3d', 192, sub_op, n,"),
         "packed option")
    block = cli.split("if op == 192 {")[1].split("\n    }", 1)[0]
    need(block.strip().startswith("let sub_op = input.word()? as usize;")
         and "elemwise_f64(sub_op, a.as_slice(), b.as_slice(), n, p0, p1, p2, out.as_mut_slice());" in block,
         "comparison forwarding")
    need("((18 ≤ sub_op) × (sub_op ≤ 23))" in vision
         and "specs.extremum_sample a.now b.now sub_op" in vision, "comparison return theorem")
    source = " ".join(spec.split("compare_value x y mode =")[1].split("\n\n")[0].split())
    cases = {}
    for _ in range(5):
        branch = re.match(r"(?:let flag = |\()cond \(eqb mode (\d+)\) \((\w+ [xy] [xy])\) ", source)
        need(branch and int(branch[1]) not in cases, "comparison grammar")
        cases[int(branch[1])] = branch[2]
        source = source[branch.end():]
    last = re.fullmatch(r"\((\w+ [xy] [xy])\)\)\)\)\) in cond flag \(of_bits binary64 (\d+)\) f64_zero", source)
    need(last and struct.unpack("<d", int(last[2]).to_bytes(8, "little"))[0] == 255.0, "mask coding")
    for name, relation in CMP.items():
        code = 18 + max(0, min(5, env[name]))
        need(cases.get(code, last[1]) == relation, name)


def rotation(tree, env, cli):
    fn = function(tree, "rotate")
    code = ast.unparse(fn)
    need("code = operator.index(rotate_code)" in code and "if code not in (0, 1, 2):" in code
         and "sub = 4 + code" in code, "rotation code")
    need(code.count("(sw, sh) if code == 1 else (sh, sw)") == 2, "rotation dimensions")
    for opcode, layout in [(25, "gray"), (46, "hwc3"), (60, "u16")]:
        plane = opcode == 60
        args = "sub, sw, sh" if plane else "sw, sh, code"
        need(f"header = struct.pack('<4H', {opcode}, {args})" in code, "rotation header")
        block = cli.split(f"if op == {opcode} {{")[1].split("\n    }", 1)[0]
        if plane:
            need(block.strip().startswith("let sub = input.word()?;")
                 and "if sub >= 2 && sub <= 6 {" in block, "u16 route")
        else:
            need(re.findall(r"let (\w+) = input.word\(\)\?", block) == ["w", "h", "code"], "reader order")
        matches = re.findall(r"(?:if (?:code|sub) == (\d+)|else)\s*\{\s*rotate_(90_cw|180|90_ccw)_"
                             + layout + r"\(", block)
        need(len(matches) == 3 and matches[-1][0] == "", "rotation branches")
        for name, direction in ROT.items():
            key = str(env[name] + (4 if plane else 0))
            selected = next(value for literal, value in matches if not literal or literal == key)
            need(selected == direction, name)


def verify():
    import rattlecv as cv
    from rattlecv import _linalg_core
    spec = load_spec(HERE / "constants_spec.json")
    trees = {m: ast.parse((PACKAGE / (m+".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, spec)
    env = {key: values[key][1] for key in CONTROLS}
    for key in (*REDUCE, "CMP_EQ"):
        need(getattr(_linalg_core, key) == env[key], "local import")
    for name, mod in [("rotate", "_imgproc"), ("compare_mask", "_linalg_core"), ("reduce", "_linalg_core")]:
        need(getattr(cv, name).__module__ == "rattlecv."+mod, "consumer export")
    paths = [PACKAGE / "_linalg_core.py", ROOT / "extra_cli/src/main.rt",
             ROOT / "vision/specs/Lib.antt", ROOT / "vision/src/lib.rt"]
    py, cli, antt, vision = [p.read_text(encoding="utf8") for p in paths]
    core = ast.parse(py)
    reduction(core, env)
    comparison(core, env, cli, antt, vision)
    rotation(trees["_imgproc"], env, cli)
    for family in [REDUCE, CMP, ROT]:
        for key, target in family.items():
            other = next(v for v in family.values() if v != target)
            try:
                if family is REDUCE:
                    old = f"out = arr.{target}(axis=axis, keepdims=True)"
                    need(py.count(old) == 1, "reduction mutation")
                    reduction(ast.parse(py.replace(old, old.replace("."+target, "."+other))), env)
                elif family is CMP:
                    head, body = antt.split("compare_value x y mode =")
                    comparison(core, env, cli, head+"compare_value x y mode ="+body.replace(
                        "("+target+")", "("+other+")", 1), vision)
                else:
                    old = "rotate_"+target+"_gray(src.as_slice(), w, h, dst.as_mut_slice());"
                    need(cli.count(old) == 1, "rotation mutation")
                    rotation(trees["_imgproc"], env, cli.replace(old, old.replace(target, other)))
            except ValueError as error:
                need(str(error) == key, "wrong rejection "+key+": "+str(error))
            else:
                raise ValueError("undetected option mutation "+key)
    h = hashlib.sha256()
    for p in [Path(__file__), HERE / "options-contract.md", HERE / "constants_spec.json",
              HERE / "constant_bindings.py", *(PACKAGE / (m+".py") for m in MODULES),
              *paths, ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
