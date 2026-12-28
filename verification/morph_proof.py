"""Finite selection and composition proofs for morphology options."""
import ast
import hashlib
import re
from pathlib import Path

from constant_bindings import MODULES, PACKAGE, load_spec, normalize
from imageopts_proof import require, specialize

HERE = Path(__file__).resolve().parent
SHAPES = {"MORPH_RECT": 0, "MORPH_CROSS": 1, "MORPH_ELLIPSE": 2}
OPEN = "dilate_fn(erode_fn(image))"
CLOSE = "erode_fn(dilate_fn(image))"
ROUTES = {"MORPH_OPEN": OPEN, "MORPH_CLOSE": CLOSE,
          "MORPH_GRADIENT": "_sat_sub(dilate_fn(image), erode_fn(image))",
          "MORPH_TOPHAT": f"_sat_sub(image, {OPEN})",
          "MORPH_BLACKHAT": f"_sat_sub({CLOSE}, image)", "MORPH_HITMISS": "hitmiss"}
CONTROLS = {key: ["swapped_"+key.lower()] for key in (*SHAPES, *ROUTES)}


def route(fn, value, env):
    branch = specialize([fn.body[2]], "op", value, env)
    if branch:
        require(ast.unparse(branch[-3:]) == """hdr = struct.pack('<5H', 136, sw, sh, kw, kh)
_exec(hdr + np.ascontiguousarray(k_arr).tobytes() + plane.tobytes(), out, worker)
return out if src.ndim == 2 else out[:, :, None]""", "hitmiss")
        return "hitmiss"
    ret, = specialize(fn.body[-6:], "op", value, env)
    require(isinstance(ret, ast.Return), "missing operation")
    return ast.unparse(ret.value)


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc
    trees = {m: ast.parse((PACKAGE/(m+".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, load_spec(HERE/"constants_spec.json"))
    env = {k: values[k][1] for k in CONTROLS}
    funcs = {f.name: f for f in trees["_imgproc"].body if isinstance(f, ast.FunctionDef)}
    for name in ("morphology_ex", "get_structuring_element"):
        require(getattr(cv, name) is getattr(_imgproc, name) and not funcs[name].decorator_list, name)
    fn = funcs["morphology_ex"]
    require(ast.unparse(fn.body[1]) == "np = _import_numpy()" and len(fn.body) == 13, "structure")
    fast = fn.body[5]
    for i, op in enumerate(("erode", "dilate")):
        require(ast.unparse(fast.body[i]) ==
                f"{op}_fn = lambda img: ({op}_3x3 if ksize == 3 else {op}_5x5)(img, worker=worker)", op)
        require(ast.unparse(fast.orelse[i+1]) == f"""def {op}_fn(img):
    cur = img
    for _ in range(max(1, int(iterations))):
        cur = {op}(cur, k_mat, border_type=border_type, border_value=border_value, worker=worker)
    return cur""", op)
    require(ast.unparse(fn.body[6].body[-2]) ==
            "_exec(struct.pack('<HI', 71, aa.nbytes) + aa.tobytes() + bb.tobytes(), out, worker)", "difference")
    for k, spec in ROUTES.items():
        require(route(fn, env[k], env) == spec, k)
        wrong = next(env[x] for x in ROUTES if x != k)
        require(route(fn, wrong, env) != spec, "missed wrong route "+k)
    shape = funcs["get_structuring_element"]
    require(ast.unparse(shape.body[-5]) == "sh = int(shape)" and
            ast.unparse(shape.body[-2:]) == """payload = struct.pack('<4H', 94, sh, kw, kh)
return _exec(payload, out, worker)""", "shape forwarding")
    paths = [HERE.parent/p for p in ("extra_cli/src/main.rt", "vision/src/lib.rt")]
    cli, vision = [p.read_text(encoding="utf8") for p in paths]
    for op, call in [(71, "saturating_sub_simd_u8(a.as_slice(), b.as_slice(), n, scratch.dst.as_mut_slice());"),
                     (136, "morph_hitmiss_gray(scratch.src.as_slice(), w, h, kern.as_slice(), kw, kh, scratch.dst.as_mut_slice());"),
                     (94, "make_structuring_element_u8(shape as u8, kw, kh, scratch.dst.as_mut_slice());")]:
        body, = re.findall(r"if op == "+str(op)+r" \{(.*?)\n    \}", cli, re.S)
        require(call in body, call)
        if op == 94:
            require(body.strip().startswith("let shape = input.word()?;"), "shape argument")
    kernel = vision.split("pub fn make_structuring_element_u8(")[1].split("\n}", 1)[0]
    require("let v: u8 = if shape == 0 { 1 } else if shape == 1 { if x == cx || y == cy { 1 } else { 0 } } else {"
            in " ".join(kernel.split()) and "dx2 * ry2 + dy2 * rx2 <= rx2 * ry2" in kernel, "mask selection")
    for key, mode in SHAPES.items():
        def selected(value):
            return ("rectangle", "cross", "ellipse")[value]
        require(selected(env[key]) == selected(mode), key)
        wrong = next(env[k] for k in SHAPES if k != key)
        require(selected(wrong) != selected(mode), "missed mask substitution "+key)
    h = hashlib.sha256()
    for p in [*paths, Path(__file__), HERE/"morph-contract.md", HERE/"imageopts_proof.py",
              HERE/"constant_bindings.py", HERE/"constants_spec.json", HERE.parent/"python/test_numpy.py",
              *(PACKAGE/(m+".py") for m in MODULES), HERE.parent/".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
