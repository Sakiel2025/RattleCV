"""Derive conversion dispatch from source and target color spaces."""
import ast
import hashlib
import re
from pathlib import Path

from constant_bindings import MODULES, PACKAGE, load_spec, normalize
from imageopts_proof import require, specialize

HERE = Path(__file__).resolve().parent
EXT = ["RGB2HLS", "HLS2RGB", "RGB2XYZ", "XYZ2RGB"]
PAIRS = ["RGB2BGR", "BGR2RGB", "GRAY2RGB", *EXT]
for layout in ("RGB", "BGR"):
    PAIRS += [layout+"2GRAY", layout+"2"+layout+"A", layout+"A2"+layout, layout+"A2GRAY"]
    for space in ("HSV", "LAB", "YCrCb"):
        PAIRS += [layout+"2"+space, space+"2"+layout]
CONTROLS = {"COLOR_"+k: ["misroute_"+k.lower()] for k in PAIRS}


def reference(pair):
    src, dst = pair.split("2")
    if pair in EXT:
        return f"""src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(3,))
out = np.empty((sh,sw,3),dtype=np.uint8)
_exec(struct.pack("<HIH",196,sw*sh,{EXT.index(pair)})+np.ascontiguousarray(src).tobytes(),out,worker)
return out"""
    if src == "GRAY":
        return """arr=np.asarray(image)
g=arr if arr.ndim==2 else arr[:,:,0]
return np.stack([g,g,g],axis=2)"""
    if dst.endswith("A"):
        return """arr=np.asarray(image)
alpha=np.full(arr.shape[:2]+(1,),255,dtype=arr.dtype)
return np.ascontiguousarray(np.concatenate([arr[:,:,:3],alpha],axis=2))"""
    if src.endswith("A") and dst != "GRAY":
        return "arr=np.asarray(image)\nreturn np.ascontiguousarray(arr[:,:,:3])"
    expr = "image"
    if src.endswith("A"):
        expr = "np.ascontiguousarray(np.asarray(image)[:,:,:3])"
        src = src[:-1]
    if src != "RGB":
        method = "swap_rb" if src == "BGR" else src.lower()+"_to_rgb"
        expr = f"{method}({expr},worker=worker)"
    if dst != "RGB":
        method = "swap_rb" if dst == "BGR" else "rgb_to_"+dst.lower()
        expr = f"{method}({expr},worker=worker)"
    return "return "+expr


def lower(fn, code, env):
    path = specialize(fn.body[3:], "c", code, env)
    if len(path) == 5:
        mapping = path[1]
        require(isinstance(mapping, ast.Assign) and ast.unparse(mapping.targets[0]) == "mode_map"
                and len(mapping.targets) == 1 and isinstance(mapping.value, ast.Dict), "mode map")
        modes = {env[k.id]: ast.literal_eval(v) for k, v in zip(mapping.value.keys, mapping.value.values)}
        require(len(modes) == len(mapping.value.keys) == 4, "duplicate mode")
        class Resolve(ast.NodeTransformer):
            def visit_Subscript(self, node):
                require(ast.unparse(node) == "mode_map[c]", "unexpected index")
                return ast.Constant(modes[code])
        path = [path[0], *path[2:]]
        import copy
        path = [Resolve().visit(copy.deepcopy(n)) for n in path]
    return ast.dump(ast.Module(body=path, type_ignores=[]))


def native(cli, vision):
    block, = re.findall(r"if op == 196 \{(.*?)\n    \}", cli, re.S)
    require(" ".join(block.split()) == " ".join("""let n = input.u32_word()? as usize;
        let mode = input.word()? as usize;
        if n == 0 || n > 67108864 { return None; }
        let src = input.read_bytes(n * 3)?;
        let mut dst = alloc_zeros_u8(n * 3)?;
        if src.len() != n * 3 || dst.len() != n * 3 { return None; }
        cvt_color_ext_hwc3(src.as_slice(), n, mode, dst.as_mut_slice());
        let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        return Some(());""".split()), "op 196")
    body = vision.split("pub fn cvt_color_ext_hwc3(")[1].split("\n}", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)
    arms = re.split(r"\n        (?:\} else )?if mode == (\d+) \{|\n        \} else \{", body)
    require(arms[1::2] == ["0", "1", "2", None], "native mode guards")
    for branch, term in zip(arms[2::2], ["let l = fmul(0.5, fadd(mx, mn))", "let h = fmul(c0, 2.0)",
                                         "fmul(0.412453, c0)", "fmul(3.240479, c0)"]):
        require(term in branch, "native mode identity")


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc
    trees = {m: ast.parse((PACKAGE/(m+".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, load_spec(HERE/"constants_spec.json"))
    env = {k: v[1] for k, v in values.items() if k.startswith("COLOR_")}
    require(set(env) == set(CONTROLS) and len(set(env.values())) == 27, "selector inventory")
    fn, = [f for f in trees["_imgproc"].body if isinstance(f, ast.FunctionDef) and f.name == "cvt_color"]
    require(cv.cvt_color is _imgproc.cvt_color and not fn.decorator_list
            and ast.unparse(fn.args) == "image, code, *, worker=None"
            and ast.unparse(fn.body[1:3]) == "np = _import_numpy()\nc = int(code)", "consumer")
    for key, value in env.items():
        require(getattr(cv, key) == getattr(_imgproc, key) == value, key)
        expected = ast.parse(reference(key[6:]))
        for n in ast.walk(expected):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.func.id.startswith("_"):
                require(getattr(cv, n.func.id) is getattr(_imgproc, n.func.id), "callee")
        require(lower(fn, value, env) == ast.dump(expected), key)
        wrong = env["COLOR_RGB2GRAY" if key != "COLOR_RGB2GRAY" else "COLOR_BGR2GRAY"]
        require(lower(fn, wrong, env) != ast.dump(expected), "undetected "+key)
    paths = [HERE.parent/p for p in ("extra_cli/src/main.rt", "vision/src/lib.rt")]
    native(*(p.read_text(encoding="utf8") for p in paths))
    h = hashlib.sha256()
    for p in [*paths, Path(__file__), HERE/"colors-contract.md", HERE/"imageopts_proof.py",
              HERE/"constant_bindings.py", HERE/"constants_spec.json",
              *(PACKAGE/(m+".py") for m in MODULES), HERE.parent/".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
