"""Restricted AST derivations for scalar Python operators."""
import ast
import hashlib
import inspect
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "python/rattlecv"
DFT, READ, WRITE = "get_optimal_dft_size", "have_image_reader", "have_image_writer"
CONTROLS = {DFT: ["next_power", "double_scale", "wrong_base"],
            READ: ["missing_tiff", "first_dot"], WRITE: ["constant_writer"]}
FORMATS = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "bmp": "bmp", "qoi": "qoi",
           "pnm": "pnm", "ppm": "pnm", "pgm": "pnm", "tif": "tiff_multi",
           "tiff": "tiff_multi", "exr": "exr", "webp": "webp_lossless"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def same(node, expression):
    return ast.dump(node) == ast.dump(ast.parse(expression).body[0])


def body(tree, name, arg):
    found = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
    need(len(found) == 1, "definition")
    fn = found[0]
    need(not fn.decorator_list and ast.get_docstring(fn) is not None
         and ast.dump(fn.args) == ast.dump(ast.parse(f"def f({arg}): pass").body[0].args),
         "signature")
    return fn.body[1:]


def prove_size(tree):
    stmts = body(tree, DFT, "vecsize")
    need(len(stmts) == 3 and same(stmts[0], "n = int(vecsize)"), "conversion")
    need(same(stmts[1], "if n <= 1: return 1"), "base")
    need(isinstance(stmts[2], ast.Return), "missing return")
    shift = stmts[2].value
    need(isinstance(shift, ast.BinOp) and isinstance(shift.op, ast.LShift)
         and isinstance(shift.left, ast.Constant) and type(shift.left.value) is int, "shift")
    k = shift.right
    need(isinstance(k, ast.Call) and not k.args and not k.keywords
         and isinstance(k.func, ast.Attribute) and k.func.attr == "bit_length", "exponent")
    m = k.func.value
    need(isinstance(m, ast.BinOp) and isinstance(m.op, ast.Sub)
         and isinstance(m.left, ast.Name) and m.left.id == "n"
         and isinstance(m.right, ast.Constant) and type(m.right.value) is int, "affine input")
    offset, scale = m.right.value, shift.left.value
    need(2-offset >= 1, "positive bit length argument")
    # m ranges from P to 2P-1 where P = 2**(k-1). n = m + offset.
    # Check min(n)-P >= 1 and 2P-max(n) >= 0 after cancelling P.
    need(offset >= 1 and 1-offset >= 0, "minimal power")
    need(scale == 1, "unit scale")


def prove_extensions(tree):
    reader = body(tree, READ, "filename")
    need(len(reader) == 2 and same(reader[0],
         'ext = str(filename).lower().rsplit(".", 1)[-1] if "." in str(filename) else ""'),
         "last separator")
    need(isinstance(reader[1], ast.Return), "query return")
    test = reader[1].value
    need(isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
         and test.left.id == "ext" and len(test.ops) == 1 and isinstance(test.ops[0], ast.In)
         and isinstance(test.comparators[0], ast.Tuple), "membership")
    accepted = ast.literal_eval(test.comparators[0])
    need(all(type(s) is str for s in accepted), "literal spelling")
    # None is a fresh representative disjoint from every string singleton.
    for suffix in set(accepted) | set(FORMATS) | {None, ""}:
        need((suffix in accepted) == (suffix in FORMATS), "suffix language")
    writer = body(tree, WRITE, "filename")
    need(len(writer) == 1 and same(writer[0], "return have_image_reader(filename)"),
         "writer composition")


def dispatch(tree):
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    enc, dec = functions["imencode"], functions["imdecode"]
    need(same(enc.body[1], 'e = str(ext).lower().lstrip(".")'), "encode spelling")
    targets = {}
    for case in enc.body[2:-1]:
        need(isinstance(case, ast.If) and not case.orelse and len(case.body) == 1
             and isinstance(case.body[0], ast.Return), "encode branch")
        test = case.test
        need(isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
             and test.left.id == "e" and len(test.ops) == 1
             and isinstance(test.ops[0], (ast.Eq, ast.In)), "dispatch predicate")
        value = ast.literal_eval(test.comparators[0])
        keys = (value,) if isinstance(test.ops[0], ast.Eq) else value
        need(type(keys) is tuple, "extension group")
        call = case.body[0].value.elts[1]
        for key in keys:
            need(key not in targets, "repeated extension")
            targets[key] = call.func.id
    need(targets == {k: "encode_"+v for k, v in FORMATS.items()}, "encoding targets")
    calls = {n.func.id for n in ast.walk(dec) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name)}
    need(all("decode_"+v in calls for v in FORMATS.values()), "decoder inventory")


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc, _codecs_ext, _linalg_core
    files = ["_linalg_core", "_codecs_ext", "_imgproc", "__init__"]
    texts = [(PKG / (f+".py")).read_text(encoding="utf8") for f in files]
    size, codecs, img, init = map(ast.parse, texts)
    for name, module in [(DFT, _linalg_core), (READ, _codecs_ext), (WRITE, _codecs_ext)]:
        fn = getattr(module, name)
        need(getattr(cv, name) is getattr(_imgproc, name) is fn and cv.__all__.count(name) == 1
             and Path(inspect.getfile(fn)).resolve() == PKG / (module.__name__.split(".")[-1]+".py"),
             "public binding")
        for tree, origin in [(img, module.__name__.split(".")[-1]), (init, "_imgproc")]:
            imports = [(node.module, node.level, item.name) for node in tree.body
                       if isinstance(node, ast.ImportFrom) for item in node.names
                       if (item.asname or item.name) == name]
            need(imports == [(origin, 1, name)], "import route")
    prove_size(size)
    prove_extensions(codecs)
    dispatch(img)
    for index, old, new, why in [
        (0, "(n - 1).bit_length()", "(n - 0).bit_length()", "minimal power"),
        (0, "1 << (n - 1).bit_length()", "2 << (n - 1).bit_length()", "unit scale"),
        (0, "if n <= 1:\n        return 1", "if n <= 1:\n        return 0", "base"),
        (1, '"tif", "tiff", "exr"', '"tif", "exr"', "suffix language"),
        (1, '.rsplit(".", 1)[-1]', '.split(".", 1)[-1]', "last separator"),
        (1, "return have_image_reader(filename)", "return True", "writer composition"),
    ]:
        need(texts[index].count(old) == 1, "ambiguous mutation "+why)
        try:
            (prove_size, prove_extensions)[index](ast.parse(texts[index].replace(old, new)))
        except ValueError as err:
            need(str(err) == why, "unrelated rejection")
        else:
            raise ValueError("undetected mutation "+why)
    digest = hashlib.sha256()
    for path in [Path(__file__), ROOT / "verification/scalar-contract.md",
                 *(PKG / (f+".py") for f in files), ROOT / ".github/workflows/verify.yml"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
