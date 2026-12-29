"""Lower straight-line wrappers into separately rounded broadcast expressions."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {"accumulate": ["wrong_ieee_sum"],
            "accumulate_square": ["wrong_ieee_product", "wrong_ieee_sum"],
            "accumulate_product": ["wrong_ieee_product", "wrong_ieee_sum"],
            "accumulate_weighted": ["wrong_ieee_weighted"]}
SPECS = dict.fromkeys(CONTROLS, "vision/specs/Lib.antt::arith_sample")
ONE = ("constant", 1.)
ZERO = ("constant", 0.)
A = ("binary64", "alpha")
TARGET = {
    "accumulate": ("src dst", ("add", "dst", "src")),
    "accumulate_square": ("src dst", ("add", "dst", ("mul", ONE, ("mul", "src", "src")))),
    "accumulate_product": ("src1 src2 dst", ("add", "dst", ("mul", ONE, ("mul", "src1", "src2")))),
    "accumulate_weighted": ("src dst alpha", ("add", ("add", ("mul", ("sub", ONE, A), "dst"),
                                                        ("mul", A, "src")), ZERO)),
}


def lower(f):
    signature, expected = TARGET[f.name]
    args = ast.parse("def ref("+signature.replace(" ", ",")+",*,worker=None): pass").body[0].args
    require(ast.dump(args) == ast.dump(f.args), "signature")
    env = {x: x for x in signature.split()}

    def expr(node):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is float:
            require(node.value.hex() in (0.0.hex(), 1.0.hex()), "coefficient")
            return ("constant", node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            return ("sub", expr(node.left), expr(node.right))
        require(isinstance(node, ast.Call) and isinstance(node.func, ast.Name), "unsupported expression")
        if node.func.id == "float":
            require(len(node.args) == 1 and not node.keywords, "cast")
            return ("binary64", expr(node.args[0]))
        require(node.keywords and ast.unparse(node.keywords[-1]) == "worker=worker", "worker")
        params = node.keywords[:-1]
        if node.func.id == "multiply":
            require(not params and len(node.args) == 2, "product")
            return ("mul", ONE, ("mul", *map(expr, node.args)))
        require(node.func.id == "_elemwise_f64_exec" and len(node.args) == 3, "callee")
        mode = ast.literal_eval(node.args[0])
        x, y = map(expr, node.args[1:])
        if mode == 0 and not params:
            return ("add", x, y)
        require(mode == 7 and [p.arg for p in params] == ["p0", "p1", "p2"], "weighted")
        p, q, r = [expr(v.value) for v in params]
        return ("add", ("add", ("mul", p, x), ("mul", q, y)), r)

    body = f.body[1:] if ast.get_docstring(f) else f.body
    for stmt in body[:-1]:
        require(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1, "statement")
        name = stmt.targets[0].id
        require(name not in env and name in ("a", "sq", "pr"), "shadow")
        env[name] = expr(stmt.value)
    require(isinstance(body[-1], ast.Return) and expr(body[-1].value) == expected, f.name)


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc as m, _linalg_core as core
    require(m.multiply is core.multiply and m._elemwise_f64_exec is core._elemwise_f64_exec, "bindings")
    path = ROOT/"python/rattlecv/_imgproc.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    for name, old, new in [
        ("accumulate", "dst, src", "dst, dst"),
        ("accumulate_square", "multiply(src, src", "multiply(src, dst"),
        ("accumulate_product", "multiply(src1, src2", "multiply(src2, src2"),
        ("accumulate_weighted", "p0=1.0 - a", "p0=a"),
    ]:
        require(getattr(cv, name) is getattr(m, name) and cv.__all__.count(name) == 1, name)
        f, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        lower(f)
        src = ast.unparse(f)
        try:
            lower(ast.parse(src.replace(old, new)).body[0])
        except ValueError as exc:
            require(str(exc) == name, "wrong reason")
        else:
            raise ValueError("missed "+name)
    # Projection through a broadcast intermediate is direct projection per axis.
    # Every compatible right-aligned extent is either 1 or the output extent d.
    # 0, 1 and symbolic nonsingleton d cover all equality patterns.
    for d in (0, 1, 5):
        for mid in (1, d):
            for src in (1, mid):
                for i in range(d):
                    j = 0 if mid == 1 else i
                    require((0 if src == 1 else j) == (0 if src == 1 else i), "projection")
    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [path, Path(__file__), HERE/"accum-contract.md", HERE/"accum_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
