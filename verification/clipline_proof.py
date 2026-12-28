"""Translation and finite order abstraction of Liang-Barsky interval updates."""
import ast
import hashlib
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "python/rattlecv"
CONTROLS = {"clip_line": ["reject_tangent", "lose_lower", "wrong_bottom", "reverse_exit"]}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def syntax(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]))


def derive(source):
    f, = [x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == "clip_line"]
    need(not f.decorator_list and ast.unparse(f.args) == "img_size, pt1, pt2"
         and ast.get_docstring(f) and len(f.body) == 8, "signature")
    initial = """w,h=int(img_size[0]),int(img_size[1])
x1,y1=float(pt1[0]),float(pt1[1])
x2,y2=float(pt2[0]),float(pt2[1])
dx,dy=x2-x1,y2-y1
t0,t1=0.0,1.0"""
    need(syntax(f.body[1:6]) == syntax(ast.parse(initial).body), "initialization")
    loop = f.body[6]
    need(isinstance(loop, ast.For) and not loop.orelse and ast.unparse(loop.target) == "(p, q)", "loop")
    # For x(t),y(t) in the box, generate p*t <= q on both sides of each axis.
    planes = []
    for axis, size in zip("xy", "wh"):
        planes.extend([f"(-d{axis},{axis}1)", f"(d{axis},({size}-1)-{axis}1)"])
    need(ast.dump(loop.iter) == ast.dump(ast.parse("("+",".join(planes)+")", mode="eval").body), "planes")
    def endpoint(t):
        return "("+",".join(f"int(round({a}1+{t}*d{a}))" for a in "xy")+")"
    result = "return True,"+endpoint("t0")+","+endpoint("t1")
    need(syntax(f.body[-1:]) == syntax(ast.parse(result).body), "endpoints")
    reject = "return False,(int(pt1[0]),int(pt1[1])),(int(pt2[0]),int(pt2[1]))"
    guard, = loop.body
    need(isinstance(guard, ast.If) and ast.unparse(guard.test) == "abs(p) < 1e-12"
         and syntax(guard.body) == syntax(ast.parse("if q < 0.0:\n    "+reject).body), "parallel")
    division, sign = guard.orelse
    need(ast.unparse(division) == "r = q / p" and isinstance(sign, ast.If)
         and ast.unparse(sign.test) == "p < 0.0", "ratio")
    for lower, branch in [(True, sign.body), (False, sign.orelse)]:
        stop, update = branch
        for stmt in branch:
            need(isinstance(stmt, ast.If) and not stmt.orelse and isinstance(stmt.test, ast.Compare)
                 and ast.unparse(stmt.test.left) == "r" and len(stmt.test.ops) == 1
                 and type(stmt.test.ops[0]) in (ast.Gt, ast.Lt, ast.GtE, ast.LtE)
                 and ast.unparse(stmt.test.comparators[0]) in ("t0", "t1"), "comparison grammar")
        need(syntax(stop.body) == syntax(ast.parse(reject).body)
             and ast.unparse(update.body) in ("t0 = r", "t1 = r"), "branch grammar")
        # Only comparisons and copies of the three ordered terms remain.
        # Compile the restricted production branch, never the specification.
        body = ast.parse("def step(t0,t1,r):\n    pass")
        body.body[0].body = [stop, update, ast.parse("return t0,t1").body[0]]
        # Replace only the already checked failure return by an empty interval.
        stop.body = [ast.Return(value=ast.Constant(None))]
        scope = {"__builtins__": {}}
        exec(compile(ast.fix_missing_locations(body), "<interval>", "exec"), scope)
        for lo, hi in [(0, 0), (0, 2)]:
            for r in sorted({lo-1, lo, (lo+hi)//2, hi, hi+1}):
                left, right = (max(lo, r), hi) if lower else (lo, min(hi, r))
                expected = None if right < left else (left, right)
                need(scope["step"](lo, hi, r) == expected, "intersection")


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc
    path = PKG/"_imgproc.py"
    need(cv.clip_line is _imgproc.clip_line and cv.__all__.count("clip_line") == 1
         and Path(inspect.getfile(cv.clip_line)).resolve() == path, "binding")
    source = path.read_text(encoding="utf8")
    derive(source)
    start = source.index("def clip_line(")
    end = source.index("\ndef ", start)
    snippet = source[start:end]
    for old, new, reason in [
        ("if r > t1:", "if r >= t1:", "intersection"),
        ("t0 = r", "t1 = r", "intersection"),
        ("(h - 1) - y1", "(w - 1) - y1", "planes"),
        ("x1 + t1 * dx", "x1 + t0 * dx", "endpoints"),
    ]:
        need(snippet.count(old) == 1, "mutation target")
        try:
            derive(snippet.replace(old, new))
        except ValueError as exc:
            need(str(exc) == reason, "unexpected negative result")
        else:
            raise ValueError("missed "+old)
    digest = hashlib.sha256()
    for p in [path, PKG/"__init__.py", Path(__file__), HERE/"clipline-contract.md",
              HERE.parent/".github/workflows/verify.yml"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
