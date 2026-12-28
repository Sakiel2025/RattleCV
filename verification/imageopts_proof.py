"""Exhaust finite image selectors, retaining coordinates and arrays as free terms."""
import ast
import hashlib
from pathlib import Path

from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
AXES = [("cx-r,cy", "cx+r,cy"), ("cx,cy-r", "cx,cy+r")]
DIAGONALS = [("cx-d,cy-d", "cx+d,cy+d"), ("cx-d,cy+d", "cx+d,cy-d")]
MARKERS = {
    "MARKER_CROSS": AXES,
    "MARKER_TILTED_CROSS": DIAGONALS,
    "MARKER_STAR": AXES + DIAGONALS,
    "MARKER_DIAMOND": ["cx,cy-r", "cx+r,cy", "cx,cy+r", "cx-r,cy"],
    "MARKER_SQUARE": "cx-r,cy-r,cx+r,cy+r",
    "MARKER_TRIANGLE_UP": ["cx,cy-r", "cx+r,cy+r", "cx-r,cy+r"],
    "MARKER_TRIANGLE_DOWN": ["cx,cy+r", "cx+r,cy-r", "cx-r,cy-r"],
}
HIST = {
    "HISTCMP_CORREL": """da,db = a-a.mean(),b-b.mean()
den = float(np.sqrt(np.sum(da*da)*np.sum(db*db)))
return float(np.sum(da*db)/den) if den>1e-15 else 0.0""",
    "HISTCMP_CHISQR": "return float(np.sum(np.where(a>1e-15,(a-b)**2/np.where(a>1e-15,a,1.0),0.0)))",
    "HISTCMP_INTERSECT": "return float(np.sum(np.minimum(a,b)))",
    "HISTCMP_BHATTACHARYYA": """sa,sb = float(a.sum()),float(b.sum())
if sa<=1e-15 or sb<=1e-15:
    return 1.0
bc = float(np.sum(np.sqrt(np.maximum(0.0,a*b)))/np.sqrt(sa*sb))
return float(np.sqrt(max(0.0,1.0-bc)))""",
}
SHAPE = {
    "CONTOURS_MATCH_I1": """return float(sum(abs((1.0/a if abs(a)>1e-12 else 0.0)
    -(1.0/b if abs(b)>1e-12 else 0.0)) for a,b in zip(m1,m2)))""",
    "CONTOURS_MATCH_I2": "return float(sum(abs(a-b) for a,b in zip(m1,m2)))",
    "CONTOURS_MATCH_I3": "return float(max((abs(a-b)/max(1e-12,abs(a)) for a,b in zip(m1,m2)),default=0.0))",
}
CONTROLS = {k: ["misroute_"+k.lower()] for k in (*MARKERS, *HIST, *SHAPE)}


def require(ok, key):
    if not ok:
        raise ValueError(key)


def drawing(plan):
    lines = ["cx,cy=int(position[0]),int(position[1])", "r=max(1,int(marker_size)//2)", "out=image"]
    tail = "color, thickness=thickness, worker=worker)"
    if isinstance(plan, str):
        lines.append(f"out=draw_rect(out,({plan}),"+tail)
    elif isinstance(plan[0], str):
        n = len(plan)
        lines.extend(["pts=["+",".join("("+p+")" for p in plan)+"]",
                      f"for i in range({n}):",
                      f"    out=draw_line(out,pts[i],pts[(i+1)%{n}],"+tail])
    else:
        for a, b in plan:
            if (a, b) == DIAGONALS[0]:
                lines.append("d=int(round(r*0.7071))")
            lines.append(f"out=draw_line(out,({a}),({b}),"+tail)
    return "\n".join(lines+["return out"])


def specialize(body, selector, value, env):
    result = []
    for node in body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            t = node.test
            if isinstance(t.left, ast.Name) and t.left.id == selector:
                op, = t.ops
                rhs, = t.comparators
                if isinstance(op, ast.Eq):
                    match = value == env[rhs.id]
                else:
                    require(isinstance(op, ast.In) and isinstance(rhs, ast.Tuple), "guard")
                    match = value in tuple(env[x.id] for x in rhs.elts)
                result.extend(specialize(node.body if match else node.orelse, selector, value, env))
                if result and isinstance(result[-1], ast.Return):
                    break
                continue
        result.append(node)
        if isinstance(node, ast.Return):
            break
    return result


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc
    trees = {m: ast.parse((PACKAGE / (m+".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, load_spec(HERE / "constants_spec.json"))
    env = {k: values[k][1] for k in CONTROLS}
    for k, v in env.items():
        require(getattr(_imgproc, k) == getattr(cv, k) == v, k)
    for family, name, arg, start in [(MARKERS, "draw_marker", "marker_type", 1),
                                      (HIST, "compare_hist", "method", 4),
                                      (SHAPE, "match_shapes", "method", 7)]:
        fn, = [f for f in trees["_imgproc"].body if isinstance(f, ast.FunctionDef) and f.name == name]
        require(getattr(cv, name) is getattr(_imgproc, name) and not fn.decorator_list, name)
        pos = [a.arg for a in fn.args.args].index(arg)
        require(fn.args.defaults[pos-len(fn.args.args)].id == next(iter(family)), name)
        require(not any(isinstance(x, ast.Name) and x.id in {arg, *env}
                        and not isinstance(x.ctx, ast.Load) for x in ast.walk(fn)), name)
        for key, spec in family.items():
            expected = ast.dump(ast.parse(drawing(spec) if family is MARKERS else spec))
            def derive(code):
                path = specialize(fn.body[start:], arg, code, env)
                return ast.dump(ast.Module(body=path, type_ignores=[]))
            require(derive(env[key]) == expected, key)
            wrong = next(env[k] for k in family if k != key)
            require(derive(wrong) != expected, "undetected misroute "+key)
    h = hashlib.sha256()
    for p in [Path(__file__), HERE/"imageopts-contract.md", HERE/"constants_spec.json",
              HERE/"constant_bindings.py", *(PACKAGE/(m+".py") for m in MODULES),
              HERE.parent/".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
