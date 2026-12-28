"""Exhaust dictionary identity, including cross-ID rotation distances."""
import ast
import hashlib
from pathlib import Path
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
SPECS = {"DICT_4X4_50": (4, 50, 0), "DICT_5X5_100": (5, 100, 3), "DICT_6X6_250": (6, 250, 6)}
CONTROLS = {k: ["duplicate_code_"+k.lower()] for k in SPECS if SPECS[k][2] > 0}


def require(value, why):
    if not value:
        raise ValueError(why)


def orbit(n, word):
    for _ in range(4):
        yield word
        word = sum(((word >> (r*n+c)) & 1) << (c*n+n-1-r)
                   for r in range(n) for c in range(n))


def distance(n, codes):
    # Simultaneous rotation preserves distance, so fix the first orientation.
    best = n*n+1
    conflicts = []
    for i, value in enumerate(codes):
        for rotated in orbit(n, value):
            for j, other in enumerate(codes[:i]):
                d = bin(other ^ rotated).count("1")
                best = min(best, d)
                if not d:
                    conflicts.append((j, i))
    return best, sorted(set(conflicts))


def verify():
    import rattlecv as cv
    from rattlecv import _markers as m
    trees = {module: ast.parse((PACKAGE/(module+".py")).read_bytes()) for module in MODULES}
    values = normalize(trees, load_spec(HERE/"constants_spec.json"))
    require(cv.ArUcoDetector is m.ArUcoDetector and cv.aruco_generate_marker is m.aruco_generate_marker,
            "consumers")
    nodes = {f.name: f for f in trees["_markers"].body if isinstance(f, (ast.ClassDef, ast.FunctionDef))}
    methods = {f.name: f for f in nodes["ArUcoDetector"].body if isinstance(f, ast.FunctionDef)}
    require(ast.unparse(methods["__init__"].body[0]) == "self.dict_id = int(dict_id)", "constructor")
    for f, arg in [(nodes["aruco_generate_marker"], "dict_id"), (methods["detectMarkers"], "self.dict_id")]:
        calls = [x for x in ast.walk(f) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
                 and x.func.id == "_aruco_dict_codes"]
        require(len(calls) == 1 and ast.unparse(calls[0]) == f"_aruco_dict_codes({arg})", "selection")
    for name, (width, count, expected) in SPECS.items():
        ident = values[name][1]
        require(ident == getattr(cv, name) == getattr(m, name), name)
        n, codes = m._aruco_dict_codes(ident)
        require((n, len(codes)) == (width, count) and len(set(codes)) == count
                and all(type(x) is int and 0 <= x < 2**(n*n) for x in codes), "dictionary domain")
        minimum, pairs = distance(n, codes)
        require(minimum == expected and pairs == ([(1, 17)] if n == 4 else []), "rotation audit "+name)
        if name in CONTROLS:
            damaged = codes.copy()
            damaged[-1] = list(orbit(n, codes[0]))[1]
            require(distance(n, damaged)[0] == 0, "missed rotated duplicate")
    h = hashlib.sha256()
    for p in [Path(__file__), HERE/"dictionaries-contract.md", HERE/"constants_spec.json",
              HERE/"constant_bindings.py", *(PACKAGE/(m+".py") for m in MODULES),
              HERE.parent/".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
