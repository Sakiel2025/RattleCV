"""Ordered assignment semantics for records with no project-defined methods."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
from registry_proof import PKG, ROOT

CONTROLS = {"KeyPoint": ["reversed_pt", "wrong_octave"],
            "DMatch": ["wrong_train", "truncated_distance"],
            "Frame": ["wrong_denominator", "wrong_field_name"],
            "NonFreeAlgorithmError": ["wrong_base", "added_behavior"]}
SPECS = {
    "KeyPoint": ("self, x, y, size=16.0, angle=-1.0, response=0.0, octave=0, class_id=-1",
                 [("pt", (("float", "x"), ("float", "y"))),
                  ("size", ("float", "size")), ("angle", ("float", "angle")),
                  ("response", ("float", "response")), ("octave", ("int", "octave")),
                  ("class_id", ("int", "class_id"))]),
    "DMatch": ("self, query_idx, train_idx, distance, img_idx=0",
               [("queryIdx", ("int", "query_idx")), ("trainIdx", ("int", "train_idx")),
                ("distance", ("float", "distance")), ("imgIdx", ("int", "img_idx"))]),
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def convert(expr):
    if isinstance(expr, ast.Tuple):
        return tuple(convert(part) for part in expr.elts)
    need(isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
         and expr.func.id in ("float", "int") and len(expr.args) == 1
         and isinstance(expr.args[0], ast.Name) and not expr.keywords, "cast grammar")
    return expr.func.id, expr.args[0].id


def trace(assignments):
    # Every conversion has a success edge and an exception edge. A store is
    # reached only after the entire RHS has been evaluated left to right.
    events = []
    state = {}
    exits = []
    for attr, rhs in assignments:
        for operation in (rhs if isinstance(rhs[0], tuple) else (rhs,)):
            events.append(operation)
            exits.append((tuple(events), tuple(state.items())))
        state[attr] = rhs
    return exits, tuple(state.items())


def check(cls, name):
    need(not cls.decorator_list and not cls.keywords, "class customization")
    body = cls.body[1:] if ast.get_docstring(cls) is not None else cls.body
    bases = [ast.unparse(b) for b in cls.bases]
    if name == "NonFreeAlgorithmError":
        need(bases == ["RuntimeError"], "exception base")
        need(not body, "exception overrides")
        return
    if name == "Frame":
        need(bases == ["NamedTuple"], "tuple semantics")
        expected = ast.parse("rows: list\nminimum: int = 0\np: int = 1\nq: int = 2").body
        need([ast.dump(n) for n in body] == [ast.dump(n) for n in expected], "tuple schema")
        return
    args, spec = SPECS[name]
    need(not bases and len(body) == 1 and isinstance(body[0], ast.FunctionDef)
         and body[0].name == "__init__" and not body[0].decorator_list, "record methods")
    fn = body[0]
    need(ast.dump(fn.args) == ast.dump(ast.parse(f"def f({args}): pass").body[0].args),
         "record defaults")
    assignments = []
    for stmt in fn.body:
        need(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1, "one assignment")
        t = stmt.targets[0]
        need(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
             and t.value.id == "self", "receiver")
        assignments.append((t.attr, convert(stmt.value)))
    need(trace(assignments) == trace(spec), "construction or failure state")


def verify():
    import rattlecv
    inventory = json.loads((ROOT / "verification/class_inventory.json").read_bytes())
    h = hashlib.sha256()
    for name in CONTROLS:
        cls = getattr(rattlecv, name)
        path = PKG / ({"Frame": "_core", "NonFreeAlgorithmError": "_nonfree"}.get(name, "_features_ext") + ".py")
        need(Path(inspect.getfile(cls)).resolve() == path and cls.__name__ == name
             and rattlecv.__all__.count(name) == 1, "record export")
        tree = ast.parse(path.read_bytes())
        matches = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
        need(len(matches) == 1 and not inventory[name]["methods"], "unreviewed class members")
        check(matches[0], name)
        if name in SPECS:
            need(sorted(k for k, _ in SPECS[name][1]) == inventory[name]["assigned_instance_fields"],
                 "field inventory")
        elif name == "Frame":
            need(cls._fields == ("rows", "minimum", "p", "q") and cls.__bases__ == (tuple,)
                 and cls._field_defaults == {"minimum": 0, "p": 1, "q": 2}, "named tuple binding")
        else:
            need(cls.__bases__ == (RuntimeError,), "error binding")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
        fragment = ast.get_source_segment(path.read_text(encoding="utf8"), matches[0])
        cases = {
            "Frame": [("q: int = 2", "q: int = 0", "tuple schema"),
                      ("p: int = 1", "numerator: int = 1", "tuple schema")],
            "NonFreeAlgorithmError": [("RuntimeError", "ValueError", "exception base"),
                                      ("(RuntimeError):", "(RuntimeError):\n    active = True", "exception overrides")],
            "KeyPoint": [("float(x), float(y)", "float(y), float(x)", "construction or failure state"),
                         ("int(octave)", "int(class_id)", "construction or failure state")],
            "DMatch": [("int(train_idx)", "int(query_idx)", "construction or failure state"),
                       ("self.distance = float(distance)", "self.distance = int(distance)", "construction or failure state")],
        }
        for old, new, expected in cases[name]:
            need(fragment.count(old) == 1, "ambiguous class mutation")
            try:
                check(ast.parse(fragment.replace(old, new)).body[0], name)
            except ValueError as err:
                need(str(err) == expected, "unrelated class rejection")
            else:
                raise ValueError("missed class mutation")
    for path in [Path(__file__), ROOT / "verification/records-contract.md",
                 ROOT / "verification/class_inventory.json", PKG / "__init__.py",
                 ROOT / ".github/workflows/verify.yml"]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
