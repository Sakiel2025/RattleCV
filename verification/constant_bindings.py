"""Normalize constant bindings through the actual package import graph.

The fragment is restricted to immutable literals and explicit imports. Ignore
function bodies and unrelated bindings under a no-import-side-effects assumption.
No claim about how native consumers interpret the exported integers.
"""
import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "python" / "rattlecv"
MODULES = ("_markers", "_imgproc", "_gui", "__init__")


class BindingError(ValueError):
    pass


def check(condition, message):
    if not condition:
        raise BindingError(message)


def normalize(trees, spec):
    environments = {}
    exported = None
    for module in MODULES:
        env = {}
        for stmt in trees[module].body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                check(stmt.name not in spec and stmt.name != "__all__", "definition shadow")
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for item in stmt.names:
                    check(item.name != "*", "star import")
                    name = item.asname or item.name.split(".")[0]
                    check(name != "__all__", "export shadow")
                    if name not in spec:
                        continue
                    check(name not in env, "import shadow")
                    check(isinstance(stmt, ast.ImportFrom) and stmt.level == 1
                          and stmt.module in environments, "unresolved import")
                    source = environments[stmt.module]
                    check(item.name == name and name in source, "import alias")
                    env[name] = source[name]
                continue
            check(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                  and isinstance(stmt.targets[0], ast.Name), f"unsupported binding in {module}")
            name = stmt.targets[0].id
            if name == "__all__":
                check(module == "__init__" and exported is None, "multiple export lists")
                exported = ast.literal_eval(stmt.value)
            if name in spec:
                check(name not in env, "duplicate binding")
                value = ast.literal_eval(stmt.value)
                check(type(value) in (int, str), "unsupported constant type")
                env[name] = (type(value).__name__, value)
        environments[module] = env
    check(type(exported) is list and all(type(n) is str for n in exported), "export list")
    for name, decl in spec.items():
        check(exported.count(name) == 1, f"export multiplicity: {name}")
        check(env.get(name) == (decl["type"], decl["value"]), f"binding mismatch: {name}")
    return env


def load_spec(path):
    data = json.loads(path.read_bytes())
    check(data["schema_version"] == 2, "constant schema")
    spec = data["constants"]
    version = spec["__version__"]
    check(version == {"type": "str", "source": "pyproject.toml:project.version"},
          "unexpected version source")
    # Restricted project metadata syntax, also usable by the Python 3.9 checker.
    text = (HERE.parent / "pyproject.toml").read_text(encoding="utf8")
    sections = re.findall(r"(?ms)^\[project\][ \t]*\n(.*?)(?=^\[|\Z)", text)
    check(len(sections) == 1, "ambiguous project section")
    values = re.findall(r'(?m)^version\s*=\s*"([^"\n]+)"[ \t]*$', sections[0])
    check(len(values) == 1, "missing or ambiguous package version")
    version["value"] = values[0]
    return spec


def verify():
    spec = load_spec(HERE / "constants_spec.json")
    frozen = json.loads((HERE / "baseline.json").read_bytes())["groups"]["C_constant"]
    check(len(spec) == 163 and set(spec) == set(frozen), "constant domain")
    trees = {m: ast.parse((PACKAGE / (m + ".py")).read_bytes()) for m in MODULES}
    normalize(trees, spec)
    # Choose two constants with identical values. A renamed import is still wrong.
    for module, old, new, expected in [
        ("_imgproc", "BORDER_CONSTANT = 0", "BORDER_CONSTANT = 1", "binding mismatch: BORDER_CONSTANT"),
        ("__init__", "    BORDER_CONSTANT,", "    ADAPTIVE_THRESH_MEAN_C as BORDER_CONSTANT,", "import alias"),
        ("__init__", '    "BORDER_CONSTANT",', '', "export multiplicity: BORDER_CONSTANT"),
    ]:
        text = (PACKAGE / (module + ".py")).read_text(encoding="utf8")
        check(text.count(old) == 1, "ambiguous mutation")
        try:
            normalize({**trees, module: ast.parse(text.replace(old, new))}, spec)
        except BindingError as exc:
            check(str(exc) == expected, "unexpected rejection: " + str(exc))
        else:
            raise BindingError("missed binding mutation")


if __name__ == "__main__":
    verify()
    print("163 constant binding derivations and three mutations passed")
