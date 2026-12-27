"""Translation validation for the registry's stable filter.

The loop IR admits only read-only equality guards, continue, and a final
append of the current key. No execution of the function being certified.
"""
import ast
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "python/rattlecv"
FIELDS = {"kind": "kind", "status": "distribution_status", "maturity": "maturity"}


class Invalid(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Invalid(reason)


def same(node, source):
    return ast.dump(node) == ast.dump(ast.parse(source).body[0])


def definition(tree, name):
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(len(matches) == 1 and not matches[0].decorator_list, "definition")
    return matches[0]


def check_loader(tree):
    # The file and cache are alternative sources of the same immutable snapshot.
    loader = definition(tree, "_load_registry")
    need(ast.unparse(loader.args) == "", "loader arguments")
    expected = ast.parse("""
global _REGISTRY_CACHE
if _REGISTRY_CACHE is None:
    with _REGISTRY_PATH.open("r", encoding="utf-8") as fh:
        _REGISTRY_CACHE = json.load(fh)
return _REGISTRY_CACHE
""")
    need([ast.dump(x) for x in loader.body] == [ast.dump(x) for x in expected.body], "loader")
    need(sum(same(n, '_REGISTRY_PATH = Path(__file__).resolve().parent / "_assets" / "algorithm_registry.json"')
             for n in tree.body) == 1, "registry path")
    stores = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
              and isinstance(n.ctx, ast.Store) and n.id in ("_REGISTRY_CACHE", "_REGISTRY_PATH")]
    need(stores.count("_REGISTRY_PATH") == 1 and stores.count("_REGISTRY_CACHE") == 2, "cache writes")
    need(any(isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
             and n.target.id == "_REGISTRY_CACHE" and isinstance(n.value, ast.Constant)
             and n.value.value is None for n in tree.body), "initial cache")


def lower_guard(stmt):
    need(isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1
         and isinstance(stmt.body[0], ast.Continue), "not a pure skip")
    cond = stmt.test
    need(isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And) and len(cond.values) == 2,
         "unsupported conjunction")
    active, mismatch = cond.values
    for arg in FIELDS:
        if ast.dump(active) == ast.dump(ast.parse(arg + " is not None", mode="eval").body):
            break
    else:
        raise Invalid("unknown filter")
    for name, field in FIELDS.items():
        for comparison in ("!=", "=="):
            expr = ast.parse(f"entry.get({field!r}) {comparison} {name}", mode="eval").body
            if ast.dump(mismatch) == ast.dump(expr):
                return arg, name, comparison
    raise Invalid("unsupported comparison")


def prove_filter(tree):
    fn = definition(tree, "list_algorithms")
    args = fn.args
    need(not (args.posonlyargs or args.args or args.vararg or args.kwarg)
         and [x.arg for x in args.kwonlyargs] == list(FIELDS)
         and all(isinstance(x, ast.Constant) and x.value is None for x in args.kw_defaults), "signature")
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    need(len(body) == 4 and same(body[0], "reg = _load_registry()")
         and same(body[1], "out: List[str] = []") and same(body[-1], "return out"), "base/exit")
    loop = body[2]
    need(isinstance(loop, ast.For) and not loop.orelse
         and ast.unparse(loop.target) == "(name, entry)"
         and ast.dump(loop.iter) == ast.dump(ast.parse('reg.get("entries", {}).items()', mode="eval").body),
         "iteration order")
    need(same(loop.body[-1], "out.append(name)"), "emitted key")
    guards = [lower_guard(stmt) for stmt in loop.body[:-1]]
    # The six atoms are independent in this abstraction. Checking even
    # infeasible valuations is sound. An arbitrary prefix is untouched.
    for valuation in itertools.product((False, True), repeat=6):
        enabled = dict(zip(FIELDS, valuation[:3]))
        equal = dict(zip(FIELDS, valuation[3:]))
        skip = any(enabled[a] and (equal[b] if op == "==" else not equal[b])
                   for a, b, op in guards)
        expected = all(not enabled[k] or equal[k] for k in FIELDS)
        need((not skip) == expected, "filter counterexample")


def fingerprint():
    digest = hashlib.sha256()
    for name in ("verification/registry_proof.py", "verification/registry-contract.md",
                 "python/rattlecv/_nonfree.py", "python/rattlecv/__init__.py",
                 "python/rattlecv/_assets/algorithm_registry.json",
                 ".github/workflows/verify.yml", "pyproject.toml"):
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def verify():
    import rattlecv
    from rattlecv import _nonfree

    source = (PKG / "_nonfree.py").read_text(encoding="utf8")
    tree = ast.parse(source)
    check_loader(tree)
    need(_nonfree._REGISTRY_PATH.resolve() == PKG / "_assets/algorithm_registry.json", "asset path")
    need(rattlecv.list_algorithms is _nonfree.list_algorithms
         and rattlecv.__all__.count("list_algorithms") == 1, "export")
    need(Path(_nonfree.list_algorithms.__code__.co_filename).resolve() == PKG / "_nonfree.py",
         "wrong module")
    entries = json.loads((PKG / "_assets/algorithm_registry.json").read_bytes())["entries"]
    need(isinstance(entries, dict) and all(isinstance(v, dict) and
         all(type(v[k]) is str for k in FIELDS.values()) for v in entries.values()), "registry shape")
    prove_filter(tree)
    for old, new, reason in [
        ('entry.get("distribution_status") != status', 'entry.get("distribution_status") == status',
         "filter counterexample"),
        ('if maturity is not None and', 'if kind is not None and', "filter counterexample"),
        ('out.append(name)', 'out.append(entry)', "emitted key"),
    ]:
        need(source.count(old) == 1, "ambiguous mutation")
        try:
            prove_filter(ast.parse(source.replace(old, new)))
        except Invalid as exc:
            need(str(exc) == reason, "wrong rejection")
        else:
            raise Invalid("undetected registry mutation")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PKG.parent))
    verify()
    print("list_algorithms stable filter induction and three mutations passed")
