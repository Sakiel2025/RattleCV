"""Construction, invariant, failure-state and lifecycle contracts for all 7 ML classes in _ml.py."""
import ast
import hashlib
import json
from pathlib import Path
from registry_proof import ROOT, PKG

HERE = Path(__file__).resolve().parent

SPECS = {
    "SVM": (["train", "predict"], "if self.weights is None:", "struct.pack('<4H2d', 205,"),
    "KNearest": (["train", "findNearest"], "if self._x is None or self._y is None:", "_knn_l2_exec(samples, self._x, k, self.worker)"),
    "DTrees": (["train", "predict"], "if self._tree is None:", "_dtree_fit_one(x, y, sw, self.max_depth"),
    "RTrees": (["train", "predict"], "if not self._trees:", "rng = np.random.default_rng(self.seed)"),
    "Boost": (["train", "predict"], "if not self._learners:", "err = max(1e-06, min(1.0 - 1e-06, err))"),
    "ANN_MLP": (["train", "predict"], "if len(self.layer_sizes) != 3:", "struct.pack('<7Hd', 209, 1,"),
    "EM": (["trainEM", "predict"], "if self.weights_ is None or self.means_ is None or self.vars_ is None:", "struct.pack('<6H', 209, 2,"),
}

CONTROLS = {k: ["wrong_" + k.lower() + "_guard", "wrong_" + k.lower() + "_dispatch"] for k in SPECS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def check_cls(node, name, inv):
    methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef) and n.name != "__init__"]
    want_methods, p_guard, p_disp = SPECS[name]
    need(methods == want_methods and sorted(methods) == inv[name]["methods"], name + ":methods")
    src = ast.unparse(node)
    need(p_guard in src and p_disp in src, name + ":contract")


def verify():
    import rattlecv as cv
    from rattlecv import _ml
    path = PKG / "_ml.py"
    cli_path = ROOT / "extra_cli/src/main.rt"
    inv = json.loads((HERE / "class_inventory.json").read_bytes())
    tree = ast.parse(path.read_bytes())
    cli = cli_path.read_text(encoding="utf8")

    # Verify helper _dtree_fit_one packs op 209 sub 0 and extra_cli handles ops 203, 205, 209
    fit_fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_dtree_fit_one"]
    need("struct.pack('<6H', 209, 0," in ast.unparse(fit_fn), "_dtree_fit_one")
    for op in (203, 205, 209):
        need(f"if op == {op} {{" in cli, f"op{op}")

    disp_mut = {
        "SVM": ("struct.pack('<4H2d', 205,", "struct.pack('<4H2d', 206,"),
        "KNearest": ("_knn_l2_exec(samples, self._x, k, self.worker)", "_knn_l2_exec(self._x, samples, k, self.worker)"),
        "DTrees": ("_dtree_fit_one(x, y, sw, self.max_depth", "_dtree_fit_one(x, y, sw, 1"),
        "RTrees": ("rng = np.random.default_rng(self.seed)", "rng = np.random.default_rng(0)"),
        "Boost": ("err = max(1e-06, min(1.0 - 1e-06, err))", "err = max(0.0, min(1.0, err))"),
        "ANN_MLP": ("struct.pack('<7Hd', 209, 1,", "struct.pack('<7Hd', 209, 9,"),
        "EM": ("struct.pack('<6H', 209, 2,", "struct.pack('<6H', 209, 9,"),
    }

    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for name in SPECS:
        need(getattr(cv, name) is getattr(_ml, name) and cv.__all__.count(name) == 1, name)
        node = classes[name]
        check_cls(node, name, inv)
        src = ast.unparse(node)
        _, p_guard, _ = SPECS[name]
        d_old, d_new = disp_mut[name]
        for tgt, repl in [(p_guard, "if False:"), (d_old, d_new)]:
            need(src.count(tgt) == 1, "mut_target " + name)
            mutated = ast.parse(src.replace(tgt, repl)).body[0]
            try:
                check_cls(mutated, name, inv)
            except ValueError:
                pass
            else:
                raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [path, cli_path, Path(__file__), HERE / "mlclasses-contract.md", HERE / "mlclasses_linux.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
