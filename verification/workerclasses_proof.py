"""Construction, resource-cleanup, guard, and lifecycle contracts for Worker, ExtraWorker, and ExtraWorkerPool."""
import ast
import hashlib
import json
from pathlib import Path
from registry_proof import ROOT

HERE = Path(__file__).resolve().parent

SPECS = {
    "Worker": (
        "if self.sock.fileno() < 0:",
        "if count < 0:",
    ),
    "ExtraWorker": (
        "if self.shm_bytes > 1073741824:",
        "os.memfd_create('rattlecv_shm', 0)",
    ),
    "ExtraWorkerPool": (
        "if num_workers < 1:",
        "s0 = max(0, y0 - halo)",
    ),
}

CONTROLS = {k: ["wrong_" + k.lower() + "_guard", "wrong_" + k.lower() + "_lifecycle"] for k in SPECS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def check_cls(node, name, inv):
    methods = sorted(
        n.name for n in node.body
        if isinstance(n, ast.FunctionDef) and n.name != "__init__" and (not n.name.startswith("_") or n.name in ("__enter__", "__exit__"))
    )
    # Exclude @property methods from methods list (inventory tracks them in declared_fields_and_properties)
    props = sorted(
        n.name for n in node.body
        if isinstance(n, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "property" for d in n.decorator_list)
    )
    methods = [m for m in methods if m not in props]
    need(methods == inv[name]["methods"], name + ":methods")
    need(props == inv[name]["declared_fields_and_properties"], name + ":props")
    p_guard, p_life = SPECS[name]
    src = ast.unparse(node)
    need(p_guard in src and p_life in src, name + ":contract")
    need("def __enter__(self):" in src and "def __exit__(self, *args):" in src and "def close(self):" in src, name + ":ctx")


def verify():
    import rattlecv as cv
    import native_worker
    path = ROOT / "python/native_worker.py"
    inv = json.loads((HERE / "class_inventory.json").read_bytes())
    tree = ast.parse(path.read_bytes())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}

    life_mut = {
        "Worker": ("if count < 0:", "if False:"),
        "ExtraWorker": ("os.memfd_create('rattlecv_shm', 0)", "-1"),
        "ExtraWorkerPool": ("s0 = max(0, y0 - halo)", "s0 = y0"),
    }

    for name, (p_guard, _) in SPECS.items():
        need(getattr(cv, name) is getattr(native_worker, name) and cv.__all__.count(name) == 1, name)
        node = classes[name]
        check_cls(node, name, inv)
        src = ast.unparse(node)
        l_old, l_new = life_mut[name]
        for tgt, repl in [(p_guard, "if False:"), (l_old, l_new)]:
            need(src.count(tgt) == 1, "mut_target " + name + ":" + tgt)
            mutated = ast.parse(src.replace(tgt, repl)).body[0]
            try:
                check_cls(mutated, name, inv)
            except ValueError:
                pass
            else:
                raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [path, Path(__file__), HERE / "workerclasses-contract.md", HERE / "workerclasses_linux.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


if __name__ == "__main__":
    print(verify())
