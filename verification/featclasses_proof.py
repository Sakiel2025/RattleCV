"""Construction, guard, IPC dispatch, and lifecycle contracts for all 9 feature/matcher/stitcher classes."""
import ast
import hashlib
import json
from pathlib import Path
from registry_proof import ROOT, PKG

HERE = Path(__file__).resolve().parent

SPECS = {
    "SIFT": (
        ["detectAndCompute"],
        "if w < 5 or h < 5:",
        "struct.pack('<5H2d', 207, 0,",
    ),
    "BFMatcher": (
        ["knnMatch", "match", "radiusMatch"],
        "if self.cross_check:",
        "k = min(16, len(train_descriptors))",
    ),
    "FlannIndex": (
        ["knnSearch", "radiusSearch"],
        "mask = dist <= float(radius)",
        "struct.pack('<7H', 207, 2,",
    ),
    "HOGDescriptor": (
        ["compute"],
        "if ncx < 1 or ncy < 1:",
        "struct.pack('<3H', 204, w, h)",
    ),
    "Stitcher": (
        ["stitch"],
        "if len(images) < 2:",
        "match_hamming(d2, d1, max_dist=64, worker=self.worker)",
    ),
    "AKAZE": (
        ["detectAndCompute"],
        "if len(pts) == 0:",
        "struct.pack('<5H', 208, 1,",
    ),
    "KAZE": (
        ["detectAndCompute"],
        "if len(pts) == 0:",
        "struct.pack('<5H', 207, 1,",
    ),
    "BRISK": (
        ["detectAndCompute"],
        "if len(pts) == 0:",
        "struct.pack('<5H', 208, 2,",
    ),
    "MSER": (
        ["detectRegions"],
        "if cnt == 0:",
        "struct.pack('<5H2IH', 208, 3,",
    ),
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
    from rattlecv import _features_ext
    path = PKG / "_features_ext.py"
    cli_path = ROOT / "extra_cli/src/main.rt"
    inv = json.loads((HERE / "class_inventory.json").read_bytes())
    tree = ast.parse(path.read_bytes())
    cli = cli_path.read_text(encoding="utf8")

    for op in (203, 204, 207, 208):
        need(f"if op == {op} {{" in cli, f"op{op}")

    disp_mut = {
        "SIFT": ("struct.pack('<5H2d', 207, 0,", "struct.pack('<5H2d', 207, 9,"),
        "BFMatcher": ("k = min(16, len(train_descriptors))", "k = 0"),
        "FlannIndex": ("struct.pack('<7H', 207, 2,", "struct.pack('<7H', 207, 9,"),
        "HOGDescriptor": ("struct.pack('<3H', 204, w, h)", "struct.pack('<3H', 205, w, h)"),
        "Stitcher": ("match_hamming(d2, d1, max_dist=64, worker=self.worker)", "match_hamming(d1, d2, max_dist=64, worker=self.worker)"),
        "AKAZE": ("struct.pack('<5H', 208, 1,", "struct.pack('<5H', 208, 9,"),
        "KAZE": ("struct.pack('<5H', 207, 1,", "struct.pack('<5H', 207, 9,"),
        "BRISK": ("struct.pack('<5H', 208, 2,", "struct.pack('<5H', 208, 9,"),
        "MSER": ("struct.pack('<5H2IH', 208, 3,", "struct.pack('<5H2IH', 208, 9,"),
    }

    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for name in SPECS:
        need(getattr(cv, name) is getattr(_features_ext, name) and cv.__all__.count(name) == 1, name)
        node = classes[name]
        check_cls(node, name, inv)
        src = ast.unparse(node)
        _, p_guard, _ = SPECS[name]
        d_old, d_new = disp_mut[name]
        for tgt, repl in [(p_guard, "if False:" if p_guard.startswith("if ") else "mask = dist > float(radius)"), (d_old, d_new)]:
            need(src.count(tgt) == 1, "mut_target " + name + ":" + tgt)
            mutated = ast.parse(src.replace(tgt, repl)).body[0]
            try:
                check_cls(mutated, name, inv)
            except ValueError:
                pass
            else:
                raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [path, cli_path, Path(__file__), HERE / "featclasses-contract.md", HERE / "featclasses_linux.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


if __name__ == "__main__":
    print(verify())
