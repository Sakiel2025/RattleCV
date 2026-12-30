"""Contracts for pipeline, PipelineInspector, export_case, verify_case and capture_on."""
import ast
import hashlib
from pathlib import Path
from registry_proof import ROOT, PKG

HERE = Path(__file__).resolve().parent

SPECS = {
    "pipeline": ("return PipelineInspector(name, show=show, port=port)", "show: bool=True"),
    "PipelineInspector": ("return list(self.steps)", "return False"),
    "export_case": ("allow_pickle=False", "hashlib.sha256((case_dir / fname).read_bytes()).hexdigest()"),
    "verify_case": ("path.is_symlink()", "return required.issubset(checksums)"),
    "capture_on": ("return _CAPTURER.step(winname, frame, bool(condition)", "after=30"),
}

CONTROLS = {
    "pipeline": ["wrong_pipeline_factory"],
    "PipelineInspector": ["suppress_exception", "alias_steps_summary"],
    "export_case": ["allow_pickle_export"],
    "verify_case": ["skip_symlink_check"],
    "capture_on": ["drop_bool_condition"],
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def find_node(tree, name):
    matches = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    need(len(matches) == 1, "missing " + name)
    return matches[0]


def check_one(node, name):
    src = ast.unparse(node)
    p1, p2 = SPECS[name]
    need(p1 in src and p2 in src, name)
    if name == "export_case":
        need("r'[/\\\\:\\x00]'" in src or 'r"[/\\\\:\\x00]"' in src or "re.search" in src, "export_path_guard")
    if name == "verify_case":
        need("hashlib.sha256(path.read_bytes()).hexdigest() != expected" in src, "verify_sha256")
    if name == "PipelineInspector":
        methods = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
        need(methods == {"__init__", "__enter__", "__exit__", "step", "summary"}, "inspector_methods")


def verify():
    import rattlecv as cv
    from rattlecv import _debug
    path = PKG / "_debug.py"
    tree = ast.parse(path.read_bytes())

    # Check _AnomalyCapturer ring-buffer and flush invariants
    cap_cls = find_node(tree, "_AnomalyCapturer")
    cap_src = ast.unparse(cap_cls)
    need("maxlen=capacity" in cap_src and "encode_qoi(rgb, worker=worker)" in cap_src
         and "if rec['remaining'] <= 0:" in cap_src, "capturer")

    for name in SPECS:
        need(getattr(cv, name) is getattr(_debug, name) and cv.__all__.count(name) == 1, name)
        node = find_node(tree, name)
        check_one(node, name)
        src = ast.unparse(node)
        mut_pairs = {
            "pipeline": [("show=show", "show=False")],
            "PipelineInspector": [("return False", "return True"), ("return list(self.steps)", "return self.steps")],
            "export_case": [("allow_pickle=False", "allow_pickle=True")],
            "verify_case": [("path.is_symlink()", "False")],
            "capture_on": [("bool(condition)", "condition")],
        }[name]
        for old, new in mut_pairs:
            need(src.count(old) >= 1, "mut_target " + name)
            mutated = ast.parse(src.replace(old, new)).body[0]
            try:
                check_one(mutated, name)
            except ValueError:
                pass
            else:
                raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [path, Path(__file__), HERE / "debugcore-contract.md", HERE / "debugcore_linux.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
