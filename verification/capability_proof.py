"""Normalize the two registry capability queries over abstract observations."""
import ast
import hashlib
import itertools
import json
from pathlib import Path

from registry_proof import PKG, ROOT, check_loader, definition, same

CONTROLS = {"algorithm_info": ["alias_cache", "inverted_availability", "missing_key"],
            "nonfree_enabled": ["bad_banner", "accept_failed_process", "timeout_success",
                                "inverted_platform"]}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def statements(fn):
    return fn.body[1:] if ast.get_docstring(fn) is not None else fn.body


def exact(nodes, source, message):
    need([ast.dump(n) for n in nodes] == [ast.dump(n) for n in ast.parse(source).body], message)


def selector(tree):
    file_probe = definition(tree, "_backend_file")
    need(ast.unparse(file_probe.args) == "path: Path", "file signature")
    exact(statements(file_probe), """
try:
    return path.is_file()
except OSError:
    return False
""", "file probe")
    f = definition(tree, "_nonfree_cmd")
    need(not ast.unparse(f.args), "selector signature")
    # Assignment templates lower path construction to symbolic leaves.
    rules = {
        'custom = os.environ.get("RATTLECV_NONFREE_BIN")': "override",
        'p = Path(custom)': "custom path",
        'bundled = Path(__file__).resolve().parent / "_bin" / "cvnonfree"': "wheel",
        'local_bin = ROOT / "bazel-bin" / "nonfree" / "cvnonfree"': "build",
        'distro = os.environ.get("RATTLECV_WSL", "Ubuntu-24.04")': "distro",
        'drive = ROOT.drive.rstrip(":").lower()': "drive",
        'rest = ROOT.as_posix().split(":", 1)[1]': "rest",
    }
    returns = {
        'return None': (None, set()),
        'return [str(bundled)]': ("wheel", {"wheel"}),
        'return ["wsl", "-d", distro, "--", custom]': ("wsl-custom", {"override", "distro"}),
        'return ["wsl", "-d", distro, "--", f"/mnt/{drive}{rest}/bazel-bin/nonfree/cvnonfree"]':
            ("wsl-build", {"distro", "drive", "rest"}),
    }
    for bits in itertools.product((False, True), repeat=6):
        override, win, slash, exists, wheel, build = bits
        tests = {"custom": override, 'os.name != "nt"': not win, 'os.name == "nt"': win,
                 'custom.startswith("/")': slash, 'not _backend_file(local_bin)': not build,
                 'os.name != "nt" and _backend_file(bundled)': not win and wheel}
        tests['os.name == "nt" and _backend_file(bundled)'] = win and wheel
        initialized = set()
        queue = f.body.copy()
        while queue:
            node = queue.pop(0)
            if isinstance(node, ast.Assign):
                match = [label for src, label in rules.items() if same(node, src)]
                need(len(match) == 1 and match[0] not in initialized, "path binding")
                if match[0] == "custom path":
                    need("override" in initialized, "unbound override")
                initialized.add(match[0])
            elif isinstance(node, ast.If):
                match = [v for test, v in tests.items() if ast.dump(node.test) ==
                         ast.dump(ast.parse(test, mode="eval").body)]
                need(len(match) == 1, "selector guard")
                used = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                for var, label in [("custom", "override"), ("bundled", "wheel"), ("local_bin", "build")]:
                    need(var not in used or label in initialized, "unbound selector guard")
                queue[:0] = node.body if match[0] else node.orelse
            elif same(node, "return [str(p)] if _backend_file(p) else None"):
                need("custom path" in initialized, "custom binding")
                result = "custom" if exists else None
                break
            elif same(node, "return [str(local_bin)] if _backend_file(local_bin) else None"):
                need("build" in initialized, "local binding")
                result = "build" if build else None
                break
            else:
                match = [v for src, v in returns.items() if same(node, src)]
                need(len(match) == 1 and match[0][1] <= initialized, "command result")
                result = match[0][0]
                break
        else:
            raise ValueError("selector fallthrough")
        if override:
            expected = "wsl-custom" if win and slash else "custom" if exists else None
        elif not win and wheel:
            expected = "wheel"
        else:
            expected = ("wsl-build" if win else "build") if build else None
        need(result == expected, "backend selection")


def handshake(tree):
    public = definition(tree, "nonfree_enabled")
    need(not ast.unparse(public.args), "handshake signature")
    exact(statements(public), "return _probe_nonfree_backend(_nonfree_cmd())", "probe route")
    for literal in ['_HANDSHAKE_BANNER = b"RCVNF001"', "_OP_HANDSHAKE = 1",
                    "ROOT = Path(__file__).resolve().parents[2]"]:
        need(sum(same(n, literal) for n in tree.body) == 1, "protocol constants")
    fn = definition(tree, "_probe_nonfree_backend")
    need(ast.unparse(fn.args) == "cmd: Optional[List[str]]", "probe signature")
    probe = statements(fn)
    exact(probe[:-1], """
if not cmd:
    return False
try:
    proc = subprocess.run(cmd, input=struct.pack("<HH", _OP_HANDSHAKE, 0),
                          capture_output=True, timeout=5)
except (OSError, subprocess.SubprocessError):
    return False
""", "failure handling")
    need(isinstance(probe[-1], ast.Return), "probe return")
    expr = probe[-1].value
    need(isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And), "probe conjunction")
    for zero, banner in itertools.product((False, True), repeat=2):
        atoms = {"proc.returncode == 0": zero, "proc.returncode != 0": not zero,
                 "proc.stdout == _HANDSHAKE_BANNER": banner}
        need(all(ast.unparse(n) in atoms for n in expr.values), "unsupported probe atom")
        need(all(atoms[ast.unparse(n)] for n in expr.values) == (zero and banner), "truth table")


def info(tree):
    f = definition(tree, "algorithm_info")
    need(ast.unparse(f.args) == "name: str", "info signature")
    body = statements(f)
    exact(body[:3], """
reg = _load_registry()
entries = reg.get("entries", {})
if name not in entries:
    raise KeyError(f"Unknown RattleCV symbol or algorithm: {name!r}")
""", "unknown key")
    exact(body[3:6], """
info = copy.deepcopy(entries[name])
info["name"] = name
enabled = nonfree_enabled()
""", "copy isolation")
    exact(body[7:], """
info["nonfree_backend_enabled"] = enabled
return info
""", "probe field")
    node = body[6]
    need(isinstance(node, ast.Assign) and len(node.targets) == 1
         and ast.unparse(node.targets[0]) == "info['available']"
         and isinstance(node.value, ast.IfExp), "availability assignment")
    cond = node.value
    need(ast.unparse(cond.test) == "info.get('requires_nonfree', False)", "required flag")
    for flag, enabled in itertools.product((None, False, True), (False, True)):
        value = cond.body if flag else cond.orelse
        env = {"enabled": enabled, "True": True, "False": False}
        need(ast.unparse(value) in env and env[ast.unparse(value)] == (not flag or enabled),
             "availability table")


def verify():
    import rattlecv
    from rattlecv import _nonfree
    source = (PKG / "_nonfree.py").read_text(encoding="utf8")
    tree = ast.parse(source)
    check_loader(tree)
    for name in CONTROLS:
        fn = getattr(_nonfree, name)
        need(getattr(rattlecv, name) is fn and rattlecv.__all__.count(name) == 1
             and Path(fn.__code__.co_filename).resolve() == PKG / "_nonfree.py", "public binding")
    entries = json.loads((PKG / "_assets/algorithm_registry.json").read_bytes())["entries"]
    need(all(type(entry.get("requires_nonfree", False)) is bool for entry in entries.values()),
         "registry flag")
    selector(tree)
    handshake(tree)
    info(tree)
    for check, old, new, why in [
        (info, "copy.deepcopy(entries[name])", "entries[name]", "copy isolation"),
        (info, 'enabled if info.get("requires_nonfree", False) else True',
         'True if info.get("requires_nonfree", False) else enabled', "availability table"),
        (info, "if name not in entries:", "if name in entries:", "unknown key"),
        (handshake, '_HANDSHAKE_BANNER = b"RCVNF001"', '_HANDSHAKE_BANNER = b"RCVNF002"', "protocol constants"),
        (handshake, "proc.returncode == 0 and proc.stdout", "proc.returncode != 0 and proc.stdout", "truth table"),
        (handshake, "except (OSError, subprocess.SubprocessError):\n        return False",
         "except (OSError, subprocess.SubprocessError):\n        return True", "failure handling"),
        (selector, 'os.name != "nt" and _backend_file(bundled)', 'os.name == "nt" and _backend_file(bundled)',
         "backend selection"),
    ]:
        need(source.count(old) == 1, "ambiguous mutation "+why)
        try:
            check(ast.parse(source.replace(old, new)))
        except ValueError as err:
            need(str(err) == why, "unrelated mutation rejection")
        else:
            raise ValueError("missed mutation "+why)
    h = hashlib.sha256()
    for path in [Path(__file__), ROOT / "verification/capability-contract.md",
                 ROOT / "verification/registry_proof.py", ROOT / "verification/registry-contract.md",
                 PKG / "_nonfree.py", PKG / "__init__.py", PKG / "_assets/algorithm_registry.json",
                 ROOT / ".github/workflows/verify.yml"]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
