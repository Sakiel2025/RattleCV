"""Local GUI query, snapshot and queue effects."""
import ast
import hashlib
from pathlib import Path
from registry_proof import definition, same, ROOT, PKG

CONTROLS = {"poll_key": ["wrong_poll_mask", "negative_event"],
            "wait_key_ex": ["wrong_timeout", "empty_is_key"],
            "wait_key": ["lose_sentinel"],
            "get_window_property": ["invert_aspect", "wrong_flags"],
            "save_window_parameters": ["alias_trackbars", "alias_metadata"]}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def body(tree, name, args):
    fn = definition(tree, name)
    need(ast.unparse(fn.args) == args and ast.get_docstring(fn) is not None, "signature")
    return fn.body[1:]


def exact(nodes, source, why):
    need([ast.dump(n) for n in nodes] == [ast.dump(n) for n in ast.parse(source).body], why)


def keys(tree, gui, native):
    need(native.count("ev.push(2u8);") == 1 and """if code >= 0 {
                        let mut ev = Vec::with_capacity(5);
                        ev.push(2u8);
                        push_i32_le(&mut ev, code);
                        emit_event(&*out_lock, ev.as_slice());
                    }""" in native, "key domain")
    need("""fn push_i32_le(dst: &mut Vec<u8>, v: i32) {
    let b = v.to_le_bytes();
    dst.push(b[0]);
    dst.push(b[1]);
    dst.push(b[2]);
    dst.push(b[3]);
}""" in native, "key encoding")
    need(gui.count("self.keys.put(") == 1 and """if ev == 2:
                    # KEY (i32 LE)
                    b = _read_exact(stdout, 4)
                    if not b:
                        return
                    code = struct.unpack("<i", b)[0]
                    self.keys.put(code)""" in gui, "key decoding")
    full = body(tree, "wait_key_ex", "delay=0")
    exact(full, """
ms = int(delay)
try:
    if ms <= 0:
        return int(_GUI.keys.get(block=True))
    return int(_GUI.keys.get(block=True, timeout=ms / 1000.0))
except queue.Empty:
    return -1
""", "blocking read")
    short = body(tree, "wait_key", "delay=0")
    need(len(short) == 2 and same(short[0], "code = wait_key_ex(delay)")
         and isinstance(short[1], ast.Return), "one wait")
    expr = short[1].value
    need(isinstance(expr, ast.IfExp) and ast.unparse(expr.test) == "code < 0"
         and ast.literal_eval(expr.body) == -1, "sentinel")
    poll = body(tree, "poll_key", "")
    need(len(poll) == 1 and isinstance(poll[0], ast.Try) and not poll[0].orelse
         and not poll[0].finalbody and len(poll[0].handlers) == 1
         and len(poll[0].body) == 1 and isinstance(poll[0].body[0], ast.Return), "one poll")
    handler = poll[0].handlers[0]
    need(ast.unparse(handler.type) == "queue.Empty" and not handler.name, "queue exception")
    exact(handler.body, "return -1", "empty poll")
    for e, lhs in [(expr.orelse, "code"), (poll[0].body[0].value, "int(_GUI.keys.get_nowait())")]:
        need(isinstance(e, ast.BinOp) and isinstance(e.op, ast.BitAnd)
             and ast.unparse(e.left) == lhs, "queue source")
        mask = ast.literal_eval(e.right)
        # AND distributes over bits. Check each independent basis vector
        # of the nonnegative signed 32-bit domain, regardless of queue tail.
        need(type(mask) is int and all(((1 << k) & mask) == (1 << k) % 256
                                      for k in range(31)), "low byte")


def snapshot(tree):
    stmts = body(tree, "save_window_parameters", "winname")
    exact(stmts, """
wname = str(winname)
with _GUI.lock:
    wm = _GUI.win_meta.get(wname)
    if wm is not None:
        tbs = {k: list(v) for k, v in _GUI.trackbar_vals.get(wname, {}).items()}
        _GUI.saved_params[wname] = {"meta": dict(wm), "trackbars": tbs}
""", "snapshot isolation")


def properties(tree):
    stmts = body(tree, "get_window_property", "winname, prop_id")
    exact(stmts[:2], "wname = str(winname)\npid = int(prop_id)", "property key")
    need(len(stmts) == 3 and isinstance(stmts[2], ast.With) and len(stmts[2].items) == 1
         and ast.unparse(stmts[2].items[0].context_expr) == "_GUI.lock"
         and stmts[2].items[0].optional_vars is None, "property lock")
    region = stmts[2].body
    exact(region[:2], "wm = _GUI.win_meta.get(wname)\nif wm is None: return -1.0", "absent window")
    exact(region[-1:], "return 0.0", "unknown property")
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id.startswith("WND_PROP_")}
    cases = {}
    for branch in region[2:-1]:
        need(isinstance(branch, ast.If) and not branch.orelse, "property branch")
        case, = [v for k, v in values.items() if ast.unparse(branch.test) == "pid == "+k]
        need(case not in cases, "duplicate property")
        cases[case] = branch.body
    need(set(cases) == {0, 1, 2, 4}, "property domain")
    exact(cases[0], 'return float(wm["fullscreen"])', "fullscreen")
    exact(cases[1], 'return float(wm["flags"])', "autosize")
    exact(cases[2], 'w, h = int(wm["w"]), int(wm["h"])\nreturn float(w) / float(h) if h > 0 else 0.0', "aspect")
    exact(cases[4], "return 1.0", "visible")


def verify():
    import rattlecv as cv
    from rattlecv import _gui
    gui_path, native_path = PKG / "_gui.py", ROOT / "gui_cli/src/main.rt"
    gui, native = [p.read_text(encoding="utf8") for p in (gui_path, native_path)]
    tree = ast.parse(gui)
    for name in CONTROLS:
        need(getattr(cv, name) is getattr(_gui, name) and cv.__all__.count(name) == 1, "export")
    keys(tree, gui, native)
    snapshot(tree)
    properties(tree)
    for name, old, new, why in [
        ("poll_key", "0xFF", "0x7F", "low byte"),
        ("native", "if code >= 0 {", "if code >= -1 {", "key domain"),
        ("wait_key_ex", "1000.0", "100.0", "blocking read"),
        ("wait_key_ex", "return -1", "return 0", "blocking read"),
        ("wait_key", "-1 if", "0 if", "sentinel"),
        ("get_window_property", "float(w) / float(h)", "float(h) / float(w)", "aspect"),
        ("get_window_property", 'wm["flags"]', 'wm["fullscreen"]', "autosize"),
        ("save_window_parameters", "list(v)", "v", "snapshot isolation"),
        ("save_window_parameters", "dict(wm)", "wm", "snapshot isolation"),
    ]:
        part = native if name == "native" else ast.get_source_segment(gui, definition(tree, name))
        need(part.count(old) == 1, "ambiguous mutation "+name)
        changed = part.replace(old, new)
        candidate = gui if name == "native" else gui.replace(part, changed)
        mutated = ast.parse(candidate)
        try:
            keys(mutated, candidate, changed if name == "native" else native)
            properties(mutated)
            snapshot(mutated)
        except ValueError as error:
            need(str(error) == why, "wrong rejection "+str(error))
        else:
            raise ValueError("missed mutation "+name)
    h = hashlib.sha256()
    for path in [Path(__file__), ROOT / "verification/localui-contract.md",
                 ROOT / "verification/registry_proof.py", gui_path, native_path,
                 PKG / "__init__.py", ROOT / ".github/workflows/verify.yml"]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
