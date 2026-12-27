"""Proof by normalization for four bounded local GUI operations.

Only built-in strings, integral metadata and immutable symbolic leaves are
admitted. No actual GUI, event generation or test windows are involved.
"""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "python/rattlecv/_gui.py"
CONTROLS = {"current_ui_framework": "wrong_backend_id",
            "set_mouse_callback": "transposed_callback",
            "get_window_image_rect": "wrong_width",
            "get_trackbar_pos": "lower_bound_as_position"}


class ProofError(ValueError):
    pass


def need(value, message):
    if not value:
        raise ProofError(message)


def exact(node, expr):
    return ast.dump(node) == ast.dump(ast.parse(expr, mode="eval").body)


def check(tree, name):
    fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
    args = fn.args
    signatures = {"current_ui_framework": [], "set_mouse_callback": ["winname", "on_mouse", "param"],
                  "get_window_image_rect": ["winname"], "get_trackbar_pos": ["trackbar_name", "winname"]}
    need([a.arg for a in args.args] == signatures[name] and not
         (args.kwarg or args.vararg or args.posonlyargs or args.kwonlyargs or fn.decorator_list), "signature")
    need([ast.literal_eval(d) for d in args.defaults] == ([None] if name == "set_mouse_callback" else []),
         "defaults")
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    need(len(body) == 1, "unmodeled effects")
    stmt = body[0]
    if name == "current_ui_framework":
        need(isinstance(stmt, ast.Return) and exact(stmt.value, "'RATTLECV_NATIVE_WEBGUI'"), "backend")
        return
    need(isinstance(stmt, ast.With) and len(stmt.items) == 1 and not stmt.items[0].optional_vars
         and exact(stmt.items[0].context_expr, "_GUI.lock"), "unlocked state")
    body = stmt.body
    if name == "set_mouse_callback":
        need(len(body) == 1 and isinstance(body[0], ast.If), "callback branch")
        branch = body[0]
        need(exact(branch.test, "on_mouse is None") and len(branch.body) == len(branch.orelse) == 1,
             "callback partition")
        delete, put = branch.body[0], branch.orelse[0]
        need(isinstance(delete, ast.Expr) and exact(delete.value, "_GUI.mouse_cbs.pop(str(winname), None)"),
             "deletion")
        need(isinstance(put, ast.Assign) and len(put.targets) == 1
             and ast.unparse(put.targets[0]) == "_GUI.mouse_cbs[str(winname)]"
             and isinstance(put.value, ast.Tuple) and all(isinstance(x, ast.Name) for x in put.value.elts),
             "update")
        # Observe the resulting map at an arbitrary key. Distinct tokens
        # denote free values, including an arbitrary prior lookup result.
        for same_key in (False, True):
            for remove in (False, True):
                prior = object()
                cb, param = object(), object()
                env = dict(on_mouse=cb, param=param)
                stored = tuple(env[x.id] for x in put.value.elts)
                actual = (None if remove else stored) if same_key else prior
                expected = prior if not same_key else (None if remove else (cb, param))
                need(actual == expected, "map transition")
        return
    lookup, guard, *rest = body
    track = name == "get_trackbar_pos"
    var = "cur" if track else "wm"
    expr = ("_GUI.trackbar_vals.get(str(winname), {}).get(str(trackbar_name))" if track
            else "_GUI.win_meta.get(str(winname))")
    need(isinstance(lookup, ast.Assign) and len(lookup.targets) == 1
         and ast.unparse(lookup.targets[0]) == var and exact(lookup.value, expr), "lookup")
    need(isinstance(guard, ast.If) and exact(guard.test, var + " is None")
         and not guard.orelse and len(guard.body) == 1, "absence guard")
    absent = guard.body[0]
    if track:
        need(isinstance(absent, ast.Raise) and absent.cause is None and exact(absent.exc,
             'KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")'), "missing trackbar")
        need(len(rest) == 1 and isinstance(rest[0], ast.Return) and exact(rest[0].value, "cur[0]"), "position")
        return
    need(isinstance(absent, ast.Return) and exact(absent.value, "(0, 0, 0, 0)"), "missing window")
    need(len(rest) == 3 and isinstance(rest[-1], ast.Return) and isinstance(rest[-1].value, ast.Tuple), "geometry")
    # int is the identity on integral metadata. Split on the two independent
    # zero tests. Every nonzero field remains symbolic, never sampled.
    for has_w in (False, True):
        for has_h in (False, True):
            fields = {k: object() for k in ("x", "y", "w", "h", "disp_w", "disp_h")}
            if not has_w:
                fields["disp_w"] = 0
            if not has_h:
                fields["disp_h"] = 0
            env = {}
            def value(e):
                if isinstance(e, ast.Name):
                    return env[e.id]
                if isinstance(e, ast.BoolOp) and isinstance(e.op, ast.Or) and len(e.values) == 2:
                    return value(e.values[0]) or value(e.values[1])
                for key, token in fields.items():
                    if exact(e, f"int(wm[{key!r}])"):
                        return token
                raise ProofError("unsupported geometry term")
            for bind in rest[:2]:
                need(isinstance(bind, ast.Assign) and len(bind.targets) == 1
                     and isinstance(bind.targets[0], ast.Name) and bind.targets[0].id in ("w", "h"), "local")
                env[bind.targets[0].id] = value(bind.value)
            result = tuple(value(x) for x in rest[-1].value.elts)
            need(result == (fields["x"], fields["y"], fields["disp_w" if has_w else "w"],
                            fields["disp_h" if has_h else "h"]), "dimensions")


def verify():
    import rattlecv
    from rattlecv import _gui
    source = MODULE.read_text(encoding="utf8")
    tree = ast.parse(source)
    for name in CONTROLS:
        need(getattr(rattlecv, name) is getattr(_gui, name) and rattlecv.__all__.count(name) == 1,
             "public export")
        check(tree, name)
    for name, before, after, target in [
        ("current_ui_framework", "RATTLECV_NATIVE_WEBGUI", "other", "backend"),
        ("get_trackbar_pos", "return cur[0]", "return cur[1]", "position"),
        ("get_window_image_rect", 'int(wm["disp_w"])', 'int(wm["disp_h"])', "dimensions"),
        ("set_mouse_callback", "(on_mouse, param)", "(param, on_mouse)", "map transition"),
    ]:
        fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        fragment = ast.get_source_segment(source, fn)
        need(fragment.count(before) == 1, "ambiguous GUI mutation")
        try:
            check(ast.parse(fragment.replace(before, after)), name)
        except ProofError as exc:
            need(str(exc) == target, "wrong GUI rejection")
        else:
            raise ProofError("surviving GUI mutation")
    digest = hashlib.sha256()
    for path in (MODULE, MODULE.with_name("__init__.py"), Path(__file__),
                 ROOT / "verification/gui-contract.md", ROOT / ".github/workflows/verify.yml"):
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()
