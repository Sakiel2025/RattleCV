"""Consumer dispatch contracts for 14 GUI property, button, drawing and GrabCut constants."""
import ast
import hashlib
from pathlib import Path
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

WND_PROP = {
    "WND_PROP_FULLSCREEN": 0,
    "WND_PROP_AUTOSIZE": 1,
    "WND_PROP_ASPECT_RATIO": 2,
    "WND_PROP_VISIBLE": 4,
}
QT_BTN = {"QT_PUSH_BUTTON": 0, "QT_CHECKBOX": 1}
DRAW_LINE = {"LINE_8": 8, "LINE_AA": 16}
DRAW_FONT = {"FONT_BITMAP": 0, "FONT_HERSHEY_SIMPLEX": 1}
GRABCUT = {"GC_BGD": 0, "GC_FGD": 1, "GC_PR_BGD": 2, "GC_PR_FGD": 3}

ALL_KEYS = (*WND_PROP, *QT_BTN, *DRAW_LINE, *DRAW_FONT, *GRABCUT)
CONTROLS = {k: ["misroute_" + k.lower()] for k in ALL_KEYS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fn_node(tree, name):
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(not fn.decorator_list, "wrapper " + name)
    return fn


def check_wnd_prop(gui_tree, env):
    f_get = fn_node(gui_tree, "get_window_property")
    s_get = ast.unparse(f_get)
    for k in WND_PROP:
        need(f"if pid == {k}:" in s_get, k)
    f_set = fn_node(gui_tree, "set_window_property")
    s_set = ast.unparse(f_set)
    need("if pid == WND_PROP_FULLSCREEN:" in s_set and "elif pid == WND_PROP_AUTOSIZE:" in s_set, "set_wnd_prop")
    for k, want in WND_PROP.items():
        need(env[k] == want, k)


def check_qt(gui_tree, env):
    f = fn_node(gui_tree, "create_button")
    s = ast.unparse(f)
    need("button_type=QT_PUSH_BUTTON" in ast.unparse(f.args)
         and "kind = 1 if int(button_type) == QT_CHECKBOX else 0" in s, "create_button")
    for k, want in QT_BTN.items():
        need(env[k] == want, k)
    need(env["QT_PUSH_BUTTON"] != env["QT_CHECKBOX"], "qt_distinct")


def check_draw(imgproc_tree, env):
    f_ln = fn_node(imgproc_tree, "draw_line")
    s_ln = ast.unparse(f_ln)
    need("line_type=LINE_8" in ast.unparse(f_ln.args) and "if int(line_type) == LINE_AA:" in s_ln, "draw_line")
    f_tx = fn_node(imgproc_tree, "draw_text")
    s_tx = ast.unparse(f_tx)
    need("font_face=FONT_BITMAP" in ast.unparse(f_tx.args)
         and "if int(font_face) == FONT_HERSHEY_SIMPLEX" in s_tx
         and "aa = 1 if int(line_type) == LINE_AA else 0" in s_tx, "draw_text")
    f_sz = fn_node(imgproc_tree, "get_text_size")
    s_sz = ast.unparse(f_sz)
    need("font_face=FONT_HERSHEY_SIMPLEX" in ast.unparse(f_sz.args)
         and "ff = 0 if int(font_face) == FONT_BITMAP else 1" in s_sz, "get_text_size")
    for k, want in (*DRAW_LINE.items(), *DRAW_FONT.items()):
        need(env[k] == want, k)


def check_grabcut(imgproc_tree, cli, env):
    f = fn_node(imgproc_tree, "grabcut")
    s = ast.unparse(f)
    need("mk = np.full((sh, sw), GC_BGD, dtype=np.uint8)" in s
         and "= GC_PR_FGD" in s
         and "struct.pack('<4Hd', 184," in s, "grabcut")
    blk184 = cli.split("if op == 184 {")[1].split("\n    }", 1)[0]
    need("grabcut_mincut_hwc3(" in blk184, "op184")
    for k, want in GRABCUT.items():
        need(env[k] == want, k)
    need(len({env[k] for k in GRABCUT}) == 4, "grabcut_distinct")


def verify():
    import rattlecv as cv
    spec = load_spec(HERE / "constants_spec.json")
    trees = {m: ast.parse((PACKAGE / (m + ".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, spec)
    env = {k: values[k][1] for k in ALL_KEYS}
    for k, v in env.items():
        need(getattr(cv, k) == v and cv.__all__.count(k) == 1, k)
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")

    check_wnd_prop(trees["_gui"], env)
    check_qt(trees["_gui"], env)
    check_draw(trees["_imgproc"], env)
    check_grabcut(trees["_imgproc"], cli, env)

    family_checks = [
        (WND_PROP, lambda e: check_wnd_prop(trees["_gui"], e)),
        (QT_BTN, lambda e: check_qt(trees["_gui"], e)),
        (DRAW_LINE, lambda e: check_draw(trees["_imgproc"], e)),
        (DRAW_FONT, lambda e: check_draw(trees["_imgproc"], e)),
        (GRABCUT, lambda e: check_grabcut(trees["_imgproc"], cli, e)),
    ]
    for fam, checker in family_checks:
        for k in fam:
            mut = dict(env)
            mut[k] = env[k] + 1 if env[k] != 0 else 99
            try:
                checker(mut)
            except ValueError:
                pass
            else:
                raise ValueError("undetected misroute " + k)

    h = hashlib.sha256()
    for p in [Path(__file__), HERE / "guiconsts-contract.md", HERE / "constants_spec.json",
              HERE / "constant_bindings.py", *(PACKAGE / (m + ".py") for m in MODULES),
              ROOT / "extra_cli/src/main.rt", ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
