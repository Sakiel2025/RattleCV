"""Consumer dispatch contracts for the final 16 ArUco, mouse-event, photo, and window constants."""
import ast
import hashlib
from pathlib import Path
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

ARUCO_4X4 = {"DICT_4X4_50": 0}
MOUSE_EVENTS = {
    "EVENT_MOUSEMOVE": 0,
    "EVENT_LBUTTONDOWN": 1,
    "EVENT_RBUTTONDOWN": 2,
    "EVENT_LBUTTONUP": 4,
    "EVENT_RBUTTONUP": 5,
    "EVENT_LBUTTONDBLCLK": 7,
    "EVENT_MOUSEWHEEL": 10,
}
PHOTO_INPAINT = {"INPAINT_NS": 0, "INPAINT_TELEA": 1}
PHOTO_CLONE = {"NORMAL_CLONE": 1, "MIXED_CLONE": 2}
WINDOW_FLAGS = {
    "WINDOW_NORMAL": 0,
    "WINDOW_AUTOSIZE": 1,
    "WINDOW_FULLSCREEN": 1,
    "WND_PROP_TOPMOST": 5,
}

ALL_KEYS = (*ARUCO_4X4, *MOUSE_EVENTS, *PHOTO_INPAINT, *PHOTO_CLONE, *WINDOW_FLAGS)
CONTROLS = {k: ["misroute_" + k.lower()] for k in ALL_KEYS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fn_node(tree, name):
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(not fn.decorator_list, "wrapper " + name)
    return fn


def cls_node(tree, name):
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    return cls


def check_aruco(markers_tree, env):
    f = fn_node(markers_tree, "_aruco_dict_codes")
    s = ast.unparse(f)
    need("4 if dict_id == DICT_4X4_50" in s and "50 if dict_id == DICT_4X4_50" in s, "aruco_codes")
    c = cls_node(markers_tree, "ArUcoDetector")
    init_fn, = [n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
    need("dict_id=DICT_4X4_50" in ast.unparse(init_fn.args), "aruco_init_default")
    for k, want in ARUCO_4X4.items():
        need(env[k] == want, k)


def check_mouse_events(debug_tree, env):
    src = ast.unparse(debug_tree)
    need("if ev != EVENT_LBUTTONDOWN:" in src, "debug_lbuttondown")
    need("if ev == EVENT_MOUSEMOVE" in src, "debug_mousemove")
    for k, want in MOUSE_EVENTS.items():
        need(env[k] == want, k)
    need(len({env[k] for k in MOUSE_EVENTS}) == len(MOUSE_EVENTS), "mouse_events_distinct")


def check_photo(video_tree, env):
    f_inp = fn_node(video_tree, "inpaint")
    s_inp = ast.unparse(f_inp)
    need("flags=INPAINT_TELEA" in ast.unparse(f_inp.args)
         and "struct.pack('<5H', 201, 0," in s_inp, "inpaint_dispatch")
    for k, want in PHOTO_INPAINT.items():
        need(env[k] == want, k)
    need(env["INPAINT_NS"] != env["INPAINT_TELEA"], "inpaint_distinct")

    f_cln = fn_node(video_tree, "seamless_clone")
    s_cln = ast.unparse(f_cln)
    need("flags=NORMAL_CLONE" in ast.unparse(f_cln.args)
         and "struct.pack('<5H', 201, 2," in s_cln, "seamless_clone_dispatch")
    for k, want in PHOTO_CLONE.items():
        need(env[k] == want, k)
    need(env["NORMAL_CLONE"] != env["MIXED_CLONE"], "clone_distinct")


def check_window_flags(gui_tree, env):
    f_nw = fn_node(gui_tree, "named_window")
    need("flags=WINDOW_AUTOSIZE" in ast.unparse(f_nw.args), "named_window_default")
    f_im = fn_node(gui_tree, "imshow")
    need("'flags': WINDOW_AUTOSIZE" in ast.unparse(f_im), "imshow_flags_default")
    for k, want in WINDOW_FLAGS.items():
        need(env[k] == want, k)
    need(env["WINDOW_NORMAL"] != env["WINDOW_AUTOSIZE"], "window_normal_autosize_distinct")
    need(env["WND_PROP_TOPMOST"] not in (0, 1, 2, 4), "wnd_prop_topmost_distinct")


def verify():
    import rattlecv as cv
    spec = load_spec(HERE / "constants_spec.json")
    trees = {m: ast.parse((PACKAGE / (m + ".py")).read_bytes()) for m in MODULES}
    values = normalize(trees, spec)
    env = {k: values[k][1] for k in ALL_KEYS}
    for k, v in env.items():
        need(getattr(cv, k) == v and cv.__all__.count(k) == 1, k)

    video_tree = ast.parse((PACKAGE / "_video_photo.py").read_bytes())
    debug_tree = ast.parse((PACKAGE / "_debug.py").read_bytes())

    check_aruco(trees["_markers"], env)
    check_mouse_events(debug_tree, env)
    check_photo(video_tree, env)
    check_window_flags(trees["_gui"], env)

    family_checks = [
        (ARUCO_4X4, lambda e: check_aruco(trees["_markers"], e)),
        (MOUSE_EVENTS, lambda e: check_mouse_events(debug_tree, e)),
        (PHOTO_INPAINT, lambda e: check_photo(video_tree, e)),
        (PHOTO_CLONE, lambda e: check_photo(video_tree, e)),
        (WINDOW_FLAGS, lambda e: check_window_flags(trees["_gui"], e)),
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
    for p in [Path(__file__), HERE / "remconsts-contract.md", HERE / "constants_spec.json",
              HERE / "constant_bindings.py", *(PACKAGE / (m + ".py") for m in MODULES),
              PACKAGE / "_video_photo.py", PACKAGE / "_debug.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
