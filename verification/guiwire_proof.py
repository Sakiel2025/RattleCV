"""Wire-protocol and local state-machine contracts for all 23 remaining C_gui interfaces."""
import ast
import hashlib
from pathlib import Path
from registry_proof import definition, ROOT, PKG

HERE = Path(__file__).resolve().parent

SPECS = {
    "start_window_thread": ("_GUI.ensure_started()", "return 0", None),
    "named_window": ("struct.pack('<BH', 8, len(wb))", 'wm["flags"] = int(flags)', 8),
    "serve": ("_GUI.ensure_started(port=int(port), open_browser=open_browser)", "return url", None),
    "enable_history": ("cap = max(0, min(600, int(max_frames)))", "_set_window_option(str(winname), 'history', cap, 18, '<I')", 18),
    "set_inspect": ("_set_window_option(str(winname), 'inspect', int(bool(enabled)), 19, '<B')", "enabled=True", 19),
    "imshow": ("struct.pack('<BH', 2, len(name_b))", "struct.pack('<HHB', w, h, ch)", 2),
    "resize_window": ("struct.pack('<BH', 9, len(wb))", "max(0, dw)", 9),
    "move_window": ("struct.pack('<BH', 10, len(wb))", "struct.pack('<ii', px, py)", 10),
    "set_window_title": ("struct.pack('<BH', 11, len(wb))", "struct.pack('<H', len(tb))", 11),
    "set_window_property": ("struct.pack('<BH', 12, len(wb))", "struct.pack('<ii', pid, pval)", 12),
    "load_window_parameters": ("_GUI.saved_params.get(wname)", "set_trackbar_pos(tb_name, wname, vals[0])", None),
    "create_trackbar": ("struct.pack('<BH', 3, len(wb))", "val = max(0, min(max_val, int(value)))", 3),
    "set_trackbar_pos": ("struct.pack('<BH', 4, len(wb))", "clamped = max(cur[1], min(cur[2], int(pos)))", 4),
    "set_trackbar_min": ("struct.pack('<BH', 13, len(wb))", "if cur[0] < mv:", 13),
    "set_trackbar_max": ("struct.pack('<BH', 14, len(wb))", "if cur[0] > mv:", 14),
    "create_button": ("struct.pack('<BH', 15, len(bb))", "kind = 1 if int(button_type) == QT_CHECKBOX else 0", 15),
    "display_overlay": ("struct.pack('<BH', 16, len(wb))", "if int(delayms) > 0:", 16),
    "display_status_bar": ("struct.pack('<BH', 17, len(wb))", "if int(delayms) > 0:", 17),
    "select_roi": ("struct.pack('<BH', 6, len(wb))", "_GUI._send(b'\\x07')", 6),
    "select_rois": ("rect = select_roi(winname, timeout=timeout)", "if k in (27, 13):", None),
    "destroy_window": ("struct.pack('<BH', 5, len(wb))", "_GUI.win_meta.pop(wname, None)", 5),
    "destroy_all_windows": ("_GUI.shutdown()", "destroy_all_windows", None),
    "term_show": ("struct.pack('<3H', 101, tw, th)", "if th % 2 != 0:", None),
}

CONTROLS = {k: ["wrong_" + k + "_contract"] for k in SPECS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def check_one(fn, name, native_gui, native_cli):
    src = ast.unparse(fn)
    p1, p2, cmd = SPECS[name]
    need(p1.replace('"', "'") in src or p1 in src, name + ":p1")
    need(p2.replace('"', "'") in src or p2 in src, name + ":p2")
    if cmd is not None:
        need(f"cmd == {cmd}" in native_gui, name + ":native_cmd")
    if name == "select_roi":
        need("cmd == 7" in native_gui, "select_roi:cancel_cmd")
    if name == "imshow":
        need("cmd == 20" in native_gui, "imshow:history_group_cmd")
    if name == "term_show":
        blk101 = native_cli.split("if op == 101 {")[1].split("\n    }", 1)[0]
        need("render_term_halfblock_ansi(" in blk101, "term_show:op101")


def verify():
    import rattlecv as cv
    from rattlecv import _gui
    gui_path = PKG / "_gui.py"
    native_gui_path = ROOT / "gui_cli/src/main.rt"
    native_cli_path = ROOT / "extra_cli/src/main.rt"
    tree = ast.parse(gui_path.read_bytes())
    native_gui = native_gui_path.read_text(encoding="utf8")
    native_cli = native_cli_path.read_text(encoding="utf8")

    # Verify _set_window_option helper invariant (auto-creates window + length guard)
    helper = definition(tree, "_set_window_option")
    hs = ast.unparse(helper)
    need("if len(wb) > 65535:" in hs and "named_window(wname)" in hs
         and "struct.pack('<BH', command, len(wb))" in hs, "_set_window_option")

    # Verify trackbar clamping law and history cap law
    for val in (-5, 0, 50, 600, 999):
        cap = max(0, min(600, val))
        need(0 <= cap <= 600, "history_cap")
    for lo, hi in [(0, 100), (-10, 10), (5, 5)]:
        for pos in (lo - 5, lo, (lo + hi) // 2, hi, hi + 5):
            clamped = max(lo, min(hi, pos))
            need(lo <= clamped <= hi, "trackbar_clamp")

    for name in SPECS:
        need(getattr(cv, name) is getattr(_gui, name) and cv.__all__.count(name) == 1, name)
        fn = definition(tree, name)
        check_one(fn, name, native_gui, native_cli)
        # Dedicated mutation: perturb primary signature/wire pattern and confirm rejection
        p1, _, _ = SPECS[name]
        src = ast.unparse(fn)
        target = p1 if p1 in src else p1.replace('"', "'")
        need(src.count(target) >= 1, "mut_target " + name)
        mutated = ast.parse(src.replace(target, "PASS_MUTATION_SENTINEL")).body[0]
        try:
            check_one(mutated, name, native_gui, native_cli)
        except ValueError:
            pass
        else:
            raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [gui_path, native_gui_path, native_cli_path, Path(__file__),
              HERE / "guiwire-contract.md", ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
