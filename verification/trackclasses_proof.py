"""Construction, state-invariant, IPC dispatch, and lifecycle contracts for 9 tracking/stereo/marker classes."""
import ast
import hashlib
import json
from pathlib import Path
from registry_proof import ROOT, PKG

HERE = Path(__file__).resolve().parent

SPECS = {
    "KalmanFilter": (
        "_video_photo.py",
        ["predict", "correct"],
        "if control is not None and self.control_matrix is not None:",
        "_, S_inv = invert(S, worker=self.worker)",
    ),
    "BackgroundSubtractorMOG2": (
        "_video_photo.py",
        ["apply", "get_background_image"],
        "if self._mean is None:",
        "struct.pack('<2HI2d', 200, 2,",
    ),
    "BackgroundSubtractorKNN": (
        "_video_photo.py",
        ["apply", "get_background_image"],
        "if self._samples is None:",
        "struct.pack('<2HI2H2I', 200, 3,",
    ),
    "StereoBM": (
        "_video_photo.py",
        ["compute"],
        "if (lw, lh) != (rw, rh):",
        "struct.pack('<5H', 202, lw, lh,",
    ),
    "StereoSGBM": (
        "_video_photo.py",
        ["compute"],
        "if (lw, lh) != (rw, rh):",
        "struct.pack('<4H2I', 206, lw, lh,",
    ),
    "CascadeClassifier": (
        "_markers.py",
        ["detectMultiScale"],
        "if cnt == 0:",
        "struct.pack('<9Hd', 210, 0,",
    ),
    "QRCodeDetector": (
        "_markers.py",
        ["detect", "detectAndDecode"],
        "if cnt < 3:",
        "struct.pack('<5H', 210, 1,",
    ),
    "ArUcoDetector": (
        "_markers.py",
        ["detectMarkers"],
        "if not det_ids:",
        "struct.pack('<4H', 210, 2,",
    ),
    "KalmanBox": (
        "_imgproc.py",
        ["step"],
        "if not (x1 < x2 and y1 < y2):",
        "struct.pack('<H', 32)",
    ),
}

CONTROLS = {k: ["wrong_" + k.lower() + "_guard", "wrong_" + k.lower() + "_dispatch"] for k in SPECS}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def check_cls(node, name, inv):
    methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef) and n.name != "__init__"]
    _, want_methods, p_guard, p_disp = SPECS[name]
    need(methods == want_methods and sorted(methods) == inv[name]["methods"], name + ":methods")
    src = ast.unparse(node)
    need(p_guard in src and p_disp in src, name + ":contract")


def verify():
    import rattlecv as cv
    from rattlecv import _video_photo, _markers, _imgproc
    mods = {
        "_video_photo.py": _video_photo,
        "_markers.py": _markers,
        "_imgproc.py": _imgproc,
    }
    cli_path = ROOT / "extra_cli/src/main.rt"
    inv = json.loads((HERE / "class_inventory.json").read_bytes())
    cli = cli_path.read_text(encoding="utf8")

    for op in (32, 200, 202, 206, 210):
        need(f"if op == {op} {{" in cli, f"op{op}")

    trees = {fn: ast.parse((PKG / fn).read_bytes()) for fn in mods}
    cls_maps = {fn: {n.name: n for n in tr.body if isinstance(n, ast.ClassDef)} for fn, tr in trees.items()}

    disp_mut = {
        "KalmanFilter": ("_, S_inv = invert(S, worker=self.worker)", "S_inv = S"),
        "BackgroundSubtractorMOG2": ("struct.pack('<2HI2d', 200, 2,", "struct.pack('<2HI2d', 200, 9,"),
        "BackgroundSubtractorKNN": ("struct.pack('<2HI2H2I', 200, 3,", "struct.pack('<2HI2H2I', 200, 9,"),
        "StereoBM": ("struct.pack('<5H', 202, lw, lh,", "struct.pack('<5H', 209, lw, lh,"),
        "StereoSGBM": ("struct.pack('<4H2I', 206, lw, lh,", "struct.pack('<4H2I', 209, lw, lh,"),
        "CascadeClassifier": ("struct.pack('<9Hd', 210, 0,", "struct.pack('<9Hd', 210, 9,"),
        "QRCodeDetector": ("struct.pack('<5H', 210, 1,", "struct.pack('<5H', 210, 9,"),
        "ArUcoDetector": ("struct.pack('<4H', 210, 2,", "struct.pack('<4H', 210, 9,"),
        "KalmanBox": ("struct.pack('<H', 32)", "struct.pack('<H', 33)"),
    }

    for name, (fn, _, p_guard, _) in SPECS.items():
        need(getattr(cv, name) is getattr(mods[fn], name) and cv.__all__.count(name) == 1, name)
        node = cls_maps[fn][name]
        check_cls(node, name, inv)
        src = ast.unparse(node)
        d_old, d_new = disp_mut[name]
        for tgt, repl in [(p_guard, "if False:"), (d_old, d_new)]:
            need(src.count(tgt) == 1, "mut_target " + name + ":" + tgt)
            mutated = ast.parse(src.replace(tgt, repl)).body[0]
            try:
                check_cls(mutated, name, inv)
            except ValueError:
                pass
            else:
                raise ValueError("undetected mutation " + name)

    h = hashlib.sha256()
    for p in [PKG / "_video_photo.py", PKG / "_markers.py", PKG / "_imgproc.py", cli_path, Path(__file__),
              HERE / "trackclasses-contract.md", HERE / "trackclasses_linux.py",
              ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


if __name__ == "__main__":
    print(verify())
