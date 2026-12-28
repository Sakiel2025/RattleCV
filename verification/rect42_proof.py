"""Join the restricted op 42 lemmas with the checked production call."""
import hashlib
import inspect
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "python/rattlecv"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def join_kernel(cli, vision):
    imports = re.findall(r"use vision::\{([^}]+)\}", cli)
    need(len(imports) == 1, "vision import")
    names = [n.strip() for n in imports[0].split(",")]
    for name in ["Rect32", "rect32_iou_above"]:
        need(names.count(name) == 1, "kernel binding")
    constructor = """pub fn try_new(x1: u32, y1: u32, x2: u32, y2: u32) -> Option<Rect32>
        ensures {
            elim result [
                Some r ↦ (r.x1 ≡ x1) × (r.y1 ≡ y1) × (r.x2 ≡ x2) × (r.y2 ≡ y2)
              | None ↦ (x2 ≤ x1) ⊎ (y2 ≤ y1)
            ]
        }"""
    need(vision.count(constructor) == 1, "constructor theorem")
    theorem = """#[total]
pub fn rect32_iou_above(a: &Rect32, b: &Rect32, p: u16, q: u16) -> bool
    requires { (0 < q) × (p ≤ q) }
    ensures {
        result ≡ specs.rect32_iou_above_spec a.now.x1 a.now.y1 a.now.x2 a.now.y2 b.now.x1 b.now.y1 b.now.x2 b.now.y2 p q
    }"""
    need(vision.count(theorem) == 1, "return theorem")


def verify():
    import rattlecv as cv
    import native_worker
    from rattlecv import _imgproc, _extra
    import wire_proof
    import worker_proof
    import rect_geometry
    import transport_selectors
    # Each proof checks its source and its mutations before any digest
    # may be emitted. In particular do not accept a marker on its own.
    for module in (transport_selectors, worker_proof, rect_geometry, wire_proof):
        module.verify()
    need(cv.rect32_iou_above is _imgproc.rect32_iou_above and _imgproc._run is _extra._run
         and cv.ExtraWorker is native_worker.ExtraWorker
         and cv.__all__.count("rect32_iou_above") == 1, "Python binding")
    for obj, path in [(cv.rect32_iou_above, PKG / "_imgproc.py"),
                      (_extra._run, PKG / "_extra.py"),
                      (cv.ExtraWorker, ROOT / "python/native_worker.py")]:
        need(Path(inspect.getfile(obj)).resolve() == path, "source identity")
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")
    vision = (ROOT / "vision/src/lib.rt").read_text(encoding="utf8")
    join_kernel(cli, vision)
    for old, new, reason in [
        ("None ↦ (x2 ≤ x1) ⊎ (y2 ≤ y1)", "None ↦ (x2 ≤ x1) ⊎ (y1 ≤ y2)", "constructor theorem"),
        ("result ≡ specs.rect32_iou_above_spec", "result ≡ result -- specs.rect32_iou_above_spec",
         "return theorem"),
    ]:
        need(vision.count(old) == 1, "ambiguous theorem mutation")
        try:
            join_kernel(cli, vision.replace(old, new))
        except ValueError as exc:
            need(str(exc) == reason, "wrong theorem rejection")
        else:
            raise ValueError("detached theorem")
    digest = hashlib.sha256()
    inputs = [Path(__file__), HERE / "rect42-contract.md", HERE / "rect_linux.py",
              HERE / "trusted_base.md", HERE / "wire_proof.py", HERE / "worker_proof.py",
              HERE / "rect_geometry.py", HERE / "transport_selectors.py",
              PKG / "__init__.py", PKG / "_imgproc.py", PKG / "_extra.py",
              ROOT / "python/native_worker.py", ROOT / "python/test_v07_hardening.py",
              ROOT / "native/build.sh", ROOT / "native/bridge.c", ROOT / "extra_cli/src/main.rt",
              ROOT / "vision/specs/Lib.antt", ROOT / "vision/src/lib.rt",
              ROOT / ".github/workflows/verify.yml"]
    for path in inputs:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()
