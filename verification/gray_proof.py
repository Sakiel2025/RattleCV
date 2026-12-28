"""Join the BT.601 kernel to rgb_to_gray on the three shipped transports."""
import ast
import hashlib
import re
from pathlib import Path
from array_proof import HERE, ROOT, norm, require, selected, prove_stream
from array_proof import handlers as array_handlers
import hdr_proof

CONTROLS = {"rgb_to_gray": ["wrong_rgb_gray"]}
SPECS = {"rgb_to_gray": "vision/specs/Lib.antt::bt601_gray"}
INNER10 = """if inner == 10 {
        let w = input.word()? as usize;
        let h = input.word()? as usize;
        if w == 0 || h == 0 || w > 8192 || h > 8192 { return None; }
        shm_read_into(shm_fd, in_off, &mut scratch.src, 3 * w * h)?;
        ensure_u8(&mut scratch.dst, w * h)?;
        if scratch.src.len() != 3 * w * h || scratch.dst.len() != w * h { return None; }
        rgb_to_gray_image(scratch.src.as_slice(), w * h, scratch.dst.as_mut_slice());
        shm_write_all(shm_fd, out_off, scratch.dst.as_slice())?;
        return write_u16(0);
    }"""


def wrappers(py):
    tree = ast.parse(py)
    fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "rgb_to_gray"]
    ref = ast.parse("""
def rgb_to_gray(image, *, worker=None):
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 RGB image")
    sh, sw = src.shape[:2]
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("dimensions must be in [1, 8192]")
    out = np.empty((sh, sw), dtype=np.uint8)
    if worker is not None:
        if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src.nbytes, out.nbytes):
            worker.exchange_shm_into(10, struct.pack("<2H", sw, sh), src, out)
            return out
        worker.exchange_hdr_into(struct.pack("<3H", 10, sw, sh), src, out)
        return out
    payload = struct.pack("<3H", 10, sw, sh) + src.tobytes()
    return _exec(payload, out, None)
""").body[0]
    ref.body.insert(0, fn.body[0])
    require(ast.dump(fn) == ast.dump(ref), "rgb_to_gray")


def routes(cli):
    array_handlers(cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", re.sub(r"//[^\n]*", "", cli))
    require("rgb_to_gray_image" in set(map(str.strip, imports.split(","))), "imports")
    block = selected(re.sub(r"//[^\n]*", "", cli), 90)
    require(block.count(norm(INNER10)) == 1, "shared memory route")


def theorem(spec, vision):
    spec, vision = norm(spec), norm(vision)
    require("ElemSpec dst n f = (i : ℕ) → i < n → get_or dst i 0 ≡ f i" in spec, "pointwise")
    require("bt601_gray rgb i = (77 * get_or rgb (3 * i) 0 + 150 * get_or rgb (3 * i + 1) 0 "
            "+ 29 * get_or rgb (3 * i + 2) 0 + 128) / 256" in spec, "luma weights")
    require("pub fn rgb_to_gray_pixel(r: u8, g: u8, b: u8) -> u8 ensures { (result ≡ "
            "(77 * r + 150 * g + 29 * b + 128) / 256) × (result ≤ 255) }" in vision, "pixel theorem")
    require(norm("""#[total] pub fn rgb_to_gray_image(rgb: &[u8], n_pixels: usize, gray: &mut [u8])
        requires { (n_pixels ≤ 67108864) × (length rgb.now ≡ 3 * n_pixels) × (length gray.old ≡ n_pixels) }
        ensures { (length gray.new ≡ n_pixels) × specs.ElemSpec gray.new n_pixels (specs.bt601_gray rgb.now) }""")
            in vision, "image theorem")
    # The weights are the BT.601 coefficients rounded to eighths of a percent
    # of 256 and sum to one, so the largest numerator is 256*255+128 and the
    # quotient stays below 256. Adding 128 before dividing rounds halfway
    # values up, which is the nearest integer of the weighted luma.
    require(77 + 150 + 29 == 256 and (256*255 + 128)//256 == 255, "luma weights")
    require([round(x*256) for x in (0.299, 0.587, 0.114)] == [77, 150, 29], "luma weights")
    for r in range(0, 256, 3):
        for g in range(0, 256, 7):
            for b in range(0, 256, 11):
                total = 77*r + 150*g + 29*b
                require((total + 128)//256 == total//256 + (2*(total % 256) >= 256), "luma rounding")
    require(8192**2 == 67108864 and 3*8192**2 == 201326592 < 2**32-8, "sizes")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc, _extra
    import native_worker
    require(cv.rgb_to_gray is _imgproc.rgb_to_gray and cv.__all__.count("rgb_to_gray") == 1
            and _imgproc._run is _extra._run and cv.ExtraWorker is native_worker.ExtraWorker, "Python binding")
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt", "native/bridge.c",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py",
                              "python/native_worker.py")]
    py, cli, bridge, spec, vision, extra, worker = [p.read_text(encoding="utf8") for p in paths]
    wrappers(py)
    routes(cli)
    theorem(spec, vision)
    prove_stream(extra, cli, (6, 8))
    hdr_proof.verify(bridge, worker, cli)
    for check, src, old, new, why in [
        (wrappers, py, 'worker.exchange_hdr_into(struct.pack("<3H", 10, sw, sh), src, out)',
         'worker.exchange_hdr_into(struct.pack("<3H", 10, sh, sw), src, out)', "rgb_to_gray"),
        (wrappers, py, 'struct.pack("<3H", 10, sw, sh) + src.tobytes()',
         'struct.pack("<3H", 11, sw, sh) + src.tobytes()', "rgb_to_gray"),
        (wrappers, py, 'worker.exchange_shm_into(10, struct.pack("<2H", sw, sh), src, out)',
         'worker.exchange_shm_into(10, struct.pack("<2H", sh, sw), src, out)', "rgb_to_gray"),
        (routes, cli, "rgb_to_gray_image(src.as_slice(), n_pixels, dst.as_mut_slice());",
         "swap_rb_image(src.as_slice(), n_pixels, dst.as_mut_slice());", "swap route"),
        (routes, cli, "rgb_to_gray_image(scratch.src.as_slice(), w * h, scratch.dst.as_mut_slice());",
         "swap_rb_image(scratch.src.as_slice(), w * h, scratch.dst.as_mut_slice());", "shared memory route"),
        (lambda s: theorem(s, vision), spec, "0 + 150 * get_or rgb (3 * i + 1)",
         "0 + 100 * get_or rgb (3 * i + 1)", "luma weights"),
        (lambda v: theorem(spec, v), vision, "specs.ElemSpec gray.new n_pixels (specs.bt601_gray rgb.now)",
         "specs.ElemSpec gray.new n_pixels (specs.bt601_gray gray.old)", "image theorem"),
    ]:
        require(old in src, "absent mutation "+why)
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == why, "wrong mutation failure")
        else:
            raise ValueError("undetected "+why)
    digest = hashlib.sha256(shared.encode("ascii"))
    for path in [*paths, Path(__file__), HERE/"hdr_proof.py", HERE/"gray-contract.md",
                 HERE/"gray_linux.py", ROOT/"python/test_v07_hardening.py"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
