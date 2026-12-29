"""Validate all Gaussian branches against a common separable stencil."""
import ast
import hashlib
import re
from array_proof import ROOT, HERE, norm, require, selected, prove_stream
from planar_proof import WINDOW, v05

CONTROLS = {"gaussian_blur_3x3": ["wrong_gaussian_hwc3"]}
SPECS = {"gaussian_blur_3x3": "vision/specs/Lib.antt::gaussian_3x3_hwc3"}


def wrapper(py):
    fn, = [f for f in ast.parse(py).body if isinstance(f, ast.FunctionDef) and f.name == "gaussian_blur_3x3"]
    ref = ast.parse("""
def gaussian_blur_3x3(image, *, border_type=BORDER_REPLICATE, border_value=0, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if border_type == BORDER_REPLICATE and src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            if getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
                worker.exchange_shm_into(49, struct.pack("<2H", sw, sh), src_c, out)
                return out
            header = struct.pack("<4H", 47, sw, sh, 0)
            worker.exchange_hdr_into(header, src_c, out)
            return out
        header = struct.pack("<4H", 47, sw, sh, 0)
        return _exec(header + src_c.tobytes(), out, None)
    if border_type != BORDER_REPLICATE:
        if border_type not in (BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT_101):
            raise ValueError("border_type must be BORDER_CONSTANT, BORDER_REPLICATE, or BORDER_REFLECT_101")
        if not (0 <= border_value <= 255):
            raise ValueError("border_value must be in [0, 255]")
        planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
        header = struct.pack("<5H", 59, sw, sh, border_type, border_value)
        payload = b"".join(header + plane.tobytes() for plane in planes)
        out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
        _exec(payload, out_planes, worker)
        return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
    return _planar_op(image, 22, worker)
""").body[0]
    require(ast.get_docstring(fn), "doc")
    ref.body.insert(0, fn.body[0])
    require(ast.dump(fn) == ast.dump(ref), "Gaussian wrapper")


def routes(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require({"gaussian_blur_3x3_"+key for key in ("gray", "hwc3", "border_gray")}
            <= set(map(str.strip, imports.split(","))), "imports")
    require("if op >= 43 { return handle_v05(op, input, scratch); }" in norm(cli), "v05")
    require(v05(cli, 59) == norm("""if op == 59 {
        let w = input.word()? as usize; let h = input.word()? as usize;
        let border_type = input.word()?; let border_val = input.word()?;
        if w == 0 || h == 0 || w > 8192 || h > 8192 || border_type > 2 || border_val > 255 { return None; }
        read_into_u8(input, &mut scratch.src, w * h)?;
        ensure_u8(&mut scratch.dst, w * h)?;
        if scratch.src.len() != w * h || scratch.dst.len() != w * h { return None; }
        gaussian_blur_3x3_border_gray(
            scratch.src.as_slice(), w, h, border_type as u8, border_val as u8, scratch.dst.as_mut_slice(),
        );
        let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; };
        return Some(());
    }"""), "border route")
    require(selected(cli, 90).count(norm("""if inner == 49 {
        let w = input.word()? as usize; let h = input.word()? as usize;
        if w == 0 || h == 0 || w > 8192 || h > 8192 { return None; }
        shm_read_into(shm_fd, in_off, &mut scratch.src, 3 * w * h)?;
        ensure_u8(&mut scratch.dst, 3 * w * h)?;
        if scratch.src.len() != 3 * w * h || scratch.dst.len() != 3 * w * h { return None; }
        gaussian_blur_3x3_hwc3(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice());
        shm_write_all(shm_fd, out_off, scratch.dst.as_slice())?;
        return write_u16(0);
    }""")) == 1, "shared route")


def theorem(spec, vision):
    spec = re.sub(r"--[^\n]*", "", spec)
    for key in ("gray", "hwc3", "border_gray"):
        suffix = {"gray": "", "hwc3": "_hwc3", "border_gray": "_border"}[key]
        name = "gaussian_3x3"+suffix
        hwc = key == "hwc3"
        border = key == "border_gray"
        length = "3 * w * h" if hwc else "w * h"
        pred = "PixelsHwc3Val" if hwc else "Pixels"
        params = " border_type border_val" if border else ""
        head = vision.split("pub fn gaussian_blur_3x3_"+key+"(")[1].split("\n{")[0]
        require(norm(head).endswith(f"ensures {{ (length dst.new ≡ {length}) × specs.{pred} dst.new w (w * h) "
                                   f"(specs.{name} src.now w h{params}) }}"), "kernel "+key)
        prefix = [] if border else [norm(WINDOW)]
        terms = []
        for y, wy in enumerate((1, 2, 1)):
            for x, wx in enumerate((1, 2, 1)):
                if border:
                    sample = f"p{y}{x}"
                    prefix.append(f"let {sample} = sample_border_3x3 src w h x y {x} {y} bt bval in")
                else:
                    address = f"(r{y} + {('xm','x','xp')[x]})"
                    if hwc:
                        address = f"({address} * 3 + c)"
                    sample = f"get_or src {address} 0"
                terms.append(("" if wx*wy == 1 else f"{wx*wy} * ")+sample)
        args = "src w h "+("bt bval " if border else "")+"x y"+(" c" if hwc else "")
        body = spec.split(name+" "+args+" =")[1].split("\n\n")[0]
        require(norm(body) == " ".join(prefix)+" ("+" + ".join(terms)+" + 8) / 16", "stencil "+key)
    for definition in [
        "clamp_dec i = cond (ltb 0 i) (i - 1) 0",
        "clamp_inc i n = cond (ltb (i + 1) n) (i + 1) (n - 1)",
        """border_oob_3x3 i len bt d = cond (eqb bt 0)
           (cond (eqb d 0) (eqb i 0) (cond (eqb d 2) (eqb (i + 1) len) (eqb 0 1))) (eqb 0 1)""",
        """border_coord_3x3 i len bt d = cond (eqb d 0)
        (cond (ltb 0 i) (i - 1) (cond (eqb bt 1) 0 (cond (eqb len 1) 0 1)))
        (cond (eqb d 1) i
        (cond (ltb (i + 1) len) (i + 1) (cond (eqb bt 1) (len - 1) (cond (eqb len 1) (len - 1) (len - 2)))))""",
        """sample_border_3x3 src w h x y dx dy bt bval = cond (border_oob_3x3 x w bt dx)
        bval (cond (border_oob_3x3 y h bt dy) bval
        (get_or src (border_coord_3x3 y h bt dy * w + border_coord_3x3 x w bt dx) 0))"""]:
        require(norm(definition) in norm(spec), "edge rule")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc
    require(cv.gaussian_blur_3x3 is _imgproc.gaussian_blur_3x3 and cv.__all__.count("gaussian_blur_3x3") == 1,
            "binding")
    for i, key in enumerate(("BORDER_CONSTANT", "BORDER_REPLICATE", "BORDER_REFLECT_101")):
        require(getattr(cv, key) == getattr(_imgproc, key) == i, "border id")
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py")]
    py, cli, spec, vision, extra = [p.read_text(encoding="utf8") for p in paths]
    wrapper(py)
    routes(cli)
    theorem(spec, vision)
    prove_stream(extra, cli, (8, 10, 12))
    for check, src, old, new, reason in [
        (wrapper, py, "49, struct.pack", "48, struct.pack", "Gaussian wrapper"),
        (wrapper, py, "59, sw, sh, border_type, border_value", "59, sw, sh, border_value, border_type", "Gaussian wrapper"),
        (routes, cli, "border_type as u8, border_val as u8", "border_val as u8, border_type as u8", "border route"),
        (lambda s: theorem(s, vision), spec, "4 * p11 + 2 * p12", "3 * p11 + 2 * p12", "stencil border_gray"),
        (lambda s: theorem(s, vision), spec, "(eqb len 1) 0 1", "(eqb len 1) 1 0", "edge rule"),
    ]:
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == reason, "unrelated mutation")
        else:
            raise ValueError("undetected "+reason)
    h = hashlib.sha256(shared.encode("ascii"))
    for p in [*paths, HERE/"gauss_proof.py", HERE/"gauss-contract.md", HERE/"gauss_linux.py"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
