"""Join signed 3x3 correlation to the two ordinary byte transports."""
import ast
import hashlib
import re
from array_proof import ROOT, HERE, norm, require, selected, prove_stream

CONTROLS = {"conv3x3_i32": ["wrong_conv3x3"]}
SPECS = {"conv3x3_i32": "vision/specs/Lib.antt::conv3x3_i32"}


def wrapper(py):
    f, = [f for f in ast.parse(py).body if isinstance(f, ast.FunctionDef) and f.name == "conv3x3_i32"]
    ref = ast.parse("""
def conv3x3_i32(image, kernel, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1,), min_side=3)
    k = np.asarray(kernel, dtype=np.int16).ravel()
    if k.size != 9:
        raise ValueError("kernel must have exactly 9 int16 elements")
    plane = src if src.ndim == 2 else src[:, :, 0]
    header = struct.pack("<3H9h", 17, sw, sh, *(int(v) for v in k))
    payload = header + plane.tobytes()
    out = np.empty((sh, sw), dtype=np.int32)
    _exec(payload, out, worker)
    return out if src.ndim == 2 else out[:, :, None]
""").body[0]
    require(ast.get_docstring(f), "docstring")
    ref.body.insert(0, f.body[0])
    require(ast.dump(f) == ast.dump(ref), "wrapper")


def route(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require("conv3x3_image_i32" in set(map(str.strip, imports.split(","))), "binding")
    require("fn i16_word(&mut self) -> Option<i16> { Some(i16::from_le_bytes([self.byte()?, self.byte()?])) }"
            in norm(cli), "signed reader")
    body = """if op == 17 {
        let w = input.word()? as usize;
        let h = input.word()? as usize;
        let k: [i16; 9] = [ @coefficients@ ];
        if w < 3 || h < 3 || w > 8192 || h > 8192 { return None; }
        let src = input.read_bytes(w * h)?;
        let mut dst = Vec::new();
        for _ in 0..(w * h) { dst.push(0i32); }
        if src.len() != w * h || dst.len() != w * h { return None; }
        conv3x3_image_i32(src.as_slice(), w, h, &k, dst.as_mut_slice());
        let mut out = Vec::new();
        for i in 0..dst.len() {
            if i >= dst.len() { return None; }
            let b = dst[i].to_le_bytes();
            @bytes@
        }
        let Ok(()) = io::write_all(1, out.as_slice()) else { return None; };
        return Some(());
    }"""
    body = body.replace("@coefficients@", " ".join(["input.i16_word()?,"]*9))
    body = body.replace("@bytes@", " ".join(f"out.push(b[{i}]);" for i in range(4)))
    require(selected(cli, 17) == norm(body), "reply")


def theorem(spec, vision):
    require(norm("""pub fn conv3x3_image_i32(src: &[u8], w: usize, h: usize, k: &[i16; 9], dst: &mut [i32])
        requires { (3 ≤ w) × (3 ≤ h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ w * h) × (length dst.old ≡ w * h) }
        ensures { (length dst.new ≡ w * h)
        × specs.PixelsI32 dst.new w (w * h) (specs.conv3x3_i32 src.now k.now w h) }""")
        in norm(vision), "signed output")
    require("PixelsI32 dst w n sample = (x y : ℕ) → x < w → y * w + x < n → "
            "get_or dst (y * w + x) (pos 0) ≡ sample x y" in norm(spec), "pixel domain")
    require("conv3x3_i32 src k w h x y = let inner = ltb 0 y && ltb (y + 1) h && ltb 0 x && ltb (x + 1) w in "
            "cond inner (conv3x3_inner src k w x y) (pos 0)" in norm(spec), "border")
    rows = ["(y - 1)", "y", "(y + 1)"]
    bases = " ".join(f"let r{i} = {y} * w in" for i, y in enumerate(rows))
    terms = []
    for j in range(9):
        row, col = divmod(j, 3)
        delta = [" - 1", "", " + 1"][col]
        terms.append(f"pos (get_or src (r{row} + x{delta}) 0) *ℤ get_or k {j} (pos 0)")
    body = spec.split("conv3x3_inner src k w x y =")[1].split("\n\n")[0]
    require(norm(body) == bases+" "+" +ℤ ".join(terms), "tap map")
    require(9*255*32768 < 2**31 and 4*8192**2 < 2**32, "integer bounds")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc
    require(cv.conv3x3_i32 is _imgproc.conv3x3_i32 and cv.__all__.count("conv3x3_i32") == 1, "export")
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py")]
    py, cli, spec, vision, extra = [p.read_text(encoding="utf8") for p in paths]
    wrapper(py)
    route(cli)
    theorem(spec, vision)
    prove_stream(extra, cli, (24, 26))
    for check, src, old, new, reason in [
        (wrapper, py, "<3H9h", "<3H9H", "wrapper"),
        (route, cli, "out.push(b[3]);", "out.push(b[2]);", "reply"),
        (lambda s: theorem(s, vision), spec, "get_or k 8 (pos 0)", "get_or k 0 (pos 0)", "tap map"),
        (lambda s: theorem(s, vision), spec, "cond inner (conv3x3_inner src k w x y) (pos 0)",
         "cond inner (conv3x3_inner src k w x y) (pos 1)", "border"),
    ]:
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == reason, "unrelated failure")
        else:
            raise ValueError("undetected "+reason)
    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [*paths, HERE/"conv_proof.py", HERE/"conv-contract.md", HERE/"conv_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
