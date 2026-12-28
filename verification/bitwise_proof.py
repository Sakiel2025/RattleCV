"""Public bitwise translation, including both mask granularities."""
import ast
import hashlib
import re
from pathlib import Path

from array_proof import HERE, ROOT, norm, require, selected, prove_stream

MODES = ("and", "or", "xor", "not")
CONTROLS = {"bitwise_"+name: ["wrong_bitwise"+("_"+name if i else "")+"_simd"]
            for i, name in enumerate(MODES)}
SPECS = {"bitwise_"+op: "vision/specs/Lib.antt::bit_"+op+"_u8_spec" for op in MODES}


def wrappers(source):
    tree = ast.parse(source)

    def check(code):
        ref = ast.parse(code).body[0]
        fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == ref.name]
        if ast.get_docstring(fn):
            ref.body.insert(0, fn.body[0])
        require(ast.dump(fn) == ast.dump(ref), ref.name)

    for mode, name in enumerate(MODES):
        args = "a" if mode == 3 else "a, b"
        second = "None" if mode == 3 else "b"
        check(f"""
def bitwise_{name}({args}, *, mask=None, worker=None):
    return _bitwise(a, {second}, {mode}, mask=mask, worker=worker)
""")
    check("""
def _bitwise(a, b, mode, *, mask=None, worker=None):
    np = _import_numpy()
    if mask is not None:
        return _masked_core_op(np, a, b, mask, 2+mode, worker)
    aa = np.ascontiguousarray(a)
    if aa.dtype != np.uint8:
        raise ValueError("expected uint8 array")
    n = aa.size
    if not (1 <= n <= 201326592):
        raise ValueError("array size must be in [1, 201326592]")
    out = np.empty_like(aa)
    if mode == 3:
        payload = struct.pack("<HIH", 80, n, 3) + aa.tobytes()
    else:
        bb = np.ascontiguousarray(b)
        if bb.dtype != np.uint8 or bb.shape != aa.shape:
            raise ValueError("expected two uint8 arrays of identical shape")
        payload = struct.pack("<HIH", 80, n, mode) + aa.tobytes() + bb.tobytes()
    return _exec(payload, out, worker)
""")
    check("""
def _masked_core_op(np, a, b, mask, sub_op, worker):
    aa = np.ascontiguousarray(a)
    if aa.dtype != np.uint8:
        raise ValueError("expected uint8 array")
    bb = aa if b is None else np.ascontiguousarray(b)
    if bb.dtype != np.uint8 or bb.shape != aa.shape:
        raise ValueError("expected two uint8 arrays of identical shape")
    mm = np.ascontiguousarray(mask, dtype=np.uint8)
    if aa.ndim == 3 and mm.shape == aa.shape[:2]:
        n, ch = int(aa.shape[0]*aa.shape[1]), int(aa.shape[2])
    elif mm.shape == aa.shape:
        n, ch = int(aa.size), 1
    else:
        raise ValueError("mask shape must match image spatial shape")
    if not (1 <= n <= 67108864 and 1 <= ch <= 4):
        raise ValueError("masked operation requires 1..67108864 mask entries and 1..4 channels")
    out = np.empty_like(aa)
    hdr = struct.pack("<HI2H",156,n,ch,int(sub_op))
    _exec(hdr + aa.tobytes() + bb.tobytes() + mm.ravel().tobytes(), out, worker)
    return out
""")


def handlers(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require({"bitwise_op_simd_u8", "masked_core_op_u8"} <= set(map(str.strip, imports.split(","))), "imports")
    require(selected(cli, 80) == norm("""if op == 80 {
        let n = input.u32_word()? as usize;
        let mode = input.word()?;
        if n == 0 || n > 201326592 || mode > 3 { return None; }
        let mut a: Vec<u8> = Vec::with_capacity(n);
        read_into_u8(input, &mut a, n)?;
        if mode < 3 { read_into_u8(input, &mut scratch.src, n)?; }
        else { ensure_u8(&mut scratch.src, n)?; }
        ensure_u8(&mut scratch.dst, n)?;
        if a.len() != n || scratch.src.len() != n || scratch.dst.len() != n { return None; }
        bitwise_op_simd_u8(a.as_slice(), scratch.src.as_slice(), n, mode as u8, scratch.dst.as_mut_slice());
        let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; };
        return Some(());
    }"""), "op80")
    require(selected(cli, 156) == norm("""if op == 156 {
        let n = input.u32_word()? as usize;
        let ch = input.word()? as usize;
        let sub_op = input.word()?;
        if n == 0 || n > 67108864 || ch == 0 || ch > 4 || sub_op > 8 { return None; }
        read_into_u8(input, &mut scratch.src, n * ch)?;
        let b_in = input.read_bytes(n * ch)?;
        let m_in = input.read_bytes(n)?;
        ensure_u8(&mut scratch.dst, n * ch)?;
        if scratch.src.len() != n * ch || b_in.len() != n * ch || m_in.len() != n || scratch.dst.len() != n * ch { return None; }
        masked_core_op_u8(scratch.src.as_slice(), b_in.as_slice(), m_in.as_slice(), n, ch, sub_op as u8, scratch.dst.as_mut_slice());
        let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; };
        return Some(());
    }"""), "op156")


def semantics(spec, vision):
    spec, vision = norm(spec), norm(vision)
    require("ElemSpec dst n f = (i : ℕ) → i < n → get_or dst i 0 ≡ f i" in spec, "universal")
    require(norm("""pub fn bitwise_op_simd_u8(a: &[u8], b: &[u8], n: usize, mode: u8, dst: &mut [u8])
        requires { (n ≤ 201326592) × (length a.now ≡ n) × (length b.now ≡ n) × (length dst.old ≡ n) }
        ensures { (length dst.new ≡ n) × specs.ElemSpec dst.new n (specs.bitwise_u8_spec a.now b.now mode) }""")
        in vision, "plain theorem")
    require(norm("""pub fn masked_core_op_u8( a: &[u8], b: &[u8], mask: &[u8], n: usize, ch: usize,
        sub_op: u8, dst: &mut [u8], )
        requires { (0 < n) × (n ≤ 67108864) × (1 ≤ ch) × (ch ≤ 4)
        × (length a.now ≡ n * ch) × (length b.now ≡ n * ch)
        × (length mask.now ≡ n) × (length dst.old ≡ n * ch) }
        ensures { (length dst.new ≡ n * ch)
        × specs.ElemSpec dst.new (n * ch) (specs.masked_core_spec a.now b.now mask.now ch sub_op) }""")
        in vision, "masked theorem")
    require("masked_core_spec a b mask ch sub_op idx = cond (eqb (get_or mask (idx / ch) 0) 0) 0 "
            "(masked_core_val (get_or a idx 0) (get_or b idx 0) sub_op)" in spec, "mask index")
    plain = "bitwise_u8_spec a b mode i = "
    masked = "masked_core_val va vb sub_op = cond (eqb sub_op 0) (min (va + vb) 255) (cond (eqb sub_op 1) (va - vb) ("
    for mode, op in enumerate(MODES):
        if mode < 3:
            plain += f"cond (eqb mode {mode}) (bit_{op}_u8_spec a b i) ("
            require(f"bit_{op}_u8_spec a b i = bit_{op} (get_or a i 0) (get_or b i 0)" in spec, op)
        else:
            plain += "bit_not_u8_spec a i)))"
            require("bit_not_u8_spec a i = 255 - get_or a i 0" in spec, "not")
        expr = "255 - va" if mode == 3 else f"bit_{op} va vb"
        masked += f"cond (eqb sub_op {mode+2}) ({expr}) ("
    require(plain in spec, "plain modes")
    require(masked in spec, "masked modes")
    for ch in range(1, 5):
        for c in range(ch):
            # divmod(i*ch+c,ch) = (i,c) by quotient uniqueness.
            require(divmod(c, ch) == (0, c) and (2*ch+1)*67108864+10 < 2**32, "layout")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc
    for name in CONTROLS:
        require(getattr(cv, name) is getattr(_imgproc, name) and cv.__all__.count(name) == 1, name)
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py")]
    py, cli, spec, vision, extra = [p.read_text(encoding="utf8") for p in paths]
    wrappers(py)
    handlers(cli)
    semantics(spec, vision)
    prove_stream(extra, cli, (8, 10, 12))
    for i, op in enumerate(MODES):
        second = "None" if i == 3 else "b"
        old = f"return _bitwise(a, {second}, {i},"
        bad = py.replace(old, f"return _bitwise(a, {second}, {(i+1)%4},")
        try:
            wrappers(bad)
        except ValueError as exc:
            require(str(exc) == "bitwise_"+op, "unrelated mutation")
        else:
            raise ValueError("undetected "+op)
        value = "255 - va" if i == 3 else f"bit_{op} va vb"
        bad = spec.replace(f"(eqb sub_op {2+i}) ({value})", f"(eqb sub_op {2+i}) (va)")
        try:
            semantics(bad, vision)
        except ValueError as exc:
            require(str(exc) == "masked modes", "unrelated mask mutation")
        else:
            raise ValueError("undetected masked "+op)
    digest = hashlib.sha256(shared.encode("ascii"))
    for path in [*paths, Path(__file__), HERE/"bitwise-contract.md", HERE/"bitwise_linux.py",
                 ROOT/"python/test_v05.py"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
