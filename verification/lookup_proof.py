"""Compose range and table selectors with the byte-stream lemma."""
import ast
import hashlib
import re
from pathlib import Path
from array_proof import HERE, ROOT, norm, require, selected, prove_stream

CONTROLS = {"lut": ["wrong_lut"], "in_range": ["wrong_in_range"]}
SPECS = {"lut": "vision/specs/Lib.antt::lut_spec", "in_range": "vision/specs/Lib.antt::in_range_pix"}


def wrappers(py):
    tree = ast.parse(py)
    def check(code):
        ref = ast.parse(code).body[0]
        fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == ref.name]
        if ast.get_docstring(fn):
            ref.body.insert(0, fn.body[0])
        require(ast.dump(fn) == ast.dump(ref), ref.name)
    check("""
def _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3, 4), min_side=1):
    src = np.asarray(image)
    if src.dtype != np.uint8:
        raise TypeError("expected uint8 image")
    if src.ndim == 2:
        sh, sw = src.shape
    elif src.ndim == 3 and src.shape[2] in allow_channels:
        sh, sw = src.shape[:2]
    else:
        raise ValueError(f"expected HW or HWC with channels in {allow_channels}")
    if not (min_side <= sw <= 8192 and min_side <= sh <= 8192):
        raise ValueError(f"dimensions must be in [{min_side}, 8192]")
    return src, sw, sh
""")
    check("""
def in_range(image, lowerb, upperb, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, allow_channels=(1, 3))
    ch = 1 if (src.ndim == 2 or src.shape[2] == 1) else 3
    if ch == 1:
        lo0 = int(lowerb[0]) if hasattr(lowerb, "__len__") else int(lowerb)
        hi0 = int(upperb[0]) if hasattr(upperb, "__len__") else int(upperb)
        lo1 = lo2 = hi1 = hi2 = 0
    else:
        lo0, lo1, lo2 = int(lowerb[0]), int(lowerb[1]), int(lowerb[2])
        hi0, hi1, hi2 = int(upperb[0]), int(upperb[1]), int(upperb[2])
    if any(not (0 <= v <= 255) for v in (lo0,lo1,lo2,hi0,hi1,hi2)):
        raise ValueError("bounds must be in [0, 255]")
    src_c = np.ascontiguousarray(src)
    n_pix = sw * sh
    out = np.empty((sh,sw), dtype=np.uint8)
    payload = struct.pack("<HI7H",81,n_pix,ch,lo0,lo1,lo2,hi0,hi1,hi2) + src_c.tobytes()
    return _exec(payload,out,worker)
""")
    check("""
def lut(image, table, *, worker=None):
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    tbl_arr = np.ascontiguousarray(table)
    if src.dtype != np.uint8 or tbl_arr.dtype != np.uint8:
        raise ValueError("expected uint8 image and uint8 lookup table")
    if tbl_arr.shape in ((3,256),(256,3)) and src.ndim == 3 and src.shape[2] == 3:
        tbl3 = tbl_arr if tbl_arr.shape == (3,256) else np.ascontiguousarray(tbl_arr.T)
        n_pix = int(src.shape[0]*src.shape[1])
        if n_pix > 67108864:
            raise ValueError("three-channel LUT supports at most 67108864 pixels")
        out = np.empty_like(src)
        if n_pix == 0:
            return out
        _exec(struct.pack("<HI",193,n_pix)+tbl3.tobytes()+src.tobytes(),out,worker)
        return out
    tbl = tbl_arr.ravel()
    if tbl.size != 256:
        raise ValueError("expected 256-entry (or 3x256 for HWC3) uint8 table")
    n = src.size
    if not (1 <= n <= 201326592):
        raise ValueError("image size must be in [1, 201326592]")
    out = np.empty_like(src)
    payload = struct.pack("<HI",82,n)+tbl.tobytes()+src.tobytes()
    return _exec(payload,out,worker)
""")


def handlers(src):
    src = re.sub(r"//[^\n]*", "", src)
    imports, = re.findall(r"use vision::\{([^}]+)\}", src)
    require({"lut_u8", "lut_u8_3ch", "in_range_u8"} <= set(map(str.strip, imports.split(","))), "imports")
    names = [side+str(c) for side in ("lo", "hi") for c in range(3)]
    parts = ["if op == 81 { let n_pix = input.u32_word()? as usize; let ch = input.word()? as usize;"]
    parts.extend(f"let {name} = input.word()?;" for name in names)
    parts.extend(["if n_pix == 0 || n_pix > 67108864 || (ch != 1 && ch != 3) { return None; }",
                  "if "+" || ".join(n+" > 255" for n in names)+" { return None; }",
                  "read_into_u8(input, &mut scratch.src, n_pix * ch)?;",
                  "ensure_u8(&mut scratch.dst, n_pix)?;",
                  "if scratch.src.len() != n_pix * ch || scratch.dst.len() != n_pix { return None; }",
                  "in_range_u8( scratch.src.as_slice(), n_pix, ch,",
                  ", ".join(n+" as u8" for n in names)+", scratch.dst.as_mut_slice(), );",
                  "let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; }; return Some(()); }"])
    require(selected(src, 81) == " ".join(parts), "bounds order")
    require(selected(src, 82) == norm("""if op == 82 {
        let n = input.u32_word()? as usize;
        if n == 0 || n > 201326592 { return None; }
        let mut table: Vec<u8> = Vec::with_capacity(256);
        read_into_u8(input, &mut table, 256)?;
        read_into_u8(input, &mut scratch.src, n)?;
        ensure_u8(&mut scratch.dst, n)?;
        if table.len() != 256 || scratch.src.len() != n || scratch.dst.len() != n { return None; }
        lut_u8(scratch.src.as_slice(), n, table.as_slice(), scratch.dst.as_mut_slice());
        let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; };
        return Some(());
    }"""), "shared table")
    require(selected(src, 193) == norm("""if op == 193 {
        let n = input.u32_word()? as usize;
        if n > 67108864 { return None; }
        let lut3 = input.read_bytes(768)?;
        let src = input.read_bytes(n * 3)?;
        let mut dst = alloc_zeros_u8(n * 3)?;
        if lut3.len() != 768 || src.len() != n * 3 || dst.len() != n * 3 { return None; }
        lut_u8_3ch(src.as_slice(), lut3.as_slice(), n, dst.as_mut_slice());
        let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        return Some(());
    }"""), "planar table")


def semantics(spec, vision):
    spec, vision = norm(spec), norm(vision)
    require("ElemSpec dst n f = (i : ℕ) → i < n → get_or dst i 0 ≡ f i" in spec, "pointwise")
    require("lut_spec src table i = get_or table (get_or src i 0) 0" in spec, "index")
    require("ensures { (length dst.new ≡ n) × specs.ElemSpec dst.new n (specs.lut_spec src.now table.now) }"
            in vision.split("pub fn lut_u8(")[1].split(" { let mut")[0], "lut theorem")
    require("ensures { (length dst.new ≡ n * 3) × specs.Lut3Ch dst.new src.now lut3.now n }"
            in vision.split("pub fn lut_u8_3ch(")[1].split(" { let mut")[0], "lut3 theorem")
    require("ensures { (length dst.new ≡ n_pix) × specs.ElemSpec dst.new n_pix "
            "(specs.in_range_pix src.now ch lo0 lo1 lo2 hi0 hi1 hi2) }"
            in vision.split("pub fn in_range_u8(")[1].split(" { let mut")[0], "range theorem")
    clauses = []
    for c in range(3):
        i = "(3 * i)" if c == 0 else f"(3 * i + {c})"
        # Channel c reads table c, i.e. the byte at offset 256*c plus the sample.
        address = "(" + (f"{256*c} + " if c else "") + f"get_or src {i} 0)"
        clauses.append(f"(get_or dst {i} 0 ≡ get_or lut3 {address} 0)")
        for value in range(256):
            offset = 256*c+value
            require(divmod(offset, 256) == (c, value) and offset < 768, "table address")
    require("Lut3Ch dst src lut3 n = (i : ℕ) → i < n → "+" × ".join(clauses) in spec, "lookup")
    def predicate(ch):
        tests = []
        for c in range(ch):
            i = "i" if ch == 1 else "(i * 3)" if c == 0 else f"(i * 3 + {c})"
            tests.append(f"leb lo{c} (get_or src {i} 0) && leb (get_or src {i} 0) hi{c}")
        return "(cond ("+" && ".join(tests)+") 255 0)"
    require("in_range_pix src ch lo0 lo1 lo2 hi0 hi1 hi2 i = cond (eqb ch 1) "
            +predicate(1)+" "+predicate(3) in spec, "closed interval")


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
    prove_stream(extra, cli, (6, 8, 20, 22))
    for check, src, old, new, why in [
        (wrappers, py, "np.ascontiguousarray(tbl_arr.T)", "tbl_arr", "lut"),
        (wrappers, py, "81, n_pix, ch, lo0, lo1", "81, n_pix, ch, lo1, lo0", "in_range"),
        (handlers, cli, "let lut3 = input.read_bytes(768)?;", "let lut3 = input.read_bytes(256)?;", "planar table"),
        (lambda s: semantics(s, vision), spec, "512 + get_or src (3 * i + 2)", "256 + get_or src (3 * i + 2)", "lookup"),
        (lambda s: semantics(s, vision), spec, "leb lo2 (get_or src (i * 3 + 2)", "ltb lo2 (get_or src (i * 3 + 2)", "closed interval"),
    ]:
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == why, "wrong mutation failure")
        else:
            raise ValueError("undetected "+why)
    digest = hashlib.sha256(shared.encode("ascii"))
    for path in [*paths, Path(__file__), HERE/"lookup-contract.md", HERE/"lookup_linux.py",
                 ROOT/"python/test_v07_hardening.py"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
