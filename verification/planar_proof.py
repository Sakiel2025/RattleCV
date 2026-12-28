"""Join four 3x3 neighbourhood kernels to their public planar operators."""
import ast
import hashlib
import re
from pathlib import Path
from array_proof import HERE, ROOT, norm, require, selected, prove_stream
import hdr_proof

CONTROLS = {"box_blur_3x3": ["wrong_box_blur"], "sobel_mag_3x3": ["wrong_sobel"],
            "erode_3x3": ["wrong_erode", "wrong_erode_simd"],
            "dilate_3x3": ["wrong_dilate", "wrong_dilate_simd"]}
SPECS = {"box_blur_3x3": "vision/specs/Lib.antt::box_blur_3x3",
         "sobel_mag_3x3": "vision/specs/Lib.antt::sobel_mag_3x3",
         "erode_3x3": "vision/specs/Lib.antt::erode_3x3", "dilate_3x3": "vision/specs/Lib.antt::dilate_3x3"}
# One frame per plane: u16 opcode, u16 width, u16 height, then the plane bytes.
PLANAR_OPS = {"sobel_mag_3x3": 27, "erode_3x3": 23, "dilate_3x3": 24}
ROUTE16 = """if op == 16 {
        let w = input.word()? as usize; let h = input.word()? as usize;
        if w < 3 || h < 3 || w > 8192 || h > 8192 { return None; }
        let src = input.read_bytes(w * h)?;
        let mut dst = alloc_zeros_u8(w * h)?;
        if src.len() != w * h || dst.len() != w * h { return None; }
        box_blur_3x3_image(src.as_slice(), w, h, dst.as_mut_slice());
        let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        return Some(());
    }"""
ROUTE27 = """if op == 27 {
        let w = input.word()? as usize; let h = input.word()? as usize;
        if w == 0 || h == 0 || w > 8192 || h > 8192 { return None; }
        let src = input.read_bytes(w * h)?;
        let mut dst = alloc_zeros_u8(w * h)?;
        if src.len() != w * h || dst.len() != w * h { return None; }
        sobel_mag_3x3_gray(src.as_slice(), w, h, dst.as_mut_slice());
        let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        return Some(());
    }"""
ROUTE_MORPH = """if op == 22 || op == 23 || op == 24 {
        let w = input.word()? as usize; let h = input.word()? as usize;
        if w == 0 || h == 0 || w > 8192 || h > 8192 { return None; }
        let src = input.read_bytes(w * h)?;
        let mut dst = alloc_zeros_u8(w * h)?;
        if src.len() != w * h || dst.len() != w * h { return None; }
        if op == 22 { gaussian_blur_3x3_gray(src.as_slice(), w, h, dst.as_mut_slice()); }
        else if op == 23 { erode_3x3_simd_gray(src.as_slice(), w, h, dst.as_mut_slice()); }
        else { dilate_3x3_simd_gray(src.as_slice(), w, h, dst.as_mut_slice()); }
        let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        return Some(());
    }"""
ROUTE47 = """if op == 47 {
        let w = input.word()? as usize; let h = input.word()? as usize; let mode = input.word()?;
        if w == 0 || h == 0 || w > 8192 || h > 8192 || mode > 2 { return None; }
        read_into_u8(input, &mut scratch.src, 3 * w * h)?;
        ensure_u8(&mut scratch.dst, 3 * w * h)?;
        if scratch.src.len() != 3 * w * h || scratch.dst.len() != 3 * w * h { return None; }
        if mode == 0 { gaussian_blur_3x3_hwc3(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
        else if mode == 1 { erode_3x3_hwc3(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
        else { dilate_3x3_hwc3(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
        let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; };
        return Some(());
    }"""
SHM_MORPH = """if inner == 22 || inner == 52 || inner == 27 || inner == 23 || inner == 24 {
            let w = input.word()? as usize;
            let h = input.word()? as usize;
            if w == 0 || h == 0 || w > 8192 || h > 8192 { return None; }
            shm_read_into(shm_fd, in_off, &mut scratch.src, w * h)?;
            ensure_u8(&mut scratch.dst, w * h)?;
            if scratch.src.len() != w * h || scratch.dst.len() != w * h { return None; }
            if inner == 22 { gaussian_blur_3x3_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
            else if inner == 52 { median_blur_3x3_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
            else if inner == 27 { sobel_mag_3x3_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
            else if inner == 23 { erode_3x3_simd_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
            else { dilate_3x3_simd_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice()); }
            shm_write_all(shm_fd, out_off, scratch.dst.as_slice())?;
            return write_u16(0);
        }"""
WRAPPERS = {
    "_check_u8_hw_or_hwc": """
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
""",
    "_planar_op": """
def _planar_op(image, op, worker):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if worker is not None and src.ndim == 2:
        src_c = np.ascontiguousarray(src)
        out = np.empty((sh, sw), dtype=np.uint8)
        if op in (22, 23, 24, 27, 52) and getattr(worker, "can_use_shm", None) and worker.can_use_shm(src_c.nbytes, out.nbytes):
            worker.exchange_shm_into(op, struct.pack("<2H", sw, sh), src_c, out)
            return out
        worker.exchange_hdr_into(struct.pack("<3H", op, sw, sh), src_c, out)
        return out
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<3H", op, sw, sh)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
""",
    "box_blur_3x3": """
def box_blur_3x3(image, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image, min_side=3)
    planes = src[None] if src.ndim == 2 else np.moveaxis(src, 2, 0)
    header = struct.pack("<3H", 16, sw, sh)
    payload = b"".join(header + plane.tobytes() for plane in planes)
    out_planes = np.empty((len(planes), sh, sw), dtype=np.uint8)
    _exec(payload, out_planes, worker)
    return out_planes[0] if src.ndim == 2 else np.ascontiguousarray(np.moveaxis(out_planes, 0, 2))
""",
    "sobel_mag_3x3": """
def sobel_mag_3x3(image, *, worker=None):
    return _planar_op(image, 27, worker)
""",
    "erode_3x3": """
def erode_3x3(image, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<4H", 47, sw, sh, 1)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    return _planar_op(image, 23, worker)
""",
    "dilate_3x3": """
def dilate_3x3(image, *, worker=None):
    np = _import_numpy()
    src, sw, sh = _check_u8_hw_or_hwc(np, image)
    if src.ndim == 3 and src.shape[2] == 3:
        src_c = np.ascontiguousarray(src)
        header = struct.pack("<4H", 47, sw, sh, 2)
        out = np.empty((sh, sw, 3), dtype=np.uint8)
        if worker is not None:
            worker.exchange_hdr_into(header, src_c, out)
            return out
        return _exec(header + src_c.tobytes(), out, None)
    return _planar_op(image, 24, worker)
""",
}
CLAMPS = """abbrev pub clamp_dec : ℕ → ℕ
clamp_dec i = cond (ltb 0 i) (i - 1) 0

abbrev pub clamp_inc : ℕ → ℕ → ℕ
clamp_inc i n = cond (ltb (i + 1) n) (i + 1) (n - 1)"""
PIXELS = """abbrev pub Pixels : List ℕ → ℕ → ℕ → (ℕ → ℕ → ℕ) → Type 0
Pixels dst w n sample =
    (x y : ℕ) → x < w → y * w + x < n → get_or dst (y * w + x) 0 ≡ sample x y"""
HWC3VAL = """abbrev pub PixelsHwc3Val : List ℕ → ℕ → ℕ → (ℕ → ℕ → ℕ → ℕ) → Type 0
PixelsHwc3Val dst w n f =
    (a b : ℕ) → a < w → b * w + a < n →
        (get_or dst ((b * w + a) * 3) 0 ≡ f a b 0)
        × (get_or dst ((b * w + a) * 3 + 1) 0 ≡ f a b 1)
        × (get_or dst ((b * w + a) * 3 + 2) 0 ≡ f a b 2)"""
WINDOW = """let ym = clamp_dec y in
    let yp = clamp_inc y h in
    let xm = clamp_dec x in
    let xp = clamp_inc x w in
    let r0 = ym * w in
    let r1 = y * w in
    let r2 = yp * w in
"""
SPECS_TEXT = {
    "box_blur_3x3": """abbrev pub box3x3_inner : List ℕ → ℕ → ℕ → ℕ → ℕ
box3x3_inner src w x y =
    let r0 = (y - 1) * w in
    let r1 = y * w in
    let r2 = (y + 1) * w in
    (get_or src (r0 + x - 1) 0 + get_or src (r0 + x) 0 + get_or src (r0 + x + 1) 0
     + get_or src (r1 + x - 1) 0 + get_or src (r1 + x) 0 + get_or src (r1 + x + 1) 0
     + get_or src (r2 + x - 1) 0 + get_or src (r2 + x) 0 + get_or src (r2 + x + 1) 0) / 9

abbrev pub box_blur_3x3 : List ℕ → ℕ → ℕ → ℕ → ℕ → ℕ
box_blur_3x3 src w h x y =
    let inner = ltb 0 y && ltb (y + 1) h && ltb 0 x && ltb (x + 1) w in
    cond inner (box3x3_inner src w x y) (get_or src (y * w + x) 0)""",
    "sobel_mag_3x3": """abbrev pub abs_diff : ℕ → ℕ → ℕ
abs_diff a b = cond (ltb b a) (a - b) (b - a)

abbrev pub sobel_mag_3x3 : List ℕ → ℕ → ℕ → ℕ → ℕ → ℕ
sobel_mag_3x3 src w h x y =
""" + WINDOW + """    let gx = abs_diff
        (get_or src (r0 + xp) 0 + 2 * get_or src (r1 + xp) 0 + get_or src (r2 + xp) 0)
        (get_or src (r0 + xm) 0 + 2 * get_or src (r1 + xm) 0 + get_or src (r2 + xm) 0) in
    let gy = abs_diff
        (get_or src (r2 + xm) 0 + 2 * get_or src (r2 + x) 0 + get_or src (r2 + xp) 0)
        (get_or src (r0 + xm) 0 + 2 * get_or src (r0 + x) 0 + get_or src (r0 + xp) 0) in
    min (gx + gy) 255""",
    "erode_3x3": """abbrev pub erode_3x3 : List ℕ → ℕ → ℕ → ℕ → ℕ → ℕ
erode_3x3 src w h x y =
""" + WINDOW + """    let m0 = min (min (get_or src (r0 + xm) 0) (get_or src (r0 + x) 0)) (get_or src (r0 + xp) 0) in
    let m1 = min (min (get_or src (r1 + xm) 0) (get_or src (r1 + x) 0)) (get_or src (r1 + xp) 0) in
    let m2 = min (min (get_or src (r2 + xm) 0) (get_or src (r2 + x) 0)) (get_or src (r2 + xp) 0) in
    min (min m0 m1) m2""",
    "dilate_3x3": """abbrev pub dilate_3x3 : List ℕ → ℕ → ℕ → ℕ → ℕ → ℕ
dilate_3x3 src w h x y =
""" + WINDOW + """    let m0 = max (max (get_or src (r0 + xm) 0) (get_or src (r0 + x) 0)) (get_or src (r0 + xp) 0) in
    let m1 = max (max (get_or src (r1 + xm) 0) (get_or src (r1 + x) 0)) (get_or src (r1 + xp) 0) in
    let m2 = max (max (get_or src (r2 + xm) 0) (get_or src (r2 + x) 0)) (get_or src (r2 + xp) 0) in
    max (max m0 m1) m2""",
}
HWC3_SPECS = {"erode_3x3_hwc3": "min", "dilate_3x3_hwc3": "max"}
THEOREMS = {
    "box_blur_3x3_image": """pub fn box_blur_3x3_image(src: &[u8], w: usize, h: usize, dst: &mut [u8])
    requires {
        (3 ≤ w) × (3 ≤ h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ w * h)
        × (length dst.old ≡ w * h)
    }
    ensures {
        (length dst.new ≡ w * h)
        × specs.Pixels dst.new w (w * h) (specs.box_blur_3x3 src.now w h)
    }""",
    "sobel_mag_3x3_gray": """pub fn sobel_mag_3x3_gray(src: &[u8], w: usize, h: usize, dst: &mut [u8])
    requires {
        (0 < w) × (0 < h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ w * h)
        × (length dst.old ≡ w * h)
    }
    ensures {
        (length dst.new ≡ w * h)
        × specs.Pixels dst.new w (w * h) (specs.sobel_mag_3x3 src.now w h)
    }""",
    "erode_3x3_simd_gray": """pub fn erode_3x3_simd_gray(src: &[u8], w: usize, h: usize, dst: &mut [u8])
    requires {
        (0 < w) × (0 < h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ w * h) × (length dst.old ≡ w * h)
    }
    ensures {
        (length dst.new ≡ w * h)
        × specs.Pixels dst.new w (w * h) (specs.erode_3x3 src.now w h)
    }""",
    "dilate_3x3_simd_gray": """pub fn dilate_3x3_simd_gray(src: &[u8], w: usize, h: usize, dst: &mut [u8])
    requires {
        (0 < w) × (0 < h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ w * h) × (length dst.old ≡ w * h)
    }
    ensures {
        (length dst.new ≡ w * h)
        × specs.Pixels dst.new w (w * h) (specs.dilate_3x3 src.now w h)
    }""",
}
HWC3_THEOREMS = {
    "erode_3x3_hwc3": """pub fn erode_3x3_hwc3(src: &[u8], w: usize, h: usize, dst: &mut [u8])
    requires {
        (0 < w) × (0 < h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ 3 * w * h) × (length dst.old ≡ 3 * w * h)
    }
    ensures {
        (length dst.new ≡ 3 * w * h)
        × specs.PixelsHwc3Val dst.new w (w * h) (specs.erode_3x3_hwc3 src.now w h)
    }""",
    "dilate_3x3_hwc3": """pub fn dilate_3x3_hwc3(src: &[u8], w: usize, h: usize, dst: &mut [u8])
    requires {
        (0 < w) × (0 < h) × (w ≤ 8192) × (h ≤ 8192)
        × (length src.now ≡ 3 * w * h) × (length dst.old ≡ 3 * w * h)
    }
    ensures {
        (length dst.new ≡ 3 * w * h)
        × specs.PixelsHwc3Val dst.new w (w * h) (specs.dilate_3x3_hwc3 src.now w h)
    }""",
}


def wrappers(py):
    tree = ast.parse(py)
    for name, text in WRAPPERS.items():
        ref = ast.parse(text).body[0]
        fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        if ast.get_docstring(fn):
            ref.body.insert(0, fn.body[0])
        require(ast.dump(fn) == ast.dump(ref), name)


def v05(cli, op):
    """The route of op inside handle_v05, as one normalized block."""
    signature = "(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {"
    body = cli.split("fn handle_v05"+signature)[1]
    depth, chosen = 0, []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if depth == 0:
            require(re.fullmatch(r"if op (?:==|>=) [0-9]+(?: \|\| op == [0-9]+)* \{", line), "guard")
            if any(op == int(v) if rel == "==" else op >= int(v)
                   for rel, v in re.findall(r"op (==|>=) (\d+)", line)):
                chosen.append(line)
        elif chosen:
            chosen.append(line)
        depth += line.count("{") - line.count("}")
        if chosen and depth == 0:
            return norm(" ".join(chosen))
    raise ValueError("missing route")


def routes(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    need = {"box_blur_3x3_image", "sobel_mag_3x3_gray", "erode_3x3_simd_gray", "dilate_3x3_simd_gray",
            "erode_3x3_hwc3", "dilate_3x3_hwc3"}
    require(need <= set(map(str.strip, imports.split(","))), "imports")
    require(selected(cli, 16) == norm(ROUTE16), "op16")
    require(selected(cli, 27) == norm(ROUTE27), "op27")
    for op in (22, 23, 24):
        require(selected(cli, op) == norm(ROUTE_MORPH), "op22-24")
    require(v05(cli, 47) == norm(ROUTE47), "op47")
    block = selected(cli, 90)
    require(block.count(norm(SHM_MORPH)) == 1, "shared memory route")


def clamp(i, n):
    return max(0, min(i, n-1))


def window(src, w, h, x, y, get):
    """The nine samples of the clamped 3x3 window in the order of the spec text."""
    ym, yp, xm, xp = clamp(y-1, h), clamp(y+1, h), clamp(x-1, w), clamp(x+1, w)
    r0, r1, r2 = ym*w, y*w, yp*w
    return [get(r0+xm), get(r0+x), get(r0+xp), get(r1+xm), get(r1+x), get(r1+xp),
            get(r2+xm), get(r2+x), get(r2+xp)]


def brute(src, w, h, x, y, get):
    """The same samples from the definition of BORDER_REPLICATE: clamp each offset."""
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = clamp(y+dy, h), clamp(x+dx, w)
            out.append(get(yy*w+xx))
    return out


def semantics(spec, vision):
    raw = spec
    spec, vision = norm(spec), norm(vision)
    for label, text in (("clamps", CLAMPS), ("pixels", PIXELS), ("hwc3 pixels", HWC3VAL), *SPECS_TEXT.items()):
        require(norm(text) in spec, label)
    for label, text in (*THEOREMS.items(), *HWC3_THEOREMS.items()):
        require(norm(text) in vision, label)
    # Channel c of an HWC3 formula reads byte ((row + column) * 3 + c) in the
    # same nine positions as the gray formula and combines them alike.
    for name, op in HWC3_SPECS.items():
        head = f"abbrev pub {name} : List ℕ → ℕ → ℕ → ℕ → ℕ → ℕ → ℕ\n{name} src w h x y c =\n"
        require(raw.count(head) == 1, name)
        body = raw[raw.index(head)+len(head):].split("\n\n")[0]
        lines = [WINDOW.rstrip("\n")]
        for r, m in (("r0", "m0"), ("r1", "m1"), ("r2", "m2")):
            a, b, c = (f"(get_or src (({r} + {k}) * 3 + c) 0)" for k in ("xm", "x", "xp"))
            lines.append(f"    let {m} = {op} ({op} {a} {b}) {c} in")
        lines.append(f"    {op} ({op} m0 m1) m2")
        require(norm(body) == norm("\n".join(lines)), name)

    # Transcriptions of the pinned formulas, compared with the definition of
    # BORDER_REPLICATE as a window of clamped offsets on small images.
    def formula(name, s, get, w, h, x, y):
        if name == "erode_3x3":
            return min(min(s[0], s[1], s[2]), min(s[3], s[4], s[5]), min(s[6], s[7], s[8]))
        if name == "dilate_3x3":
            return max(max(s[0], s[1], s[2]), max(s[3], s[4], s[5]), max(s[6], s[7], s[8]))
        if name == "sobel_mag_3x3":
            gx = abs((s[2] + 2*s[5] + s[8]) - (s[0] + 2*s[3] + s[6]))
            gy = abs((s[6] + 2*s[7] + s[8]) - (s[0] + 2*s[1] + s[2]))
            return min(gx + gy, 255)
        inner = 0 < y and y + 1 < h and 0 < x and x + 1 < w
        return sum(s)//9 if inner else get(y*w + x)

    def definition(name, s, get, w, h, x, y):
        # brute() lists the window row by row: a b c / d e f / g h i.
        if name == "erode_3x3":
            return min(s)
        if name == "dilate_3x3":
            return max(s)
        if name == "sobel_mag_3x3":
            gx = abs((s[2] + 2*s[5] + s[8]) - (s[0] + 2*s[3] + s[6]))
            gy = abs((s[6] + 2*s[7] + s[8]) - (s[0] + 2*s[1] + s[2]))
            return min(gx + gy, 255)
        return get(y*w + x) if (x in (0, w-1) or y in (0, h-1)) else sum(s)//9

    pattern = [(37*i*i + 11*i + 250) % 256 for i in range(200)]
    for w, h in ((1, 1), (1, 4), (4, 1), (3, 3), (2, 5), (5, 4), (8, 8)):
        n = w*h
        for shift in (0, 1, 17):
            src = pattern[shift:shift+n]
            for name in ("erode_3x3", "dilate_3x3", "sobel_mag_3x3", "box_blur_3x3"):
                if name == "box_blur_3x3" and (w < 3 or h < 3):
                    continue
                for y in range(h):
                    for x in range(w):
                        get = lambda i, src=src: src[i]
                        a = formula(name, window(src, w, h, x, y, get), get, w, h, x, y)
                        b = definition(name, brute(src, w, h, x, y, get), get, w, h, x, y)
                        require(a == b and 0 <= a <= 255, "window "+name)
    for w, h in ((1, 1), (1, 3), (3, 2), (4, 4)):
        n = w*h
        for shift in (0, 53):
            src = pattern[shift:shift+3*n]
            for name, op in HWC3_SPECS.items():
                gray = "erode_3x3" if op == "min" else "dilate_3x3"
                combine = min if op == "min" else max
                for c in range(3):
                    plane = lambda i, src=src, c=c: src[i*3+c]
                    for y in range(h):
                        for x in range(w):
                            a = formula(gray, window(src, w, h, x, y, plane), plane, w, h, x, y)
                            b = combine(brute(src, w, h, x, y, plane))
                            require(a == b and 0 <= a <= 255, "window "+name)
    # Plane p of an HxWxC image in C order holds byte (y*W+x)*C+p at index
    # y*W+x. The frames are sent in plane order and the replies fill one
    # contiguous buffer, so reply byte p*H*W + y*W + x is result byte (y*W+x)*C+p.
    for h, w, ch in ((1, 1, 1), (1, 1, 3), (2, 5, 4), (3, 2, 3), (4, 4, 2)):
        for p in range(ch):
            for i in range(h*w):
                y, x = divmod(i, w)
                require((y*w + x)*ch + p == i*ch + p and p*h*w + i == (p*h + y)*w + x, "plane layout")
    require(8192**2 == 67108864 and 8192*8192*3 == 201326592 < 2**32-12, "sizes")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc, _extra
    import native_worker
    for name in CONTROLS:
        require(getattr(cv, name) is getattr(_imgproc, name) and cv.__all__.count(name) == 1, name)
    require(_imgproc._run is _extra._run and cv.ExtraWorker is native_worker.ExtraWorker, "Python binding")
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt", "native/bridge.c",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py",
                              "python/native_worker.py")]
    py, cli, bridge, spec, vision, extra, worker = [p.read_text(encoding="utf8") for p in paths]
    wrappers(py)
    routes(cli)
    semantics(spec, vision)
    # One request holds one frame per plane; each frame is the six-byte
    # header followed by the plane bytes. Check every plane count with
    # small planes, with and without the terminating zero opcode.
    prove_stream(extra, cli, tuple(sorted({p*(6+n)+z for p in range(1, 5) for n in (1, 4, 9, 16) for z in (0, 2)})))
    hdr_proof.verify(bridge, worker, cli)
    for check, src, old, new, why in [
        (wrappers, py, 'worker.exchange_hdr_into(struct.pack("<3H", op, sw, sh), src_c, out)',
         'worker.exchange_hdr_into(struct.pack("<3H", op, sh, sw), src_c, out)', "_planar_op"),
        (wrappers, py, 'worker.exchange_shm_into(op, struct.pack("<2H", sw, sh), src_c, out)',
         'worker.exchange_shm_into(op, struct.pack("<2H", sh, sw), src_c, out)', "_planar_op"),
        (wrappers, py, "src, sw, sh = _check_u8_hw_or_hwc(np, image, min_side=3)",
         "src, sw, sh = _check_u8_hw_or_hwc(np, image, min_side=2)", "box_blur_3x3"),
        (wrappers, py, "return _planar_op(image, 27, worker)", "return _planar_op(image, 23, worker)", "sobel_mag_3x3"),
        (wrappers, py, 'struct.pack("<4H", 47, sw, sh, 1)', 'struct.pack("<4H", 47, sw, sh, 2)', "erode_3x3"),
        (wrappers, py, "return _planar_op(image, 24, worker)", "return _planar_op(image, 23, worker)", "dilate_3x3"),
        (routes, cli, "box_blur_3x3_image(src.as_slice(), w, h, dst.as_mut_slice());",
         "sobel_mag_3x3_gray(src.as_slice(), w, h, dst.as_mut_slice());", "op16"),
        (routes, cli, "sobel_mag_3x3_gray(src.as_slice(), w, h, dst.as_mut_slice());\n        let Ok(()) = io::write_all(1, dst.as_slice())",
         "erode_3x3_simd_gray(src.as_slice(), w, h, dst.as_mut_slice());\n        let Ok(()) = io::write_all(1, dst.as_slice())", "op27"),
        (routes, cli, "erode_3x3_simd_gray(src.as_slice(), w, h, dst.as_mut_slice());",
         "dilate_3x3_simd_gray(src.as_slice(), w, h, dst.as_mut_slice());", "op22-24"),
        (routes, cli, "erode_3x3_hwc3(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice());",
         "dilate_3x3_hwc3(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice());", "op47"),
        (routes, cli, "sobel_mag_3x3_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice());",
         "erode_3x3_simd_gray(scratch.src.as_slice(), w, h, scratch.dst.as_mut_slice());", "shared memory route"),
        (lambda s: semantics(s, vision), spec, "+ get_or src (r2 + x + 1) 0) / 9", "+ get_or src (r2 + x + 1) 0) / 8",
         "box_blur_3x3"),
        (lambda s: semantics(s, vision), spec, "    min (gx + gy) 255", "    min (gx + gy) 254", "sobel_mag_3x3"),
        (lambda s: semantics(s, vision), spec, "    min (min m0 m1) m2\n\nabbrev pub dilate_3x3",
         "    min (min m0 m1) 0\n\nabbrev pub dilate_3x3", "erode_3x3"),
        (lambda s: semantics(s, vision), spec, "    max (max m0 m1) m2\n\nabbrev pub abs_diff",
         "    max (max m0 m1) 255\n\nabbrev pub abs_diff", "dilate_3x3"),
        (lambda v: semantics(spec, v), vision, "× specs.Pixels dst.new w (w * h) (specs.box_blur_3x3 src.now w h)",
         "× specs.Pixels dst.new w (w * h) (specs.box_blur_3x3 src.old)", "box_blur_3x3_image"),
    ]:
        require(old in src, "absent mutation "+why)
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == why, "wrong mutation failure")
        else:
            raise ValueError("undetected "+why)
    digest = hashlib.sha256(shared.encode("ascii"))
    for path in [*paths, Path(__file__), HERE/"hdr_proof.py", HERE/"planar-contract.md",
                 HERE/"planar_linux.py", ROOT/"python/test_v07_hardening.py"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
