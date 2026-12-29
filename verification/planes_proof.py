"""Shape, plane and byte-layout derivations for four image operators."""
import ast
import hashlib
from pathlib import Path
import re
from array_proof import ROOT, HERE, selected, norm, require, prove_stream
from planar_proof import v05

CONTROLS = {"rotate": ["wrong_rot90_cw"], "flip": ["wrong_flip_h"],
            "threshold_binary": ["wrong_thresh_simd"], "crop_roi": ["wrong_crop_roi"]}
SPECS = {key: "vision/specs/Lib.antt::"+value for key, value in
         [("rotate", "PixelsHwc3"), ("flip", "PixelsHwc3"),
          ("threshold_binary", "thresh_bin"), ("crop_roi", "roi_byte")]}
LAYOUT16 = """
if src.ndim not in (2,3) or (src.ndim==3 and src.shape[2] not in (1,3,4)):
    raise ValueError("expected HW or HWC with channels in (1, 3, 4)")
sh,sw=src.shape[:2]
if not (1<=sw<=8192 and 1<=sh<=8192):
    raise ValueError("dimensions must be in [1, 8192]")
"""
PLANES = "planes=src[None] if src.ndim==2 else np.moveaxis(src,2,0)"
RESTORE = "out_planes[0] if src.ndim==2 else np.ascontiguousarray(np.moveaxis(out_planes,0,2))"
OUTPUT = "out_planes=np.empty((len(planes),sh,sw), dtype=np.uint8)"
SHAPE = "dw,dh=(sw,sh) if code==1 else (sh,sw)"


def statements(code):
    return [ast.dump(x) for x in ast.parse(code).body]


def wrappers(py):
    functions = {f.name: f for f in ast.parse(py).body if isinstance(f, ast.FunctionDef)}
    for name, signature in [("flip", "image, flip_code=1, *, worker=None"),
                            ("rotate", "image, rotate_code, *, worker=None"),
                            ("threshold_binary", "image, thresh, maxval=255, *, worker=None")]:
        f = functions[name]
        require(not f.decorator_list and ast.get_docstring(f) and ast.unparse(f.args) == signature, name)
        rot = name == "rotate"
        thresh = name == "threshold_binary"
        dim = "dh,dw" if rot else "sh,sw"
        pre = "np=_import_numpy()\n"
        if not thresh:
            var = "rotate_code" if rot else "flip_code"
            pre += f"""if isinstance({var}, (bool,np.bool_)):
    raise TypeError("{var} must be an integer")
"""
            pre += ("""code=operator.index(rotate_code)
if code not in (0,1,2):
    raise ValueError("rotate_code must be 0 (90 CW), 1 (180), or 2 (90 CCW)")
""" if rot else """flip_code=operator.index(flip_code)
if flip_code<0:
    return rotate(image,ROTATE_180,worker=worker)
""")
        pre += "src=np.asarray(image)"
        i = 1+len(statements(pre))
        require([ast.dump(x) for x in f.body[1:i]] == statements(pre), name)
        branch = f.body[i]
        require(isinstance(branch, ast.If) and ast.unparse(branch.test) == "src.dtype == np.uint16"
                and not branch.orelse, name)
        check = """if any(isinstance(x,(bool,np.bool_)) for x in (thresh,maxval)):
    raise TypeError("thresh and maxval must be integers")
thresh,maxval=operator.index(thresh),operator.index(maxval)
if not (0<=thresh<=255 and 0<=maxval<=255):
    raise ValueError("thresh and maxval must be in [0, 255]")
"""
        u16 = [LAYOUT16]
        if rot:
            u16 += [SHAPE]
        if thresh:
            u16 += [check.replace("255", "65535").replace('65535]"', '65535] for uint16"')]
        else:
            u16 += ["sub=4+code" if rot else "sub=2 if flip_code>0 else 3"]
        u16 += [PLANES, 'header=struct.pack("<5H",41,sw,sh,thresh,maxval)' if thresh else
                'header=struct.pack("<4H",60,sub,sw,sh)']
        v = "plane" if thresh else "p"
        u16 += [f'payload=b"".join(header+np.ascontiguousarray({v},dtype="<u2").tobytes() for {v} in planes)',
                f'out_planes=np.empty((len(planes),{dim}),dtype="<u2")', "_exec(payload,out_planes,worker)",
                "res="+RESTORE, "return res.astype(np.uint16,copy=False)"]
        require([ast.dump(x) for x in branch.body] == statements("\n".join(u16)), name+" u16")
        u8 = ["src,sw,sh=_check_u8_hw_or_hwc(np,image)"]
        if rot:
            u8 += [SHAPE]
        if thresh:
            u8 += [check, """if worker is not None and src.ndim==2:
    src_c=np.ascontiguousarray(src)
    out=np.empty((sh,sw),dtype=np.uint8)
    if getattr(worker,"can_use_shm",None) and worker.can_use_shm(src_c.nbytes,out.nbytes):
        worker.exchange_shm_into(15,struct.pack("<4H",sw,sh,thresh,maxval),src_c,out)
        return out
    worker.exchange_hdr_into(struct.pack("<5H",15,sw,sh,thresh,maxval),src_c,out)
    return out"""]
            header = '"<5H",15,sw,sh,thresh,maxval'
        else:
            mode = "46,sw,sh,code" if rot else "45,sw,sh,0 if flip_code>0 else 1"
            u8 += [f"""if src.ndim==3 and src.shape[2]==3:
    src_c=np.ascontiguousarray(src)
    header=struct.pack("<4H",{mode})
    out=np.empty(({dim},3),dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header,src_c,out)
        return out
    return _exec(header+src_c.tobytes(),out,None)"""]
            if not rot:
                u8 += ["op=13 if flip_code>0 else 14"]
            header = '"<4H",25,sw,sh,code' if rot else '"<3H",op,sw,sh'
        u8 += [PLANES, "header=struct.pack("+header+")",
               'payload=b"".join(header+plane.tobytes() for plane in planes)',
               OUTPUT.replace("sh,sw", dim), "_exec(payload,out_planes,worker)", "return "+RESTORE]
        require([ast.dump(x) for x in f.body[i+1:]] == statements("\n".join(u8)), name+" u8")
    crop = functions["crop_roi"]
    expected = ast.parse("""
def crop_roi(image,x,y,width,height,*,stride=None,worker=None):
    np=_import_numpy()
    src=np.asarray(image)
    if src.dtype not in (np.uint8,np.uint16):
        raise TypeError("expected uint8 or uint16 image")
    if src.ndim==2:
        sh,sw=src.shape
        ch=1
    elif src.ndim==3 and src.shape[2] in (1,3,4):
        sh,sw,ch=src.shape
    else:
        raise ValueError("expected HW or HWC with channels in (1, 3, 4)")
    rx,ry,rw,rh=operator.index(x),operator.index(y),operator.index(width),operator.index(height)
    if not (1<=sw<=8192 and 1<=sh<=8192):
        raise ValueError("image dimensions must be in [1, 8192]")
    if rw<=0 or rh<=0 or rx<0 or ry<0 or rx+rw>sw or ry+rh>sh:
        raise ValueError("ROI out of image bounds")
    if stride is None:
        raw_src=np.ascontiguousarray(src)
        row_stride=sw*ch
    else:
        row_stride=operator.index(stride)
        if row_stride<sw*ch or row_stride>32768:
            raise ValueError("stride must be in [width * channels, 32768]")
        raw_src=np.ascontiguousarray(src).ravel()
        if raw_src.size<sh*row_stride:
            raise ValueError("buffer smaller than height * stride")
    out_shape=(rh,rw) if src.ndim==2 else (rh,rw,ch)
    if src.dtype==np.uint16:
        header=struct.pack("<10H",60,1,sw,sh,row_stride,ch,rx,ry,rw,rh)
        in_arr=np.ascontiguousarray(raw_src.ravel()[:sh*row_stride],dtype="<u2")
        out=np.empty(out_shape,dtype="<u2")
        if worker is not None:
            worker.exchange_hdr_into(header,in_arr,out)
        else:
            _exec(header+in_arr.tobytes(),out,None)
        return out.astype(np.uint16,copy=False)
    header=struct.pack("<9H",39,sw,sh,row_stride,ch,rx,ry,rw,rh)
    out=np.empty(out_shape,dtype=np.uint8)
    if worker is not None:
        worker.exchange_hdr_into(header,raw_src.ravel()[:sh*row_stride],out)
        return out
    return _exec(header+raw_src.ravel()[:sh*row_stride].tobytes(),out,None)
""").body[0]
    require(ast.get_docstring(crop), "crop doc")
    expected.body.insert(0, crop.body[0])
    require(ast.dump(expected) == ast.dump(crop), "crop")

OPS = ("flip_h", "flip_v", "rotate_90_cw", "rotate_180", "rotate_90_ccw")
READ_WH = "let w = input.word()? as usize; let h = input.word()? as usize;"
INVALID = "w == 0 || h == 0 || w > 8192 || h > 8192"
WRITE = "let Ok(()) = io::write_all(1, BUF.as_slice()) else { return None; }; return Some(()); }"


def choose(names, field, start, suffix, src, dst):
    parts = []
    for j, name in enumerate(names):
        guard = "" if j == len(names)-1 else f"if {field} == {start+j} "
        parts.append(guard+"{ "+name+"_"+suffix+f"({src}.as_slice(), w, h, {dst}.as_mut_slice()); }}")
    return " else ".join(parts)


def routes(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    required = {op+"_"+s for op in OPS for s in ("gray", "hwc3", "u16")}
    required.update(["ImageLayout", "copy_roi_u8", "copy_roi_u16", "threshold_binary_simd_u8",
                     "threshold_binary_u16"])
    require(required <= set(map(str.strip, imports.split(","))), "kernel imports")
    for code in (13, 14, 25, 45, 46):
        interleaved = code >= 45
        flip = code in (13, 14, 45)
        direct = code in (13, 14)
        order = OPS[:2] if flip else OPS[2:]
        lines = ["if op == 13 || op == 14 {" if direct else f"if op == {code} {{", READ_WH]
        if not direct:
            lines.append("let code = input.word()?;")
        lines.append("if "+INVALID+("" if direct else f" || code > {len(order)-1}")+" { return None; }")
        if interleaved:
            lines.append("""read_into_u8(input, &mut scratch.src, 3 * w * h)?;
                ensure_u8(&mut scratch.dst, 3 * w * h)?;
                if scratch.src.len() != 3 * w * h || scratch.dst.len() != 3 * w * h { return None; }""")
            buf = "scratch.dst"
            lines.append(choose(order, "code", 0, "hwc3", "scratch.src", buf))
        else:
            lines.append("""let src = input.read_bytes(w * h)?;
                let mut dst = alloc_zeros_u8(w * h)?;
                if src.len() != w * h || dst.len() != w * h { return None; }""")
            buf = "dst"
            lines.append(choose(order, "op" if direct else "code", 13 if direct else 0, "gray", "src", buf))
        lines.append(WRITE.replace("BUF", buf))
        require((v05 if interleaved else selected)(cli, code) == norm(" ".join(lines)), "route "+str(code))

    fields = " ".join(f"let {k} = input.word()? as usize;" for k in "w h stride ch rx ry rw rh".split())
    layout = fields+""" let layout = ImageLayout::try_new(w, h, stride, ch)?;
        if rw == 0 || rh == 0 || rx + rw > w || ry + rh > h { return None; }"""
    require(selected(cli, 39) == norm("if op == 39 { "+layout+"""
        let src = input.read_bytes(h * stride)?;
        let out_len = rh * (rw * ch);
        let mut dst = alloc_zeros_u8(out_len)?;
        if src.len() < h * stride || dst.len() != out_len { return None; }
        copy_roi_u8(src.as_slice(), &layout, rx, ry, rw, rh, dst.as_mut_slice());
        """+WRITE.replace("BUF", "dst")), "crop8")
    block = v05(cli, 60)
    prefix = "if op == 60 { let sub = input.word()?; if sub == 0 {"
    require(block.startswith(prefix), "subcode")
    # Skip exactly the balanced body of subcode zero.
    depth = 1
    for i in range(len(prefix), len(block)):
        depth += (block[i] == "{") - (block[i] == "}")
        if not depth:
            break
    tail = """ensure_u8(&mut scratch.dst, 2 * SIZE)?;
        for i in 0..SIZE {
            if i >= d16.len() || 2 * i + 1 >= scratch.dst.len() { return None; }
            let b = d16[i].to_le_bytes();
            scratch.dst[2 * i] = b[0]; scratch.dst[2 * i + 1] = b[1];
        } """+WRITE.replace("BUF", "scratch.dst")
    decode = """if 2 * i + 1 >= scratch.src.len() { return None; }
        s16.push(u16::from_le_bytes([scratch.src[2 * i], scratch.src[2 * i + 1]]));"""
    crop16 = "if sub == 1 { "+layout+"""
        let in_elems = h * stride;
        let out_elems = rh * (rw * ch);
        read_into_u8(input, &mut scratch.src, 2 * in_elems)?;
        let mut s16 = Vec::new();
        for i in 0..in_elems { """+decode+""" }
        let mut d16 = Vec::new();
        for _ in 0..out_elems { d16.push(0u16); }
        if s16.len() < in_elems || d16.len() != out_elems { return None; }
        copy_roi_u16(s16.as_slice(), &layout, rx, ry, rw, rh, d16.as_mut_slice());
        """+tail.replace("SIZE", "out_elems")
    perm16 = "if sub >= 2 && sub <= 6 { "+READ_WH+" if "+INVALID+""" { return None; }
        let n = w * h;
        read_into_u8(input, &mut scratch.src, 2 * n)?;
        let mut s16 = Vec::new();
        let mut d16 = Vec::new();
        for i in 0..n { """+decode+""" d16.push(0u16); }
        if s16.len() != n || d16.len() != n { return None; }
        """+choose(OPS, "sub", 2, "u16", "s16", "d16")+" "+tail.replace("SIZE", "n")
    require(block[i+1:].strip() == norm(crop16+" "+perm16+" return None; }"), "word routes")

    params = READ_WH+" let thresh = input.word()?; let maxval = input.word()?; if "+INVALID
    byte = params+" || thresh > 255 || maxval > 255 { return None; }"
    require(selected(cli, 15) == norm("if op == 15 { "+byte+"""
        let n = w * h;
        let src = input.read_bytes(n)?;
        let mut dst = alloc_zeros_u8(n)?;
        if src.len() != n || dst.len() != n { return None; }
        threshold_binary_simd_u8(src.as_slice(), n, thresh as u8, maxval as u8, dst.as_mut_slice());
        """+WRITE.replace("BUF", "dst")), "threshold8")
    require(selected(cli, 90).count(norm("if inner == 15 { "+byte+"""
        shm_read_into(shm_fd, in_off, &mut scratch.src, w * h)?;
        ensure_u8(&mut scratch.dst, w * h)?;
        if scratch.src.len() != w * h || scratch.dst.len() != w * h { return None; }
        threshold_binary_simd_u8(scratch.src.as_slice(), w * h, thresh as u8, maxval as u8, scratch.dst.as_mut_slice());
        shm_write_all(shm_fd, out_off, scratch.dst.as_slice())?;
        return write_u16(0);
    }""")) == 1, "threshold shm")
    require(selected(cli, 41) == norm("if op == 41 { "+params+""" { return None; }
        let n = w * h;
        let raw = input.read_bytes(2 * n)?;
        if raw.len() != 2 * n { return None; }
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for i in 0..n {
            if 2 * i + 1 >= raw.len() { return None; }
            src.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            dst.push(0u16);
        }
        if src.len() != n || dst.len() != n { return None; }
        threshold_binary_u16(src.as_slice(), n, thresh, maxval, dst.as_mut_slice());
        let mut out = Vec::new();
        for i in 0..n {
            if i >= dst.len() { return None; }
            let b = dst[i].to_le_bytes();
            out.push(b[0]); out.push(b[1]);
        }
        """+WRITE.replace("BUF", "out")), "threshold16")


def theorem(spec, vision):
    spec = norm(spec)
    require("Pixels dst w n sample = (x y : ℕ) → x < w → y * w + x < n → "
            "get_or dst (y * w + x) 0 ≡ sample x y" in spec, "pixels")
    require(norm("""PixelsHwc3 dst src dw n src_idx =
        (x y : ℕ) → x < dw → y * dw + x < n →
        let sb = (src_idx x y) * 3 in let db = (y * dw + x) * 3 in
        (get_or dst db 0 ≡ get_or src sb 0)
        × (get_or dst (db + 1) 0 ≡ get_or src (sb + 1) 0)
        × (get_or dst (db + 2) 0 ≡ get_or src (sb + 2) 0)""") in spec, "channel preservation")
    maps = [((0, 1), (True, False)), ((0, 1), (False, True)),
            ((1, 0), (False, True)), ((0, 1), (True, True)), ((1, 0), (True, False))]
    for i, (op, (axis, reverse)) in enumerate(zip(OPS, maps)):
        axes = "dx dy" if axis == (1, 0) else "x y"
        coords = axes.split()
        sx, sy = [f"({dim} - 1 - {coords[a]})" if rev else coords[a]
                  for dim, a, rev in zip(("w", "h"), axis, reverse)]
        term = f"{sy} * w + {sx}"
        dims = "w" if i == 0 else "w h"
        width = "h" if i in (2, 4) else "w"
        symbol = op.replace("rotate_", "rot")
        require(f"{symbol} src {dims} {axes} = get_or src ({term}) 0" in spec and
                f"{symbol}_idx {dims} {axes} = {term}" in spec, op+" map")
        for suffix in ("gray", "u16", "hwc3"):
            block = norm(vision.split(f"pub fn {op}_{suffix}(")[1].split("\n{")[0])
            pred = (f"PixelsHwc3 dst.new src.now {width} (w * h) (specs.{symbol}_idx {dims})"
                    if suffix == "hwc3" else f"Pixels dst.new {width} (w * h) (specs.{symbol} src.now {dims})")
            require(block.endswith("× specs."+pred+" }"), op+" theorem")
    require("thresh_bin src thresh maxval i = cond (ltb thresh (get_or src i 0)) maxval 0" in spec,
            "strict comparison")
    require("roi_byte src stride channels rx ry k y = get_or src ((ry + y) * stride + rx * channels + k) 0"
            in spec, "region offset")
    require(norm("""if width == 0 || height == 0 || width > 8192 || height > 8192 { return None; }
         if channels != 1 && channels != 3 && channels != 4 { return None; }
         if stride < width * channels || stride > 32768 { return None; }
         Some(ImageLayout { width, height, stride, channels })""") in norm(vision), "layout construction")
    for dtype, fn in [("u8", "simd_u8"), ("u16", "u16")]:
        require(norm(vision.split("pub fn threshold_binary_"+fn+"(")[1].split("\n{")[0]).endswith(
            "ensures { (length dst.new ≡ n) × specs.ElemSpec dst.new n (specs.thresh_bin src.now thresh maxval) }"),
            "threshold result")
        require(norm(vision.split("pub fn copy_roi_"+dtype+"(")[1].split("\n{")[0]).endswith(
            "× specs.Pixels dst.new (rw * layout.now.channels) (rh * (rw * layout.now.channels)) "
            "(specs.roi_byte src.now layout.now.stride layout.now.channels rx ry) }"), "crop result")
    # The five inverse maps permute axes then optionally reverse each axis.
    # For a reversed coordinate u, its slack L-1-u becomes the coordinate.
    # Checking both basis coefficients covers all nonnegative (u, slack).
    for axis, reverse in maps:
        for basis in range(4):
            dst = [(int(basis == 2*j), int(basis == 2*j+1)) for j in (0, 1)]
            src = [dst[k][::-1] if rev else dst[k] for k, rev in zip(axis, reverse)]
            require(all(min(p) >= 0 and sum(p) == sum(dst[axis[j]]) for j, p in enumerate(src)), "bounds")
            require([src[axis[j]][::-1] if reverse[axis[j]] else src[axis[j]] for j in (0, 1)] == dst,
                    "inverse")
    require(8192*4 == 32768 and 2*8192*32768+4*10 < 2**32, "layout size")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc
    for name in CONTROLS:
        require(getattr(cv, name) is getattr(_imgproc, name) and cv.__all__.count(name) == 1, name)
    require(_imgproc.ROTATE_180 == 1, "both axes")
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py")]
    py, cli, spec, vision, extra = [p.read_text(encoding="utf8") for p in paths]
    wrappers(py)
    routes(cli)
    theorem(spec, vision)
    prove_stream(extra, cli, (6, 8, 10, 12, 18, 20, 22))
    for check, src, old, new, reason in [
        (wrappers, py, "rotate(image, ROTATE_180, worker=worker)", "rotate(image, 0, worker=worker)", "flip"),
        (wrappers, py, "sub = 4 + code", "sub = 3 + code", "rotate u16"),
        (wrappers, py, "41, sw, sh, thresh, maxval", "41, sw, sh, maxval, thresh", "threshold_binary u16"),
        (wrappers, py, "39, sw, sh, row_stride, ch, rx, ry", "39, sw, sh, row_stride, ch, ry, rx", "crop"),
        (routes, cli, "flip_v_hwc3(scratch.src.as_slice()", "flip_h_hwc3(scratch.src.as_slice()", "route 45"),
        (routes, cli, "rotate_90_cw_u16(s16.as_slice()", "rotate_90_ccw_u16(s16.as_slice()", "word routes"),
        (lambda s: theorem(s, vision), spec, "ltb thresh (get_or src i 0)", "leb thresh (get_or src i 0)", "strict comparison"),
        (lambda s: theorem(s, vision), spec, "stride + rx * channels + k", "stride + rx + k", "region offset"),
    ]:
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == reason, "unexpected mutation failure "+str(exc))
        else:
            raise ValueError("undetected "+reason)
    h = hashlib.sha256(shared.encode("ascii"))
    for p in [*paths, Path(__file__), HERE/"planes-contract.md", HERE/"planes_linux.py"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
