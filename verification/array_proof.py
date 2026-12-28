"""Join two variable-size byte streams to kernel proofs at the public API."""
import ast
import hashlib
import inspect
import re
from pathlib import Path

from wire_proof import BRIDGE, require, prove_stream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTROLS = {"swap_rb": ["wrong_swap_rb"], "count_non_zero": ["wrong_count_nz"]}
SPECS = {"swap_rb": "vision/specs/Lib.antt::SwapRB",
         "count_non_zero": "vision/specs/Lib.antt::count_nz_prefix"}


def wrappers(py):
    funcs = {}
    for node in ast.parse(py).body:
        if isinstance(node, ast.FunctionDef) and node.name in (*CONTROLS, "_exec"):
            require(node.name not in funcs, "duplicate definition")
            funcs[node.name] = node

    def match(code):
        ref = ast.parse(code).body[0]
        fn = funcs[ref.name]
        if ast.get_docstring(fn):
            ref.body.insert(0, fn.body[0])
        require(ast.dump(fn) == ast.dump(ref), ref.name)

    match("""
def _exec(payload, out_buf, worker):
    if worker is not None:
        worker.exchange_into(payload, out_buf)
        return out_buf
    raw = _run(payload)
    if len(raw) != out_buf.nbytes:
        raise RuntimeError("incorrect cvextra response size")
    out_buf.view(dtype="u1").ravel()[:] = memoryview(raw).cast("B")
    return out_buf
""")
    match("""
def swap_rb(image, *, worker=None):
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 image")
    sh, sw = src.shape[:2]
    if not (1 <= sw <= 8192 and 1 <= sh <= 8192):
        raise ValueError("dimensions must be in [1, 8192]")
    payload = struct.pack("<3H", 11, sw, sh) + src.tobytes()
    out = np.empty((sh, sw, 3), dtype=np.uint8)
    return _exec(payload, out, worker)
""")
    match("""
def count_non_zero(image, *, worker=None):
    np = _import_numpy()
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8:
        raise ValueError("expected uint8 array")
    n = src.size
    if n > 201326592:
        raise ValueError("array size must be <= 201326592")
    out = np.empty(1, dtype="<u8")
    payload = struct.pack("<HI", 84, n) + src.tobytes()
    _exec(payload, out, worker)
    return int(out[0])
""")


def norm(s):
    return " ".join(s.split())


def readers(cli, bridge):
    expected = BRIDGE.replace("@send@", "in_buf + sent, in_len - sent").replace(
        "@recv@", "out_buf + recvd, out_len - recvd")
    require(bridge.count(expected) == 1, "bridge prefix")
    for kind, size in [("word", 2), ("u32_word", 4)]:
        typ = "u"+str(8*size)
        args = ", ".join(["self.byte()?"]*size)
        require(f"fn {kind}(&mut self) -> Option<{typ}> {{ Some({typ}::from_le_bytes([{args}])) }}"
                in norm(cli), "word order")
    for scratch in (False, True):
        owner = "input" if scratch else "self"
        head = ("fn read_into_u8(input: &mut Input, buf: &mut Vec<u8>, n_bytes: usize) -> Option<()> { "
                "ensure_u8(buf, n_bytes)?; let mut written: usize = 0; while written < n_bytes {"
                if scratch else "fn read_bytes(&mut self, n_bytes: usize) -> Option<Vec<u8>> { "
                "let mut out = Vec::new(); let mut rem = n_bytes; while rem > 0 {")
        refill = """if OBJ.pos >= OBJ.size {
            let Ok(n) = io::read(0, &mut OBJ.data) else { return None; };
            if n == 0 { return None; }
            OBJ.size = n; OBJ.pos = 0;
        }
        let avail = OBJ.size - OBJ.pos;"""
        remaining = "let rem = n_bytes - written;" if scratch else ""
        step = """let take = if avail < rem { avail } else { rem };
            let mut k: usize = 0; while k < take {"""
        copy = ("""if OBJ.pos + k >= OBJ.data.len() || written + k >= buf.len() { return None; }
                   buf[written + k] = OBJ.data[OBJ.pos + k];""" if scratch else
                """if OBJ.pos + k >= OBJ.data.len() { return None; }
                   out.push(OBJ.data[OBJ.pos + k]);""")
        tail = ("written += take; } Some(()) }" if scratch else
                "rem -= take; } if out.len() != n_bytes { return None; } Some(out) }")
        template = " ".join([head, refill, remaining, step, copy, "k += 1; } OBJ.pos += take;", tail])
        require(norm(cli).count(norm(template.replace("OBJ", owner))) == 1, "chunk copy")
    # Affine normal forms over nonnegative independent variables:
    # consumed, buffer position, index in chunk, chunk tail, unused slack.
    # take = k+1+tail. Either avail=take or remaining=take, including equality.
    for read_limited in (False, True):
        for j in range(6):
            done, pos, k, tail, slack, unit = [int(i == j) for i in range(6)]
            take = k+unit+tail
            avail = take if read_limited else take+slack
            rem = take+slack if read_limited else take
            size, total, base = pos+avail, done+rem, done-pos
            require(base+pos+k == done+k and size-(pos+k)-unit >= 0
                    and total-(done+k)-unit >= 0 and base+pos+take == done+take
                    and total-(done+take) == rem-take and rem-take >= 0
                    and avail-take >= 0, "prefix induction")


def selected(cli, op):
    signature = "(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {"
    body = cli.split("fn handle"+signature)[1]
    require(norm(body).startswith("if op >= 61 { return handle_v06(op, input, scratch); }"), "routing")
    if op >= 61:
        body = cli.split("fn handle_v06"+signature)[1]
    depth = 0
    chosen = []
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


def handlers(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    require(selected(cli, 84) == norm("""if op == 84 {
        let n = input.u32_word()? as usize;
        if n > 201326592 { return None; }
        read_into_u8(input, &mut scratch.src, n)?;
        if scratch.src.len() != n { return None; }
        let cnt = count_non_zero_u8(scratch.src.as_slice(), n);
        let out = cnt.to_le_bytes();
        let Ok(()) = io::write_all(1, &out) else { return None; };
        return Some(());
    }"""), "count route")
    require(selected(cli, 11) == norm("""if op == 10 || op == 11 {
        let w = input.word()? as usize; let h = input.word()? as usize;
        if w == 0 || h == 0 || w > 8192 || h > 8192 { return None; }
        let n_pixels = w * h;
        if n_pixels > 67108864 { return None; }
        let src = input.read_bytes(3 * n_pixels)?;
        if src.len() != 3 * n_pixels { return None; }
        if op == 10 {
            let mut dst = alloc_zeros_u8(n_pixels)?;
            if dst.len() != n_pixels { return None; }
            rgb_to_gray_image(src.as_slice(), n_pixels, dst.as_mut_slice());
            let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        } else {
            let mut dst = alloc_zeros_u8(3 * n_pixels)?;
            if dst.len() != 3 * n_pixels { return None; }
            swap_rb_image(src.as_slice(), n_pixels, dst.as_mut_slice());
            let Ok(()) = io::write_all(1, dst.as_slice()) else { return None; };
        }
        return Some(());
    }"""), "swap route")


def theorem(vision, spec):
    require(norm("""#[total] pub fn swap_rb_image(src: &[u8], n_pixels: usize, dst: &mut [u8])
        requires { (n_pixels ≤ 67108864) × (length src.now ≡ 3 * n_pixels) × (length dst.old ≡ 3 * n_pixels) }
        ensures { (length dst.new ≡ 3 * n_pixels) × specs.SwapRB dst.new src.now n_pixels }""")
        in norm(vision), "swap theorem")
    require(norm("""#[total] pub fn count_non_zero_u8(src: &[u8], n: usize) -> u64
        requires { (n ≤ 201326592) × (length src.now ≡ n) }
        ensures { (result ≤ n) × (result ≡ specs.count_nz_prefix src.now n) }""")
        in norm(vision), "count theorem")
    def index(c):
        return "(3 * i)" if c == 0 else f"(3 * i + {c})"
    relation = " × ".join(f"(get_or dst {index(c)} 0 ≡ get_or src {index(2-c)} 0)" for c in range(3))
    require("SwapRB dst src n = (i : ℕ) → i < n → "+relation in norm(spec), "channel map")
    require("count_nz_prefix xs zero = 0 count_nz_prefix xs (suc m) = count_nz_prefix xs m + "
            "cond (ltb 0 (get_or xs m 0)) 1 0" in norm(spec), "count recurrence")
    require(8192**2 == 67108864 and 3*8192**2 == 201326592 < 2**32-6, "sizes")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc, _extra
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
             "native/bridge.c", "vision/src/lib.rt", "vision/specs/Lib.antt", "python/rattlecv/_extra.py")]
    py, cli, bridge, vision, spec, extra = [p.read_text(encoding="utf8") for p in paths]
    for name in CONTROLS:
        require(getattr(cv, name) is getattr(_imgproc, name) and cv.__all__.count(name) == 1
                and Path(inspect.getfile(getattr(cv, name))).resolve() == paths[0], name)
    require(_imgproc._run is _extra._run, "backend")
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require({"count_non_zero_u8", "swap_rb_image"} <= {x.strip() for x in imports.split(",")}, "imports")
    wrappers(py)
    readers(cli, bridge)
    handlers(cli)
    theorem(vision, spec)
    prove_stream(extra, cli, (6, 8))
    for check, src, old, new, reason in [
        (wrappers, py, '11, sw, sh) + src.tobytes()', '11, sh, sw) + src.tobytes()', "swap_rb"),
        (wrappers, py, '84, n) + src.tobytes()', '84, n+1) + src.tobytes()', "count_non_zero"),
        (wrappers, py, 'out_buf.view(dtype="u1").ravel()[:]', 'out_buf.view(dtype="u1").ravel()[1:]', "_exec"),
        (handlers, cli, "let cnt = count_non_zero_u8(scratch.src.as_slice(), n);",
         "let cnt = count_non_zero_u8(scratch.src.as_slice(), 0);", "count route"),
        (handlers, cli, "swap_rb_image(src.as_slice(), n_pixels, dst.as_mut_slice());",
         "swap_rb_image(src.as_slice(), 0, dst.as_mut_slice());", "swap route"),
        (lambda x: readers(x, bridge), cli, "buf[written + k] = input.data[input.pos + k];",
         "buf[written + k] = input.data[k];", "chunk copy"),
        (lambda x: theorem(vision, x), spec, "count_nz_prefix xs zero = 0",
         "count_nz_prefix xs zero = 1", "count recurrence"),
    ]:
        require(old in src, "absent mutation "+reason)
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == reason, "unrelated failure "+reason)
        else:
            raise ValueError("missed "+reason)
    digest = hashlib.sha256(shared.encode("ascii"))
    for path in [*paths, Path(__file__), HERE/"array-contract.md", HERE/"array_linux.py",
                 ROOT/"python/test_resize.py"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
