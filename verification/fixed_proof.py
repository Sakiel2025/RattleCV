"""Fixed-record Python-to-Rattle translation validation for ops 1..4 and 6."""
import ast
import hashlib
import re
from pathlib import Path

from registry_proof import ROOT, PKG, definition
from wire_proof import prove_stream

CONTROLS = {"giou_above": ["inclusive_giou"], "diou_above": ["inclusive_diou"],
            "soft_nms_score": ["wrong_soft_nms", "wrong_soft_class"],
            "adaptive_classify": ["wrong_adaptive_threshold"], "bilinear_q8": ["wrong_bilinear"]}
SPECS = {"giou_above": "metrics/specs/Lib.antt::giou_gt",
         "diou_above": "metrics/specs/Lib.antt::diou_gt",
         "adaptive_classify": "metrics/specs/Lib.antt::adaptive_code",
         "soft_nms_score": "metrics/specs/Lib.antt::linear_soft_score",
         "bilinear_q8": "vision/src/lib.rt::bilinear_q8"}
FIELDS = {1: "a b p q", 2: "a b p q", 3: "kept cand p q", 4: "a b p q", 6: "p00 p01 p10 p11 fx fy"}


def need(test, reason):
    if not test:
        raise ValueError(reason)


def exact(tree, name, args, code):
    fn = definition(tree, name)
    a = fn.args
    need([n.arg for n in a.args] == args.split() and not (a.defaults or a.vararg or a.kwarg
         or a.kwonlyargs or a.posonlyargs), "signature "+name)
    need([ast.dump(n) for n in fn.body] == [ast.dump(n) for n in ast.parse(code).body], name)


def wrappers(source):
    tree = ast.parse(source)
    exact(tree, "_record", "values width", """
fields = tuple(values)
if len(fields) != width:
    raise ValueError(f"expected {width} fields per record")
fields = tuple(map(operator.index, fields))
if not all(0 <= value <= 65535 for value in fields):
    raise ValueError("expected unsigned 16-bit fields")
if fields[0] >= fields[2] or fields[1] >= fields[3]:
    raise ValueError("empty or reversed rectangle")
return fields
""")
    exact(tree, "_fraction", "p q multiplier", """
p, q = operator.index(p), operator.index(q)
if not (1 <= q <= 65535 and 0 <= p <= multiplier * q):
    raise ValueError(f"expected 1 <= q <= 65535 and 0 <= p <= {multiplier} * q")
return p, q
""")
    exact(tree, "_reply", "payload size", """
raw = _run(payload)
if not isinstance(raw, (bytes, bytearray)) or len(raw) != size:
    raise RuntimeError("invalid cvextra reply length or type")
return raw
""")
    for op, name in [(1, "giou_above"), (2, "diou_above")]:
        exact(tree, name, FIELDS[op], f"return _shifted_above({op}, a, b, p, q)")
    exact(tree, "_shifted_above", "op a b p q", """
a, b = _record(a, 4), _record(b, 4)
p, q = _fraction(p, q, 2)
payload = struct.pack("<H4H4HIH", op, *a, *b, p, q)
code = _reply(payload, 1)[0]
if code > 1:
    raise RuntimeError("invalid cvextra boolean")
return code == 1
""")
    exact(tree, "soft_nms_score", FIELDS[3], """
kept, cand = _record(kept, 6), _record(cand, 6)
p, q = _fraction(p, q, 1)
payload = struct.pack("<H6H6HHH", 3, *kept, *cand, p, q)
return struct.unpack("<H", _reply(payload, 2))[0]
""")
    exact(tree, "adaptive_classify", FIELDS[4], """
a, b = _record(a, 4), _record(b, 4)
p, q = _fraction(p, q, 1)
payload = struct.pack("<H4H4HHH", 4, *a, *b, p, q)
code = _reply(payload, 1)[0]
if code > 2:
    raise RuntimeError("invalid cvextra classification")
return {0:"keep", 1:"suppress", 2:"refine"}[code]
""")
    exact(tree, "bilinear_q8", FIELDS[6], """
pixels = tuple(map(operator.index, (p00, p01, p10, p11)))
fx, fy = operator.index(fx), operator.index(fy)
if not all(0 <= x <= 255 for x in pixels) or not (0 <= fx <= 256 and 0 <= fy <= 256):
    raise ValueError("expected u8 pixels and Q8 weights in [0, 256]")
payload = struct.pack("<7H", 6, *pixels, fx, fy)
return _reply(payload, 1)[0]
""")
    return tree


def bits(field, size):
    return [(field, k) for k in range(size)]


def cli_templates(op):
    raw = {
        1: """let a = input.rect()?;
let b = input.rect()?;
let plo = input.word()? as u32;
let phi = input.word()? as u32;
let p = plo + (phi << 16);
let q = input.word()?;
if q == 0 || p > 2 * (q as u32) { return None; }
let ans = if op == 1 { giou_above(&a, &b, p, q) } else { diou_above(&a, &b, p, q) };
return write_u8(if ans { 1 } else { 0 });""",
        3: """let kept = input.det()?;
let cand = input.det()?;
let p = input.word()?;
let q = input.word()?;
if q == 0 || p > q { return None; }
return write_u16(soft_nms_score(&kept, &cand, p, q));""",
        4: """let a = input.rect()?;
let b = input.rect()?;
let p = input.word()?;
let q = input.word()?;
if q == 0 || p > q { return None; }
let code = adaptive_classify_code(&a, &b, p, q);
return write_u8(code);""",
        6: """let p00 = input.word()?;
let p01 = input.word()?;
let p10 = input.word()?;
let p11 = input.word()?;
let fx = input.word()?;
let fy = input.word()?;
if p00 > 255 || p01 > 255 || p10 > 255 || p11 > 255 || fx > 256 || fy > 256 {
return None;
}
return write_u8(bilinear_q8(p00 as u8, p01 as u8, p10 as u8, p11 as u8, fx, fy));""",
    }
    return raw[1 if op == 2 else op].splitlines()


def frames(tree, cli):
    # Each possible prefix dispatch is a disjunction of unsigned comparisons.
    handle = cli.split("fn handle(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {")[1]
    for line in handle.split("    if op == 1 || op == 2 {")[0].splitlines():
        if re.match(r"^    [^ /}]", line):
            need(re.fullmatch(r"    if op (?:>=|==) [0-9]+(?: \|\| op == [0-9]+)* \{", line)
                 and all(int(n) > 6 for n in re.findall("[0-9]+", line)), "earlier branch")
    need("""fn rect(&mut self) -> Option<Rect> {
        let x1 = self.word()?;
        let y1 = self.word()?;
        let x2 = self.word()?;
        let y2 = self.word()?;
        Rect::try_new(x1, y1, x2, y2)
    }""" in cli and """fn det(&mut self) -> Option<Detection> {
        let rect = self.rect()?;
        let class_id = self.word()?;
        let score = self.word()?;
        Some(Detection { rect, class_id, score })
    }""" in cli, "record decoder")
    need("""fn write_u16(v: u16) -> Option<()> {
    let buf = v.to_le_bytes();
    let Ok(()) = io::write_all(1, &buf) else { return None; };
    Some(())
}""" in cli, "score output")
    lengths = []
    for op, name in [(1, "_shifted_above"), (2, "_shifted_above"), (3, "soft_nms_score"),
                     (4, "adaptive_classify"), (6, "bilinear_q8")]:
        fn = definition(tree, name)
        pack, = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and ast.unparse(c.func) == "struct.pack"]
        fmt = ast.literal_eval(pack.args[0])
        sizes = [16 if c == "H" else 32 for n, c in re.findall(r"(\d*)([HI])", fmt)
                 for _ in range(int(n or 1))]
        names = []
        for arg in pack.args[2:]:
            if isinstance(arg, ast.Starred):
                key = arg.value.id
                if key == "pixels":
                    names.extend(FIELDS[6].split()[:4])
                else:
                    names.extend(key + "." + field for field in
                                 ("x1 y1 x2 y2 class_id score" if op == 3 else "x1 y1 x2 y2").split())
            else:
                names.append(arg.id)
        need(len(sizes) == 1+len(names) and sizes[0] == 16, "frame arity")
        stream = [bit for k, w in zip(names, sizes[1:]) for bit in bits(k, w)]
        lengths.append(4+len(stream)//8)
        guard = "1 || op == 2" if op <= 2 else str(op)
        block = handle.split("    if op == "+guard+" {")[1].split("\n    }", 1)[0]
        need([line.strip() for line in block.splitlines() if line.strip()] == cli_templates(op),
             "complete handler "+str(op))
        reads = re.findall(r"let (\w+) = input\.(rect|det|word)\(\)\?", block)
        received = {}
        for key, typ in reads:
            fields = {"rect": "x1 y1 x2 y2", "det": "x1 y1 x2 y2 class_id score", "word": ""}[typ]
            for field in fields.split() or [""]:
                received[key+"."+field if field else key] = stream[:16]
                del stream[:16]
        if op <= 2:
            received["p"] = received.pop("plo") + received.pop("phi")
        need(not stream and received == {k: bits(k, w) for k, w in zip(names, sizes[1:])},
             "decoded field identity")
    return sorted(set(lengths))


def verify():
    import rattlecv as cv
    from rattlecv import _extra
    for name in CONTROLS:
        need(getattr(cv, name) is getattr(_extra, name) and cv.__all__.count(name) == 1, "export")
    source = (PKG / "_extra.py").read_text(encoding="utf8")
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")
    tree = wrappers(source)
    lengths = frames(tree, cli)
    need(lengths == [16, 24, 26, 32], "request lengths")
    prove_stream(source, cli, lengths)
    for old, new, reason in [
        ("_shifted_above(1, a, b", "_shifted_above(2, a, b", "giou_above"),
        ("_shifted_above(2, a, b", "_shifted_above(1, a, b", "diou_above"),
        ("3, *kept, *cand", "3, *cand, *kept", "soft_nms_score"),
        ('2: "refine"', '2: "keep"', "adaptive_classify"),
        ("(p00, p01, p10, p11)", "(p00, p10, p01, p11)", "bilinear_q8"),
        ("0 <= p <= multiplier * q", "0 <= p < multiplier * q", "_fraction"),
        ("len(fields) != width", "len(fields) < width", "_record"),
    ]:
        need(source.count(old) == 1, "ambiguous mutation "+reason)
        try:
            wrappers(source.replace(old, new))
        except ValueError as exc:
            need(str(exc) == reason, "unrelated rejection")
        else:
            raise ValueError("surviving mutation")
    for old, new, op in [
        ("let p = plo + (phi << 16);", "let p = plo + (phi << 15);", 1),
        ("let kept = input.det()?;", "let kept = input.det()?; let kept = input.det()?;", 3),
        ("return write_u8(code);", "return write_u8(0);", 4),
        ("p11 as u8, fx, fy));", "p11 as u8, fy, fx));", 6),
    ]:
        need(cli.count(old) == 1, "ambiguous native mutation "+str(op))
        try:
            frames(tree, cli.replace(old, new))
        except ValueError as exc:
            need(str(exc) == "complete handler "+str(op), "unrelated native rejection")
        else:
            raise ValueError("surviving native mutation")
    h = hashlib.sha256()
    for path in [Path(__file__), ROOT / "verification/fixed-contract.md",
                 ROOT / "verification/wire_proof.py", ROOT / "verification/registry_proof.py",
                 PKG / "_extra.py", PKG / "__init__.py", ROOT / "extra_cli/src/main.rt",
                 ROOT / "metrics/specs/Lib.antt", ROOT / "metrics/src/lib.rt",
                 ROOT / "vision/src/lib.rt", ROOT / "rattlecv/src/lib.rt",
                 ROOT / "python/test_extra.py", ROOT / ".github/workflows/verify.yml"]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
