"""Translation validation for optional rectangles on both cvextra transports."""
import ast
import hashlib
import re
from pathlib import Path

from wire_proof import BRIDGE, prove_stream, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OPS = {"clip_rect": (30, "img_w, img_h"),
       "letterbox_unmap_rect": (31, "pad_x, pad_y, scaled_w, scaled_h, orig_w, orig_h")}
CONTROLS = {"clip_rect": ["wrong_clip_rect"], "letterbox_unmap_rect": ["wrong_letterbox_unmap"]}
SPECS = {"clip_rect": "vision/src/lib.rt::clip_rect",
         "letterbox_unmap_rect": "vision/specs/Lib.antt::unmap_coord_spec"}


def compact(s):
    return " ".join(s.split())


def bridge(source, size):
    # Require the exact advancing slices, including both remaining counts.
    expected = BRIDGE.replace("@send@", "in_buf + sent, in_len - sent").replace(
        "@recv@", "out_buf + recvd, out_len - recvd")
    require(source.count(expected) == 1, "bridge offsets")
    seen = {(0, 0)}
    for i in range(size+1):
        for j in range(10):
            require((i, j) in seen, "transfer prefix")
            for k in range(1, size-i+1):
                seen.add((i+k, j))
            for k in range(1, 10-j):
                seen.add((i, j+k))
    require(len(seen) == (size+1)*10, "transfer grid")


def wrapper(tree, name, code, args):
    n = 5 + len(args.split(", "))
    fn, = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name]
    ref = ast.parse(f"""
def {name}(rect, {args}, *, worker=None):
    payload = struct.pack("<{n}H", {code}, *rect, {args})
    raw = worker.exchange(payload, 9) if worker is not None else _run(payload)
    if raw[0] == 0:
        return None
    return struct.unpack("<4H", raw[1:9])
""").body[0]
    require(ast.get_docstring(fn) is not None, "wrapper doc")
    ref.body.insert(0, fn.body[0])
    require(ast.dump(ref) == ast.dump(fn), "wrapper "+name)
    return 2*n


def dispatch(cli, name, code, args):
    source = re.sub(r"//[^\n]*", "", cli)
    head, rest = source.split("fn handle(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {")
    prefix, arm = rest.split(f"if op == {code} {{", 1)
    depth = 0
    for line in prefix.splitlines():
        line = line.strip()
        if not line:
            continue
        if depth == 0:
            require(re.fullmatch(r"if op (?:==|>=) [0-9]+(?: \|\| op == [0-9]+)* \{", line), "guard")
            for rel, num in re.findall(r"op (==|>=) (\d+)", line):
                require(code != int(num) if rel == "==" else code < int(num), "shadow")
        depth += line.count("{") - line.count("}")
        require(depth >= 0, "nesting")
    require(depth == 0 and '"' not in prefix and "/*" not in prefix, "prefix")
    lines = ["let r = input.rect()?;"] + [f"let {x} = input.word()?;" for x in args.split(", ")]
    if code == 31:
        lines.append("if scaled_w == 0 || scaled_h == 0 { return None; }")
    lines += ["let mut out = [0u8; 9];", f"match {name}(&r, {args}) {{",
              "Some(c) => { out[0] = 1;"]
    fields = ("x1", "y1", "x2", "y2")
    lines.extend(f"let {v} = c.{field}.to_le_bytes();" for v, field in zip("abde", fields))
    # Byte i after the tag carries byte i mod 2 of coordinate floor(i/2).
    lines.extend(f"out[{i+1}] = {'abde'[i//2]}[{i%2}];" for i in range(8))
    lines += ["} None => {} }", "let Ok(()) = io::write_all(1, &out) else { return None; };",
              "return Some(());"]
    require(compact(arm.split("\n    }", 1)[0]) == " ".join(lines), "arm "+name)


def kernels(base, vision, spec):
    require("ghost valid: { x1 < x2 × y1 < y2 }" in base and
            compact("""pub fn try_new(x1: u16, y1: u16, x2: u16, y2: u16) -> Option<Rect>
            ensures { elim result [
            Some r ↦ (r.x1 ≡ x1) × (r.y1 ≡ y1) × (r.x2 ≡ x2) × (r.y2 ≡ y2)
            | None ↦ (x2 ≤ x1) ⊎ (y2 ≤ y1) ] }""") in compact(base), "constructor")
    require("unmap_coord_spec coord pad orig_len scaled_len = min (((coord - pad) * orig_len) / scaled_len) orig_len"
            in compact(spec), "scale")
    for name, (_, args) in OPS.items():
        params = ", ".join(a+": u16" for a in args.split(", "))
        if name == "clip_rect":
            post = """ensures { elim result [
            Some c ↦ (c.x1 ≡ r.now.x1) × (c.y1 ≡ r.now.y1) × (c.x2 ≡ min r.now.x2 img_w) × (c.y2 ≡ min r.now.y2 img_h)
            | None ↦ (img_w ≤ r.now.x1) ⊎ (img_h ≤ r.now.y1) ] }"""
            signature = f"(r: &Rect, {params})"
        else:
            signature = f"( r: &Rect, {params}, )"
            post = "requires { (0 < scaled_w) × (0 < scaled_h) } ensures { "
            for field in ("x1", "y1", "x2", "y2"):
                axis = field[0]
                dim = "w" if axis == "x" else "h"
                post += f"let u{field} = specs.unmap_coord_spec r.now.{field} pad_{axis} orig_{dim} scaled_{dim} in "
            post += """elim result [
            Some c ↦ (c.x1 ≡ ux1) × (c.y1 ≡ uy1) × (c.x2 ≡ ux2) × (c.y2 ≡ uy2) × (c.x2 ≤ orig_w) × (c.y2 ≤ orig_h)
            | None ↦ (ux2 ≤ ux1) ⊎ (uy2 ≤ uy1) ] }"""
        require(compact(f"#[total] pub fn {name}{signature} -> Option<Rect> "+post+" {") in compact(vision), name)


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
             "python/rattlecv/_extra.py", "native/bridge.c", "rattlecv/src/lib.rt",
             "vision/src/lib.rt", "vision/specs/Lib.antt")]
    py, cli, extra, c, base, vision, spec = [p.read_text(encoding="utf8") for p in paths]
    kernels(base, vision, spec)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require("use rattlecv::{Detection, Rect};" in cli and compact("""fn rect(&mut self) -> Option<Rect> {
        let x1 = self.word()?; let y1 = self.word()?; let x2 = self.word()?; let y2 = self.word()?;
        Rect::try_new(x1, y1, x2, y2) }""") in compact(cli) and
        "fn word(&mut self) -> Option<u16> { Some(u16::from_le_bytes([self.byte()?, self.byte()?])) }"
        in compact(cli), "reader")
    for name, (code, args) in OPS.items():
        require(getattr(cv, name) is getattr(_imgproc, name) and cv.__all__.count(name) == 1
                and name in [x.strip() for x in imports.split(",")], "binding")
        size = wrapper(ast.parse(py), name, code, args)
        dispatch(cli, name, code, args)
        prove_stream(extra, cli, (size, size+2))
        bridge(c, size)
        start = cli.index(f"if op == {code} {{")
        bad = cli[:start]+cli[start:].replace("out[8] = e[1]", "out[8] = e[0]", 1)
        for check, inputs, reason in [
            (dispatch, (bad, name, code, args), "arm "+name),
            (wrapper, (ast.parse(py.replace("raw[1:9]", "raw[0:8]")), name, code, args), "wrapper "+name)]:
            try:
                check(*inputs)
            except ValueError as exc:
                require(str(exc) == reason, "wrong negative")
            else:
                raise ValueError("missed negative "+reason)
    h = hashlib.sha256(shared.encode("ascii"))
    for path in [*paths, Path(__file__), HERE/"rect16-contract.md", ROOT/"python/test_imgproc.py"]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()
