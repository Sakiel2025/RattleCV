"""Source-linked op 42 frame lemma. No assumption of correct arbitrary workers.

Each (field, bit) is a free Boolean variable. Equality of the resulting
vectors is an identity for every valuation, including the maximal u32 box.
Only the pack statement, CLI request body and Boolean result are translated.
"""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("ax1", "ay1", "ax2", "ay2", "bx1", "by1", "bx2", "by2", "p", "q")
WIDTH = dict(zip(FIELDS, [32] * 8 + [16] * 2))


class WireError(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise WireError(reason)


def bits(name):
    return [(name, i) for i in range(WIDTH[name])]


def pack(call):
    require(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "struct"
            and call.func.attr == "pack" and not call.keywords, "unsupported encoder")
    fmt = ast.literal_eval(call.args[0])
    require(re.fullmatch(r"<(?:[1-9]?[HI])+", fmt), "unsupported endian or type")
    widths = [16 if code == "H" else 32 for n, code in re.findall(r"([1-9]?)([HI])", fmt)
              for _ in range(int(n or 1))]
    args = []
    for arg in call.args[1:]:
        if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
            require(arg.value.id in ("a", "b"), "unsupported rectangle")
            args.extend(arg.value.id + k for k in ("x1", "y1", "x2", "y2"))
        elif isinstance(arg, ast.Name) and arg.id in WIDTH:
            args.append(arg.id)
        else:
            args.append(ast.literal_eval(arg))
    require(len(widths) == len(args), "encoder arity")
    frame = []
    for width, arg in zip(widths, args):
        if type(arg) is int:
            require(0 <= arg < 2**width, "integer overflow")
            word = [(arg >> i) & 1 for i in range(width)]
        else:
            require(arg in WIDTH and WIDTH[arg] == width, "field width")
            word = bits(arg)
        frame.extend(word[i:i + 8] for i in range(0, width, 8))
    return frame


def prove(py, cli):
    funcs = [n for n in ast.parse(py).body if isinstance(n, ast.FunctionDef)
             and n.name == "rect32_iou_above"]
    require(len(funcs) == 1, "ambiguous wrapper")
    fn = funcs[0]
    require([a.arg for a in fn.args.args] == ["a", "b", "p", "q"], "signature")
    enc, route, check, ret = fn.body[-4:]
    require(isinstance(enc, ast.Assign) and len(enc.targets) == 1
            and isinstance(enc.targets[0], ast.Name) and enc.targets[0].id == "payload", "payload")
    frame = pack(enc.value)
    require(len(frame) == 38, "frame length")
    require(frame[:2] == [[(42 >> i) & 1 for i in range(8)], [0] * 8], "opcode")
    del frame[:2]
    # Check the two concrete word primitives before applying their decoding rules.
    compact = re.sub(r"\s+", "", cli)
    for method, width in (("word", 16), ("u32_word", 32)):
        signature = f"fn{method}(&mutself)->Option<u{width}>"
        reads = ",".join(["self.byte()?"] * (width // 8))
        body = "{Some(u" + str(width) + "::from_le_bytes([" + reads + "]))}"
        require(compact.count(signature + body) == 1, "decoder byte order")
    require(cli.count("if op == 42 {") == 1, "dispatch")
    block = cli.split("if op == 42 {")[1].split("\n    }", 1)[0]
    lines = [s.strip() for s in block.splitlines() if s.strip()]
    env = {}
    for line in lines[:10]:
        m = re.fullmatch(r"let (\w+) = input\.(word|u32_word)\(\)\?;", line)
        require(m is not None and m[1] not in env, "unsupported read")
        n = 2 if m[2] == "word" else 4
        env[m[1]] = sum(frame[:n], [])
        del frame[:n]
    require(not frame and len(lines) == 14, "decoder length")
    require(lines[10] == "if q == 0 || p > q { return None; }", "invalid fraction guard")
    for j, box in enumerate("ab"):
        m = re.fullmatch(r"let " + box + r" = Rect32::try_new\((\w+, \w+, \w+, \w+)\)\?;", lines[11+j])
        require(m is not None, "constructor")
        for actual, expected in zip(m[1].split(", "), FIELDS[4*j:4*j+4]):
            require(env.get(actual) == bits(expected), "coordinate mapping")
    require(all(env.get(k) == bits(k) for k in ("p", "q")), "fraction mapping")
    m = re.fullmatch(r"return write_u8\(if rect32_iou_above\(&a, &b, p, q\) \{ (\d+) \} else \{ (\d+) \}\);", lines[13])
    require(m is not None, "kernel invocation")
    expected = ast.parse(r"""
raw = worker.exchange(payload, 1) if worker is not None else _run(payload)
if not isinstance(raw, (bytes, bytearray)) or raw not in (b"\x00", b"\x01"):
    raise RuntimeError("invalid cvextra op 42 boolean reply")
return bool(raw[0])
""").body
    require(all(ast.dump(x) == ast.dump(y) for x, y in zip((route, check, ret), expected)),
            "reply decoder")
    for result, val in zip((True, False), m.groups()):
        require(int(val) in (0, 1) and bool(int(val)) is result, "Boolean correspondence")


def verify():
    py = (ROOT / "python/rattlecv/_imgproc.py").read_text(encoding="utf8")
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")
    prove(py, cli)
    for source, old, new, reason in [
        (py, '42, *a, *b, p, q)', '42, *b, *a, p, q)', "coordinate mapping"),
        (py, '42, *a, *b, p, q)', '42, *a, *b, q, p)', "fraction mapping"),
        (cli, 'rect32_iou_above(&a, &b, p, q) { 1 }', 'rect32_iou_above(&a, &b, p, q) { 0 }', "Boolean correspondence"),
    ]:
        require(source.count(old) == 1, "ambiguous mutation")
        mutant = source.replace(old, new)
        try:
            prove(mutant, cli) if source is py else prove(py, mutant)
        except WireError as exc:
            require(str(exc) == reason, "unrelated rejection")
        else:
            raise WireError("undetected mutation: " + reason)


if __name__ == "__main__":
    verify()
    print("op 42 symbolic frame identity and three mutations passed")
