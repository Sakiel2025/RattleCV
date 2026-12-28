"""Translation validation of batch serialization and command selection."""
import ast
import hashlib
import itertools
import re
from pathlib import Path
from registry_proof import ROOT, PKG, definition, same

CONTROLS = {"command": ["empty_override", "wheel_platform", "launcher"],
            "encode": ["row_order", "byte_order", "threshold_equality", "rectangle_equality"]}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def exact(nodes, source, why):
    need([ast.dump(n) for n in nodes] == [ast.dump(n) for n in ast.parse(source).body], why)


def command(tree):
    fn = definition(tree, "command")
    need(not ast.unparse(fn.args) and len(fn.body) == 4, "command signature")
    init, choose, launch, fallback = fn.body
    need(same(init, 'binary = os.environ.get("RATTLECV_BIN")'), "override")
    need(isinstance(choose, ast.If) and not choose.orelse and len(choose.body) == 2, "choice")
    local, wheel = choose.body
    need(same(local, 'bundled = Path(__file__).resolve().parent / "_bin" / "cvpipe"'), "wheel path")
    need(isinstance(wheel, ast.If) and len(wheel.orelse) == 2, "wheel choice")
    exact(wheel.body, "binary = str(bundled)", "wheel result")
    root, drive = wheel.orelse
    need(same(root, "root = Path(__file__).resolve().parents[2]"), "checkout")
    need(isinstance(drive, ast.If), "drive branch")
    exact(drive.body, 'binary = "/mnt/" + root.drive[0].lower() + root.as_posix()[2:] + "/bazel-bin/cli/cvpipe"', "drive path")
    exact(drive.orelse, 'binary = str(root / "bazel-bin/cli/cvpipe")', "local path")
    need(isinstance(launch, ast.If) and not launch.orelse, "launch")
    exact(launch.body, 'return ["wsl.exe", "-d", os.environ.get("RATTLECV_WSL", "Ubuntu-24.04"), "--exec", binary]', "launcher")
    need(same(fallback, "return [binary]"), "local argv")
    for override, windows, bundled in itertools.product((None, "", "opaque"), (False, True), (False, True)):
        atoms = {"binary is None": override is None, "not binary": not override,
                 "os.name == 'nt'": windows, "os.name != 'nt'": not windows,
                 "os.name != 'nt' and bundled.is_file()": not windows and bundled,
                 "os.name == 'nt' and bundled.is_file()": windows and bundled}
        def test(node):
            text = ast.unparse(node.test)
            need(text in atoms, "unknown command predicate")
            return atoms[text]
        actual = "override"
        if test(choose):
            actual = "wheel" if test(wheel) else "mounted" if test(drive) else "checkout"
        expected = "override" if override is not None else "mounted" if windows else "wheel" if bundled else "checkout"
        need((actual, test(launch)) == (expected, windows), "command decision")


def packet(call, expected):
    need(isinstance(call, ast.Call) and not call.keywords and ast.unparse(call.func) == "struct.pack",
         "pack primitive")
    fmt = ast.literal_eval(call.args[0])
    need(fmt == ("<H" if len(expected) == 1 else f"<{len(expected)}H"), "little endian")
    # A u16 consists of two ordered vectors of eight independent bits.
    words = [ast.unparse(arg) for arg in call.args[1:]]
    emitted = [(x, bit) for x in words for byte in (0, 1) for bit in range(8*byte, 8*byte+8)]
    need(emitted == [(x, bit) for x in expected for bit in range(16)], "field order")
    return len(emitted)//8


def argument(stmt):
    need(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
         and ast.unparse(stmt.value.func) == "buf.extend" and not stmt.value.keywords
         and len(stmt.value.args) == 1, "append only")
    return stmt.value.args[0]


def loop(stmt, target, iterable, count):
    need(isinstance(stmt, ast.For) and not stmt.orelse and len(stmt.body) == count
         and ast.unparse(stmt.target) == target and ast.unparse(stmt.iter) == iterable, "ordered fold")
    return stmt.body


def encoder(tree):
    for name, args in [("_word", "x"), ("_threshold", "p, q"), ("encode", "frames")]:
        need(ast.unparse(definition(tree, name).args) == args, "signature")
    exact(definition(tree, "_word").body, """
x = operator.index(x)
if not 0 <= x <= 65535:
    raise ValueError("expected an unsigned 16-bit integer")
return x
""", "word domain")
    exact(definition(tree, "_threshold").body, """
p, q = _word(p), _word(q)
if not q or p > q:
    raise ValueError("threshold must satisfy 0 <= p <= q and q > 0")
return p, q
""", "threshold domain")
    body = definition(tree, "encode").body
    need(len(body) == 3 and same(body[2], "return bytes(buf)"), "immutable result")
    start = body[0]
    need(isinstance(start, ast.Assign) and len(start.targets) == 1 and ast.unparse(start.targets[0]) == "buf"
         and isinstance(start.value, ast.Call) and ast.unparse(start.value.func) == "bytearray"
         and len(start.value.args) == 1 and not start.value.keywords, "buffer base")
    base = packet(start.value.args[0], ["_word(len(frames))"])
    threshold, header, rows = loop(body[1], "(rows, minimum, p, q)", "frames", 3)
    need(same(threshold, "p, q = _threshold(p, q)"), "threshold binding")
    frame = packet(argument(header), ["_word(len(rows))", "_word(minimum)", "p", "q"])
    unpack, guard, append = loop(rows, "row", "rows", 3)
    need(same(unpack, "x1, y1, x2, y2, label, score = map(_word, row)"), "row binding")
    need(same(guard, 'if x1 >= x2 or y1 >= y2: raise ValueError("empty or reversed rectangle")'),
         "rectangle domain")
    row = packet(argument(append), ["x1", "y1", "x2", "y2", "label", "score"])
    need((base, frame, row) == (2, 8, 12), "length polynomial")


def verify():
    import rattlecv
    from rattlecv import _core
    path = PKG / "_core.py"
    source = path.read_text(encoding="utf8")
    tree = ast.parse(source)
    for name in CONTROLS:
        fn = getattr(_core, name)
        need(fn is getattr(rattlecv, name) and Path(fn.__code__.co_filename).resolve() == path
             and rattlecv.__all__.count(name) == 1, "public binding")
    command(tree)
    encoder(tree)
    cli = (ROOT / "cli/src/main.rt").read_text(encoding="utf8")
    need("Some(u16::from_le_bytes([self.byte()?, self.byte()?]))" in cli, "word reader")
    need(re.findall(r"let (\w+) = input\.word\(\)\?;", cli) ==
         "count minimum p q x1 y1 x2 y2 class_id score".split(), "CLI reader order")
    need("let Some(mut frames) = input.word()" in cli, "frame count")
    for check, old, new, why in [
        (command, "if binary is None:", "if not binary:", "command decision"),
        (command, 'os.name != "nt" and bundled', 'os.name == "nt" and bundled', "command decision"),
        (command, '"--exec", binary', '"--exec", ""', "launcher"),
        (encoder, 'y2, label, score))', 'y2, score, label))', "field order"),
        (encoder, '"<6H"', '">6H"', "little endian"),
        (encoder, 'if not q or p > q:', 'if not q or p >= q:', "threshold domain"),
        (encoder, 'if x1 >= x2 or y1 >= y2:', 'if x1 > x2 or y1 >= y2:', "rectangle domain"),
    ]:
        need(source.count(old) == 1, "ambiguous mutation "+why)
        try:
            check(ast.parse(source.replace(old, new)))
        except ValueError as exc:
            need(str(exc) == why, "wrong mutation rejection")
        else:
            raise ValueError("missed mutation "+why)
    h = hashlib.sha256()
    for p in [Path(__file__), ROOT / "verification/batch-contract.md",
              ROOT / "verification/registry_proof.py", path, PKG / "__init__.py",
              ROOT / "cli/src/main.rt", ROOT / ".github/workflows/verify.yml"]:
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
