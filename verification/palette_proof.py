"""Prove the finite COLORMAP_* identifier-to-table relation."""
import ast
import hashlib
import re
from pathlib import Path
from constant_bindings import MODULES, PACKAGE, load_spec, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def palettes():
    result = {}
    for line in (HERE / "palette_stops.txt").read_text(encoding="utf8").splitlines():
        suffix, *colors = line.split()
        name = "COLORMAP_" + suffix
        need(name not in result and len(colors) == 9 and all(
             re.fullmatch("[0-9a-f]{6}", color) for color in colors), "RGB schema")
        result[name] = bytes.fromhex("".join(colors))
    need(len(set(result.values())) == len(result) == 22, "palette uniqueness")
    return result


def need(ok, why):
    if not ok:
        raise ValueError(why)


CONTROLS = {name: ["misroute_" + name.lower()] for name in palettes()}


def python_path(tree):
    fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "apply_color_map"]
    need(not fn.decorator_list and ast.unparse(fn.args) == "src, colormap=COLORMAP_JET, *, worker=None",
         "preset default")
    # The ordinary integer path cannot redefine or consume the selector
    # before the custom-array split.
    need(not any(isinstance(n, ast.Name) and n.id == "colormap"
                 for stmt in fn.body[:-4] for n in ast.walk(stmt)), "early selector use")
    split = fn.body[-4]
    need(isinstance(split, ast.If) and not split.orelse and ast.unparse(split.test) ==
         "not isinstance(colormap, (int, np.integer))", "preset split")
    expected = ast.parse("""
out = np.empty((h, w, 3), dtype=np.uint8)
_exec(struct.pack("<HIH", 187, n, int(colormap)) + gray.tobytes(), out, worker)
return out
""").body
    need([ast.dump(n) for n in fn.body[-3:]] == [ast.dump(n) for n in expected], "identifier encoder")


def cli_path(source):
    source = re.sub(r"//[^\n]*", "", source)
    need(source.count("fn handle(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {\n"
                      "    if op >= 61 {\n        return handle_v06(op, input, scratch);\n    }") == 1,
         "handler route")
    head = "fn handle_v06(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {"
    need(source.count(head) == 1 and source.count("if op == 187 {") == 1, "handler uniqueness")
    prefix, block = source.split(head)[1].split("if op == 187 {")
    depth = 0
    for line in prefix.splitlines():
        line = line.strip()
        if not line:
            continue
        if depth == 0:
            m = re.fullmatch(r"if op == ([0-9]+) \{", line)
            need(m and int(m[1]) != 187, "earlier opcode")
        for i, char in enumerate(line):
            depth += (char == "{") - (char == "}")
            if char == "}" and depth <= 0:
                need(depth == 0 and i == len(line)-1, "block scope")
    need(depth == 0 and block.startswith("""
        let n = input.u32_word()? as usize;
        let cmap = input.word()? as usize;
        if n == 0 || n > 67108864 { return None; }
        let src = input.read_bytes(n)?;
        let mut dst = alloc_zeros_u8(n * 3)?;
        if src.len() != n || dst.len() != n * 3 { return None; }
        apply_color_map_gray_to_rgb(src.as_slice(), n, cmap, dst.as_mut_slice());"""), "preset decoder")
    for bits, method in [(16, "word"), (32, "u32_word")]:
        reads = ",".join(["self.byte()?"] * (bits//8))
        expected = f"fn{method}(&mutself)->Option<u{bits}>{{Some(u{bits}::from_le_bytes([{reads}]))}}"
        need(re.sub(r"\s+", "", source).count(expected) == 1, "word decoder")


def lower(source):
    head = "pub fn apply_color_map_gray_to_rgb("
    need(source.count(head) == 1, "selector function")
    fragment = source.split(head)[1].split("\n}", 1)[0]
    head, tail = fragment.split("let stops: [u8; 27] = ")
    need(head.rstrip().endswith("\n{") and "colormap: usize," in head
         and head.count("colormap") == 1, "selector parameter")
    code, use = tail.split("};", 1)
    need("colormap" not in use and "let stops" not in use and "stops[b0]" in use,
         "selector shadow")
    code = re.sub(r"//[^\n]*", "", code)
    cases = re.split(r"\}\s*else\s*", code)
    result = {}
    for i, case in enumerate(cases):
        m = re.fullmatch(r"\s*(?:if colormap == ([0-9]+)\s*)?\{\s*\[([0-9,\s]+)\]\s*", case)
        need(m and (m[1] is None) == (i == len(cases)-1), "selector grammar")
        key = None if m[1] is None else int(m[1])
        values = bytes(int(v) for v in m[2].split(","))
        need(key not in result and len(values) == 27, "branch shape")
        result[key] = values
    return result


def check_relation(values, tables, branches):
    need(set(values) == set(tables) and set(values.values()) == set(range(22)), "identifier domain")
    for name, code in values.items():
        # Header bytes 2..5 are arbitrary pixel-count bits. They are
        # consumed by the u32 reader before either identifier byte.
        low, high = code % 256, code // 256
        decoded = low | (high << 8)
        need(decoded == code and branches.get(decoded, branches[None]) == tables[name], name)


def verify():
    spec = load_spec(HERE / "constants_spec.json")
    trees = {m: ast.parse((PACKAGE / (m+".py")).read_bytes()) for m in MODULES}
    env = normalize(trees, spec)
    values = {key: value for key, (kind, value) in env.items()
              if key.startswith("COLORMAP_") and kind == "int"}
    python_path(trees["_imgproc"])
    cli = ROOT / "extra_cli/src/main.rt"
    vision = ROOT / "vision/src/lib.rt"
    cli_path(cli.read_text(encoding="utf8"))
    source = vision.read_text(encoding="utf8")
    tables = palettes()
    branches = lower(source)
    check_relation(values, tables, branches)
    for name, code in values.items():
        # Mutate one native branch to select a different valid RGB table.
        key = code if code in branches else None
        other = (code+1) % 22
        replacement = branches.get(other, branches[None])
        pattern = r"\[\s*" + r"\s*,\s*".join(map(str, branches[key])) + r"\s*\]"
        start = source.index("let stops: [u8; 27] = ")
        end = source.index("};", start)
        changed, count = re.subn(pattern, str(list(replacement)), source[start:end])
        need(count == 1, "ambiguous native table")
        invalid = lower(source[:start] + changed + source[end:])
        try:
            check_relation(values, tables, invalid)
        except ValueError as exc:
            need(str(exc) == name, "unrelated palette rejection")
        else:
            raise ValueError("missed branch substitution")
    h = hashlib.sha256()
    for path in [Path(__file__), HERE / "palette-contract.md", HERE / "palette_stops.txt",
                 HERE / "constants_spec.json", HERE / "constant_bindings.py",
                 *(PACKAGE / (m+".py") for m in MODULES), cli, vision,
                 ROOT / ".github/workflows/verify.yml"]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
