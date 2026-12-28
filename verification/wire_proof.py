"""Source-linked op 42 frame lemma. No assumption of correct arbitrary workers.

Each (field, bit) is a free Boolean variable. Equality of the resulting
vectors is an identity for every valuation, including the maximal u32 box.
Includes validation and handler selection under the documented I/O assumptions.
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


def prove_guards(fn):
    # Reject changes to coercion, exception order, tuple binding or loop scope.
    template = ast.parse("""
def rect32_iou_above(a, b, p, q, *, worker=None):
    a, b = tuple(a), tuple(b)
    if len(a) != 4 or len(b) != 4:
        raise ValueError("each rectangle must have four coordinates")
    a, b = tuple(map(operator.index, a)), tuple(map(operator.index, b))
    p, q = operator.index(p), operator.index(q)
    for x1, y1, x2, y2 in (a, b):
        if False:
            raise ValueError("expected a nondegenerate u32 rectangle")
    if False:
        raise ValueError("expected 0 <= p <= q <= 65535 with q positive")
""").body[0]
    require(not fn.decorator_list and ast.get_docstring(fn) is not None
            and len(fn.body) == 11 and ast.dump(fn.args) == ast.dump(template.args),
            "wrapper shape")
    prefix = fn.body[1:-4]
    require(isinstance(prefix[4], ast.For) and len(prefix[4].body) == 1
            and isinstance(prefix[4].body[0], ast.If) and isinstance(prefix[5], ast.If),
            "guard location")
    rectangle, fraction = prefix[4].body[0].test, prefix[5].test
    template.body[4].body[0].test = rectangle
    template.body[5].test = fraction
    require(all(ast.dump(x) == ast.dump(y) for x, y in zip(prefix, template.body)),
            "input normalization")

    # Translate the complement of each exception guard to integer constraints.
    # Each pair is (left, relation, right). Reject all other AST constructs.
    def clauses(node, positive):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return clauses(node.operand, not positive)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And if positive else ast.Or):
            return set().union(*(clauses(child, positive) for child in node.values))
        require(isinstance(node, ast.Compare) and (positive or len(node.ops) == 1),
                "unsupported predicate")
        terms = []
        for t in [node.left, *node.comparators]:
            require(isinstance(t, ast.Name) or
                    (isinstance(t, ast.Constant) and type(t.value) is int), "integer term")
            terms.append(t.id if isinstance(t, ast.Name) else t.value)
        ops = {ast.Lt: "<", ast.LtE: "<="} if positive else {ast.Eq: "!="}
        require(all(type(o) in ops for o in node.ops), "unsupported relation")
        return {(a, ops[type(o)], b) for a, o, b in zip(terms, node.ops, terms[1:])}

    bounds = set()
    for axis in "xy":
        lo, hi = axis + "1", axis + "2"
        bounds.update([(0, "<=", lo), (lo, "<", hi), (hi, "<=", 2**32 - 1)])
    require(clauses(rectangle, False) == bounds, "rectangle domain")
    # With 0 <= p <= q, exclusion of zero is equivalent to positivity.
    require(clauses(fraction, False) == {(0, "<=", "p"), ("p", "<=", "q"),
            ("q", "<=", 2**16 - 1), ("q", "!=", 0)}, "fraction domain")


def prove_dispatch(cli):
    # Only accept the current restricted sequence of independent if blocks.
    # No string literals, macros containing braces, or block comments in this fragment.
    source = re.sub(r"//[^\n]*", "", cli)
    signature = "fn handle(op: u16, input: &mut Input, scratch: &mut Scratch) -> Option<()> {"
    require(source.count(signature) == 1, "handler")
    prefix, marker, rest = source.split(signature)[1].partition("if op == 42 {")
    require(marker and '"' not in prefix and "/*" not in prefix, "handler syntax")
    depth = 0
    for line in prefix.splitlines():
        line = line.strip()
        if not line:
            continue
        if depth == 0:
            require(re.fullmatch(r"if op (?:==|>=) [0-9]+(?: \|\| op == [0-9]+)* \{", line),
                    "unsupported dispatch")
            for relation, literal in re.findall(r"op (==|>=) ([0-9]+)", line):
                require(not (42 == int(literal) if relation == "==" else 42 >= int(literal)),
                        "shadowed opcode")
        for i, char in enumerate(line):
            depth += (char == "{") - (char == "}")
            if char == "}" and depth <= 0:
                require(depth == 0 and i == len(line)-1, "dispatch nesting")
    require(depth == 0 and rest.startswith("\n"), "dispatch nesting")
    require(source.count("""fn write_u8(v: u8) -> Option<()> {
    let buf = [v];
    let Ok(()) = io::write_all(1, &buf) else { return None; };
    Some(())
}""") == 1, "reply byte")



def prove(py, cli):
    funcs = [n for n in ast.parse(py).body if isinstance(n, ast.FunctionDef)
             and n.name == "rect32_iou_above"]
    require(len(funcs) == 1, "ambiguous wrapper")
    fn = funcs[0]
    prove_guards(fn)
    prove_dispatch(cli)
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


def prove_stream(extra, cli, lengths=(38, 40)):
    # Lower the one-shot subprocess call to a frame followed by a zero opcode.
    run = [n for n in ast.parse(extra).body if isinstance(n, ast.FunctionDef)
           and n.name == "_run"]
    expected = ast.parse("""
def _run(payload: bytes) -> bytes:
    proc = subprocess.run(_cmd(), input=payload + struct.pack("<H", 0), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"cvextra failed with exit code {proc.returncode}: {proc.stderr.decode(errors='replace')}")
    return proc.stdout
""").body[0]
    require(len(run) == 1 and ast.dump(run[0]) == ast.dump(expected), "one-shot frame")
    source = re.sub(r"//[^\n]*", "", cli)
    require(source.count("""fn byte(&mut self) -> Option<u8> {
        if self.pos >= self.size {
            let Ok(n) = io::read(0, &mut self.data) else { return None; };
            if n == 0 { return None; }
            self.size = n;
            self.pos = 0;
        }
        if self.pos >= self.data.len() { return None; }
        let b = self.data[self.pos];
        self.pos += 1;
        Some(b)
    }""") == 1, "byte transition")
    require(source.count("""fn main() -> u8 {
    let mut input = Input { data: [0; 65536], pos: 0, size: 0 };
    let mut scratch = Scratch {
        src: Vec::new(),
        dst: Vec::new(),
        x0: Vec::new(),
        x1: Vec::new(),
        fx: Vec::new(),
    };
    loop {
        let Some(op) = input.word() else { return 0; };
        if op == 0 { return 0; }
        if handle(op, &mut input, &mut scratch).is_none() { return 2; }
    }
}""") == 1, "main loop")
    # A state (base, size, pos) represents the slice [base, base+size)
    # of the symbolic stream held in Input.data. Merge equal states after
    # every byte. All positive short reads are possible, independently.
    for length in lengths:
        states = {(0, 0, 0)}
        for offset in range(length):
            successors = set()
            for base, size, pos in states:
                require(0 <= pos <= size and base + pos == offset, "stream invariant")
                reads = ((base + size, n, 0) for n in range(1, length-offset+1)) if pos == size else [(base, size, pos)]
                for start, count, index in reads:
                    require(start + index == offset and index < count <= 65536, "stream identity")
                    successors.add((start, count, index+1))
            require(successors, "empty transition")
            states = successors
        require(all(base + pos == length and pos == size for base, size, pos in states),
                "unconsumed frame")



# Fixed C control flow reviewed for rcv_exchange_bytes. Only the pointer
# offsets and remaining lengths below are translated as variable expressions.
BRIDGE = """int rcv_exchange_bytes(int fd, const unsigned char *in_buf, size_t in_len,
                       unsigned char *out_buf, size_t out_len) {
    if ((in_len && !in_buf) || (out_len && !out_buf)) return -EINVAL;
    size_t sent = 0;
    size_t recvd = 0;
    while (sent < in_len || recvd < out_len) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = 0;
        pfd.revents = 0;
        if (sent < in_len) pfd.events |= POLLOUT;
        if (recvd < out_len) pfd.events |= POLLIN;
        int rc = poll(&pfd, 1, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (pfd.revents & POLLOUT) {
            ssize_t k = send(fd, @send@, MSG_DONTWAIT | MSG_NOSIGNAL);
            if (k > 0) {
                sent += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLIN | POLLHUP)) {
            ssize_t k = recv(fd, @recv@, MSG_DONTWAIT);
            if (k > 0) {
                recvd += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            return -EIO;
        }
    }
    return 0;
}"""


def prove_bridge(source):
    require(source.count("int rcv_exchange_bytes(") == 1, "bridge definition")
    start = source.index("int rcv_exchange_bytes(")
    body = source[start:source.index("\n}", start)+2]
    pattern = re.escape(BRIDGE)
    for key, buf, length in [("send", "in_buf", "in_len"), ("recv", "out_buf", "out_len")]:
        pattern = pattern.replace("@" + key + "@", re.escape(buf + " + ") +
                                  "(sent|recvd|0)" + re.escape(", " + length + " - ") +
                                  "(sent|recvd|0)")
    match = re.fullmatch(pattern, body)
    require(match is not None, "bridge control flow")
    # Overapproximate readiness by allowing either positive transfer at
    # every state. Retry events stutter. Fatal errors never return success.
    reachable = {(0, 0)}
    for sent in range(39):
        for recvd in range(2):
            require((sent, recvd) in reachable, "missing bridge state")
            env = {"sent": sent, "recvd": recvd, "0": 0}
            for send, size, done, group in [(True, 38, sent, 1), (False, 1, recvd, 3)]:
                if done == size:
                    continue
                offset = env[match[group]]
                remaining = size - env[match[group+1]]
                require(offset == done and remaining == size - done, "bridge slice")
                for k in range(1, remaining+1):
                    # The next stream slice follows the existing prefix with no gap.
                    require(offset+k <= size, "bridge bounds")
                    reachable.add((sent+k, recvd) if send else (sent, recvd+k))
    require(len(reachable) == 78, "bridge domain")


def verify():
    py = (ROOT / "python/rattlecv/_imgproc.py").read_text(encoding="utf8")
    cli = (ROOT / "extra_cli/src/main.rt").read_text(encoding="utf8")
    extra = (ROOT / "python/rattlecv/_extra.py").read_text(encoding="utf8")
    bridge = (ROOT / "native/bridge.c").read_text(encoding="utf8")
    prove_bridge(bridge)
    bridge = bridge.split("// Zero-copy header", 1)[0]
    prove(py, cli)
    prove_stream(extra, cli)
    for source, old, new, reason in [
        (bridge, 'in_buf + sent, in_len - sent, MSG_DONTWAIT | MSG_NOSIGNAL);', 'in_buf + 0, in_len - sent, MSG_DONTWAIT | MSG_NOSIGNAL);', "bridge slice"),
        (bridge, 'out_buf + recvd, out_len - recvd, MSG_DONTWAIT);', 'out_buf + recvd, out_len - sent, MSG_DONTWAIT);', "bridge slice"),
        (extra, 'input=payload + struct.pack("<H", 0)', 'input=payload + struct.pack("<H", 1)', "one-shot frame"),
        (cli, 'self.pos += 1;', 'self.pos += 2;', "byte transition"),
        (cli, 'if op == 0 { return 0; }', 'if op >= 42 { return 0; }', "main loop"),
        (py, '0 <= x1 < x2 <= 0xffffffff and 0 <= y1', '0 <= x1 <= x2 <= 0xffffffff and 0 <= y1', "rectangle domain"),
        (py, '0 <= p <= q <= 65535 or q == 0:', '0 <= p <= q <= 65535 or q == 1:', "fraction domain"),
        (cli, 'if op >= 43 {', 'if op >= 42 {', "shadowed opcode"),
        (cli, 'let buf = [v];', 'let buf = [0];', "reply byte"),
        (py, '42, *a, *b, p, q)', '42, *b, *a, p, q)', "coordinate mapping"),
        (py, '42, *a, *b, p, q)', '42, *a, *b, q, p)', "fraction mapping"),
        (cli, 'rect32_iou_above(&a, &b, p, q) { 1 }', 'rect32_iou_above(&a, &b, p, q) { 0 }', "Boolean correspondence"),
    ]:
        require(source.count(old) == 1, "ambiguous mutation")
        mutant = source.replace(old, new)
        try:
            if source is bridge:
                prove_bridge(mutant)
            elif source is extra:
                prove_stream(mutant, cli)
            elif source is py:
                prove(mutant, cli)
            else:
                prove(py, mutant)
                prove_stream(extra, mutant)
        except WireError as exc:
            require(str(exc) == reason, "unrelated rejection")
        else:
            raise WireError("undetected mutation: " + reason)


if __name__ == "__main__":
    verify()
    print("op 42 guards, dispatch, stream identity, bridge slices and twelve mutations passed")
