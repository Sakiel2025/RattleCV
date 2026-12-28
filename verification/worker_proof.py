"""Restricted refinement for ExtraWorker.exchange(bytes, positive_length).

The tracked template fixes control flow. The interpreter below derives buffer
provenance and sizes at the ctypes call. No C function is executed here.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def method(cls, name):
    found = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name]
    require(len(found) == 1 and not found[0].decorator_list, "method " + name)
    return found[0]


def equal(actual, source):
    return ast.dump(actual) == ast.dump(ast.parse(source).body[0])


def worker_contract(source):
    cls = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "ExtraWorker"]
    require(len(cls) == 1 and not cls[0].bases and not cls[0].decorator_list, "worker class")
    cls = cls[0]
    require(equal(method(cls, "exchange"), """
def exchange(self, payload, out_len):
    out = bytearray(out_len)
    self.exchange_into(payload, out)
    return bytes(out)
"""), "reply ownership")
    fn = method(cls, "exchange_into")
    # Discard only the docstring. Reject unsupported statements even in the
    # branches eliminated by the bytes and positive-length preconditions.
    require(ast.get_docstring(fn) is not None, "method shape")
    fn.body = fn.body[1:]
    require(isinstance(fn.body[-1], ast.With) and len(fn.body[-1].body) == 3,
            "lock scope")
    assignment = fn.body[-1].body[1]
    require(isinstance(assignment, ast.Assign) and isinstance(assignment.value, ast.Call)
            and len(assignment.value.args) == 5, "bridge arity")
    args = assignment.value.args[1:]
    assignment.value.args[1:] = []
    require(equal(fn, """
def exchange_into(self, payload, out_buf):
    in_view = memoryview(payload).cast("B")
    out_view = memoryview(out_buf).cast("B")
    in_ptr = c.c_void_p(0)
    if len(in_view):
        if isinstance(payload, bytes):
            in_arr = c.c_char_p(payload)
            in_ptr = c.cast(in_arr, c.c_void_p)
        elif not in_view.readonly:
            in_arr = (c.c_char * len(in_view)).from_buffer(in_view)
            in_ptr = c.cast(in_arr, c.c_void_p)
        else:
            in_arr = c.c_char_p(in_view.tobytes())
            in_ptr = c.cast(in_arr, c.c_void_p)
    out_ptr = c.c_void_p(0)
    if len(out_view):
        out_arr = (c.c_char * len(out_view)).from_buffer(out_view)
        out_ptr = c.cast(out_arr, c.c_void_p)
    with self.lock:
        if self.sock.fileno() < 0:
            raise RuntimeError("extra worker closed")
        rc = self.exchange_bytes(self.sock.fileno())
        if rc < 0:
            self.close()
            raise OSError(-rc, "cvextra exchange failed")
"""), "exchange path")
    # len(memoryview(...).cast("B")) is the byte extent. For bytes,
    # c_char_p retains its owner and the explicit size includes embedded
    # NULs. from_buffer shares the writable bytearray until the call returns.
    names = {"in_ptr": ("ptr", "request"), "out_ptr": ("ptr", "reply")}
    views = {"in_view": "request", "out_view": "reply"}

    def derive(arg):
        if isinstance(arg, ast.Name) and arg.id in names:
            return names[arg.id]
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name)
                and arg.func.id == "len" and len(arg.args) == 1 and not arg.keywords
                and isinstance(arg.args[0], ast.Name) and arg.args[0].id in views):
            return "size", views[arg.args[0].id]
        raise ValueError("unsupported buffer argument")

    require([derive(arg) for arg in args] == [
        ("ptr", "request"), ("size", "request"), ("ptr", "reply"), ("size", "reply")
    ], "buffer provenance")
    init = method(cls, "__init__")
    # Check the FFI declaration and subprocess bindings, keeping initialization
    # of unrelated SHM and variable-size protocols outside this derivation.
    def contiguous(block, pattern):
        statements = [ast.dump(n) for n in block]
        expected = [ast.dump(n) for n in ast.parse(pattern).body]
        return sum(statements[i:i+len(expected)] == expected for i in range(len(block))) == 1

    require(contiguous(init.body, """
lib = c.CDLL(_lib_path())
self.exchange_bytes = lib.rcv_exchange_bytes
self.exchange_bytes.argtypes = [c.c_int, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
self.exchange_bytes.restype = c.c_int
"""), "bridge ABI")
    require(contiguous(init.body, "self.sock, child = socket.socketpair()"), "socket pair")
    require(isinstance(init.body[-1], ast.Try) and contiguous(init.body[-1].body, """
with child:
    self.proc = subprocess.Popen(_cmd(), stdin=child, stdout=child, pass_fds=pass_fds)
"""), "worker peer")


def verify():
    src = (ROOT / "python/native_worker.py").read_text(encoding="utf8")
    worker_contract(src)
    start = src.index("class ExtraWorker:")
    end = src.index("    def exchange_hdr_into(", start)
    fragment = src[start:end]
    for old, new, reason in [
        ("in_ptr,\n                len(in_view),", "out_ptr,\n                len(in_view),", "buffer provenance"),
        ("out_ptr,\n                len(out_view),", "out_ptr,\n                len(in_view),", "buffer provenance"),
        ("self.exchange_bytes = lib.rcv_exchange_bytes", "self.exchange_bytes = lib.rcv_exchange", "bridge ABI"),
        ("self.exchange_into(payload, out)\n        return bytes(out)", "self.exchange_into(payload, out)\n        return bytes(payload)", "reply ownership"),
        ('raise OSError(-rc, "cvextra exchange failed")', 'return None', "exchange path"),
    ]:
        require(fragment.count(old) == 1, "ambiguous mutation " + reason)
        try:
            worker_contract(src[:start] + fragment.replace(old, new) + src[end:])
        except ValueError as error:
            require(str(error) == reason, "unexpected rejection " + str(error))
        else:
            raise ValueError("missed worker mutation " + reason)


if __name__ == "__main__":
    verify()
    print("worker buffer provenance and five mutations passed")
