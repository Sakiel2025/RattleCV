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
    # Fix the complete initialization flow, including the optional SHM
    # setup. No later assignment may rebind the exchange function or peer.
    require(equal(init, """
def __init__(self, shm_bytes=0):
    from rattlecv._extra import _cmd
    self.lock = threading.RLock()
    self.shm_bytes = int(shm_bytes)
    self._shm_fd = -1
    self._shm_mm = None
    lib = c.CDLL(_lib_path())
    self.exchange_bytes = lib.rcv_exchange_bytes
    self.exchange_bytes.argtypes = [c.c_int, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
    self.exchange_bytes.restype = c.c_int
    self.exchange_hdr_bytes = lib.rcv_exchange_hdr_bytes
    self.exchange_hdr_bytes.argtypes = [
        c.c_int, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
    self.exchange_hdr_bytes.restype = c.c_int
    self.recv_exact = lib.rcv_recv_exact
    self.recv_exact.argtypes = [c.c_int, c.c_void_p, c.c_size_t]
    self.recv_exact.restype = c.c_int
    self.sock, child = socket.socketpair()
    try:
        pass_fds = ()
        if self.shm_bytes > 0:
            if self.shm_bytes > 1073741824:
                raise ValueError("shm_bytes must be <= 1 GiB")
            fd = os.memfd_create("rattlecv_shm", 0)
            os.ftruncate(fd, self.shm_bytes)
            self._shm_fd = fd
            self._shm_mm = mmap.mmap(fd, self.shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            pass_fds = (fd,)
        with child:
            self.proc = subprocess.Popen(_cmd(), stdin=child, stdout=child, pass_fds=pass_fds)
    except BaseException:
        self.sock.close()
        if self._shm_mm is not None:
            self._shm_mm.close()
            self._shm_mm = None
        if self._shm_fd >= 0:
            os.close(self._shm_fd)
            self._shm_fd = -1
        raise
"""), "bridge ABI or initialization")
    require(equal(method(cls, "close"), r"""
def close(self):
    with self.lock:
        if self.sock.fileno() >= 0:
            try:
                self.sock.sendall(b"\x00\x00")
            except OSError:
                pass
            self.sock.close()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        if self._shm_mm is not None:
            self._shm_mm.close()
            self._shm_mm = None
        if self._shm_fd >= 0:
            os.close(self._shm_fd)
            self._shm_fd = -1
"""), "error cleanup")


def verify():
    src = (ROOT / "python/native_worker.py").read_text(encoding="utf8")
    worker_contract(src)
    start = src.index("class ExtraWorker:")
    end = src.index("class ExtraWorkerPool:", start)
    fragment = src[start:end]
    for old, new, reason in [
        ("stdout=child,", "stdout=None,", "bridge ABI or initialization"),
        ("self.proc.kill()", "self.proc.wait()", "error cleanup"),
        ("in_ptr,\n                len(in_view),", "out_ptr,\n                len(in_view),", "buffer provenance"),
        ("out_ptr,\n                len(out_view),", "out_ptr,\n                len(in_view),", "buffer provenance"),
        ("self.exchange_bytes = lib.rcv_exchange_bytes", "self.exchange_bytes = lib.rcv_exchange", "bridge ABI or initialization"),
        ("self.exchange_into(payload, out)\n        return bytes(out)", "self.exchange_into(payload, out)\n        return bytes(payload)", "reply ownership"),
        ('raise OSError(-rc, "cvextra exchange failed")', 'return None', "exchange path"),
    ]:
        target = fragment.split("    def exchange_hdr_into(")[0] if reason == "exchange path" else fragment
        require(target.count(old) == 1, "ambiguous mutation " + reason)
        try:
            worker_contract(src[:start] + fragment.replace(old, new, 1) + src[end:])
        except ValueError as error:
            require(str(error) == reason, "unexpected rejection " + str(error))
        else:
            raise ValueError("missed worker mutation " + reason)


if __name__ == "__main__":
    verify()
    print("worker initialization, buffer provenance and seven mutations passed")
