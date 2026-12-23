"""Linux x86-64 persistent worker. Each instance supports one request at a time."""
import ctypes as c
import os
from pathlib import Path
import socket
import subprocess
import threading
from rattlecv import command, encode


def _lib_path():
    custom = os.environ.get("RATTLECV_LIB")
    if custom:
        return custom
    import rattlecv
    bundled = Path(rattlecv.__file__).resolve().parent / "_bin" / "librcv.so"
    if bundled.is_file():
        return str(bundled)
    return str(Path(__file__).resolve().parents[1] / "build/librcv.so")


class Worker:
    def __init__(self):
        self.lock = threading.RLock()
        lib = c.CDLL(_lib_path())
        self.exchange = lib.rcv_exchange
        self.exchange.argtypes = [c.c_int,c.c_char_p,c.c_size_t,c.POINTER(c.c_uint16),c.c_size_t]
        self.exchange.restype = c.c_int
        self.sock, child = socket.socketpair()
        try:
            with child:
                self.proc = subprocess.Popen(command(), stdin=child, stdout=child)
        except BaseException:
            self.sock.close()
            raise

    def detect(self, frame):
        packet = encode([frame])
        result, count = self._exchange(packet, len(frame.rows))
        return result[:count]

    def _exchange(self, packet, n):
        # The NumPy encoder owns a writable byte view for this entire call.
        # Pass its address to the bridge without materializing Python bytes.
        data = packet
        if isinstance(packet, memoryview):
            data = c.cast(c.byref(c.c_char.from_buffer(packet)), c.c_char_p)
        result = (c.c_uint16 * (n+1))()
        with self.lock:
            if self.sock.fileno()<0:
                raise RuntimeError("worker closed")
            count = self.exchange(self.sock.fileno(),data,len(packet),result,len(result))
            if count < 0:
                self.close()
                raise OSError(-count,"cvpipe exchange failed")
            return result, count

    def close(self):
        with self.lock:
            self.sock.close()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


class ExtraWorker:
    """Persistent Linux x86-64 worker for cvextra (resize, vision, metrics, tracker)."""

    def __init__(self):
        from rattlecv._extra import _cmd

        self.lock = threading.RLock()
        lib = c.CDLL(_lib_path())
        self.exchange_bytes = lib.rcv_exchange_bytes
        self.exchange_bytes.argtypes = [
            c.c_int,
            c.c_void_p,
            c.c_size_t,
            c.c_void_p,
            c.c_size_t,
        ]
        self.exchange_bytes.restype = c.c_int
        self.exchange_hdr_bytes = lib.rcv_exchange_hdr_bytes
        self.exchange_hdr_bytes.argtypes = [
            c.c_int,
            c.c_void_p,
            c.c_size_t,
            c.c_void_p,
            c.c_size_t,
            c.c_void_p,
            c.c_size_t,
        ]
        self.exchange_hdr_bytes.restype = c.c_int
        self.sock, child = socket.socketpair()
        try:
            with child:
                self.proc = subprocess.Popen(_cmd(), stdin=child, stdout=child)
        except BaseException:
            self.sock.close()
            raise

    def exchange_into(self, payload, out_buf):
        """Send payload bytes/memoryview and receive exactly len(out_buf) bytes into writable out_buf."""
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
            rc = self.exchange_bytes(
                self.sock.fileno(),
                in_ptr,
                len(in_view),
                out_ptr,
                len(out_view),
            )
            if rc < 0:
                self.close()
                raise OSError(-rc, "cvextra exchange failed")

    def exchange(self, payload, out_len):
        out = bytearray(out_len)
        self.exchange_into(payload, out)
        return bytes(out)

    def exchange_hdr_into(self, hdr, body_arr, out_arr):
        """Zero-copy send of header bytes + C-contiguous NumPy array directly into C-contiguous out_arr."""
        hdr_ptr = c.cast(c.c_char_p(hdr), c.c_void_p) if hdr else c.c_void_p(0)
        body_ptr = c.c_void_p(body_arr.ctypes.data) if body_arr.nbytes else c.c_void_p(0)
        out_ptr = c.c_void_p(out_arr.ctypes.data) if out_arr.nbytes else c.c_void_p(0)
        with self.lock:
            if self.sock.fileno() < 0:
                raise RuntimeError("extra worker closed")
            rc = self.exchange_hdr_bytes(
                self.sock.fileno(),
                hdr_ptr,
                len(hdr),
                body_ptr,
                body_arr.nbytes,
                out_ptr,
                out_arr.nbytes,
            )
            if rc < 0:
                self.close()
                raise OSError(-rc, "cvextra exchange failed")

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

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
