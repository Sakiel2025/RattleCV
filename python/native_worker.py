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
