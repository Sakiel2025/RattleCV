"""Linux x86-64 persistent worker and multi-worker pool with optional shared memory."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import mmap
import os
from pathlib import Path
import socket
import struct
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
    """Persistent Linux x86-64 worker for cvextra (resize, vision, metrics, tracker, codecs).

    When ``shm_bytes > 0``, allocates a Linux memfd shared-memory region (passed to ``cvextra``
    on fd 3) so large images bypass socket framing via ``pread64``/``pwrite64``.
    """

    def __init__(self, shm_bytes=0):
        from rattlecv._extra import _cmd

        self.lock = threading.RLock()
        self.shm_bytes = int(shm_bytes)
        self._shm_fd = -1
        self._shm_mm = None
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
                self.proc = subprocess.Popen(
                    _cmd(),
                    stdin=child,
                    stdout=child,
                    pass_fds=pass_fds,
                )
        except BaseException:
            self.sock.close()
            if self._shm_mm is not None:
                self._shm_mm.close()
                self._shm_mm = None
            if self._shm_fd >= 0:
                os.close(self._shm_fd)
                self._shm_fd = -1
            raise

    @property
    def has_shm(self):
        return self._shm_mm is not None and self.shm_bytes > 0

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

    def exchange_var(self, hdr, body, resp_hdr_len, body_len_fn):
        """Send hdr + body, read resp_hdr_len bytes, compute body_len via body_len_fn(resp_hdr), then read body."""
        hdr_ptr = c.cast(c.c_char_p(hdr), c.c_void_p) if hdr else c.c_void_p(0)
        body_view = memoryview(body).cast("B")
        body_ptr = c.c_void_p(0)
        if len(body_view):
            if isinstance(body, bytes):
                body_arr = c.c_char_p(body)
                body_ptr = c.cast(body_arr, c.c_void_p)
            elif not body_view.readonly:
                body_arr = (c.c_char * len(body_view)).from_buffer(body_view)
                body_ptr = c.cast(body_arr, c.c_void_p)
            else:
                body_arr = c.c_char_p(body_view.tobytes())
                body_ptr = c.cast(body_arr, c.c_void_p)
        resp_hdr = bytearray(resp_hdr_len)
        resp_hdr_arr = (c.c_char * resp_hdr_len).from_buffer(resp_hdr)
        with self.lock:
            if self.sock.fileno() < 0:
                raise RuntimeError("extra worker closed")
            rc = self.exchange_hdr_bytes(
                self.sock.fileno(),
                hdr_ptr,
                len(hdr),
                body_ptr,
                len(body_view),
                c.cast(resp_hdr_arr, c.c_void_p),
                resp_hdr_len,
            )
            if rc < 0:
                self.close()
                raise OSError(-rc, "cvextra variable header exchange failed")
            body_len = int(body_len_fn(bytes(resp_hdr)))
            out_body = bytearray(body_len)
            if body_len > 0:
                out_arr = (c.c_char * body_len).from_buffer(out_body)
                rc2 = self.recv_exact(self.sock.fileno(), c.cast(out_arr, c.c_void_p), body_len)
                if rc2 < 0:
                    self.close()
                    raise OSError(-rc2, "cvextra variable body recv failed")
            return bytes(resp_hdr), bytes(out_body)

    def can_use_shm(self, in_nbytes, out_nbytes):
        if not self.has_shm:
            return False
        aligned_in = (in_nbytes + 63) & ~63
        return aligned_in + out_nbytes <= self.shm_bytes

    def exchange_shm_into(self, inner_op, params_bytes, in_arr, out_arr, ack_len=2):
        """Transfer in_arr -> memfd -> cvextra(op=90) -> memfd -> out_arr with ack_len-byte socket ACK."""
        in_len = in_arr.nbytes
        out_len = out_arr.nbytes
        in_off = 0
        out_off = (in_len + 63) & ~63
        if not self.has_shm or out_off + out_len > self.shm_bytes:
            raise ValueError("shm buffer too small or disabled")
        ctrl = struct.pack("<HHHII", 90, inner_op, self._shm_fd, in_off, out_off) + params_bytes
        ack = bytearray(ack_len)
        ack_arr = (c.c_char * ack_len).from_buffer(ack)
        ctrl_ptr = c.cast(c.c_char_p(ctrl), c.c_void_p)
        with self.lock:
            if self.sock.fileno() < 0 or self._shm_mm is None:
                raise RuntimeError("extra worker closed")
            mm = self._shm_mm
            mm[in_off : in_off + in_len] = memoryview(in_arr).cast("B")
            rc = self.exchange_bytes(
                self.sock.fileno(),
                ctrl_ptr,
                len(ctrl),
                c.cast(ack_arr, c.c_void_p),
                ack_len,
            )
            if rc < 0:
                self.close()
                raise OSError(-rc, "cvextra shm exchange failed")
            out_view = memoryview(out_arr).cast("B")
            out_view[:] = mm[out_off : out_off + out_len]
        return bytes(ack)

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

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ExtraWorkerPool:
    """Multi-core parallel pool of persistent cvextra workers with optional shared memory.

    Supports both multi-frame batch parallelism (``map``) and strip-parallel single-image
    acceleration (``resize``, ``gaussian_blur_3x3``, ``median_blur_3x3``, ``sobel_mag_3x3``,
    ``erode_3x3``, ``dilate_3x3``, ``rgb_to_gray``, ``threshold_binary``).
    """

    def __init__(self, num_workers=None, shm_bytes=16 * 1024 * 1024):
        if num_workers is None:
            num_workers = max(1, min(os.cpu_count() or 1, 8))
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        self.num_workers = int(num_workers)
        self.shm_bytes = int(shm_bytes)
        self.workers = [ExtraWorker(shm_bytes=self.shm_bytes) for _ in range(self.num_workers)]
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)

    def map(self, fn, items):
        """Run ``fn(item, worker)`` in parallel across pool workers, preserving order."""
        items = list(items)
        if not items:
            return []
        if self.num_workers == 1 or len(items) == 1:
            return [fn(item, self.workers[0]) for item in items]
        futures = [
            self._executor.submit(fn, item, self.workers[i % self.num_workers])
            for i, item in enumerate(items)
        ]
        return [f.result() for f in futures]

    def _strip_neighborhood(self, image, op_fn, halo=1):
        import numpy as np

        src = np.ascontiguousarray(image)
        h = src.shape[0]
        if self.num_workers == 1 or h < self.num_workers * 8:
            return op_fn(src, self.workers[0])
        n = min(self.num_workers, h // 4)
        out = np.empty_like(src)
        bounds = [(i * h // n, (i + 1) * h // n) for i in range(n)]

        def _run_strip(idx):
            y0, y1 = bounds[idx]
            s0 = max(0, y0 - halo)
            s1 = min(h, y1 + halo)
            strip = np.ascontiguousarray(src[s0:s1])
            res = op_fn(strip, self.workers[idx])
            trim_top = y0 - s0
            out[y0:y1] = res[trim_top : trim_top + (y1 - y0)]

        futures = [self._executor.submit(_run_strip, i) for i in range(n)]
        for f in futures:
            f.result()
        return out

    def gaussian_blur_3x3(self, image):
        from rattlecv._imgproc import gaussian_blur_3x3 as _op
        return self._strip_neighborhood(image, lambda img, w: _op(img, worker=w), halo=1)

    def median_blur_3x3(self, image):
        from rattlecv._imgproc import median_blur_3x3 as _op
        return self._strip_neighborhood(image, lambda img, w: _op(img, worker=w), halo=1)

    def sobel_mag_3x3(self, image):
        from rattlecv._imgproc import sobel_mag_3x3 as _op
        return self._strip_neighborhood(image, lambda img, w: _op(img, worker=w), halo=1)

    def erode_3x3(self, image):
        from rattlecv._imgproc import erode_3x3 as _op
        return self._strip_neighborhood(image, lambda img, w: _op(img, worker=w), halo=1)

    def dilate_3x3(self, image):
        from rattlecv._imgproc import dilate_3x3 as _op
        return self._strip_neighborhood(image, lambda img, w: _op(img, worker=w), halo=1)

    def rgb_to_gray(self, image):
        import numpy as np
        from rattlecv._imgproc import rgb_to_gray as _op

        src = np.ascontiguousarray(image)
        h = src.shape[0]
        if self.num_workers == 1 or h < self.num_workers * 4:
            return _op(src, worker=self.workers[0])
        n = min(self.num_workers, h)
        out = np.empty((h, src.shape[1]), dtype=np.uint8)
        bounds = [(i * h // n, (i + 1) * h // n) for i in range(n)]

        def _run_strip(idx):
            y0, y1 = bounds[idx]
            out[y0:y1] = _op(np.ascontiguousarray(src[y0:y1]), worker=self.workers[idx])

        futures = [self._executor.submit(_run_strip, i) for i in range(n)]
        for f in futures:
            f.result()
        return out

    def threshold_binary(self, image, thresh, maxval=255):
        from rattlecv._imgproc import threshold_binary as _op
        return self._strip_neighborhood(
            image, lambda img, w: _op(img, thresh, maxval=maxval, worker=w), halo=0
        )

    def resize_batch(self, images, dsize, interpolation="linear_opencv"):
        from rattlecv._resize import resize as _resize
        return self.map(lambda img, w: _resize(img, dsize, interpolation, worker=w), images)

    def letterbox_batch(self, images, dsize=(640, 640), color=114, *, swap_rb=False):
        from rattlecv._imgproc import letterbox as _letterbox
        return self.map(
            lambda img, w: _letterbox(img, dsize=dsize, color=color, swap_rb=swap_rb, worker=w),
            images,
        )

    def close(self):
        self._executor.shutdown(wait=True)
        for w in self.workers:
            w.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
