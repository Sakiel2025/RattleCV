"""Header and shared-memory transports of the standard ExtraWorker.

Both join the byte stream of wire_proof.py. The header route sends a header
segment and a body segment in order through a poll loop of the same shape as
rcv_exchange_bytes. The shared-memory route copies the body through a memfd
region and keeps only the control frame on the socket. Fixed source templates
are checked; no C or Rattle code runs here.
"""
import ast
import re

from array_proof import require, selected, norm
from worker_proof import method, equal

BRIDGE = """int rcv_exchange_hdr_bytes(int fd,
                           const unsigned char *hdr, size_t hdr_len,
                           const unsigned char *body, size_t body_len,
                           unsigned char *out_buf, size_t out_len) {
    if ((hdr_len && !hdr) || (body_len && !body) || (out_len && !out_buf)) return -EINVAL;
    size_t total_in = hdr_len + body_len;
    size_t sent = 0;
    size_t recvd = 0;
    while (sent < total_in || recvd < out_len) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = 0;
        pfd.revents = 0;
        if (sent < total_in) pfd.events |= POLLOUT;
        if (recvd < out_len) pfd.events |= POLLIN;
        int rc = poll(&pfd, 1, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (pfd.revents & POLLOUT) {
            const unsigned char *ptr;
            size_t chunk;
            if (sent < hdr_len) {
                ptr = hdr + sent;
                chunk = hdr_len - sent;
            } else {
                ptr = body + (sent - hdr_len);
                chunk = total_in - sent;
            }
            ssize_t k = send(fd, ptr, chunk, MSG_DONTWAIT | MSG_NOSIGNAL);
            if (k > 0) {
                sent += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLIN | POLLHUP)) {
            ssize_t k = recv(fd, out_buf + recvd, out_len - recvd, MSG_DONTWAIT);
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

READ = """fn shm_read_into(fd: u32, offset: usize, buf: &mut Vec<u8>, n_bytes: usize) -> Option<()> {
    if offset > 1073741824 || n_bytes > 1073741824 { return None; }
    ensure_u8(buf, n_bytes)?;
    let mut done: usize = 0;
    while done < n_bytes {
        let slice = buf.as_mut_slice();
        if done >= slice.len() || n_bytes > slice.len() { return None; }
        let k = linux::pread64(fd, &mut slice[done..n_bytes], offset + done);
        if k <= 0 { return None; }
        done += k as usize;
    }
    Some(())
}"""

WRITE = """fn shm_write_all(fd: u32, offset: usize, data: &[u8]) -> Option<()> {
    let n_bytes = data.len();
    if offset > 1073741824 || n_bytes > 1073741824 { return None; }
    let mut done: usize = 0;
    while done < n_bytes {
        if done >= data.len() { return None; }
        let k = linux::pwrite64(fd, &data[done..n_bytes], offset + done);
        if k <= 0 { return None; }
        done += k as usize;
    }
    Some(())
}"""

ACK = """fn write_u16(v: u16) -> Option<()> {
    let buf = v.to_le_bytes();
    let Ok(()) = io::write_all(1, &buf) else { return None; };
    Some(())
}"""

# op 90: u16 inner opcode, u16 descriptor, u32 input and output offsets.
PREFIX = """if op == 90 {
        let inner = input.word()?;
        let shm_fd = input.word()? as u32;
        if shm_fd < 3 { return None; }
        let in_off = input.u32_word()? as usize;
        let out_off = input.u32_word()? as usize;
"""


def bridge(source):
    require(source.count("int rcv_exchange_hdr_bytes(") == 1, "header bridge definition")
    start = source.index("int rcv_exchange_hdr_bytes(")
    body = source[start:source.index("\n}", start)+2]
    require(body == BRIDGE, "header bridge control flow")
    # The receive half repeats the reviewed rcv_exchange_bytes loop.
    from wire_proof import BRIDGE as PLAIN
    PLAIN = PLAIN.replace("@recv@", "out_buf + recvd, out_len - recvd")
    first, last = "if (pfd.revents & (POLLIN | POLLHUP)) {", "if (pfd.revents & (POLLERR | POLLNVAL)) {"
    for text in (body, PLAIN):
        require(text.count(first) == 1 and text.count(last) == 1, "receive half")
    require(body[body.index(first):body.index(last)] == PLAIN[PLAIN.index(first):PLAIN.index(last)],
            "receive half")
    # Only the two segment expressions differ. sent counts bytes of the
    # concatenation hdr ++ body. A send starts at concatenation index sent
    # and stops at the end of its segment, so it never reorders the stream.
    selection = body[body.index("if (sent < hdr_len) {"):body.index("ssize_t k = send(")]
    require(norm(selection) == norm("""if (sent < hdr_len) {
                ptr = hdr + sent;
                chunk = hdr_len - sent;
            } else {
                ptr = body + (sent - hdr_len);
                chunk = total_in - sent;
            }
            """), "segment selection")
    for hdr_len in range(7):
        for body_len in range(7):
            stream = list(range(hdr_len+body_len))
            head, tail, total = stream[:hdr_len], stream[hdr_len:], hdr_len+body_len
            require(head + tail == stream and total == hdr_len + body_len, "concatenation")
            for sent in range(total):
                if sent < hdr_len:
                    seg, base, offset, chunk = head, 0, sent, hdr_len - sent
                else:
                    seg, base, offset, chunk = tail, hdr_len, sent - hdr_len, total - sent
                require(0 <= offset and offset + chunk <= len(seg) and base + offset == sent
                        and 0 < chunk <= total - sent, "segment bounds")
                require(seg[offset:offset+chunk] == stream[sent:sent+chunk], "segment bytes")
    return body


def worker(source):
    cls, = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "ExtraWorker"]
    props = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "has_shm"]
    require(len(props) == 1 and [d.id for d in props[0].decorator_list if isinstance(d, ast.Name)] == ["property"]
            and len(props[0].decorator_list) == 1, "shared memory flag")
    props[0].decorator_list = []
    require(equal(props[0], """
def has_shm(self):
    return self._shm_mm is not None and self.shm_bytes > 0
"""), "shared memory flag")
    require(equal(method(cls, "can_use_shm"), """
def can_use_shm(self, in_nbytes, out_nbytes):
    if not self.has_shm:
        return False
    aligned_in = (in_nbytes + 63) & ~63
    return aligned_in + out_nbytes <= self.shm_bytes
"""), "shared memory capacity")
    fn = method(cls, "exchange_hdr_into")
    require(ast.get_docstring(fn) is not None, "header call")
    fn.body = fn.body[1:]
    call = fn.body[-1].body[1].value
    args, call.args[1:] = call.args[1:], []
    require(equal(fn, """
def exchange_hdr_into(self, hdr, body_arr, out_arr):
    hdr_ptr = c.cast(c.c_char_p(hdr), c.c_void_p) if hdr else c.c_void_p(0)
    body_ptr = c.c_void_p(body_arr.ctypes.data) if body_arr.nbytes else c.c_void_p(0)
    out_ptr = c.c_void_p(out_arr.ctypes.data) if out_arr.nbytes else c.c_void_p(0)
    with self.lock:
        if self.sock.fileno() < 0:
            raise RuntimeError("extra worker closed")
        rc = self.exchange_hdr_bytes(self.sock.fileno())
        if rc < 0:
            self.close()
            raise OSError(-rc, "cvextra exchange failed")
"""), "header call")

    def expr(text):
        return ast.dump(ast.parse(text, mode="eval").body)

    # Each pointer is the data address of its owner and is paired with the
    # byte extent of the same owner, in the order fixed by the C prototype.
    require([ast.dump(a) for a in args] == [expr(s) for s in (
        "hdr_ptr", "len(hdr)", "body_ptr", "body_arr.nbytes", "out_ptr", "out_arr.nbytes")],
        "header arguments")
    fn = method(cls, "exchange_shm_into")
    require(ast.get_docstring(fn) is not None, "shared memory call")
    fn.body = fn.body[1:]
    require(equal(fn, """
def exchange_shm_into(self, inner_op, params_bytes, in_arr, out_arr, ack_len=2):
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
        rc = self.exchange_bytes(self.sock.fileno(), ctrl_ptr, len(ctrl), c.cast(ack_arr, c.c_void_p), ack_len)
        if rc < 0:
            self.close()
            raise OSError(-rc, "cvextra shm exchange failed")
        out_view = memoryview(out_arr).cast("B")
        out_view[:] = mm[out_off : out_off + out_len]
    return bytes(ack)
"""), "shared memory call")
    # The input occupies [0, in_len) and the output starts at the next
    # multiple of 64, so the regions are disjoint. The capacity test of
    # can_use_shm is exactly the guard of the copy, hence a selected
    # transfer never raises for lack of space and stays inside the region.
    for in_len in range(0, 200):
        out_off = (in_len + 63) & ~63
        require(out_off >= in_len and out_off % 64 == 0 and out_off - in_len < 64, "output offset")
        for out_len in range(0, 200, 7):
            for size in (0, out_off + out_len - 1, out_off + out_len, 1 << 20):
                aligned_in = (in_len + 63) & ~63
                capacity = aligned_in + out_len <= size
                guard = out_off + out_len > size
                require(capacity == (not guard) and aligned_in == out_off, "capacity guard")
                if capacity:
                    require(out_off + out_len <= size, "region extent")


def native(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    for name, text in (("shm_read_into", READ), ("shm_write_all", WRITE), ("write_u16", ACK)):
        signature = text.split("{")[0].strip()
        require(cli.count(signature) == 1, "duplicate "+name)
        start = cli.index(signature)
        require(norm(cli[start:cli.index("\n}", start)+2]) == norm(text), name)
    require(selected(cli, 90).startswith(norm(PREFIX)), "shared memory prefix")
    # Both loops move exactly n_bytes between the buffer prefix and the file
    # interval [offset, offset+n_bytes): each call offers the slice from
    # done to n_bytes at file position offset+done, and a transfer of k
    # positive bytes advances done by k. Every composition of n_bytes into
    # positive transfers covers the buffer indices in order, exactly once.
    def compositions(n):
        if n == 0:
            yield ()
            return
        for first in range(1, n+1):
            for rest in compositions(n-first):
                yield (first,)+rest

    for n_bytes in range(1, 8):
        for parts in compositions(n_bytes):
            done, covered = 0, []
            for k in parts:
                require(0 < k <= n_bytes-done, "short transfer")
                covered += list(range(done, done+k))
                done += k
            require(done == n_bytes and covered == list(range(n_bytes)), "loop coverage")


def verify(bridge_source, worker_source, cli):
    """Check both transports of this checkout and reject their mutations."""
    bridge(bridge_source)
    worker(worker_source)
    native(cli)
    for check, src, old, new, why in [
        (bridge, bridge_source, "ptr = body + (sent - hdr_len);", "ptr = body + sent;", "header bridge control flow"),
        (worker, worker_source, "len(hdr),\n                body_ptr,\n                body_arr.nbytes,",
         "body_arr.nbytes,\n                body_ptr,\n                len(hdr),", "header arguments"),
        (worker, worker_source, "aligned_in = (in_nbytes + 63) & ~63", "aligned_in = in_nbytes",
         "shared memory capacity"),
        (worker, worker_source, "out_view[:] = mm[out_off : out_off + out_len]", "out_view[:] = mm[0 : out_len]",
         "shared memory call"),
        (native, cli, "let k = linux::pwrite64(fd, &data[done..n_bytes], offset + done);",
         "let k = linux::pwrite64(fd, &data[done..n_bytes], offset);", "shm_write_all"),
        (native, cli, "let k = linux::pread64(fd, &mut slice[done..n_bytes], offset + done);",
         "let k = linux::pread64(fd, &mut slice[0..n_bytes], offset + done);", "shm_read_into"),
    ]:
        require(old in src, "absent mutation "+why)
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == why, "unrelated failure "+why)
        else:
            raise ValueError("missed "+why)
