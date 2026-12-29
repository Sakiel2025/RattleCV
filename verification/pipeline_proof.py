"""Single-frame refinement of pipeline.Output for detect and nms."""
import ast
import hashlib
from pathlib import Path
from array_proof import HERE, ROOT, require, norm

CONTROLS = {"detect": ["wrong_index", "unstable", "cutoff_equality", "inclusive_iou", "classless"],
            "nms": ["inclusive_iou", "classless", "ties", "inverted_mask", "unstable", "cutoff_equality", "wrong_index"]}
SPECS = dict.fromkeys(CONTROLS, "pipeline/specs/Lib.antt::Output")


def python_routes(core, numpy, worker):
    def match(source, reference):
        nodes = ast.parse(source).body
        for f in ast.parse(reference).body:
            actual, = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == f.name]
            if ast.get_docstring(actual):
                actual.body.pop(0)
            require(ast.dump(f) == ast.dump(actual), f.name)

    match(core, """
def detect(rows, minimum=0, p=1, q=2):
    return run_batch([Frame(list(rows),minimum,p,q)])[0]

def _run_packet(packet,timeout=120):
    proc=subprocess.run(command(),input=packet,capture_output=True,timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"cvpipe returned {proc.returncode}: {proc.stderr[:300]!r}")
    return proc.stdout

def run_batch(frames,timeout=120):
    frames=list(frames)
    if len(frames)>65535:
        return [out for start in range(0,len(frames),65535) for out in run_batch(frames[start:start+65535],timeout)]
    output=_run_packet(encode(frames),timeout)
    result,one=[],[]
    for (i,) in struct.iter_unpack("<H",output):
        if i==65535:
            result.append(one)
            one=[]
        elif len(result)>=len(frames) or i>=len(frames[len(result)].rows):
            raise RuntimeError("invalid output index")
        else:
            one.append(i)
    if one or len(result)!=len(frames):
        raise RuntimeError("incorrect frame count")
    return result
""")
    match(numpy, r"""
def _check_words(a,name):
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if a.size and ((a.dtype.kind=="i" and a.min()<0) or (a.itemsize>2 and a.max()>65535)):
        raise ValueError(f"{name} must be in [0, 65535]")

def nms(boxes,scores,class_ids=None,*,minimum=0,p=1,q=2,worker=None):
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("nms requires rattlecv[numpy]") from exc
    boxes=np.asarray(boxes)
    scores=np.asarray(scores)
    if boxes.ndim!=2 or boxes.shape[1]!=4:
        raise ValueError("boxes must have shape (N, 4)")
    n=_word(len(boxes))
    minimum=_word(minimum)
    p,q=_threshold(p,q)
    if scores.shape!=(n,):
        raise ValueError("scores must have shape (N,)")
    _check_words(boxes,"boxes")
    _check_words(scores,"scores")
    if class_ids is not None:
        class_ids=np.asarray(class_ids)
        if class_ids.shape!=(n,):
            raise ValueError("class_ids must have shape (N,)")
        _check_words(class_ids,"class_ids")
    if (boxes[:,:2]>=boxes[:,2:]).any():
        raise ValueError("empty or reversed rectangle")
    words=np.empty(5+6*n,dtype="<u2")
    words[:5]=(1,n,minimum,p,q)
    rows=words[5:].reshape(n,6)
    rows[:,:4]=boxes
    rows[:,4]=0 if class_ids is None else class_ids
    rows[:,5]=scores
    packet=memoryview(words).cast("B")
    if worker is None:
        raw=_run_packet(packet)
        if len(raw)<2 or len(raw)%2 or raw[-2:]!=b"\xff\xff":
            raise RuntimeError("invalid cvpipe response")
        indices=np.frombuffer(raw,dtype="<u2")[:-1]
    else:
        raw,count=worker._exchange(packet,n)
        indices=np.frombuffer(raw,dtype="<u2",count=count)
    if len(indices)>n or (indices.size and indices.max()>=n):
        raise RuntimeError("invalid output index")
    return indices.astype(np.intp)
""")
    cls, = [n for n in ast.parse(worker).body if isinstance(n, ast.ClassDef) and n.name == "Worker"]
    match("\n".join(ast.unparse(f) for f in cls.body), """
def __init__(self):
    self.lock=threading.RLock()
    lib=c.CDLL(_lib_path())
    self.exchange=lib.rcv_exchange
    self.exchange.argtypes=[c.c_int,c.c_char_p,c.c_size_t,c.POINTER(c.c_uint16),c.c_size_t]
    self.exchange.restype=c.c_int
    self.sock,child=socket.socketpair()
    try:
        with child:
            self.proc=subprocess.Popen(command(),stdin=child,stdout=child)
    except BaseException:
        self.sock.close()
        raise

def _exchange(self,packet,n):
    data=packet
    if isinstance(packet,memoryview):
        data=c.cast(c.byref(c.c_char.from_buffer(packet)),c.c_char_p)
    result=(c.c_uint16*(n+1))()
    with self.lock:
        if self.sock.fileno()<0:
            raise RuntimeError("worker closed")
        count=self.exchange(self.sock.fileno(),data,len(packet),result,len(result))
        if count<0:
            self.close()
            raise OSError(-count,"cvpipe exchange failed")
        return result,count
""")


def transport(cli, bridge):
    require(norm(bridge.split("int rcv_exchange(", 1)[1].split("\n}", 1)[0]) == norm("""
    int fd, const unsigned char *buf, size_t len, uint16_t *out, size_t capacity) {
    if (!buf || !out || len < 10 || buf[0] != 1 || buf[1]) return -EINVAL;
    size_t n = buf[2] + 256u * buf[3];
    if (len != 10 + n * 12 || capacity < n + 1) return -EINVAL;
    while (len) {
        ssize_t k = send(fd, buf, len, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return k ? -errno : -EPIPE;
        buf += k;
        len -= k;
    }
    size_t used = 0;
    while (used < 2*(n+1)) {
        ssize_t k = recv(fd, (unsigned char *)out + used, 2*(n+1)-used, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return k ? -errno : -EPIPE;
        used += k;
        if (!(used % 2) && out[used/2-1] == UINT16_MAX) return (int)(used/2-1);
    }
    return -EPROTO;
"""), "exchange")
    header, row = [" ".join(f"let {field} = input.word()?;" for field in names.split())
                   for names in ("count minimum p q", "x1 y1 x2 y2 class_id score")]
    require(norm(cli[cli.index("fn frame("):]) == norm("""
fn frame(input: &mut Input) -> Option<()> {
    HEADER
    if q == 0 || p > q { return None; }
    let mut rows = Vec::new();
    for _ in 0..count {
        ROW
        let rect = Rect::try_new(x1,y1,x2,y2)?;
        rows.push(Detection { rect, class_id, score });
    }
    let kept = detect(rows.as_slice(),minimum,p,q);
    let mut out = Vec::new();
    for i in 0..kept.len() {
        if i >= kept.len() { return None; }
        let idx = kept[i];
        if idx >= 65535 { return None; }
        let bytes = (idx as u16).to_le_bytes();
        out.push(bytes[0]);
        out.push(bytes[1]);
    }
    out.push(255u8);
    out.push(255u8);
    let Ok(()) = io::write_all(1, out.as_slice()) else { return None; };
    Some(())
}
#[unconfined]
fn main() -> u8 {
    let mut input = Input { data:[0;8192], pos:0, size:0 };
    let Some(mut frames) = input.word() else { return 1; };
    loop {
        for _ in 0..frames {
            if frame(&mut input).is_none() { return 2; }
        }
        let Some(next) = input.word() else { return 0; };
        frames = next;
    }
}
""".replace("HEADER", header).replace("ROW", row)), "frame")
    require(norm("""fn byte(&mut self) -> Option<u8> {
        if self.pos >= self.size {
            let Ok(n) = io::read(0, &mut self.data) else { return None; };
            if n == 0 { return None; }
            self.size = n; self.pos = 0;
        }
        if self.pos >= self.data.len() { return None; }
        let b = self.data[self.pos]; self.pos += 1; Some(b)
    }""") in norm(cli) and "use pipeline::detect;" in cli, "reader")


def semantics(pipeline, output, sorting, decisions, rect):
    for text, law in (
        (pipeline, "pub fn detect(xs: &[Detection], minimum: u16, p: u16, q: u16) -> Vec<usize> requires { (0 < q) × (p ≤ q) } ensures { specs.Output xs.now minimum p q result }"),
        (rect, "Some r ↦ (r.x1 ≡ x1) × (r.y1 ≡ y1) × (r.x2 ≡ x2) × (r.y2 ≡ y2) | None ↦ (x2 ≤ x1) ⊎ (y2 ≤ y1)"),
        (output, "Output xs m p q out = (ids : List ℕ) × (mask : List Bool) × Correct xs m p q ids mask × (out ≡ emit ids mask (length mask))"),
        (output, "× Scores xs s (length xs) × Sorted s ids (length xs) × Split s ids m (length keep) × (length ys ≡ length keep) × Gather xs ids ys (length keep) × Ordered ys (length keep) × Prefix ys keep p q (length keep)"),
        (output, "cond (get_or mask i false) (out ++ (at ids i ∷ [])) out"),
        (sorting, "Before s x y = (at s y ≤ at s x) × (at s y ≡ at s x → x < y)"),
        (sorting, "Sorted s a n = ((i : ℕ) → i < n → at a i < n) × ((i j : ℕ) → i < j → j < n → Before s (at a i) (at a j)) × ((x : ℕ) → x < n → (i : ℕ) × (i < n) × (at a i ≡ x))"),
        (sorting, "High s a m k = (i : ℕ) → i < k → m ≤ at s (at a i)"),
        (sorting, "Split s a m k = (k ≤ length s) × High s a m k × ((i : ℕ) → k ≤ i → i < length s → at s (at a i) < m)"),
        (decisions, "eqb a.class_id b.class_id && ltb (u * p) (i * q)"),
        (decisions, "(v ≡ true → Clear xs keep i p q i) × (v ≡ false → (j : ℕ) × (j < i) × (get_or keep j false ≡ true) × (hit xs j i p q ≡ true))"),
    ):
        require(law in norm(text), law[:20])


def verify(shared):
    import rattlecv as cv
    from rattlecv import _core, _numpy
    require(cv.detect is _core.detect and cv.nms is _numpy.nms and _core.Frame._fields ==
            ("rows", "minimum", "p", "q") and all(getattr(_core, k) is getattr(_numpy, k)
            for k in ("_word", "_threshold", "_run_packet")), "binding")
    paths = [ROOT/p for p in ("python/rattlecv/_core.py", "python/rattlecv/_numpy.py", "python/native_worker.py",
                              "cli/src/main.rt", "native/bridge.c", "pipeline/src/lib.rt", "pipeline/specs/Lib.antt",
                              "sort/specs/Lib.antt", "rattlecv/specs/Lib.antt", "rattlecv/src/lib.rt")]
    core, numpy, worker, cli, bridge, *laws = [p.read_text(encoding="utf8") for p in paths]
    python_routes(core, numpy, worker)
    transport(cli, bridge)
    semantics(*laws)
    for n in range(65536):
        require(int.from_bytes(n.to_bytes(2, "little"), "little") == n, "word")
        require(2*(5+6*n) == 10+12*n < 2**31 and 2*(n+1) <= 131072, "capacity")
        require(n == 0 or n-1 < 65535, "delimiter")
    for fn, src, old, new, why in (
        (lambda s: python_routes(s, numpy, worker), core, "one.append(i)", "one.append(0)", "run_batch"),
        (lambda s: python_routes(core, s, worker), numpy, "rows[:, 5] = scores", "rows[:, 4] = scores", "nms"),
        (lambda s: python_routes(core, s, worker), numpy, "count=count", "count=count+1", "nms"),
        (lambda s: python_routes(core, numpy, s), worker, "n+1", "n", "_exchange"),
        (lambda s: transport(s, bridge), cli, "minimum,p,q", "minimum,q,p", "frame"),
        (lambda s: transport(s, bridge), cli, "out.push(bytes[0])", "out.push(bytes[1])", "frame"),
        (lambda s: transport(cli, s), bridge, "!(used % 2)", "(used % 2)", "exchange"),
        (lambda s: transport(cli, s), bridge, "buf += k", "buf += 1", "exchange"),
    ):
        try:
            fn(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == why, "wrong mutation")
        else:
            raise ValueError("missed "+why)
    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [*paths, Path(__file__), HERE/"pipeline-contract.md", HERE/"pipeline_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
