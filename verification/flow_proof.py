"""Checked .flo structural rules and byte-address coefficients."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

CONTROLS = {"write_optical_flow": ["swap_dimensions", "big_endian_payload"],
            "read_optical_flow": ["transpose_dimensions", "skip_partial_chunk"]}
RULES = """
def write_optical_flow(path,flow):
    np=_import_numpy()
    fl=np.ascontiguousarray(flow,dtype="<f4")
    h,w,c=fl.shape
    if c!=2:
        raise ValueError("flow must have shape (H, W, 2)")
    if max(w,h)>2147483647:
        raise ValueError("flow dimensions exceed signed 32-bit range")
    with open(path,"wb") as f:
        f.write(b"PIEH")
        f.write(struct.pack("<2i",w,h))
        f.write(fl.tobytes())

def read_optical_flow(path):
    np=_import_numpy()
    with open(path,"rb") as f:
        tag=f.read(4)
        if tag!=b"PIEH":
            raise ValueError("invalid .flo header")
        shape=f.read(8)
        if len(shape)!=8:
            raise ValueError("truncated .flo dimensions")
        w,h=struct.unpack("<2i",shape)
        if w<0 or h<0:
            raise ValueError("negative .flo dimension")
        remaining=w*h*8
        payload=bytearray()
        while remaining:
            chunk=f.read(min(remaining,1048576))
            if not chunk:
                raise ValueError("truncated .flo data")
            payload.extend(chunk)
            remaining-=len(chunk)
        data=np.frombuffer(payload,dtype="<f4").reshape(h,w,2).copy()
    return data
"""


def laws():
    import struct
    # Basis (1, y*w, x, component). Header, C order, two binary32s per pixel.
    item = struct.calcsize("<f")
    require((len(b"PIEH")+struct.calcsize("<2i"), 2*item, 2*item, item) ==
            (12, 8, 8, 4), "byte address")
    # Basis (total, consumed, chunk). Invariant consumed + remaining = total.
    consumed_next = (0, 1, 1)
    remaining_next = (1, -1, -1)
    require(tuple(a+b for a, b in zip(consumed_next, remaining_next)) == (1, 0, 0), "chunk step")
    require(2**31-1 == 2147483647 and 0 < 1048576 < 2**31, "dimension and read bounds")


def verify():
    import rattlecv as cv
    from rattlecv import _video_photo as m
    path = ROOT/"python/rattlecv/_video_photo.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    laws()
    for rule in ast.parse(RULES).body:
        name = rule.name
        require(getattr(cv, name) is getattr(m, name) and cv.__all__.count(name) == 1, name)
        f, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if ast.get_docstring(f):
            f.body.pop(0)
        require(ast.dump(f) == ast.dump(rule), name)
        source = ast.unparse(f)
        changes = [("'<2i', w, h", "'<2i', h, w"), ("'<f4'", "'>f4'")] if name.startswith("write") else [
            ("reshape(h, w, 2)", "reshape(w, h, 2)"), ("remaining -= len(chunk)", "remaining -= 1048576")]
        for old, new in changes:
            require(source.count(old) == 1, old)
            mutant, = ast.parse(source.replace(old, new)).body
            require(ast.dump(mutant) != ast.dump(rule), "missed "+old)
    digest = hashlib.sha256()
    for p in [path, path.with_name("__init__.py"), Path(__file__), HERE/"flow-contract.md", HERE/"flow_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
