"""Broadcast and binary64 wire refinement for op 192."""
import ast
import hashlib
import re
import struct
from pathlib import Path
from array_proof import ROOT, HERE, selected, norm, require, prove_stream

CONTROLS = {"multiply": ["wrong_ieee_product"], "divide": ["wrong_divide_cutoff"],
            "scale_add": ["wrong_ieee_scale_add"], "magnitude": ["wrong_ieee_magnitude"],
            "sqrt": ["wrong_sqrt_fallback"], "patch_nans": ["wrong_nan_replacement", "wrong_float_dispatch"],
            "compare_mask": ["wrong_compare_eq"]}
SPECS = {k: "vision/specs/Lib.antt::"+{"patch_nans": "patched_sample", "compare_mask": "compare_value"}.get(
    k, "arith_sample") for k in CONTROLS}
CALLS = {
    "multiply": ("src1,src2,scale=1.0", 2, "src1,src2,p0=scale"),
    "divide": ("src1,src2,scale=1.0", 3, "src1,src2,p0=scale"),
    "scale_add": ("src1,alpha,src2", 8, "src1,src2,p0=alpha"),
    "magnitude": ("x,y", 9, "x,y"),
    "sqrt": ("src", 14, "src"),
    "patch_nans": ("src,val=0.0", 15, "src,p0=val"),
}


def wrappers(py):
    tree = ast.parse(py)
    def check(code):
        ref = ast.parse(code).body[0]
        f, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == ref.name]
        if ast.get_docstring(f):
            ref.body.insert(0, f.body[0])
        require(ast.dump(f) == ast.dump(ref), ref.name)
    for name, (args, mode, actual) in CALLS.items():
        check(f"def {name}({args},*,worker=None): return _elemwise_f64_exec({mode},{actual},worker=worker)")
    check("""
def compare_mask(src1,src2,cmpop=CMP_EQ,*,worker=None):
    np=_import_numpy()
    op_idx=18+max(0,min(5,int(cmpop)))
    return _elemwise_f64_exec(op_idx,src1,src2,worker=worker).astype(np.uint8)
""")
    check("""
def _elemwise_f64_exec(sub_op,a,b=None,p0=1.0,p1=0.0,p2=0.0,*,worker=None):
    np=_import_numpy()
    aa=np.asarray(a,dtype=np.float64)
    if b is None:
        bb=np.zeros_like(aa,dtype=np.float64)
        shape=aa.shape
    else:
        bb_in=np.asarray(b,dtype=np.float64)
        aa,bb=np.broadcast_arrays(aa,bb_in)
        shape=aa.shape
    a_c=np.ascontiguousarray(aa,dtype="<f8").ravel()
    b_c=np.ascontiguousarray(bb,dtype="<f8").ravel()
    n=len(a_c)
    out=np.empty(n,dtype="<f8")
    _exec(struct.pack("<2HI3d",192,sub_op,n,float(p0),float(p1),float(p2))+a_c.tobytes()+b_c.tobytes(),out,worker)
    return out.reshape(shape).astype(np.float64,copy=False)
""")


def route(cli):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require("elemwise_f64" in set(map(str.strip, imports.split(","))), "import")
    seq = ", ".join(["self.byte()?"]*8)
    require("fn u64_word(&mut self) -> Option<u64> { Some(u64::from_le_bytes([ "+seq+", ])) }"
            in norm(cli), "u64")
    require(selected(cli, 192) == norm("""if op == 192 {
        let sub_op = input.word()? as usize; let n = input.u32_word()? as usize;
        let p0 = f64::from_bits(input.u64_word()?);
        let p1 = f64::from_bits(input.u64_word()?);
        let p2 = f64::from_bits(input.u64_word()?);
        if n > 16777216 { return None; }
        let mut a: Vec<f64> = Vec::with_capacity(n);
        let mut b: Vec<f64> = Vec::with_capacity(n);
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let mut i1: usize = 0; while i1 < n { a.push(f64::from_bits(input.u64_word()?)); out.push(0.0); i1 += 1; }
        let mut i2: usize = 0; while i2 < n { b.push(f64::from_bits(input.u64_word()?)); i2 += 1; }
        if a.len() != n || b.len() != n || out.len() != n { return None; }
        elemwise_f64(sub_op, a.as_slice(), b.as_slice(), n, p0, p1, p2, out.as_mut_slice());
        let mut out_b: Vec<u8> = Vec::with_capacity(n * 8);
        let mut k: usize = 0; while k < n { for bt in out[k].to_bits().to_le_bytes() { out_b.push(bt); } k += 1; }
        let Ok(()) = io::write_all(1, out_b.as_slice()) else { return None; };
        return Some(());
    }"""), "op192")


def bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def theorem(spec, vision):
    head = vision.split("pub fn elemwise_f64(")[1].split("\n{")[0]
    require(norm(head).endswith(norm("""requires {
        (n ≤ 16777216) × (length a.now ≡ n) × (length b.now ≡ n) × (length out.old ≡ n) }
        ensures { (length out.new ≡ n)
        × (sub_op ≡ 15 → specs.FloatPrefix out.new n (specs.patched_sample a.now p0))
        × (((sub_op ≡ 5) ⊎ (sub_op ≡ 6) ⊎ ((18 ≤ sub_op) × (sub_op ≤ 23)))
           → specs.FloatPrefix out.new n (specs.extremum_sample a.now b.now sub_op))
        × (((sub_op ≤ 4) ⊎ ((7 ≤ sub_op) × (sub_op ≤ 9)) ⊎ (sub_op ≡ 14))
           → specs.RoundedPrefix out.new n (specs.arith_sample sub_op a.now b.now p0 p1 p2)) }""")), "kernel")
    text = norm(spec)
    for equation in [
        "FloatPrefix dst n f = (i : ℕ) → i < n → get_or dst i f64_zero ≡ f i",
        "RoundedPrefix dst n f = (i : ℕ) → i < n → canonicalize (get_or dst i f64_zero) ≡ f i",
        "patch_value x replacement = cond (eq x x) x replacement",
        "patched_sample src replacement i = patch_value (get_or src i f64_zero) replacement",
        "extremum_sample a b mode i = extremum_value (get_or a i f64_zero) (get_or b i f64_zero) mode",
        "extremum_value x y mode = cond (eqb mode 5) (cond (lt x y) x y) "
        "(cond (eqb mode 6) (cond (lt y x) x y) (compare_value x y mode))",
        "arith_sample op a b p q r i = arith_value op (get_or a i f64_zero) (get_or b i f64_zero) p q r",
    ]:
        require(equation in text, "sample")
    expected = "compare_value x y mode = let flag = "
    for m, rel in enumerate(("eq x y", "lt y x", "le y x", "lt x y", "le x y"), 18):
        expected += f"cond (eqb mode {m}) ({rel}) ("
    require(expected+f"ne x y))))) in cond flag (of_bits binary64 {bits(255.)}) f64_zero" in text, "compare")
    arithmetic = """arith_value op a b alpha beta bias =
        let x = canonicalize a in let y = canonicalize b in let p = canonicalize alpha in
        let t = canonicalize beta in let z = canonicalize bias in
        let plus = Arithmetic.add binary64 in let times = Arithmetic.mul binary64 in """
    quotient = "Arithmetic.div binary64 (times p x) y"
    ops = [(0, "plus x y"), (1, "Arithmetic.sub binary64 x y"), (2, "times p (times x y)"),
           (4, "with_sign false (Arithmetic.sub binary64 x y)"), (7, "plus (plus (times p x) (times t y)) z"),
           (8, "plus (times p x) y"), (14, "cond (lt f64_zero a) (Arithmetic.sqrt binary64 x) f64_zero"),
           (3, f"cond (lt (of_bits binary64 {bits(1e-300)}) b) ({quotient}) "
               f"(cond (lt b (of_bits binary64 {bits(-1e-300)})) ({quotient}) f64_zero)")]
    for mode, expr in ops:
        arithmetic += f"cond (eqb op {mode}) ({expr}) ("
    arithmetic += "Arithmetic.sqrt binary64 (plus (times x x) (times y y))"+")"*len(ops)
    require(norm(arithmetic) in text, "rounded expression")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc, _linalg_core as core
    for key in CONTROLS:
        require(getattr(cv, key) is getattr(core, key) and cv.__all__.count(key) == 1, key)
    require(core._exec is _imgproc._exec and core.CMP_EQ == 0 and
            core._elemwise_f64_exec is _imgproc._elemwise_f64_exec, "binding")
    paths = [ROOT/p for p in ("python/rattlecv/_linalg_core.py", "extra_cli/src/main.rt",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py")]
    py, cli, spec, vision, extra = [p.read_text(encoding="utf8") for p in paths]
    wrappers(py)
    route(cli)
    theorem(spec, vision)
    prove_stream(extra, cli, (32, 34))
    for name, (_, mode, _) in CALLS.items():
        try:
            wrappers(py.replace(f"return _elemwise_f64_exec({mode},", "return _elemwise_f64_exec(99,"))
        except ValueError as exc:
            require(str(exc) == name, "wrong dispatch failure")
        else:
            raise ValueError("missed "+name)
    for check, src, old, new, why in [
        (wrappers, py, "18 + max(0", "19 + max(0", "compare_mask"),
        (wrappers, py, "a_c.tobytes() + b_c.tobytes()", "b_c.tobytes() + a_c.tobytes()", "_elemwise_f64_exec"),
        (route, cli, "out[k].to_bits().to_le_bytes()", "out[k].to_bits().to_be_bytes()", "op192"),
        (lambda s: theorem(s, vision), spec, "times p (times x y)", "times (times p x) y", "rounded expression"),
    ]:
        try:
            check(src.replace(old, new))
        except ValueError as exc:
            require(str(exc) == why, "wrong mutation "+str(exc))
        else:
            raise ValueError("missed "+why)
    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [*paths, Path(__file__), HERE/"float-contract.md", HERE/"float_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
