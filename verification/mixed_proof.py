"""Connect typed Python branches to byte, masked, binary64 and Q8 postconditions."""
import ast
import hashlib
import re
from pathlib import Path
from array_proof import ROOT, HERE, norm, selected, require, prove_stream

CONTROLS = {"add": ["wrong_ieee_sum"], "subtract": ["wrong_ieee_difference"],
            "pixel_min": ["wrong_float_min", "wrong_min_lane"],
            "pixel_max": ["wrong_float_max", "wrong_max_lane"],
            "absdiff": ["wrong_ieee_absdiff", "wrong_absdiff_simd"],
            "add_weighted": ["wrong_ieee_weighted", "wrong_q8_round"],
            "convert_scale_abs": ["wrong_convert_scale_abs"]}
SPECS = {k: "vision/specs/Lib.antt::"+("extremum_sample" if k.startswith("pixel_") else
         "convert_scale_abs_spec" if k == "convert_scale_abs" else "arith_sample") for k in CONTROLS}
MODES = {"add": (0, 103, 0), "subtract": (1, 71, 1), "pixel_min": (6, 104, 5),
         "pixel_max": (7, 104, 6), "absdiff": (8, 79, 4)}
KERNELS = {103: ("sat_add_simd_u8", "sat_add_u8_spec"), 71: ("saturating_sub_simd_u8", "sat_sub_u8_spec"),
           79: ("absdiff_simd_u8", "absdiff_u8_spec"), 104: ("min_max_simd_u8", "minmax_u8_spec"),
           83: ("add_weighted_q8_u8", "blend_sample"), 106: ("convert_scale_abs_i32", "convert_scale_abs_spec")}


def wrappers(py):
    tree = ast.parse(py)

    def check(code):
        ref, = ast.parse(code).body
        impl, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ref.name]
        if ast.get_docstring(impl):
            ref.body.insert(0, impl.body[0])
        require(ast.dump(impl) == ast.dump(ref), ref.name)

    start = """
    aa=np.ascontiguousarray(a)
    bb=np.ascontiguousarray(b)
    if aa.dtype==np.uint8 and bb.dtype==np.uint8 and aa.shape==bb.shape:
"""
    bounded = """
        n=aa.size
        if not 1<=n<=201326592:
            raise ValueError("array size must be in [1, 201326592]")
"""
    for name, (masked, op, mode) in MODES.items():
        header = f"struct.pack('<HIH',104,n,{mode-5})" if op == 104 else f"struct.pack('<HI',{op},n)"
        payload = header+"+aa.tobytes()+bb.tobytes()"
        fast = bounded+f"""
        out=np.empty_like(aa)
        payload={payload}
        return _exec(payload,out,worker)
""" if op == 79 else f"""
        n=int(aa.size)
        out=np.empty(aa.shape,dtype=np.uint8)
        _exec({payload},out,worker)
        return out
"""
        check(f"""
def {name}(a,b,*,mask=None,worker=None):
    np=_import_numpy()
    if mask is not None:
        return _masked_core_op(np,a,b,mask,{masked},worker)
{start}{fast}
    res=_elemwise_f64_exec({mode},aa,bb,worker=worker)
    if aa.dtype==np.uint8 and (bb.ndim==0 or bb.dtype==np.uint8):
        return np.clip(np.rint(res),0.,255.).astype(np.uint8)
    if aa.dtype==np.float32 and bb.dtype in (np.float32,np.uint8,np.int32,np.int64):
        return res.astype(np.float32,copy=False)
    return res
""")
    check(f"""
def add_weighted(a,alpha,b,beta,gamma=0.,*,worker=None):
    np=_import_numpy()
{start}{bounded}
        aq=int(round(float(alpha)*256.))
        bq=int(round(float(beta)*256.))
        gq=int(round(float(gamma)*256.))
        out=np.empty_like(aa)
        payload=struct.pack('<HI3i',83,n,aq,bq,gq)+aa.tobytes()+bb.tobytes()
        return _exec(payload,out,worker)
    res=_elemwise_f64_exec(7,aa,bb,p0=alpha,p1=beta,p2=gamma,worker=worker)
    if aa.dtype==np.float32 and bb.dtype in (np.float32,np.uint8):
        return res.astype(np.float32,copy=False)
    return res
""")
    check("""
def convert_scale_abs(image,alpha=1.,beta=0.,*,worker=None):
    np=_import_numpy()
    arr=np.ascontiguousarray(np.asarray(image,dtype=np.int32))
    n=int(arr.size)
    alpha_q8=int(round(float(alpha)*256.))
    beta_q8=int(round(float(beta)*256.))
    out=np.empty(arr.shape,dtype=np.uint8)
    _exec(struct.pack('<HIii',106,n,alpha_q8,beta_q8)+arr.astype('<i4').tobytes(),out,worker)
    return out
""")


def routes(cli, vision):
    cli = re.sub(r"//[^\n]*", "", cli)
    imports, = re.findall(r"use vision::\{([^}]+)\}", cli)
    require("fn i32_word(&mut self) -> Option<i32> { Some(i32::from_le_bytes([self.byte()?, self.byte()?, self.byte()?, self.byte()?])) }"
            in norm(cli), "signed reader")
    for op, (kernel, spec) in KERNELS.items():
        require(kernel in set(map(str.strip, imports.split(","))), kernel)
        params = {104: ["mode"], 83: ["alpha_q8", "beta_q8", "gamma_q8"], 106: ["alpha_q8", "beta_q8"]}.get(op, [])
        body = f"if op == {op} {{ let n = input.u32_word()? as usize; "
        for p in params:
            body += f"let {p} = input."+("word" if p == "mode" else "i32_word")+"()?; "
        guard = ("n == 0 || " if op in (71, 79, 83) else "")+("n > 67108864" if op == 106 else "n > 201326592")
        body += "if "+guard+(" || mode > 1" if op == 104 else "")+" { return None; } "
        if op == 106:
            inputs = ["src_i"]
            body += "let mut src_i: Vec<i32> = Vec::with_capacity(n); let mut i: usize = 0; while i < n { src_i.push(input.i32_word()?); i += 1; } "
        elif op in (79, 83):
            inputs = ["a", "scratch.src"]
            body += "let mut a: Vec<u8> = Vec::with_capacity(n); read_into_u8(input, &mut a, n)?; read_into_u8(input, &mut scratch.src, n)?; "
        else:
            inputs = ["a" if op == 71 else "scratch.src", "b"]
            body += ("let a = input.read_bytes(n)?; " if op == 71 else "read_into_u8(input, &mut scratch.src, n)?; ")
            body += "let b = input.read_bytes(n)?; "
        body += "ensure_u8(&mut scratch.dst, n)?; if "+" || ".join(x+".len() != n" for x in inputs+["scratch.dst"])+" { return None; } "
        args = [x+".as_slice()" for x in inputs]+["n"]+["mode as u8" if p == "mode" else p for p in params]
        body += kernel+"("+", ".join(args+["scratch.dst.as_mut_slice()"])+"); "
        body += "let Ok(()) = io::write_all(1, scratch.dst.as_slice()) else { return None; }; return Some(()); }"
        require(selected(cli, op) == body, f"op{op}")
        src = ["src"] if op == 106 else ["a", "b"]
        lengths = " × ".join(f"(length {x}.now ≡ n)" for x in src)
        arguments = " ".join([x+".now" for x in src]+params)
        contract = f"requires {{ (n ≤ 201326592) × {lengths} × (length dst.old ≡ n) }} ensures {{ (length dst.new ≡ n) × specs.ElemSpec dst.new n (specs.{spec} {arguments}) }}"
        definition, = re.findall(r"pub fn "+kernel+r"\((.*?)\n\{", vision, re.S)
        require(norm(definition).endswith(contract), spec)


def equations(spec):
    spec = norm(re.sub(r"--[^\n]*", "", spec))
    for law in (
        "sat_add_u8_spec a b i = min (get_or a i 0 + get_or b i 0) 255",
        "sat_sub_u8_spec a b i = get_or a i 0 - get_or b i 0",
        "absdiff_u8_spec a b i = max (get_or a i 0) (get_or b i 0) - min (get_or a i 0) (get_or b i 0)",
        "minmax_u8_spec a b mode i = cond (eqb mode 0) (min_u8_spec a b i) (max_u8_spec a b i)",
        "min_u8_spec a b i = min (get_or a i 0) (get_or b i 0)",
        "max_u8_spec a b i = max (get_or a i 0) (get_or b i 0)",
        "blend_sample a b p q r i = blend_value (get_or a i 0) (get_or b i 0) p q r",
        "blend_value x y p q r = min (positive_part ((pos x *ℤ p) +ℤ (pos y *ℤ q) +ℤ r +ℤ pos 128) / 256) 255",
        "convert_scale_abs_spec src aq bq i = convert_scale_abs_val (get_or src i (pos 0)) aq bq",
        "convert_scale_abs_val s aq bq = min ((magnitude (s *ℤ aq +ℤ bq) + 128) / 256) 255",
        "cond (eqb sub_op 6) (min va vb) (cond (eqb sub_op 7) (max va vb) (max va vb - min va vb))))))))",
    ):
        require(law in spec, law.split()[0])
    require((2**31)**2+2**31 < 2**63 and 511*2**31+128 < 2**63, "Q8 bounds")


def verify(shared):
    import rattlecv as cv
    from rattlecv import _imgproc
    for name in CONTROLS:
        require(getattr(cv, name) is getattr(_imgproc, name) and cv.__all__.count(name) == 1, name)
    paths = [ROOT/p for p in ("python/rattlecv/_imgproc.py", "extra_cli/src/main.rt",
                              "vision/specs/Lib.antt", "vision/src/lib.rt", "python/rattlecv/_extra.py")]
    py, cli, spec, vision, extra = [p.read_text(encoding="utf8") for p in paths]
    wrappers(py)
    routes(cli, vision)
    equations(spec)
    prove_stream(extra, cli, (6, 8, 14, 18))
    for name, (masked, op, mode) in MODES.items():
        for old in (f"_masked_core_op(np, a, b, mask, {masked}, worker)", f"_elemwise_f64_exec({mode}, aa, bb, worker=worker)"):
            try:
                wrappers(py.replace(old, "None"))
            except ValueError as exc:
                require(str(exc) == name, "wrong mutation")
            else:
                raise ValueError("missed "+name)
    for old, why in [("r +ℤ pos 128", "blend_value"), ("bq) + 128", "convert_scale_abs_val")]:
        try:
            equations(spec.replace(old, old.replace("128", "127")))
        except ValueError as exc:
            require(str(exc) == why, "wrong rounding mutation")
        else:
            raise ValueError("missed "+why)
    digest = hashlib.sha256(shared.encode("ascii"))
    for p in [*paths, Path(__file__), HERE/"mixed-contract.md", HERE/"mixed_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
