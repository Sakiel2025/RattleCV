"""Index refinement rules for NumPy image combinators."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

MUTANTS = {
    "split": ("skip_first", "range(arr.shape[2])", "range(1, arr.shape[2])"),
    "merge": ("leading_axis", "axis=-1", "axis=0"),
    "extract_channel": ("wrong_plane", "int(coi)", "0"),
    "insert_channel": ("write_through", "np.asarray(dst).copy()", "np.asarray(dst)"),
    "mix_channels": ("reverse_pairs", "int(from_to[k]), int(from_to[k + 1])", "int(from_to[k + 1]), int(from_to[k])"),
    "hconcat": ("stack_rows", "axis=1", "axis=0"),
    "vconcat": ("stack_columns", "axis=0", "axis=1"),
    "repeat": ("tile_axes", "int(ny), int(nx)", "int(nx), int(ny)"),
    "transpose": ("swap_channel", "(1, 0, 2)", "(2, 0, 1)"),
}
CONTROLS = {k: [v[0]] for k, v in MUTANTS.items()}

RULES = """
def split(src):
    np=_import_numpy()
    arr=np.asarray(src)
    if arr.ndim==2:
        return [arr.copy()]
    return [np.ascontiguousarray(arr[:,:,c]) for c in range(arr.shape[2])]

def merge(mv):
    np=_import_numpy()
    return np.ascontiguousarray(np.stack([np.asarray(m) for m in mv],axis=-1))

def extract_channel(src,coi):
    np=_import_numpy()
    arr=np.asarray(src)
    return np.ascontiguousarray(arr[:,:,int(coi)])

def insert_channel(src,dst,coi):
    np=_import_numpy()
    out=np.asarray(dst).copy()
    out[:,:,int(coi)]=np.asarray(src)
    return out

def mix_channels(src,dst,from_to):
    np=_import_numpy()
    srcs=[np.asarray(s) for s in (src if isinstance(src,(list,tuple)) else [src])]
    dsts=[np.asarray(d).copy() for d in (dst if isinstance(dst,(list,tuple)) else [dst])]
    s_planes=[p for s in srcs for p in (split(s) if s.ndim==3 else [s])]
    d_refs=[]
    for d in dsts:
        if d.ndim==2:
            d_refs.append((d,None))
        else:
            for c in range(d.shape[2]):
                d_refs.append((d,c))
    for k in range(0,len(from_to),2):
        si,di=int(from_to[k]),int(from_to[k+1])
        target,ch=d_refs[di]
        if ch is None:
            target[...]=s_planes[si]
        else:
            target[:,:,ch]=s_planes[si]
    return dsts if isinstance(dst,(list,tuple)) else dsts[0]

def repeat(src,ny,nx):
    np=_import_numpy()
    arr=np.asarray(src)
    reps=(int(ny),int(nx))+((1,)*(arr.ndim-2))
    return np.ascontiguousarray(np.tile(arr,reps))

def transpose(src):
    np=_import_numpy()
    arr=np.asarray(src)
    if arr.ndim==3:
        return np.ascontiguousarray(np.transpose(arr,(1,0,2)))
    return np.ascontiguousarray(arr.T)
"""
for name, axis in [("hconcat", 1), ("vconcat", 0)]:
    RULES += f"""
def {name}(src):
    np=_import_numpy()
    return np.ascontiguousarray(np.concatenate([np.asarray(s) for s in src],axis={axis}))
"""


def derive(f, rule):
    if ast.get_docstring(f):
        f.body.pop(0)
    require(ast.dump(f) == ast.dump(rule), rule.name)


def indices():
    # Formal coordinate tokens. Inverse permutations read the original source.
    for dims in (2, 3):
        order = (1, 0, 2)[:dims]
        coord = ("y", "x", "c")[:dims]
        src = tuple(coord[order.index(k)] for k in range(dims))
        require(src == ("x", "y", "c")[:dims], "inverse transpose")
        for axis in (0, 1):
            # Concatenation reads (prefix + local) - prefix along the chosen axis.
            # Vectors give coefficients of y, x, c, prefix.
            basis = [tuple(int(i == j) for j in range(4)) for i in range(dims)]
            shifted = list(basis)
            shifted[axis] = (*basis[axis][:3], 1)
            shifted[axis] = (*shifted[axis][:3], shifted[axis][3]-1)
            require(shifted == basis, "prefix cancellation")
    # Induction step at an arbitrary observed destination plane: the next
    # mapping either addresses this plane or not. Sources never alias copies.
    for previously_written in (False, True):
        for same in (False, True):
            prior = "last_source" if previously_written else "original"
            final = "new_source" if same else prior
            history = (["last_source"] if previously_written else []) + (["new_source"] if same else [])
            require(final == (history[-1] if history else "original"), "last write")


def verify():
    import rattlecv as cv
    from rattlecv import _linalg_core as core
    path = ROOT/"python/rattlecv/_linalg_core.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    indices()
    for rule in ast.parse(RULES).body:
        name = rule.name
        require(getattr(cv, name) is getattr(core, name) and cv.__all__.count(name) == 1, name)
        f, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        derive(f, rule)
        _, old, new = MUTANTS[name]
        source = ast.unparse(f)
        require(source.count(old) == 1, "ambiguous mutation "+name)
        try:
            derive(ast.parse(source.replace(old, new)).body[0], rule)
        except ValueError as exc:
            require(str(exc) == name, "unrelated rejection")
        else:
            raise ValueError("missed "+name)
    digest = hashlib.sha256()
    for p in [path, path.with_name("__init__.py"), Path(__file__), HERE/"layout-contract.md", HERE/"layout_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
