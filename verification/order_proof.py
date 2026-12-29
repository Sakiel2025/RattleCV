"""Derive axis order, first extremum and first range violation under NumPy primitives."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

MUTANTS = {
    "sort": ("wrong_direction", "if descending else out", "if not descending else out"),
    "sort_idx": ("lost_tie_order", "np.flip(arr, axis=axis)", "arr"),
    "reduce_arg_min": ("last_extreme", "np.argmin", "np.argmax"),
    "reduce_arg_max": ("first_minimum", "np.argmax", "np.argmin"),
    "check_range": ("inclusive_upper", "arr >= float(max_val)", "arr > float(max_val)"),
}
CONTROLS = {k: [v[0]] for k, v in MUTANTS.items()}
RULES = """
def sort(src,axis=-1,descending=False):
    np=_import_numpy()
    out=np.sort(np.asarray(src),axis=int(axis))
    return np.flip(out,axis=int(axis)).copy() if descending else out

def sort_idx(src,axis=-1,descending=False):
    np=_import_numpy()
    arr=np.asarray(src)
    axis=int(axis)
    if descending:
        backward=np.argsort(np.flip(arr,axis=axis),axis=axis,kind="stable")
        idx=arr.shape[axis]-1-np.flip(backward,axis=axis)
    else:
        idx=np.argsort(arr,axis=axis,kind="stable")
    return idx.astype(np.int32)

def check_range(src,min_val=-1e308,max_val=1e308):
    np=_import_numpy()
    arr=np.asarray(src,dtype=np.float64)
    bad=(~np.isfinite(arr)) | (arr<float(min_val)) | (arr>=float(max_val))
    if not np.any(bad):
        return True,None
    pos=tuple(int(i) for i in np.argwhere(bad)[0])
    return False,pos
"""
for direction in ("min", "max"):
    RULES += f"""
def reduce_arg_{direction}(src,axis=0):
    np=_import_numpy()
    return np.arg{direction}(np.asarray(src),axis=int(axis)).astype(np.int32)
"""


def laws():
    # Linear forms in (n,i,1). R(t)=n-1-t.
    def reverse(t):
        return tuple(a-b for a, b in zip((1, 0, -1), t))
    i = (0, 1, 0)
    require(reverse(reverse(i)) == i, "index involution")
    # Compare a pair with original i<j. Stable order on the reversed input
    # uses R(i)>R(j) on ties. Reverse that relation for descending output.
    for cmp in (-1, 0, 1):
        reversed_first = cmp < 0 or (cmp == 0 and reverse(i)[1] > 0)
        require((not reversed_first) == (cmp >= 0), "descending comparison")
    # For ordered bounds, finite values fall into below, inside or above.
    for finite in (False, True):
        for region in (-1, 0, 1):
            require((not finite or region < 0 or region > 0) == (not (finite and region == 0)), "range")


def verify():
    import rattlecv as cv
    from rattlecv import _linalg_core as core
    path = ROOT/"python/rattlecv/_linalg_core.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    laws()
    for rule in ast.parse(RULES).body:
        name = rule.name
        require(getattr(cv, name) is getattr(core, name) and cv.__all__.count(name) == 1, name)
        f, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        if ast.get_docstring(f):
            f.body.pop(0)
        require(ast.dump(f) == ast.dump(rule), name)
        _, old, new = MUTANTS[name]
        source = ast.unparse(f)
        require(source.count(old) == 1, "mutation site "+name)
        mutant, = ast.parse(source.replace(old, new)).body
        require(ast.dump(mutant) != ast.dump(rule), "missed "+name)
    digest = hashlib.sha256()
    for p in [path, path.with_name("__init__.py"), Path(__file__), HERE/"order-contract.md", HERE/"order_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
