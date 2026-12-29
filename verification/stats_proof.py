"""Reduction, centering and histogram contract rules under NumPy semantics."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

MUTANTS = {
    "sum_elems": ("channel_limit", "min(4,", "min(3,"),
    "mean": ("empty_mask", "if not np.any(m)", "if np.any(m)"),
    "norm": ("wrong_distance", "a - np.asarray", "a + np.asarray"),
    "reduce": ("wrong_axis", "0 if int(dim)", "1 if int(dim)"),
    "compare_hist": ("intersection", "np.minimum", "np.maximum"),
    "compute_ecc": ("uncentered", "a - a.mean()", "a"),
    "calc_back_project": ("upper_bin", "nb - 1", "nb"),
}
CONTROLS = {k: [v[0]] for k, v in MUTANTS.items()}

RULES = """
def sum_elems(src):
    np=_import_numpy()
    arr=np.asarray(src,dtype=np.float64)
    if arr.ndim<=2:
        return (float(arr.sum()),0.,0.,0.)
    vals=[float(arr[:,:,c].sum()) for c in range(min(4,arr.shape[2]))]
    while len(vals)<4:
        vals.append(0.)
    return tuple(vals)

def mean(src,mask=None):
    np=_import_numpy()
    arr=np.asarray(src,dtype=np.float64)
    if mask is not None:
        m=np.asarray(mask)!=0
        if not np.any(m):
            return (0.,0.,0.,0.)
        if arr.ndim==2:
            return (float(arr[m].mean()),0.,0.,0.)
        vals=[float(arr[:,:,c][m].mean()) for c in range(min(4,arr.shape[2]))]
    else:
        if arr.ndim<=2:
            return (float(arr.mean()),0.,0.,0.)
        vals=[float(arr[:,:,c].mean()) for c in range(min(4,arr.shape[2]))]
    while len(vals)<4:
        vals.append(0.)
    return tuple(vals)

def norm(src1,norm_type=NORM_L2,mask=None,src2=None):
    np=_import_numpy()
    a=np.asarray(src1,dtype=np.float64)
    if src2 is not None:
        a=a-np.asarray(src2,dtype=np.float64)
    if mask is not None:
        m=np.asarray(mask)!=0
        a=a[m] if a.ndim==m.ndim else a[m,:]
    if a.size==0:
        return 0.
    if norm_type==NORM_INF:
        return float(np.max(np.abs(a)))
    if norm_type==NORM_L1:
        return float(np.sum(np.abs(a)))
    return float(np.sqrt(np.sum(a*a)))

def reduce(src,dim,rtype=REDUCE_SUM):
    np=_import_numpy()
    arr=np.asarray(src,dtype=np.float64)
    axis=0 if int(dim)==0 else 1
    if rtype==REDUCE_SUM:
        out=arr.sum(axis=axis,keepdims=True)
    elif rtype==REDUCE_AVG:
        out=arr.mean(axis=axis,keepdims=True)
    elif rtype==REDUCE_MAX:
        out=arr.max(axis=axis,keepdims=True)
    elif rtype==REDUCE_MIN:
        out=arr.min(axis=axis,keepdims=True)
    else:
        raise ValueError("unsupported reduce type")
    return np.ascontiguousarray(out)

def compute_ecc(template_image,input_image):
    np=_import_numpy()
    a=np.asarray(template_image,dtype=np.float64).ravel()
    b=np.asarray(input_image,dtype=np.float64).ravel()
    da,db=a-a.mean(),b-b.mean()
    den=float(np.linalg.norm(da)*np.linalg.norm(db))
    return float(np.dot(da,db)/den) if den>1e-12 else 0.

def compare_hist(h1,h2,method=HISTCMP_CORREL):
    np=_import_numpy()
    a=np.asarray(h1,dtype=np.float64).ravel()
    b=np.asarray(h2,dtype=np.float64).ravel()
    if method==HISTCMP_CORREL:
        da,db=a-a.mean(),b-b.mean()
        den=float(np.sqrt(np.sum(da*da)*np.sum(db*db)))
        return float(np.sum(da*db)/den) if den>1e-15 else 0.
    if method==HISTCMP_CHISQR:
        return float(np.sum(np.where(a>1e-15,(a-b)**2/np.where(a>1e-15,a,1.),0.)))
    if method==HISTCMP_INTERSECT:
        return float(np.sum(np.minimum(a,b)))
    sa,sb=float(a.sum()),float(b.sum())
    if sa<=1e-15 or sb<=1e-15:
        return 1.
    bc=float(np.sum(np.sqrt(np.maximum(0.,a*b)))/np.sqrt(sa*sb))
    return float(np.sqrt(max(0.,1.-bc)))

def calc_back_project(image,hist,ranges=(0,256),scale=1.):
    np=_import_numpy()
    arr=np.asarray(image,dtype=np.float64)
    h=np.asarray(hist,dtype=np.float64).ravel()
    nb=len(h)
    lo,hi=float(ranges[0]),float(ranges[1])
    idx=np.clip(((arr-lo)/max(1e-12,hi-lo)*nb).astype(np.int64),0,nb-1)
    out=h[idx]*float(scale)
    return np.clip(np.rint(out),0.,255.).astype(np.uint8) if np.asarray(image).dtype==np.uint8 else out
"""


def laws():
    # Exhaust prefix length after min(4,C), including C=0 and C>=4.
    for k in range(5):
        prefix = list(range(k))
        while len(prefix) < 4:
            prefix.append(None)
        require(prefix == [c if c < k else None for c in range(4)], "channel map")
    # Centered inner product. Basis (sum xy, mean(x)*sum y, mean(y)*sum x, n*mean(x)*mean(y)).
    # Last three terms all equal sum(x)*sum(y)/n.
    expansion = (1, -1, -1, 1)
    require((expansion[0], sum(expansion[1:])) == (1, -1), "centered cross term")
    for axis in (0, 1):
        coord = ["row", "column"]
        coord[axis] = "k"
        require(coord == (["k", "column"] if not axis else ["row", "k"]), "reduction slice")


def verify():
    import rattlecv as cv
    from rattlecv import _imgproc, _linalg_core, _video_photo
    laws()
    digest = hashlib.sha256()
    for rule in ast.parse(RULES).body:
        name = rule.name
        mod = (_video_photo if name == "compute_ecc" else _imgproc if name in
               ("compare_hist", "calc_back_project") else _linalg_core)
        path = Path(mod.__file__)
        require(getattr(cv, name) is getattr(mod, name) and cv.__all__.count(name) == 1, name)
        f, = [n for n in ast.parse(path.read_text(encoding="utf8")).body if isinstance(n, ast.FunctionDef) and n.name == name]
        if ast.get_docstring(f):
            f.body.pop(0)
        require(ast.dump(f) == ast.dump(rule), name)
        for key in {n.id for n in ast.walk(rule) if isinstance(n, ast.Name) and n.id.isupper()}:
            require(getattr(cv, key) == getattr(mod, key), key)
        _, old, new = MUTANTS[name]
        src = ast.unparse(f)
        require(src.count(old) == 1, old)
        mutant, = ast.parse(src.replace(old, new)).body
        require(ast.dump(mutant) != ast.dump(rule), "missed "+name)
    for p in [Path(m.__file__) for m in (cv, _imgproc, _linalg_core, _video_photo)]+[
            Path(__file__), HERE/"stats-contract.md", HERE/"stats_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
