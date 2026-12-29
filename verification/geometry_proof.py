"""Coordinate rules for NCHW extraction, affine inversion and projective geometry."""
import ast
import hashlib
from pathlib import Path
from array_proof import ROOT, HERE, require

RULES = """
def images_from_blob(blob):
    np=_import_numpy()
    b=np.asarray(blob)
    return [np.ascontiguousarray(np.transpose(b[i],(1,2,0))) for i in range(b.shape[0])]

def invert_affine_transform(M):
    np=_import_numpy()
    m=np.asarray(M,dtype=np.float64).reshape(2,3)
    A=m[:,:2]
    b=m[:,2:3]
    A_inv=np.linalg.inv(A)
    return np.hstack([A_inv,-(A_inv@b)])

def sampson_distance(pt1,pt2,F):
    np=_import_numpy()
    x1=np.array([float(pt1[0]),float(pt1[1]),1.],dtype=np.float64)
    x2=np.array([float(pt2[0]),float(pt2[1]),1.],dtype=np.float64)
    Fm=np.asarray(F,dtype=np.float64).reshape(3,3)
    Fx1=Fm@x1
    Ftx2=Fm.T@x2
    num=float(x2@Fx1)
    den=float(Fx1[0]**2+Fx1[1]**2+Ftx2[0]**2+Ftx2[1]**2)
    return num*num/den if den>1e-15 else 0.

def reproject_image_to_3d(disparity,Q):
    np=_import_numpy()
    d=np.asarray(disparity,dtype=np.float64)
    if np.asarray(disparity).dtype==np.int16:
        d=d/16.
    Qm=np.asarray(Q,dtype=np.float64).reshape(4,4)
    h,w=d.shape
    xs,ys=np.meshgrid(np.arange(w,dtype=np.float64),np.arange(h,dtype=np.float64))
"""
for row, label in enumerate("XYZW"):
    terms = [f"Qm[{row},{j}]*{coord}" for j, coord in enumerate(("xs", "ys", "d"))]
    RULES += "    "+label+"="+"+".join(terms+[f"Qm[{row},3]"])+"\n"
RULES += """
    W=np.where(np.abs(W)>1e-12,W,1.)
    return np.stack([X/W,Y/W,Z/W],axis=-1).astype(np.float32)
"""
MUTANTS = {
    "images_from_blob": ("_features_ext", "channel_first", "(1, 2, 0)", "(0, 1, 2)"),
    "invert_affine_transform": ("_imgproc", "translation_sign", "-(A_inv @ b)", "A_inv @ b"),
    "sampson_distance": ("_calib3d", "transpose_gradient", "Fm.T @ x2", "Fm @ x2"),
    "reproject_image_to_3d": ("_video_photo", "wrong_fixed_point", "d / 16.0", "d / 8.0"),
}
CONTROLS = {k: [v[1]] for k, v in MUTANTS.items()}


def identities():
    # Inverse permutation of the C,H,W axes.
    require(tuple((1, 2, 0).index(i) for i in range(3)) == (2, 0, 1), "blob")
    # In exact algebra A*adj(A) and adj(A)*A reduce to det(A)*I.
    a = [[(1, "a"), (1, "b")], [(1, "c"), (1, "d")]]
    adj = [[(1, "d"), (-1, "b")], [(-1, "c"), (1, "a")]]
    for left, right in [(a, adj), (adj, a)]:
        for i in range(2):
            for j in range(2):
                poly = {}
                for k in range(2):
                    s, x = left[i][k]
                    t, y = right[k][j]
                    term = "".join(sorted(x+y))
                    poly[term] = poly.get(term, 0)+s*t
                require({k: v for k, v in poly.items() if v} == ({"ad": 1, "bc": -1} if i == j else {}), "inverse")
    # Differentiate sum y_i F_ij x_j termwise. Coordinate 2 is fixed.
    terms = [(i, (i, j), j) for i in range(3) for j in range(3)]
    for k in (0, 1):
        require([(f, x) for y, f, x in terms if y == k] == [((k, j), j) for j in range(3)], "F x")
        require([(f, y) for y, f, x in terms if x == k] == [((j, k), j) for j in range(3)], "transpose F y")


def verify():
    import rattlecv as cv
    from importlib import import_module
    identities()
    package = ROOT/"python/rattlecv"
    digest = hashlib.sha256()
    for rule in ast.parse(RULES).body:
        name = rule.name
        module, _, old, new = MUTANTS[name]
        path = package/(module+".py")
        require(getattr(cv, name) is getattr(import_module("rattlecv."+module), name)
                and cv.__all__.count(name) == 1, name)
        tree = ast.parse(path.read_text(encoding="utf8"))
        f, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        if ast.get_docstring(f):
            f.body.pop(0)
        require(ast.dump(f) == ast.dump(rule), name)
        source = ast.unparse(f)
        require(source.count(old) == 1, old)
        mutant, = ast.parse(source.replace(old, new)).body
        require(ast.dump(mutant) != ast.dump(rule), "missed "+name)
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    for p in [package/"__init__.py", Path(__file__), HERE/"geometry-contract.md", HERE/"geometry_linux.py"]:
        digest.update(p.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()
