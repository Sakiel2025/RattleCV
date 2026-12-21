"""Cross-check the tracking experiment's grid comparator against cvpipe."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from adaptive import detect
from rattlecv import Frame, run_batch


def check(path):
    with np.load(path) as z:
        data,n=z["rows"],int(z["frames"])
    frames=[]
    expected=[]
    for a in np.split(data,np.searchsorted(data[:,0],np.arange(2,n+1))):
        rows=a[:,1:]
        grid=np.rint(rows*[32,32,32,32,1,65535]).astype(np.int64)
        if (grid[:,2:4]<=grid[:,:2]).any():
            raise ValueError("grid collapsed a box")
        frames.append(Frame(grid.tolist(),0,3,10))
        expected.append(detect(rows,32,mode="grid")[0].tolist())
    if run_batch(frames)!=expected:
        raise AssertionError(path)
    print(path.stem,n,flush=True)


if __name__=="__main__":
    for path in sorted(Path(sys.argv[1]).glob("SNMOT-*.npz")):
        check(path)
