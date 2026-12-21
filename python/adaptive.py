"""Coordinate-only precision refinement. Rows are xyxy, class, score."""
import numpy as np
from numba import njit


def exact(a, b, p, q):
    ratios = [float(x).as_integer_ratio() for x in (*a[:4], *b[:4])]
    scale = max(d for _, d in ratios)
    l,t,r,u,x,y,z,w = [v*(scale//d) for v,d in ratios]
    inter = max(0,min(r,z)-max(l,x))*max(0,min(u,w)-max(t,y))
    return inter*q > ((r-l)*(u-t)+(z-x)*(w-y)-inter)*p


@njit(cache=True)
def bounds(a,b):
    w = min(a[2],b[2])-max(a[0],b[0])
    h = min(a[3],b[3])-max(a[1],b[1])
    il, ih = max(0,w-1)*max(0,h-1), max(0,w+1)*max(0,h+1)
    aw,ah,bw,bh = a[2]-a[0],a[3]-a[1],b[2]-b[0],b[3]-b[1]
    al,bl = max(0,aw-1)*max(0,ah-1),max(0,bw-1)*max(0,bh-1)
    return il,ih,max(al,bl,al+bl-ih),(aw+1)*(ah+1)+(bw+1)*(bh+1)-il


@njit(cache=True)
def above(a,b,p,q):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter*q > ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)*p


@njit(cache=True)
def _scan(raw,grid,p,q,mode,keep,start,j,stats):
    for i in range(start,len(raw)):
        if not keep[i]:
            continue
        for k in range(j if i==start else 0,i):
            if not keep[k] or raw[i,4]!=raw[k,4]:
                continue
            stats[0]+=1
            if mode==0:
                hit = above(raw[i],raw[k],p,q)
            elif mode==1:
                hit = above(grid[i],grid[k],p,q)
            else:
                il,ih,ul,uh = bounds(grid[i],grid[k])
                if ih*q<=ul*p or p==q:
                    continue
                if il*q<=uh*p:
                    return i,k
                hit = True
            if hit:
                keep[i]=False
                break
    return len(raw),0


def detect(rows, scale=32, p=3, q=10, mode="adaptive", minimum=0):
    """Return original indices, [same-class comparisons, exact refinements]."""
    x = np.asarray(rows,dtype=np.float64)
    if x.size==0:
        x=x.reshape(0,6)
    if (x.ndim!=2 or x.shape[1]!=6 or not np.isfinite(x).all() or
            (x<0).any() or (x[:,2:4]<=x[:,:2]).any() or (x[:,5]>1).any()
            or (x[:,4]>65535).any() or (x[:,4]%1!=0).any()):
        raise ValueError("invalid xyxy, class or score")
    if not (type(scale) is int and 1<=scale<=65536 and scale&(scale-1)==0
            and type(p) is type(q) is int and 0<=p<=q<=65535 and q and 0<=minimum<=1):
        raise ValueError("invalid scale or threshold")
    scores=np.rint(x[:,5]*65535)
    ids=np.argsort(-scores,kind="stable")
    ids=ids[scores[ids]>=round(minimum*65535)]
    raw=x[ids]
    grid=np.rint(raw[:,:4]*scale)
    if (grid>65535).any():
        raise ValueError("grid outside u16")
    grid=grid.astype(np.int64)
    keep=np.ones(len(raw),dtype=np.bool_)
    stats=np.zeros(2,dtype=np.int64)
    m=("float64","grid","adaptive").index(mode)
    i=j=0
    while True:
        i,j=_scan(raw,grid,p,q,m,keep,i,j,stats)
        if i==len(raw):
            return ids[keep], stats
        stats[1]+=1
        keep[i]=not exact(raw[i],raw[j],p,q)
        j+=1
