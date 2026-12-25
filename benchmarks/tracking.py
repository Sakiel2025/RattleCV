"""Run on extracted SoccerNet MOT detections. No appearance or gap filling."""
import os, sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import HOTA, CLEAR, Identity
import rattlecv as rcv

variants={"float64":("float64",1),"pixel":("grid",1),"grid32":("grid",32),"adaptive":("adaptive",32)}


def overlap(a,b):
    d=np.maximum(0,np.minimum(a[:,None,2:4],b[:,2:4])-np.maximum(a[:,None,:2],b[:,:2]))
    inter=d.prod(2)
    area=lambda x: (x[:,2:4]-x[:,:2]).prod(1)
    return inter/(area(a)[:,None]+area(b)-inter)


def metrics():
    return [HOTA(), CLEAR({"PRINT_CONFIG":False}), Identity({"PRINT_CONFIG":False})]


def evaluate(frames,gt):
    prev=np.empty((0,6))
    ids=np.empty(0,dtype=int)
    n=0
    tracks=[]
    sim=[]
    for rows,g in zip(frames,gt):
        iou=overlap(prev,rows)
        valid=(iou>=0.3)&(prev[:,None,4]==rows[:,4])
        i,j=linear_sum_assignment(-np.where(valid,iou,0))
        ok=valid[i,j]
        new=np.full(len(rows),-1,dtype=int)
        new[j[ok]]=ids[i[ok]]
        count=(new<0).sum()
        new[new<0]=np.arange(n,n+count)
        n+=count
        tracks.append(new)
        prev,ids=rows,new
        sim.append(overlap(g[:,2:6],rows))
    data=dict(num_gt_ids=len(np.unique(np.concatenate(gt)[:,1])),num_tracker_ids=n,
              num_gt_dets=sum(map(len,gt)),num_tracker_dets=sum(map(len,tracks)),
              num_timesteps=len(gt),gt_ids=[a[:,1].astype(int) for a in gt],
              tracker_ids=tracks,similarity_scores=sim)
    return [m.eval_sequence(data) for m in metrics()]


def split(x,n):
    return np.split(x,np.searchsorted(x[:,0],np.arange(2,n+1)))


def run(args):
    path,root=args
    with np.load(path) as f:
        rows,n=f["rows"],int(f["frames"])
        digest=str(f["weights"])
    truth=np.loadtxt(root/path.stem/"gt/gt.txt",delimiter=",")
    truth=truth[(truth[:,0]<=n)&(truth[:,6]==1)]
    truth=truth[truth[:,0].argsort()]
    truth[:,4:6]+=truth[:,2:4]
    truth[:,1]=np.unique(truth[:,1],return_inverse=True)[1]
    gt=split(truth,n)
    frames=split(rows,n)
    results={}
    counts={}
    for key,(mode,scale) in variants.items():
        kept=[]
        stats=np.zeros(2,dtype=np.int64)
        for frame in frames:
            idx,s=rcv.adaptive_detect(frame[:,1:],scale,mode=mode)
            kept.append(idx)
            stats+=s
        if key=="float64":
            ref=kept
        diff=sum(not np.array_equal(a,b) for a,b in zip(kept,ref))
        counts[key]=[diff,*map(int,stats),sum(map(len,kept))]
        results[key]=results["float64"] if not diff and key!="float64" else evaluate(
            [a[b,1:] for a,b in zip(frames,kept)],gt)
    print(path.stem,counts,flush=True)
    return path.stem,n,len(rows),digest,counts,results


if __name__=="__main__":
    paths=sorted(Path(sys.argv[1]).glob("SNMOT-*.npz"))
    with ProcessPoolExecutor(3) as pool:
        records=list(pool.map(run,[(p,Path(sys.argv[2])) for p in paths]))
    assert len(set(r[3] for r in records))==1
    report=dict(frames=sum(r[1] for r in records),candidates=sum(r[2] for r in records),
                weights=records[0][3],sequences=[r[0] for r in records])
    for key in variants:
        vals=np.sum([r[4][key] for r in records],axis=0)
        report[key]=dict(zip(["changed_frames","pairs","refined","kept"],map(int,vals)))
        for i,(m,k) in enumerate(zip(metrics(),["HOTA","MOTA","IDF1"])):
            report[key][k]=float(m.combine_sequences({r[0]:r[5][key][i] for r in records})[k].mean()*100)
    Path(sys.argv[3]).write_text(json.dumps(report,indent=2)+"\n")
