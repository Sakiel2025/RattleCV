"""Extract contiguous SoccerNet frames once, before NMS, for paired tracking runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def load(path):
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(str(path))
    h, w = im.shape[:2]
    return cv2.resize(im, (960, 544))[:, :, ::-1].copy(), (w, h)


@torch.inference_mode()
def extract(root, weights, out, frames=750, batch=8):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = YOLO(str(weights)).model.eval().cuda()
    assert model.names == {0: "person", 1: "ball"}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for seq in sorted(root.glob("SNMOT-*")):
            target = out / (seq.name + ".npz")
            if target.exists():
                with np.load(target) as z:
                    assert str(z["weights"]) == digest and int(z["frames"]) == frames
                continue
            rows = []
            paths = [seq / "img1" / f"{i:06}.jpg" for i in range(1, frames+1)]
            stream = iter(pool.map(load, paths))
            for start in range(0, frames, batch):
                ims, sizes = zip(*(next(stream) for _ in range(min(batch, frames-start))))
                x = torch.from_numpy(np.stack(ims)).cuda().permute(0,3,1,2).float()/255
                pred = model(x)[0].transpose(1,2)
                assert pred.shape[-1] == 6
                score, label = pred[:,:,4:].max(2)
                f, k = torch.where(score >= 0.25)
                xy, wh = pred[f,k,:2], pred[f,k,2:4]
                boxes = torch.cat((xy-wh/2,xy+wh/2),1).cpu().numpy().astype(float)
                idx = f.cpu().numpy()
                scale = np.tile(np.asarray(sizes)[idx], (1,2))
                boxes = np.clip(boxes * (scale/[960,544,960,544]), 0, scale)
                valid = (boxes[:,2:] > boxes[:,:2]).all(1)
                rows.append(np.column_stack((idx+start+1, boxes, label[f,k].cpu().numpy(),
                                             score[f,k].cpu().numpy()))[valid])
            data = np.concatenate(rows)
            tmp = target.with_suffix(".part.npz")
            np.savez(tmp, rows=data, frames=frames, weights=digest)
            tmp.replace(target)
            print(seq.name, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root","weights","out"):
        p.add_argument(key, type=Path)
    p.add_argument("--frames",type=int,default=750)
    p.add_argument("--batch",type=int,default=8)
    extract(**vars(p.parse_args()))
