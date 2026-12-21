"""Find the first divergence between unrounded and 1/32-pixel coordinates."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rattlecv import Frame, run_batch
from test_pipeline import torch_nms


def iou(a, b):
    low = np.maximum(a[:2], b[:2])
    high = np.minimum(a[2:], b[2:])
    inter = (high-low).clip(min=0).prod()
    return inter / ((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - inter)


def trace(path):
    for f in json.loads(path.read_text())["frames"]:
        raw = np.array(f["boxes"], dtype=np.float64).reshape(-1,4)
        grid = np.rint(raw*32).astype(np.int64)
        scores = np.rint(np.array(f["scores"])*65535).astype(np.int64)
        rows = np.column_stack((grid, np.array(f["labels"],dtype=np.int64), scores)).tolist()
        frame = Frame(rows,16384,3,10)
        original = torch_nms(frame,torch.float64,raw)
        rounded = torch_nms(frame,torch.float64)
        if original == rounded:
            continue
        assert run_batch([frame])[0] == rounded
        order = sorted(set(original)^set(rounded), key=lambda i:(-scores[i],i))
        i = order[0]
        for j in original:
            if j == i or (-scores[j],j) >= (-scores[i],i):
                break
            if rows[j][4] != rows[i][4] or j not in rounded:
                continue
            x, y = iou(raw[i],raw[j]), iou(grid[i],grid[j])
            if (x > 0.3) != (y > 0.3):
                yield dict(frame=f["id"], earlier=j, candidate=i, original_iou=x,
                           grid_iou=y, original_keep=i in original, grid_keep=i in rounded,
                           changed_indices=order)


if __name__ == "__main__":
    print(json.dumps(list(trace(Path(sys.argv[1]))),indent=2))
