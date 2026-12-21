"""Extract raw YOLOv8 candidates before NMS. No frames or weights are bundled."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def extract(root, weights, output, device):
    model = YOLO(str(weights)).model.eval().to(device)
    print(model.names, flush=True)
    frames = []
    for seq in sorted(root.glob("SNMOT-*")):
        for frame in (1, 151, 301, 451):
            path = seq / "img1" / f"{frame:06d}.jpg"
            if not path.exists():
                continue
            im = cv2.imread(str(path))
            h, w = im.shape[:2]
            # Explicit fixed-size resize for a reproducible detector workload.
            rgb = cv2.resize(im, (960, 544))[:, :, ::-1].copy()
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
            with torch.inference_mode():
                pred = model(x)[0][0].T
            assert pred.shape[1] == 4 + len(model.names)
            conf, label = pred[:, 4:].max(1)
            valid = conf >= 0.05
            xy, wh = pred[valid, :2], pred[valid, 2:4]
            boxes = torch.cat((xy-wh/2, xy+wh/2), dim=1).cpu().numpy().astype(float)
            boxes *= [w/960, h/544, w/960, h/544]
            boxes = boxes.clip(0, [w,h,w,h])
            frames.append(dict(id=f"{seq.name}/{frame}", boxes=boxes.tolist(),
                               scores=conf[valid].tolist(), labels=label[valid].tolist()))
    output.write_text(json.dumps(dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                                      frames=frames)), encoding="utf8")
    print(len(frames), sum(len(f["boxes"]) for f in frames))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "weights", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    extract(**vars(p.parse_args()))
