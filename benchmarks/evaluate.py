"""CPU comparisons on real pre-NMS candidates. Run from the repository root."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

import numpy as np
import torch
import torchvision
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import rattlecv as rcv
from test_pipeline import exact, torch_nms


def pair_stats(x, cls):
    # Only same-class, unordered pairs among threshold survivors.
    b = torch.as_tensor(x, dtype=torch.int64)
    i, j = torch.triu_indices(len(b), len(b), 1)
    same = torch.as_tensor(cls)[i] == torch.as_tensor(cls)[j]
    i, j = i[same], j[same]
    wh = (torch.minimum(b[i, 2:], b[j, 2:]) - torch.maximum(b[i, :2], b[j, :2])).clamp(min=0)
    inter = wh.prod(1)
    areas = (b[:, 2:] - b[:, :2]).prod(1)
    union = areas[i] + areas[j] - inter
    truth = inter.double()/union.double()
    fp = box_iou(b.float(), b.float())[i, j].double()
    return (fp-truth).abs().numpy(), inter.numpy(), union.numpy(), i.numpy(), j.numpy()


def timed(fn, expected):
    assert fn() == expected
    times = []
    for _ in range(9):
        t = perf_counter()
        result = fn()
        times.append(1000*(perf_counter()-t))
        assert result == expected
    return dict(median_ms=statistics.median(times), min_ms=min(times), samples_ms=times)


def benchmark(path):
    torch.set_num_threads(1)
    source = json.loads(path.read_text())
    frames, raw, errors, probes = [], [], [], []
    for f in source["frames"]:
        orig = np.array(f["boxes"], dtype=np.float64).reshape(-1,4)
        grid = np.rint(orig*32).astype(np.int64)
        scores = np.rint(np.array(f["scores"])*65535).astype(np.int64)
        labels = np.asarray(f["labels"], dtype=np.int64)
        rows = np.column_stack((grid, labels, scores)).tolist()
        frames.append(rcv.Frame(rows,16384,1,2))
        raw.append(orig)
        use = np.flatnonzero(scores >= 16384)
        err, inter, union, ii, jj = pair_stats(grid[use], labels[use])
        errors.append(err)
        # Stress only: choose a rational threshold close to each nontrivial pair.
        for k in np.flatnonzero((inter > 0) & (inter < union)):
            t = Fraction(int(inter[k]), int(union[k])).limit_denominator(65535)
            pair = [rows[use[ii[k]]], rows[use[jj[k]]]]
            probes.append(rcv.Frame(pair,0,t.numerator,t.denominator))
    expected = [exact(f) for f in frames]
    actual = rcv.run_batch(frames)
    assert actual == expected
    def compare(out):
        return dict(differing_frames=sum(a != b for a,b in zip(expected,out)),
                    changed_indices=sum(len(set(a)^set(b)) for a,b in zip(expected,out)))
    fixed32 = [torch_nms(f) for f in frames]
    fixed64 = [torch_nms(f,torch.float64) for f in frames]
    raw64 = [torch_nms(f,torch.float64,b) for f,b in zip(frames,raw)]
    e = np.concatenate(errors)
    probe_expected = [exact(f) for f in probes]
    assert rcv.run_batch(probes) == probe_expected
    sweep = {}
    for p,q in ((3,10),(2,5),(3,5),(7,10)):
        batch = [f._replace(p=p,q=q) for f in frames]
        reference = [exact(f) for f in batch]
        assert rcv.run_batch(batch) == reference
        def differences(dtype, original):
            other = [torch_nms(f,dtype,b if original else None) for f,b in zip(batch,raw)]
            return sum(a != b for a,b in zip(reference,other))
        sweep[f"{p}/{q}"] = dict(kept=sum(map(len,reference)),
                                  fp32_grid_frames=differences(torch.float32,False),
                                  fp64_grid_frames=differences(torch.float64,False),
                                  fp64_unrounded_frames=differences(torch.float64,True))
    bad = [i for i,f in enumerate(probes) if torch_nms(f) != probe_expected[i]]
    case = None
    if bad:
        i = bad[0]
        case = dict(frame=probes[i], exact=probe_expected[i], torch32=torch_nms(probes[i]),
                    torch64=torch_nms(probes[i],torch.float64))
    return dict(packet_sha256=hashlib.sha256(rcv.encode(frames)).hexdigest(), sweep=sweep,
                torch=torch.__version__,torchvision=torchvision.__version__,
                platform=platform.platform(), weights_sha256=source["weights_sha256"],
                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frames=len(frames), candidates=sum(len(f.rows) for f in frames),
                eligible=sum(row[5]>=f.minimum for f in frames for row in f.rows),
                kept=sum(map(len,expected)), pairs=len(e), nonzero_errors=int((e!=0).sum()),
                max_abs_error=float(e.max()), mean_abs_error=float(e.mean()),
                rattle_vs_exact=compare(actual), fp32_grid=compare(fixed32),
                fp64_grid=compare(fixed64), fp64_unrounded_boxes=compare(raw64),
                adaptive_pairs=len(probes), adaptive_fp32_mismatch=len(bad),
                adaptive_example=case,
                python_to_rattle=timed(lambda:rcv.run_batch(frames),actual),
                python_torch32=timed(lambda:[torch_nms(f) for f in frames],fixed32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.data), indent=2))
