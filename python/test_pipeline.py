import random
import unittest

import torch
from torchvision.ops import nms
import rattlecv as rcv


def exact(frame):
    rows, minimum, p, q = frame
    keep = []
    for i in sorted(range(len(rows)), key=lambda i: -rows[i][5]):
        x, y, r, b, c, score = rows[i]
        if score < minimum:
            continue
        for j in keep:
            X, Y, R, B, C, _ = rows[j]
            if C != c:
                continue
            a = max(0, min(r,R)-max(x,X)) * max(0, min(b,B)-max(y,Y))
            if a*q > ((r-x)*(b-y)+(R-X)*(B-Y)-a)*p:
                break
        else:
            keep.append(i)
    return keep


def torch_nms(frame, dtype=torch.float32, boxes=None):
    rows, minimum, p, q = frame
    if not len(rows):
        return []
    data = torch.as_tensor(rows, dtype=torch.int64)
    xy = data[:, :4].to(dtype) if boxes is None else torch.as_tensor(boxes, dtype=dtype)
    order = data[:, 5].argsort(descending=True, stable=True)
    order = order[data[order, 5] >= minimum]
    labels = data[order, 4]
    keep = torch.zeros(len(order), dtype=torch.bool)
    # Unique rank scores prevent backend-dependent tie breaking.
    for label in labels.unique():
        loc = torch.where(labels == label)[0]
        rank = torch.arange(len(loc), 0, -1, dtype=dtype)
        keep[loc[nms(xy[order[loc]], rank, p/q)]] = True
    return order[keep].tolist()


class Pipeline(unittest.TestCase):
    def test_random(self):
        rng = random.Random(3237)
        frames = []
        for _ in range(500):
            rows = []
            for _ in range(rng.randrange(50)):
                x, y = rng.randrange(32), rng.randrange(32)
                rows.append((x,y,x+rng.randint(1,32),y+rng.randint(1,32),
                             rng.randrange(3),rng.randrange(10)))
            frames.append(rcv.Frame(rows,rng.randrange(11),rng.randrange(9),8))
        actual = rcv.run_batch(frames)
        for i, (out, f) in enumerate(zip(actual, frames)):
            self.assertEqual(out, exact(f), i)
            self.assertEqual(out, torch_nms(f), i)

    def test_boundary(self):
        rows = [(0,0,4,4,1,3),(2,0,6,4,1,3),(0,0,4,4,2,5),(0,0,4,4,1,2)]
        self.assertEqual(rcv.detect(rows,3,1,3), [2,0,1])
        self.assertEqual(rcv.detect(rows,3,1,4), [2,0])
        self.assertEqual(rcv.detect(rows,6), [])
        self.assertEqual(rcv.detect([]), [])
        self.assertEqual(rcv.run_batch([]), [])

    def test_split_batch(self):
        # u16 limits apply to the wire format, not to the total batch size.
        tail = rcv.Frame([(2,2,6,6,0,1)])
        self.assertEqual(rcv.run_batch([rcv.Frame([])]*65535+[tail]), [[]]*65535+[[0]])

    def test_near_boundary(self):
        # A real pair where float32 is near its rounding limit.
        f = rcv.Frame([(17842,9670,18849,12301,0,23847),
                       (17850,9687,18846,12292,0,19410)],0,34161,34883)
        self.assertEqual(rcv.run_batch([f]), [[0]])
        self.assertEqual(exact(f), [0])
        self.assertEqual(torch_nms(f,torch.float64), [0])

    def test_invalid(self):
        for f in [rcv.Frame([],0,1,0),rcv.Frame([],0,2,1),rcv.Frame([(0,1,2,1,0,0)]),
                  rcv.Frame([(0,0,65536,1,0,0)]),rcv.Frame([], -1)]:
            with self.assertRaises(ValueError):
                rcv.run_batch([f])


if __name__ == "__main__":
    unittest.main()
