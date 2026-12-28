"""Differential tests for verified extra kernels (GIoU, DIoU, Soft-NMS, Adaptive, Tracker, Bilinear)."""

from fractions import Fraction
import random
import unittest
from unittest.mock import patch

import rattlecv_extra as ext


def rect_area(r):
    return (r[2] - r[0]) * (r[3] - r[1])


def inter_area(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def giou_ref(a, b):
    i = inter_area(a, b)
    u = rect_area(a) + rect_area(b) - i
    c = (max(a[2], b[2]) - min(a[0], b[0])) * (max(a[3], b[3]) - min(a[1], b[1]))
    return Fraction(i, u) - Fraction(c - u, c)


def diou_ref(a, b):
    i = inter_area(a, b)
    u = rect_area(a) + rect_area(b) - i
    dx = (a[0] + a[2]) - (b[0] + b[2])
    dy = (a[1] + a[3]) - (b[1] + b[3])
    rho2_4 = dx * dx + dy * dy
    ew = max(a[2], b[2]) - min(a[0], b[0])
    eh = max(a[3], b[3]) - min(a[1], b[1])
    c2_4 = 4 * (ew * ew + eh * eh)
    return Fraction(i, u) - Fraction(rho2_4, c2_4)


def assoc_ref(prev, curr, p, q):
    used = [False] * len(prev)
    out = []
    thr = Fraction(p, q)
    for c in curr:
        best_j = len(prev)
        best_iou = Fraction(-1, 1)
        for j, pr in enumerate(prev):
            if used[j] or pr[4] != c[4]:
                continue
            i = inter_area(pr[:4], c[:4])
            u = rect_area(pr[:4]) + rect_area(c[:4]) - i
            iou = Fraction(i, u)
            if iou >= thr and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j < len(prev):
            used[best_j] = True
        out.append(best_j)
    return out


class ExtraKernelTests(unittest.TestCase):
    def test_invalid_fixed_frames_rejected_before_launch(self):
        r = (0, 0, 4, 4)
        with patch("rattlecv._extra._run") as run:
            for query in (ext.giou_above, ext.diou_above, ext.adaptive_classify):
                for a, b, p, q in [(r, r, 2**32, 1), (r, r, -2**32, 1),
                                   (r[:3], (4,) + r, 1, 1), (r, r, 0, 0),
                                   (r, r, 3, 1), (r, (1, 0, 1, 1), 1, 1)]:
                    with self.subTest(query=query, p=p, q=q), self.assertRaises(ValueError):
                        query(a, b, p, q)
            with self.assertRaises(ValueError):
                ext.soft_nms_score(r+(0,), (0,)+r+(0, 4), 0, 1)
            for args in [(0, 0, 0, 256, 1, 1), (1, 2, 3, 4, -1, 0), (1, 2, 3, 4, 256, 257)]:
                with self.assertRaises(ValueError):
                    ext.bilinear_q8(*args)
            run.assert_not_called()

    def test_shifted_fraction_high_word_and_invalid_replies(self):
        r = (0, 0, 65535, 65535)
        for query in (ext.giou_above, ext.diou_above):
            self.assertTrue(query(r, r, 131069, 65535))
            self.assertFalse(query(r, r, 131070, 65535))
            for raw in (b"", b"\x02", b"\x01\x00", None):
                with patch("rattlecv._extra._run", return_value=raw), self.assertRaises(RuntimeError):
                    query(r, r, 0, 1)
        with patch("rattlecv._extra._run", return_value=b"\x03"), self.assertRaises(RuntimeError):
            ext.adaptive_classify(r, r, 0, 1)

    def test_giou_diou_differential(self):
        rng = random.Random(42)
        for _ in range(15):
            a = (rng.randint(0, 500), rng.randint(0, 500))
            a = (a[0], a[1], a[0] + rng.randint(1, 200), a[1] + rng.randint(1, 200))
            b = (rng.randint(0, 500), rng.randint(0, 500))
            b = (b[0], b[1], b[0] + rng.randint(1, 200), b[1] + rng.randint(1, 200))
            q = rng.randint(1, 20)
            p = rng.randint(0, 2 * q)
            shifted_thr = Fraction(p, q) - 1
            self.assertEqual(ext.giou_above(a, b, p, q), giou_ref(a, b) > shifted_thr)
            self.assertEqual(ext.diou_above(a, b, p, q), diou_ref(a, b) > shifted_thr)

    def test_soft_nms_and_adaptive(self):
        kept = (0, 0, 4, 4, 0, 1000)
        cand = (2, 0, 6, 4, 0, 900)
        self.assertEqual(ext.soft_nms_score(kept, cand, 1, 4), 600)
        self.assertEqual(ext.soft_nms_score(kept, cand, 1, 3), 900)
        self.assertEqual(ext.adaptive_classify((0, 0, 100, 100), (0, 0, 100, 100), 1, 2), "suppress")
        self.assertEqual(ext.adaptive_classify((0, 0, 100, 100), (500, 500, 600, 600), 1, 2), "keep")
        self.assertEqual(ext.adaptive_classify((0, 0, 4, 4), (2, 0, 6, 4), 1, 3), "refine")

    def test_soft_nms_exact_score(self):
        full = (0, 0, 65535, 65535, 65535, 65535)
        kept = (0, 0, 4, 4, 2, 101)
        overlap = (2, 0, 6, 4, 2, 101)
        cases = [
            (kept, overlap, 1, 4),  # non-integral decay, round down
            (kept, overlap, 1, 3),  # equal threshold
            (kept, overlap[:4] + (3, 101), 0, 1),
            (kept, (4, 0, 8, 4, 2, 91), 0, 1),
            (full, full, 65534, 65535),
            (full, full, 65535, 65535),
            (full, full[:5] + (0,), 0, 1),
        ]
        for a, b, p, q in cases:
            with self.subTest(a=a, b=b, p=p, q=q):
                i = inter_area(a, b)
                iou = Fraction(i, rect_area(a) + rect_area(b) - i)
                score = b[5]
                if a[4] == b[4] and iou > Fraction(p, q):
                    score = int(score * (1 - iou))
                self.assertEqual(ext.soft_nms_score(a, b, p, q), score)

    def test_tracker_differential(self):
        rng = random.Random(7)
        for _ in range(8):
            prev = []
            for _ in range(rng.randint(0, 6)):
                x, y = rng.randint(0, 40), rng.randint(0, 40)
                prev.append((x, y, x + rng.randint(5, 20), y + rng.randint(5, 20), rng.randint(0, 1), 100))
            curr = []
            for _ in range(rng.randint(0, 6)):
                x, y = rng.randint(0, 40), rng.randint(0, 40)
                curr.append((x, y, x + rng.randint(5, 20), y + rng.randint(5, 20), rng.randint(0, 1), 100))
            self.assertEqual(ext.associate_greedy(prev, curr, 3, 10), assoc_ref(prev, curr, 3, 10))

    def test_bilinear(self):
        self.assertEqual(ext.bilinear_q8(0, 100, 100, 200, 128, 128), 100)
        self.assertEqual(ext.bilinear_q8(10, 20, 30, 40, 0, 0), 10)
        self.assertEqual(ext.bilinear_q8(10, 20, 30, 40, 256, 256), 40)

    def test_unified_package_entry(self):
        import rattlecv as rcv
        rows = [(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90), (5, 5, 7, 7, 1, 80)]
        self.assertEqual(rcv.detect(rows, minimum=70, p=1, q=2), [1, 2])
        self.assertTrue(rcv.giou_above((0, 0, 4, 4), (0, 0, 4, 4), 3, 2))
        self.assertEqual(rcv.bilinear_q8(0, 100, 100, 200, 128, 128), 100)
        self.assertTrue(hasattr(rcv, "Worker"))


if __name__ == "__main__":
    unittest.main()
