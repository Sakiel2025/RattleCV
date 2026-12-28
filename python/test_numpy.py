"""Integration checks for vectorized packing, cvpipe and the persistent bridge."""
import unittest

import numpy as np
import rattlecv as rcv


class StructuringElements(unittest.TestCase):
    def test_all_masks(self):
        count = 0
        with rcv.ExtraWorker() as worker:
            for height in range(1, 64):
                for width in range(1, 64):
                    y, x = np.ogrid[:height, :width]
                    a, b = width // 2, height // 2
                    cases = [(rcv.MORPH_RECT, np.ones((height, width))),
                             (rcv.MORPH_CROSS, (x == a) | (y == b)),
                             (rcv.MORPH_ELLIPSE, ((x-a)*b)**2 + ((y-b)*a)**2 <= (a*b)**2)]
                    for shape, expected in cases:
                        mask = rcv.get_structuring_element(shape, (width, height), worker=worker)
                        self.assertEqual(mask.dtype, np.uint8)
                        self.assertTrue(np.array_equal(mask, expected), (shape, width, height))
                        count += 1
        self.assertEqual(count, 11907)
        print(f"MORPH_LINUX {count}", flush=True)


class NumPyNMS(unittest.TestCase):
    def test_order_cutoff_and_exact_threshold(self):
        boxes = np.array([[0,0,4,4], [2,0,6,4], [0,0,4,4], [0,0,4,4]], dtype=">u2")
        scores = np.array([3, 3, 5, 2], dtype=np.int32)
        classes = np.array([1, 1, 2, 1], dtype=np.uint8)
        keep = rcv.nms(boxes, scores, classes, minimum=3, p=1, q=3)
        self.assertEqual(keep.dtype, np.dtype(np.intp))
        self.assertEqual(keep.tolist(), [2, 0, 1])
        self.assertEqual(rcv.nms(boxes, scores, classes, p=1, q=4).tolist(), [2, 0])
        self.assertEqual(rcv.nms(boxes, scores, p=1, q=4).tolist(), [2])

    def test_worker_matches_row_api(self):
        rng = np.random.default_rng(3237)
        frames = []
        arrays = []
        for n in [0, 1, 1024] + rng.integers(0, 80, size=100).tolist():
            # Reversed non-contiguous views into one detection buffer.
            rows = rng.integers(0, 32, (n, 6), dtype=np.uint16)[::-1]
            rows[:, 2:4] += rows[:, :2] + 1
            rows[:, 4] %= 3
            rows.setflags(write=False)
            minimum = int(rng.integers(0, 32))
            p = int(rng.integers(0, 9))
            frames.append(rcv.Frame(rows.tolist(), minimum, p, 8))
            arrays.append((rows[:, :4], rows[:, 5], rows[:, 4]))
        expected = rcv.run_batch(frames)
        with rcv.Worker() as worker:
            for args, frame, ref in zip(arrays, frames, expected):
                indices = rcv.nms(*args, minimum=frame.minimum, p=frame.p, q=8, worker=worker)
                self.assertEqual(indices.tolist(), ref)
            self.assertEqual(worker.detect(frames[1]), expected[1])
        with self.assertRaises(RuntimeError):
            rcv.nms(*arrays[1], worker=worker)

    def test_u16_extremes(self):
        boxes = np.array([[0, 0, 65535, 65535]] * 2, dtype=np.int64)
        scores = np.array([65535, 65535], dtype=np.uint64)
        self.assertEqual(rcv.nms(boxes, scores, minimum=65535, p=65535, q=65535).tolist(), [0, 1])
        self.assertEqual(rcv.nms(boxes[:0], scores[:0]).shape, (0,))

    def test_largest_packet_and_last_valid_index(self):
        # This packet exceeds socket buffers. 65535 is the wire terminator.
        b = np.tile(np.array([0, 0, 65535, 65535], dtype=np.uint16), (65535, 1))
        scores = np.zeros(65535, dtype=np.uint16)
        scores[-1] = 65535
        with rcv.Worker() as worker:
            for backend in (None, worker):
                kept = rcv.nms(b, scores, minimum=65535, worker=backend)
                self.assertEqual(kept.tolist(), [65534])

    def test_reject_before_narrowing(self):
        b = np.array([[0, 0, 2, 2]])
        for boxes, scores, labels in [
            (b[0], [0], None), (b, [[0]], None), (b, [0], [1, 2]),
            (b - 1, [0], None), (b * 32768, [0], None), (b, [-1], None),
            (b, np.array([2**64 - 1], dtype=np.uint64), None),
            (b, [0], [65536]), (b, [0], [-1]), (b * 0, [1], None),
            (np.empty((65536, 4), dtype=np.uint16), np.zeros(65536, dtype=np.uint16), None),
        ]:
            with self.assertRaises(ValueError):
                rcv.nms(boxes, scores, labels)
        for args in [(b.astype(float), [1]), (b, [0.5]), (b, [1], [True])]:
            with self.assertRaises(TypeError):
                rcv.nms(*args)
        for kwargs in [dict(q=0), dict(p=3, q=2), dict(minimum=-1), dict(q=65536)]:
            with self.assertRaises(ValueError):
                rcv.nms(b, [0], **kwargs)


if __name__ == "__main__":
    unittest.main()
