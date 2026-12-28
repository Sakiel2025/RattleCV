"""Linux witnesses for the byte-array contract. Invoked by the image test suite."""
import unittest
import numpy as np
import rattlecv as cv


class ArrayTransport(unittest.TestCase):
    def test_byte_streams(self):
        n = 0
        with cv.ExtraWorker() as worker:
            for route in (None, worker):
                for length in (0, 1, 65529, 65530, 65531, 65536, 131073, 524289):
                    src = np.arange(length, dtype=np.uint8)[::-1]
                    self.assertEqual(cv.count_non_zero(src, worker=route), length - (length+255)//256)
                    n += 1
                for src in (np.array(42, dtype=np.uint8), np.zeros((2, 0, 3), dtype=np.uint8),
                            np.broadcast_to(np.array([0, 255], dtype=np.uint8), (257, 2))):
                    self.assertEqual(cv.count_non_zero(src, worker=route), np.count_nonzero(src))
                    n += 1
                for h, w in ((1, 1), (1, 8192), (8192, 1), (89, 257), (513, 1025)):
                    base = np.arange(h*w*3, dtype=np.uint8).reshape(h, w, 3)
                    for src in (base, base[::-1, ::-1], base.transpose(1, 0, 2), base[:, :, ::-1]):
                        result = cv.swap_rb(src, worker=route)
                        self.assertTrue(result.flags.c_contiguous)
                        self.assertEqual(result.dtype, np.uint8)
                        self.assertFalse(np.shares_memory(src, result))
                        np.testing.assert_array_equal(result, src[:, :, [2, 1, 0]])
                        n += 1
                for src in (np.empty((0, 1, 3), np.uint8), np.empty((8193, 1, 3), np.uint8),
                            np.empty((1, 1, 4), np.uint8), np.empty((2, 2, 3), np.int8)):
                    with self.assertRaises(ValueError):
                        cv.swap_rb(src, worker=route)
                    n += 1
                with self.assertRaises(ValueError):
                    cv.count_non_zero(np.array([1], dtype=np.uint16), worker=route)
                n += 1
        self.assertEqual(n, 72)
        print(f"ARRAY_LINUX {n}", flush=True)


if __name__ == "__main__":
    unittest.main()
