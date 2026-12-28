"""Exercise the plain and masked bitwise handlers through both transports."""
import unittest
import numpy as np
import rattlecv as cv


class BitwiseRoutes(unittest.TestCase):
    def test_routes(self):
        count = 0
        with cv.ExtraWorker() as worker:
            for route in (None, worker):
                for name, ref in [("and", np.bitwise_and), ("or", np.bitwise_or),
                                  ("xor", np.bitwise_xor), ("not", np.bitwise_not)]:
                    fn = getattr(cv, "bitwise_"+name)
                    for size in (1, 31, 32, 33, 65535, 65536, 65537):
                        a = np.arange(size, dtype=np.uint8)[::-1]
                        b = np.arange(size, dtype=np.uint8) ^ 83
                        args = (a,) if name == "not" else (a, b)
                        np.testing.assert_array_equal(fn(*args, worker=route), ref(*args))
                        count += 1
                    for ch in (1, 2, 3, 4):
                        a = np.arange(257*256*ch, dtype=np.uint8).reshape(257, 256, ch)[:, ::-1]
                        b = np.broadcast_to(np.arange(257, dtype=np.uint8)[:, None, None], a.shape)
                        args = (a,) if name == "not" else (a, b)
                        for mask in (None, a[:, :, 0] % 3, b % 7):
                            expected = ref(*args)
                            if mask is not None:
                                m = mask[:, :, None] if mask.ndim == 2 else mask
                                expected = np.where(m != 0, expected, 0)
                            actual = fn(*args, mask=mask, worker=route)
                            np.testing.assert_array_equal(actual, expected)
                            self.assertFalse(np.shares_memory(a, actual))
                            count += 1
                    for shape in ((1, 0, 3), (2, 2, 5)):
                        bad = np.zeros(shape, np.uint8)
                        with self.assertRaisesRegex(ValueError, "mask entries"):
                            fn(*((bad,) if name == "not" else (bad, bad)),
                               mask=np.zeros(shape[:2], np.uint8), worker=route)
                        count += 1
                    for bad in (np.zeros((2, 2), np.float32), np.empty(0, np.uint8)):
                        with self.assertRaises(ValueError):
                            fn(*((bad,) if name == "not" else (bad, bad)), worker=route)
                        count += 1
        self.assertEqual(count, 184)
        print(f"BITWISE_LINUX {count}", flush=True)


if __name__ == "__main__":
    unittest.main()
