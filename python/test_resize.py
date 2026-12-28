"""Check resize pixels, supported dtypes and input validation."""
import struct
import subprocess
import unittest

import numpy as np
import rattlecv as rcv
from rattlecv._extra import _cmd


def reference(src, dsize, mode):
    dw, dh = dsize
    sh, sw = src.shape[:2]
    dst = np.empty((dh, dw) + src.shape[2:], dtype=np.uint8)
    a = src.astype(np.int64)
    for y in range(dh):
        i, ry = divmod(y * sh, dh)
        for x in range(dw):
            j, rx = divmod(x * sw, dw)
            if mode == "nearest":
                dst[y, x] = a[i, j]
                continue
            u, v = rx * 256 // dw, ry * 256 // dh
            total = sum(
                a[min(i+dy, sh-1), min(j+dx, sw-1)] * wx * wy
                for dx, wx in enumerate((256-u, u))
                for dy, wy in enumerate((256-v, v))
            )
            dst[y, x] = (total + 32768) // 65536
    return dst


class ResizeTests(unittest.TestCase):
    def test_pixels(self):
        rng = np.random.default_rng(624)
        for channels in ((), (1,), (3,), (4,)):
            for h, w, size in [(1, 1, (3, 5)), (1, 7, (1, 4)), (9, 1, (4, 1)),
                               (6, 11, (11, 6)), (9, 13, (4, 3)), (5, 3, (11, 7))]:
                a = rng.integers(256, size=(h,w)+channels, dtype=np.uint8)[:, ::-1]
                for mode in ("nearest", "bilinear"):
                    with self.subTest(shape=a.shape, size=size, mode=mode):
                        out = rcv.resize(a, size, mode)
                        np.testing.assert_array_equal(out, reference(a, size, mode))
                        self.assertEqual(out.dtype, np.uint8)
                        self.assertTrue(out.flags.c_contiguous and out.flags.writeable)

    def test_rounding_and_edges(self):
        a = np.array([[0, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(rcv.resize(a, (4,1)), [[0,128,255,255]])
        a = np.full((3,4096,4), 255, dtype=np.uint8)
        np.testing.assert_array_equal(rcv.resize(a, (4096,3)), a)

    def test_float_bilinear(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                a = np.array([[-1.5, 2.5]], dtype=dtype)
                out = rcv.resize(a, (3, 1))
                self.assertEqual(out.dtype, a.dtype)
                np.testing.assert_array_equal(out, [[-1.5, 0.5, 2.5]])

    def test_invalid(self):
        a = np.zeros((1,2), dtype=np.uint8)
        for size in ((0,1), (1,8193), (-1,2), (1.5,2), (True,2)):
            with self.assertRaises((ValueError, TypeError)):
                rcv.resize(a, size)
        with self.assertRaises(TypeError):
            rcv.resize(a.astype(np.int32), (1, 1))
        for bad in (a[:0], a.ravel(), a[None, :, :]):
            with self.assertRaises((ValueError, TypeError)):
                rcv.resize(bad, (1,1))
        with self.assertRaises(ValueError):
            rcv.resize(a, (1,1), "lanczos")

    def test_truncated_or_oversized_wire_input(self):
        for width in (0, 2, 8193):
            payload = struct.pack("<5H", 8, width, 1, 1, 1)
            p = subprocess.run(_cmd(), input=payload, capture_output=True, timeout=5)
            self.assertNotEqual(p.returncode, 0)
            self.assertEqual(p.stdout, b"")


if __name__ == "__main__":
    import runpy
    from pathlib import Path
    ArrayTransport = runpy.run_path(str(Path(__file__).resolve().parents[1] / "verification/array_linux.py"))["ArrayTransport"]
    unittest.main()
