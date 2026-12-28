"""Hardening, malformed-input, and API parity tests for RattleCV v0.7."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
import rattlecv as rcv


class FloatPatchTests(unittest.TestCase):
    def test_division_cutoff_sqrt_and_comparisons(self):
        d = np.array([0., -0., 1e-300, -1e-300, np.nextafter(1e-300, np.inf),
                      np.nextafter(-1e-300, -np.inf), np.inf, -np.inf, np.nan, 4.])
        x = d[::-1].copy()
        with rcv.ExtraWorker() as worker, np.errstate(all="ignore"):
            div = np.where(np.abs(d) > 1e-300, (0.5 * x) / d, 0.)
            root = np.where(d > 0., np.sqrt(d), 0.)
            np.testing.assert_array_equal(rcv.divide(x, d, 0.5, worker=worker), div)
            np.testing.assert_array_equal(rcv.sqrt(d, worker=worker).view("<u8"), root.view("<u8"))
            for i, predicate in enumerate((np.equal, np.greater, np.greater_equal,
                                           np.less, np.less_equal, np.not_equal)):
                for rhs in (d, x):
                    mask = rcv.compare_mask(d, rhs, i, worker=worker)
                    np.testing.assert_array_equal(mask, predicate(d, rhs).astype(np.uint8)*255)

    def test_binary64_rounding_order(self):
        x = np.array([1., -1., -0., 1e-170, 1e308, np.inf, np.nan, 2.**53])
        y = np.array([0.5, 0., 0., -1e-170, -2., -np.inf, 4., 1.])
        with rcv.ExtraWorker() as worker, np.errstate(all="ignore"):
            for op, args, expected in [
                (rcv.add, (x, y), x + y),
                (rcv.subtract, (x, y), x - y),
                (rcv.multiply, (x, y, 0.25), 0.25 * (x * y)),
                (rcv.absdiff, (x, y), np.abs(x - y)),
                (rcv.add_weighted, (x, 0.25, y, -2., 1.), (0.25*x + (-2.)*y) + 1.),
                (rcv.scale_add, (x, 0.25, y), 0.25*x + y),
                (rcv.magnitude, (x, y), np.sqrt(x*x + y*y)),
            ]:
                with self.subTest(op=op.__name__):
                    out = op(*args, worker=worker)
                    np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
                    keep = ~np.isnan(expected)
                    np.testing.assert_array_equal(out[keep].view("<u8"), expected[keep].view("<u8"))

    def test_blend_q8_saturation_and_half_steps(self):
        a = np.arange(256, dtype=np.uint8)
        b = a[::-1].copy()
        with rcv.ExtraWorker() as worker:
            for p, q, r in [(128, 0, 0), (-256, 512, -128), (0, 0, 255 * 256 - 128),
                            (2147483647, -2147483648, 127)]:
                expected = np.clip((a.astype(np.int64)*p + b.astype(np.int64)*q + r + 128)//256,
                                   0, 255).astype(np.uint8)
                out = rcv.add_weighted(a, p/256, b, q/256, r/256, worker=worker)
                np.testing.assert_array_equal(out, expected)

    def test_extrema_ties_unordered_and_lane_boundaries(self):
        raw = np.array([0, 0x8000000000000000, 0x7ff8000000000051,
                        0xfff8000000000062, 0x7ff0000000000000, 0xfff0000000000000], dtype="<u8")
        x, y = np.meshgrid(raw.view("<f8"), raw.view("<f8"))
        with rcv.ExtraWorker() as worker:
            for op, cmp, reference in [(rcv.pixel_min, np.less, np.minimum),
                                        (rcv.pixel_max, np.greater, np.maximum)]:
                expected = np.where(cmp(x, y), x, y)
                actual = op(x, y, worker=worker)
                np.testing.assert_array_equal(actual.view("<u8"), expected.view("<u8"))
                for n in (1, 31, 32, 33, 64, 65):
                    a = np.arange(n, dtype=np.uint8).reshape(1, n)
                    b = np.ascontiguousarray(a[:, ::-1])
                    mask = (a % 3).astype(np.uint8)
                    np.testing.assert_array_equal(op(a, b, worker=worker), reference(a, b))
                    np.testing.assert_array_equal(op(a, b, mask=mask, worker=worker),
                                                  np.where(mask, reference(a, b), 0))

    def test_nan_replacement_preserves_bits(self):
        raw = np.array([0, 1, 0x8000000000000000, 0x7ff0000000000000,
                        0xfff0000000000000, 0x7ff8000000000042,
                        0xfff8000000000011, 0x7ff0000000000001], dtype="<u8")
        arr = raw.view("<f8").reshape(2, 4)
        with rcv.ExtraWorker() as worker:
            for replacement in (-0.0, 7.25, float("inf"), raw.view("<f8")[5]):
                expected = raw.copy()
                expected[5:] = np.array([replacement], dtype="<f8").view("<u8")[0]
                out = rcv.patch_nans(arr, replacement, worker=worker)
                self.assertEqual(out.shape, arr.shape)
                np.testing.assert_array_equal(out.view("<u8").ravel(), expected)


class MorphologyLaneTests(unittest.TestCase):
    def test_replicated_edges_and_simd_tail(self):
        rng = np.random.default_rng(183)
        with rcv.ExtraWorker() as worker:
            for h, w in [(1, 1), (2, 35), (3, 34), (3, 35), (5, 36), (4, 66), (5, 67)]:
                for shape in ((h, w), (h, w, 3)):
                    image = rng.integers(0, 256, size=shape, dtype=np.uint8)
                    padded = np.pad(image, [(1, 1), (1, 1)] + [(0, 0)] * (image.ndim - 2),
                                    mode="edge")
                    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
                    for op, reduction in [(rcv.erode_3x3, np.min), (rcv.dilate_3x3, np.max)]:
                        with self.subTest(shape=shape, op=op.__name__):
                            np.testing.assert_array_equal(op(image, worker=worker),
                                                          reduction(windows, axis=(-2, -1)))


class PaletteContractTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux ExtraWorker")
    def test_all_native_palette_values(self):
        # Independent scalar interpolation from the reviewed named stops.
        pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        spec = (ROOT / "verification/palette_stops.txt").read_text(encoding="utf8")
        with rcv.ExtraWorker() as worker:
            for line in spec.splitlines():
                name, *colors = line.split()
                stops = [bytes.fromhex(color) for color in colors]
                rows = []
                for k in range(255):
                    j, f = divmod(k, 32)
                    rows.append([(a*(32-f)+b*f+16)//32 for a, b in zip(stops[j], stops[j+1])])
                rows.append(list(stops[-1]))
                expected = np.array(rows, dtype=np.uint8).reshape(16, 16, 3)
                for route in (None, worker):
                    with self.subTest(name=name, persistent=route is not None):
                        got = rcv.apply_color_map(pixels, getattr(rcv, "COLORMAP_" + name), worker=route)
                        np.testing.assert_array_equal(got, expected)


class Rect32WireTests(unittest.TestCase):
    A = (1, 2, 0x12345678, 0xffffffff)
    B = (5, 6, 7, 8)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux ExtraWorker")
    def test_op42_both_linux_transports(self):
        sys.path.insert(0, str(ROOT))
        try:
            from verification.rect_linux import run
            run()
        finally:
            sys.path.pop(0)

    def test_both_wire_paths(self):
        expected = bytes.fromhex("2a00 01000000 02000000 78563412 ffffffff "
                                 "05000000 06000000 07000000 08000000 3412 ffff")
        worker = Mock()
        for reply in [bytes([0]), bytes([1]), bytes(), bytes([2]), bytes([1, 0])]:
            with self.subTest(reply=reply), patch("rattlecv._imgproc._run", return_value=reply) as run:
                worker.exchange.reset_mock()
                worker.exchange.return_value = reply
                for route in (None, worker):
                    args = (self.A, self.B, 0x1234, 65535)
                    if len(reply) == 1 and reply[0] <= 1:
                        self.assertIs(rcv.rect32_iou_above(*args, worker=route), bool(reply[0]))
                    else:
                        with self.assertRaises(RuntimeError):
                            rcv.rect32_iou_above(*args, worker=route)
                run.assert_called_once_with(expected)
                worker.exchange.assert_called_once_with(expected, 1)

    def test_invalid_inputs_never_reach_transport(self):
        worker = Mock()
        for args in [(self.A, self.B, 0, 0), (self.A, self.B, 2, 1),
                     (self.A, self.B, -1, 1), (self.A, self.B, 0, 65536),
                     (self.A[:3], (4,) + self.B, 1, 2),
                     ((0, 0, 0, 1), self.B, 1, 2), (self.A, (0, 0, 1, 2**32), 1, 2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                rcv.rect32_iou_above(*args, worker=worker)
        with self.assertRaises(TypeError):
            rcv.rect32_iou_above(self.A, self.B, 0.5, 1, worker=worker)
        worker.exchange.assert_not_called()


class LookupRoutes(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux ExtraWorker")
    def test_lookup_both_linux_transports(self):
        sys.path.insert(0, str(ROOT))
        try:
            from verification.lookup_linux import run
            run()
        finally:
            sys.path.pop(0)


class GrayRoutes(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux ExtraWorker")
    def test_gray_three_linux_transports(self):
        sys.path.insert(0, str(ROOT))
        try:
            from verification.gray_linux import run
            run()
        finally:
            sys.path.pop(0)


class PlanarRoutes(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux ExtraWorker")
    def test_planar_three_linux_transports(self):
        sys.path.insert(0, str(ROOT))
        try:
            from verification.planar_linux import run
            run()
        finally:
            sys.path.pop(0)


class ByteTrackContractTests(unittest.TestCase):
    A = (0, 0, 10, 10)
    B = (20, 0, 30, 10)
    C = (40, 0, 50, 10)

    def test_partition_domain(self):
        for scores, options in [([], {}), ([0.1, 0.2], {}), ([np.nan], {}),
                                ([0.5], {"low_thresh": 0.6}),
                                ([0.5], {"iou_thresh": np.inf}),
                                ([0.5], {"high_thresh": np.nan})]:
            with self.subTest(scores=scores, options=options), self.assertRaises(ValueError):
                rcv.bytetrack_associate([], [self.A], scores, **options)
        with self.assertRaises(ValueError):
            rcv.bytetrack_associate([(0, 0, np.inf, 1)], [], [])
        self.assertEqual(rcv.bytetrack_associate([], [self.A], [0.5], low_thresh=0.5),
                         ([], [], [0]))

    def test_assignment_precedes_gate(self):
        # Diagonal IoUs sum to 1 + 1/9, off-diagonal to 6/7.
        # Gating before assignment would instead admit both off-diagonal edges.
        result = rcv.bytetrack_associate(
            [self.A, (4, 0, 14, 10)], [self.A, (-4, 0, 6, 10)],
            [0.8, 0.9], iou_thresh=0.4)
        self.assertEqual(result, ([(0, 0)], [1], [1]))

    def test_equal_cost_and_padding(self):
        for rows, cols in [(1, 2), (2, 1), (2, 2)]:
            with self.subTest(rows=rows, cols=cols):
                n = min(rows, cols)
                self.assertEqual(
                    rcv.bytetrack_associate([self.A] * rows, [self.A] * cols, [0.5] * cols),
                    ([(i, i) for i in range(n)], list(range(n, rows)), list(range(n, cols))))

    def test_empty_partitions(self):
        self.assertEqual(rcv.bytetrack_associate([], [], []), ([], [], []))
        self.assertEqual(rcv.bytetrack_associate([self.A], [], []), ([], [0], []))
        self.assertEqual(rcv.bytetrack_associate([], [self.A, self.B], [0.1, 0.5]),
                         ([], [], [1]))
        below = np.nextafter(0.1, 0.0)
        self.assertEqual(rcv.bytetrack_associate([self.A], [self.A], [below]),
                         ([], [0], []))

    def test_original_indices_and_boundary_scores(self):
        # Stage one takes track 1. Stage two takes remaining row 1 (original 2).
        boxes = [self.B, self.C, self.B, (80, 0, 90, 10)]
        scores = [0.49, 0.1, 0.5, 0.9]
        result = rcv.bytetrack_associate([self.A, self.B, self.C], boxes, scores)
        self.assertEqual(result, ([(1, 2), (2, 1)], [0], [3]))

    def test_high_priority_over_perfect_low_match(self):
        # IoU is exactly 1/2 for the high detection. The gate is inclusive.
        high = (0, 0, 5, 10)
        for threshold, expected in [
            (0.5, ([(0, 1)], [], [])),
            (0.51, ([(0, 0)], [], [1])),
        ]:
            with self.subTest(threshold=threshold):
                result = rcv.bytetrack_associate([self.A], [self.A, high], [0.1, 0.5],
                                                  iou_thresh=threshold)
                self.assertEqual(result, expected)

    def test_one_detection_cannot_bind_two_tracks(self):
        for score in (0.1, 0.5):
            with self.subTest(score=score):
                pairs, unmatched, high = rcv.bytetrack_associate(
                    [self.A, self.A], [self.A], [score])
                self.assertEqual([d for _, d in pairs], [0])
                self.assertCountEqual([t for t, _ in pairs] + unmatched, [0, 1])
                self.assertEqual(high, [])


class HardeningCodecValidationTests(unittest.TestCase):
    """Malformed, truncated, and adversarial inputs must fail cleanly with ValueError."""

    def test_decode_exr_malformed_inputs(self):
        # Bad magic / too short
        with self.assertRaises(ValueError):
            rcv.decode_exr(b"BAD!")
        # Truncated attribute size
        with self.assertRaises(ValueError):
            rcv.decode_exr(struct.pack("<II", 20000630, 2) + b"foo\x00bar\x00\x01")
        # Negative attribute size
        with self.assertRaises(ValueError):
            rcv.decode_exr(struct.pack("<II", 20000630, 2) + b"foo\x00bar\x00" + struct.pack("<i", -5))
        # Missing dataWindow
        with self.assertRaises(ValueError):
            rcv.decode_exr(struct.pack("<II", 20000630, 2) + b"\x00")
        # Valid dataWindow (2x2) but truncated scanline bytes
        hdr = bytearray(struct.pack("<II", 20000630, 2))
        hdr += b"dataWindow\x00box2i\x00" + struct.pack("<i4i", 16, 0, 0, 1, 1) + b"\x00"
        hdr += b"\x00" * (2 * 8)  # offset table only, no scanline payload
        with self.assertRaises(ValueError):
            rcv.decode_exr(bytes(hdr))
        # Out-of-range dataWindow (> 2048)
        hdr_big = bytearray(struct.pack("<II", 20000630, 2))
        hdr_big += b"dataWindow\x00box2i\x00" + struct.pack("<i4i", 16, 0, 0, 4096, 1) + b"\x00"
        with self.assertRaises(ValueError):
            rcv.decode_exr(bytes(hdr_big))

    def test_decode_tiff_multi_malformed_and_cyclic(self):
        # Bad magic
        with self.assertRaises(ValueError):
            rcv.decode_tiff_multi(b"MM\x00\x2a\x00\x00\x00\x08")
        # Truncated IFD header
        with self.assertRaises(ValueError):
            rcv.decode_tiff_multi(b"II\x2a\x00" + struct.pack("<I", 100))
        # Cyclic IFD self-loop (must raise ValueError, never hang!)
        cyclic = bytearray(b"II\x2a\x00" + struct.pack("<I", 8))
        # 4 minimal tags (256, 257, 273, 279) pointing to 1x1x3 raw bytes, next_ifd = 8 (self-loop!)
        px_off = 8 + 2 + 4 * 12 + 4
        cyclic += struct.pack("<H", 4)
        cyclic += struct.pack("<HHII", 256, 4, 1, 1)
        cyclic += struct.pack("<HHII", 257, 4, 1, 1)
        cyclic += struct.pack("<HHII", 273, 4, 1, px_off)
        cyclic += struct.pack("<HHII", 279, 4, 1, 3)
        cyclic += struct.pack("<I", 8)  # self-cycle back to offset 8
        cyclic += b"\x01\x02\x03"
        with self.assertRaises(ValueError):
            rcv.decode_tiff_multi(bytes(cyclic))
        # Missing required tag
        missing_tag = bytearray(b"II\x2a\x00" + struct.pack("<I", 8))
        missing_tag += struct.pack("<H", 1)
        missing_tag += struct.pack("<HHII", 256, 4, 1, 4)
        missing_tag += struct.pack("<I", 0)
        with self.assertRaises(ValueError):
            rcv.decode_tiff_multi(bytes(missing_tag))
        # Unsupported compression (e.g. LZW = 5)
        bad_comp = bytearray(b"II\x2a\x00" + struct.pack("<I", 8))
        px_off2 = 8 + 2 + 5 * 12 + 4
        bad_comp += struct.pack("<H", 5)
        bad_comp += struct.pack("<HHII", 256, 4, 1, 1)
        bad_comp += struct.pack("<HHII", 257, 4, 1, 1)
        bad_comp += struct.pack("<HHII", 259, 3, 1, 5)
        bad_comp += struct.pack("<HHII", 273, 4, 1, px_off2)
        bad_comp += struct.pack("<HHII", 279, 4, 1, 3)
        bad_comp += struct.pack("<I", 0)
        bad_comp += b"\x01\x02\x03"
        with self.assertRaises(ValueError):
            rcv.decode_tiff_multi(bytes(bad_comp))

    def test_decode_webp_lossless_malformed(self):
        with self.assertRaises(ValueError):
            rcv.decode_webp_lossless(b"NOT_WEBP")
        # External VP8 chunk rejected cleanly
        with self.assertRaises(ValueError):
            rcv.decode_webp_lossless(b"RIFF\x10\x00\x00\x00WEBPVP8 \x04\x00\x00\x00ABCD")
        # Truncated RCVL payload
        with self.assertRaises(ValueError):
            rcv.decode_webp_lossless(b"RIFF\x10\x00\x00\x00WEBPRCVL" + struct.pack("<I", 100) + b"\x01\x00\x01\x00\x00")
        # Zero dimensions
        with self.assertRaises(ValueError):
            rcv.decode_webp_lossless(b"RIFF\x10\x00\x00\x00WEBPRCVL" + struct.pack("<I2H", 5, 0, 2) + b"\x00")

    def test_uncompressed_tiff_roundtrip_pure_python_path(self):
        # Uncompressed TIFF decode does not require cvextra; verify clean round-trip on all platforms.
        img = np.array([[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]], dtype=np.uint8)
        raw = rcv.encode_tiff_multi([img], compress=False)
        pages = rcv.decode_tiff_multi(raw)
        self.assertEqual(len(pages), 1)
        self.assertTrue(np.array_equal(pages[0], img))
        # Unified imencode/imdecode & imwrite/imread dispatch for .tif/.tiff
        ok, enc = rcv.imencode(".tiff", img)
        self.assertTrue(ok)
        dec = rcv.imdecode(enc, flags=rcv.IMREAD_UNCHANGED)
        self.assertTrue(np.array_equal(dec, img))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.tif"
            self.assertTrue(rcv.imwrite(str(p), img))
            loaded = rcv.imread(str(p), flags=rcv.IMREAD_UNCHANGED)
            self.assertTrue(np.array_equal(loaded, img))

    def test_codec_extension_parity_and_errors(self):
        for ext in ("png", "jpg", "jpeg", "bmp", "qoi", "pnm", "pgm", "ppm", "tif", "tiff", "exr", "webp"):
            self.assertTrue(rcv.have_image_reader(f"test.{ext}"))
            self.assertTrue(rcv.have_image_writer(f"test.{ext}"))
        self.assertFalse(rcv.have_image_reader("test.xyz"))
        with self.assertRaises(ValueError):
            rcv.imencode(".xyz", np.zeros((4, 4, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            rcv.imdecode(b"123")
        with self.assertRaises(ValueError):
            rcv.imdecode(b"UNKNOWN_MAGIC_BYTES")


class UntrainedMLGuardTests(unittest.TestCase):
    """Calling predict/findNearest before train must raise ValueError cleanly."""

    def test_untrained_models_raise_value_error(self):
        x = np.array([[1.0, 2.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            rcv.SVM().predict(x)
        with self.assertRaises(ValueError):
            rcv.KNearest().findNearest(x, k=1)
        with self.assertRaises(ValueError):
            rcv.DTrees().predict(x)
        with self.assertRaises(ValueError):
            rcv.RTrees().predict(x)
        with self.assertRaises(ValueError):
            rcv.Boost().predict(x)
        with self.assertRaises(ValueError):
            rcv.ANN_MLP().predict(x)
        with self.assertRaises(ValueError):
            rcv.EM().predict(x)


class PurePythonHelpersAndRegistryTests(unittest.TestCase):
    """Cross-platform checks for pure-Python math/geometry helpers and metadata registry."""

    def test_fisheye_distort_undistort_roundtrip(self):
        K = np.array([[200.0, 0.0, 100.0], [0.0, 200.0, 80.0], [0.0, 0.0, 1.0]])
        D = np.array([0.08, -0.02, 0.005, -0.001])
        pts = np.array([[0.0, 0.0], [0.15, -0.1], [-0.2, 0.25]], dtype=np.float64)
        dist = rcv.fisheye.distortPoints(pts, K, D)
        undist = rcv.fisheye.undistortPoints(dist, K, D)
        self.assertTrue(np.allclose(undist.reshape(-1, 2), pts, atol=1e-6))

    def test_aruco_generate_marker_determinism(self):
        m1 = rcv.aruco_generate_marker(rcv.DICT_4X4_50, 7, side_pixels=36)
        m2 = rcv.aruco_generate_marker(rcv.DICT_4X4_50, 7, side_pixels=36)
        self.assertEqual(m1.shape, (36, 36))
        self.assertEqual(m1.dtype, np.uint8)
        self.assertTrue(np.array_equal(m1, m2))
        # Default non-multiple side_pixels=64 must work zero-IPC without spawning cvextra
        m64 = rcv.aruco_generate_marker(rcv.DICT_4X4_50, 7)
        self.assertEqual(m64.shape, (64, 64))
        self.assertEqual(int(m64[0, 0]), 0)
        self.assertEqual(int(m64[-1, -1]), 0)
        with self.assertRaises(ValueError):
            rcv.aruco_generate_marker(rcv.DICT_4X4_50, 7, side_pixels=3)
        # Black 1-cell border must be 0
        self.assertEqual(int(m1[0, 0]), 0)
        self.assertEqual(int(m1[-1, -1]), 0)

    def test_array_and_geometry_helpers(self):
        rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        ch = rcv.split(rgb)
        self.assertEqual(len(ch), 3)
        self.assertTrue(np.array_equal(rcv.merge(ch), rgb))
        self.assertTrue(np.array_equal(rcv.extract_channel(rgb, 1), rgb[:, :, 1]))
        self.assertEqual(rcv.get_optimal_dft_size(13), 16)
        ok_r1, pos_r1 = rcv.check_range(np.array([1.0, 2.0, 3.0]), min_val=0.0, max_val=4.0)
        self.assertTrue(ok_r1)
        self.assertIsNone(pos_r1)
        ok_r2, pos_r2 = rcv.check_range(np.array([1.0, float("nan")]), min_val=0.0, max_val=4.0)
        self.assertFalse(ok_r2)
        self.assertEqual(pos_r2, (1,))
        ok, p1, p2 = rcv.clip_line((10, 10), (-5, 5), (15, 5))
        self.assertTrue(ok)
        self.assertEqual((p1, p2), ((0, 5), (9, 5)))
        poly = rcv.ellipse2poly((50, 50), (20, 10), 0, 0, 360, 45)
        self.assertEqual(poly.ndim, 2)
        self.assertEqual(poly.shape[1], 2)

    def test_exports_and_registry_consistency(self):
        reg_path = ROOT / "python" / "rattlecv" / "_assets" / "algorithm_registry.json"
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        entries = reg["entries"]
        for name in rcv.__all__:
            self.assertTrue(hasattr(rcv, name), f"Missing export {name}")
            self.assertIn(name, entries, f"Export {name} missing from algorithm_registry.json")
        self.assertFalse(reg["default_nonfree_enabled"])
        self.assertEqual(reg["restricted_algorithms"], [])


@unittest.skipUnless(sys.platform == "linux", "Linux x86-64 Rattle binary required")
class LinuxCodecDispatchTests(unittest.TestCase):
    """Binary-backed unified imread/imwrite/imdecode/imencode round-trips for EXR, TIFF, WebP."""

    def test_unified_exr_webp_tiff_io(self):
        rng = np.random.default_rng(1234)
        img_u8 = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
        hdr_f32 = rng.uniform(0.0, 2.5, size=(12, 16, 3)).astype(np.float32)
        with rcv.ExtraWorker() as ew:
            # WebP via imencode / imdecode
            ok, wb = rcv.imencode(".webp", img_u8, worker=ew)
            self.assertTrue(ok)
            self.assertTrue(np.array_equal(rcv.imdecode(wb, flags=rcv.IMREAD_UNCHANGED, worker=ew), img_u8))
            # EXR via imencode / imdecode (both UNCHANGED and GRAYSCALE float32!)
            ok, eb = rcv.imencode(".exr", hdr_f32, worker=ew)
            self.assertTrue(ok)
            self.assertTrue(np.array_equal(rcv.imdecode(eb, flags=rcv.IMREAD_UNCHANGED, worker=ew), hdr_f32))
            gray_f32 = rcv.imdecode(eb, flags=rcv.IMREAD_GRAYSCALE, worker=ew)
            self.assertEqual(gray_f32.shape, (12, 16))
            self.assertEqual(gray_f32.dtype, np.float32)
            # File round-trips
            with tempfile.TemporaryDirectory() as td:
                for fname, arr in (("a.webp", img_u8), ("b.exr", hdr_f32), ("c.tiff", img_u8)):
                    fpath = Path(td) / fname
                    self.assertTrue(rcv.imwrite(str(fpath), arr, worker=ew))
                    got = rcv.imread(str(fpath), flags=rcv.IMREAD_UNCHANGED, worker=ew)
                    self.assertTrue(np.array_equal(got, arr))


if __name__ == "__main__":
    unittest.main()
