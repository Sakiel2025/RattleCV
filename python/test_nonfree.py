"""Tests for RattleCV opt-in nonfree mechanism, registry integrity, protocol & dist isolation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import rattlecv as rcv
from rattlecv._extra import _cmd as _extra_cmd
from rattlecv._nonfree import (
    NonFreeAlgorithmError,
    _call_nonfree_test_fixture,
    algorithm_info,
    list_algorithms,
    nonfree_enabled,
)

REVIEW_PENDING_EXPECTED = {
    "dehaze_dcp",
    "guided_filter",
    "bytetrack_associate",
    "optical_flow_bm",
    "optical_flow_pyr_lk",
    "laplacian_blend",
}


class NonFreeRegistryTests(unittest.TestCase):
    def test_inaccessible_optional_backend(self):
        with patch.dict(os.environ, {"RATTLECV_NONFREE_BIN": "missing-backend"}), \
             patch.object(Path, "is_file", side_effect=OSError("unreachable")):
            self.assertFalse(nonfree_enabled())

    def test_info_uses_single_backend_snapshot(self):
        for restricted in (False, True):
            for enabled in (False, True):
                entry = {"requires_nonfree": restricted, "details": ["original"]}
                with patch("rattlecv._nonfree._load_registry", return_value={"entries": {"x": entry}}), \
                     patch("rattlecv._nonfree.nonfree_enabled", side_effect=[enabled, not enabled]) as probe:
                    result = algorithm_info("x")
                    probe.assert_called_once_with()
                    self.assertIs(result["available"], enabled or not restricted)
                    self.assertIs(result["nonfree_backend_enabled"], enabled)
                    result["details"].clear()
                    self.assertEqual(entry["details"], ["original"])


    def test_all_public_exports_registered_and_honest(self):
        lazy = ("Worker", "ExtraWorker", "ExtraWorkerPool", "adaptive_detect")
        expected = set(rcv.__all__) | set(lazy)
        registered = set(list_algorithms())
        missing = sorted(expected - registered)
        extra = sorted(registered - expected)
        self.assertEqual(missing, [], f"Unregistered public exports: {missing}")
        self.assertEqual(extra, [], f"Stale registry entries: {extra}")

        for name in registered:
            info = algorithm_info(name)
            self.assertNotIn(
                info["distribution_status"],
                {"patent_free", "cleared"},
                f"Unreviewed entry must never claim patent_free/cleared: {name}",
            )
            self.assertIn(info["maturity"], {"main", "contrib", "experimental"})
            self.assertIn(
                info["verification_scope"],
                {"functional_and_safety", "safety_and_termination", "python_composition", "unknown"},
            )

    def test_initial_restricted_empty_and_review_pending_preserved(self):
        self.assertEqual(list_algorithms(status="restricted"), [])
        pending = set(list_algorithms(status="review_pending"))
        self.assertEqual(pending, REVIEW_PENDING_EXPECTED)
        for name in REVIEW_PENDING_EXPECTED:
            info = algorithm_info(name)
            self.assertFalse(info["requires_nonfree"])
            self.assertTrue(info["available"])
            self.assertTrue(len(info["review_notes"]) > 20)

    def test_unknown_symbol_raises_key_error(self):
        with self.assertRaises(KeyError):
            algorithm_info("definitely_not_a_real_rattlecv_symbol")


class NonFreeRuntimeIsolationTests(unittest.TestCase):
    def test_default_off_and_env_override_cannot_fabricate_capability(self):
        with patch.dict(
            os.environ,
            {
                "RATTLECV_NONFREE_BIN": "/nonexistent/path/cvnonfree",
                "RATTLECV_ENABLE_NONFREE": "1",
            },
            clear=False,
        ):
            self.assertFalse(nonfree_enabled())
            with self.assertRaises(NonFreeAlgorithmError) as ctx:
                _call_nonfree_test_fixture(b"\x01\x02\x03")
            self.assertIn("--//nonfree:enable_nonfree=true", str(ctx.exception))

    def test_wrong_backend_binary_rejected(self):
        extra_bin = _extra_cmd()
        if len(extra_bin) == 1 and Path(extra_bin[0]).is_file():
            with patch.dict(os.environ, {"RATTLECV_NONFREE_BIN": extra_bin[0]}, clear=False):
                self.assertFalse(nonfree_enabled())
                with self.assertRaises(NonFreeAlgorithmError):
                    _call_nonfree_test_fixture(b"hello")

        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "fake_nonfree.sh"
            fake.write_text("#!/bin/sh\nprintf 'WRONG000'\n", encoding="utf-8")
            fake.chmod(0o755)
            with patch.dict(os.environ, {"RATTLECV_NONFREE_BIN": str(fake)}, clear=False):
                self.assertFalse(nonfree_enabled())
                with self.assertRaises(NonFreeAlgorithmError):
                    _call_nonfree_test_fixture(b"hello")

    def test_direct_protocol_negative_on_default_cvextra(self):
        cmd = _extra_cmd()
        # Reserved nonfree opcode 60001 must be safely rejected by default cvextra.
        proc = subprocess.run(cmd, input=struct.pack("<HH", 60001, 0), capture_output=True, timeout=10)
        self.assertNotEqual(proc.returncode, 0)
        # Subsequent normal requests still work cleanly.
        self.assertEqual(rcv.bilinear_q8(0, 100, 100, 200, 128, 128), 100)

    def test_existing_normal_operators_unchanged(self):
        import numpy as np

        kept = rcv.detect([(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90)], minimum=70, p=1, q=2)
        self.assertEqual(kept, [1])
        img = np.full((16, 16, 3), 120, dtype=np.uint8)
        resized = rcv.resize(img, (8, 8), "linear_opencv")
        self.assertEqual(resized.shape, (8, 8, 3))
        dehazed = rcv.dehaze_dcp(img)
        self.assertEqual(dehazed.shape, (16, 16, 3))
        with rcv.Worker() as w:
            self.assertEqual(w.detect(rcv.Frame([(0, 0, 32, 32, 0, 65535)])), [0])
        with rcv.ExtraWorker() as ew:
            r2 = rcv.resize(img, (8, 8), "linear_opencv", worker=ew)
            self.assertTrue(np.array_equal(resized, r2))

    def test_optional_enabled_fixture_when_built(self):
        nf_bin = os.environ.get("RATTLECV_NONFREE_BIN")
        if not nf_bin or not Path(nf_bin).is_file():
            self.skipTest("Optional //nonfree:cvnonfree not active in this test run")
        self.assertTrue(nonfree_enabled())
        sample = bytes([0x00, 0x01, 0x5A, 0xFF, 0xA5])
        expected = bytes(b ^ 0x5A for b in sample)
        self.assertEqual(_call_nonfree_test_fixture(sample), expected)


class DistributionIsolationTests(unittest.TestCase):
    def test_check_dist_rejects_nonfree_contamination_and_bad_inputs(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import check_dist

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            bins = base / "verified"
            dist = base / "dist"
            build_dir = base / "build"
            bins.mkdir()
            dist.mkdir()
            build_dir.mkdir()

            # Create fake default binaries where cvextra rejects op 60001
            for name in ("cvpipe", "cvgui"):
                p = bins / name
                p.write_bytes(b"ELF-" + name.encode())
                p.chmod(0o755)
            cvextra = bins / "cvextra"
            cvextra.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
            cvextra.chmod(0o755)
            librcv = build_dir / "librcv.so"
            librcv.write_bytes(b"SO-BYTES")

            reg_bytes = (ROOT / "python" / "rattlecv" / "_assets" / "algorithm_registry.json").read_bytes()

            def make_archives(extra_wheel_files=None, duplicate=False):
                for f in dist.iterdir():
                    f.unlink()
                whl = dist / "rattlecv-0.6.0-py3-none-manylinux_2_28_x86_64.whl"
                with zipfile.ZipFile(whl, "w") as zf:
                    zf.writestr("rattlecv/_bin/cvpipe", (bins / "cvpipe").read_bytes())
                    zf.writestr("rattlecv/_bin/cvextra", cvextra.read_bytes())
                    zf.writestr("rattlecv/_bin/cvgui", (bins / "cvgui").read_bytes())
                    zf.writestr("rattlecv/_bin/librcv.so", librcv.read_bytes())
                    zf.writestr("rattlecv/_assets/algorithm_registry.json", reg_bytes)
                    zf.writestr("rattlecv-0.6.0.dist-info/licenses/LICENSE", b"Apache-2.0")
                    zf.writestr("rattlecv-0.6.0.dist-info/licenses/NOTICE", b"NOTICE")
                    if duplicate:
                        zf.writestr("rattlecv/_bin/cvpipe", (bins / "cvpipe").read_bytes())
                    for k, v in (extra_wheel_files or {}).items():
                        zf.writestr(k, v)
                sdist = dist / "rattlecv-0.6.0.tar.gz"
                with tarfile.open(sdist, "w:gz") as tf:
                    p = base / "README.md"
                    p.write_text("# test\n", encoding="utf-8")
                    tf.add(p, arcname="rattlecv-0.6.0/README.md")

            old_cwd = os.getcwd()
            os.chdir(base)
            try:
                # 1. Clean default archives pass
                make_archives()
                check_dist.check(bins, dist)

                # 2. Extra cvnonfree inside wheel is rejected
                make_archives(extra_wheel_files={"rattlecv/_bin/cvnonfree": b"BAD"})
                with self.assertRaises(ValueError):
                    check_dist.check(bins, dist)

                # 3. Leaked test file inside wheel is rejected
                make_archives(extra_wheel_files={"rattlecv/test_nonfree.py": b"pass"})
                with self.assertRaises(ValueError):
                    check_dist.check(bins, dist)

                # 4. Duplicate archive entry is rejected
                make_archives(duplicate=True)
                with self.assertRaises(ValueError):
                    check_dist.check(bins, dist)

                # 5. Polluted verified/ input dir with cvnonfree is rejected
                make_archives()
                (bins / "cvnonfree").write_bytes(b"POLLUTED")
                with self.assertRaises(ValueError):
                    check_dist.check(bins, dist)
                (bins / "cvnonfree").unlink()

                # 6. Tainted cvextra that accepts op 60001 (exit 0) is rejected
                cvextra.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                cvextra.chmod(0o755)
                make_archives()
                with self.assertRaises(ValueError):
                    check_dist.check(bins, dist)
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
