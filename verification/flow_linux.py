"""Independent Middlebury byte fixtures and truncated files."""
from pathlib import Path
import tempfile
import numpy as np
import rattlecv as cv


def run():
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"witness.flo"
        for h, w in [(0, 2), (1, 0), (2, 3), (257, 513)]:
            x = np.arange(h*w*2, dtype=">f4").reshape(h, w, 2)[:, ::-1]
            if x.size:
                x[0, 0] = [-0., np.inf]
            expected = b"PIEH"+w.to_bytes(4, "little")+h.to_bytes(4, "little")+x.astype("<f4").tobytes()
            if cv.write_optical_flow(path, x) is not None or path.read_bytes() != expected:
                raise AssertionError("flow encoding")
            path.write_bytes(expected+b"suffix")
            got = cv.read_optical_flow(path)
            if (got.shape != x.shape or got.dtype != np.dtype("<f4") or not got.flags.owndata
                    or got.tobytes() != expected[12:]):
                raise AssertionError("flow decoding")
            count += 2
        valid = bytes.fromhex("50494548 01000000 01000000 0000803f 000000c0")
        path.write_bytes(valid)
        np.testing.assert_array_equal(cv.read_optical_flow(path), [[[1., -2.]]])
        count += 1
        for bad in [valid[:i] for i in range(len(valid))]+[
                b"PIEH"+b"\xff"*8, b"PIEH"+bytes.fromhex("ffffff7f ffffff7f"), b"BAD!"+valid[4:]]:
            path.write_bytes(bad)
            try:
                cv.read_optical_flow(path)
            except ValueError:
                count += 1
            else:
                raise AssertionError("invalid file accepted")
        for bad in [np.zeros((1, 2)), np.zeros((1, 2, 3)), np.empty((0, 2**31, 2), np.float32)]:
            path.write_bytes(valid)
            try:
                cv.write_optical_flow(path, bad)
            except ValueError:
                if path.read_bytes() != valid:
                    raise AssertionError("invalid shape truncated existing file")
                count += 1
            else:
                raise AssertionError("invalid shape")
    print("FLOW_LINUX", count)
