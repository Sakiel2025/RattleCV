"""Independent runtime checks for pipeline, PipelineInspector, export_case and verify_case."""
import json
from pathlib import Path
import tempfile
import numpy as np
import rattlecv as cv


def run():
    count = 0

    # 1. pipeline + PipelineInspector: timing, summary defensive copy, non-suppression of exceptions
    with cv.pipeline("demo", show=False) as insp:
        assert isinstance(insp, cv.PipelineInspector)
        out = insp.step("scale", lambda x: x * 2, np.array([[1, 2], [3, 4]], dtype=np.int32), proved=True)
        assert np.array_equal(out, [[2, 4], [6, 8]])
        s1 = insp.summary()
        assert len(s1) == 1 and s1[0]["name"] == "scale" and s1[0]["proved"] is True
        s1.append({"name": "mutated"})
        assert len(insp.summary()) == 1  # defensive copy invariant
        count += 1

    try:
        with cv.pipeline("err", show=False) as insp2:
            insp2.step("boom", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    except RuntimeError:
        count += 1
    else:
        raise AssertionError("PipelineInspector must not suppress exceptions")

    # 2. export_case + verify_case: round-trip integrity, tamper detection, missing file, bad key guard
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "case1"
        arr_in = np.array([[1, 2], [3, 4]], dtype=np.float32)
        arr_out = np.array([[2, 4], [6, 8]], dtype=np.float32)
        cv.export_case(cdir, name="unit", inputs={"a": arr_in}, output=arr_out, reference=arr_out, params={"k": 2})
        assert cv.verify_case(cdir) is True
        count += 1

        # Tampering parameters.json must fail verify_case
        (cdir / "parameters.json").write_text('{"k": 999}', encoding="utf-8")
        assert cv.verify_case(cdir) is False
        count += 1

        # Path traversal key in inputs must be rejected by export_case
        try:
            cv.export_case(Path(td) / "bad", name="bad", inputs={"../evil": arr_in})
        except ValueError:
            count += 1
        else:
            raise AssertionError("export_case must reject path traversal keys")

        # Tampering checksums.json to drop input_a.npy while metadata declares it must fail verify_case
        cdir2 = Path(td) / "case2"
        cv.export_case(cdir2, name="unit2", inputs={"a": arr_in})
        cs = json.loads((cdir2 / "checksums.json").read_text(encoding="utf-8"))
        cs.pop("input_a.npy")
        (cdir2 / "checksums.json").write_text(json.dumps(cs), encoding="utf-8")
        assert cv.verify_case(cdir2) is False
        count += 1

    print("DEBUGCORE_LINUX", count)


if __name__ == "__main__":
    run()
