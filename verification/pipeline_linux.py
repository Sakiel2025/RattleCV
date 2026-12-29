"""Independent integer greedy oracle for both single-frame transports."""
import numpy as np
import rattlecv as cv


def greedy(rows, minimum, p, q):
    def blocks(a, b):
        if a[4] != b[4]:
            return False
        dx, dy = [max(0, min(a[k+2], b[k+2])-max(a[k], b[k])) for k in (0, 1)]
        area = sum((r[2]-r[0])*(r[3]-r[1]) for r in (a, b))
        return dx*dy*(q+p) > p*area

    out = []
    for i in sorted(range(len(rows)), key=lambda i: (-rows[i][5], i)):
        if rows[i][5] >= minimum and not any(blocks(rows[j], rows[i]) for j in out):
            out.append(i)
    return out


def run():
    count = 0
    rows = [(0, 0, 4, 4, 1, 4), (0, 0, 4, 4, 1, 9), (0, 0, 2, 4, 1, 9),
            (0, 0, 4, 4, 2, 9), (0, 0, 4, 4, 1, 9), (4, 0, 5, 1, 1, 5)]
    chain = [(i, 0, i+4, 4, 0, 7) for i in range(3)]
    large = [(0, 0, 65535, 65535, 65535, 65535)]*700
    with cv.Worker() as worker:
        for source in ([], rows, rows[::-1], chain, large):
            for m, p, q in [(0, 0, 1), (5, 1, 2), (9, 1, 1), (65535, 65534, 65535)]:
                args = dict(minimum=m, p=p, q=q)
                expected = greedy(source, m, p, q)
                if cv.detect(iter(source), **args) != expected:
                    raise AssertionError(("detect", args))
                count += 1
                data = np.empty((len(source), 12), dtype=">u4")[:, ::2]
                data[:] = np.asarray(source, dtype=np.int64).reshape(-1, 6)
                for classes in (data[:, 4], None):
                    target = expected if classes is not None else greedy([r[:4]+(0, r[5]) for r in source], m, p, q)
                    for w in (None, worker):
                        got = cv.nms(data[:, :4], data[:, 5], classes, worker=w, **args)
                        if got.dtype != np.intp or got.shape != (len(target),) or got.tolist() != target:
                            raise AssertionError(("nms", args, got))
                        count += 1
        # Maximum legal index, one qualifying row. Crosses many reader refills.
        data = np.tile(np.array([0, 0, 1, 1], np.uint16), (65535, 1))
        scores = np.zeros(65535, np.uint16)
        scores[-1] = 1
        for w in (None, worker):
            if cv.nms(data, scores, minimum=1, worker=w).tolist() != [65534]:
                raise AssertionError("sentinel collision")
            count += 1
    print("PIPELINE_LINUX", count)
