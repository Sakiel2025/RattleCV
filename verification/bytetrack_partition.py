"""ByteTrack partition proof over total preorders and composition counterexamples."""
import ast
import itertools
import operator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge}


class PartitionError(ValueError):
    pass


def predicate(node, ranks):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return predicate(node.left, ranks) & predicate(node.right, ranks)
    if (isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in OPS
            and isinstance(node.left, ast.Name) and isinstance(node.comparators[0], ast.Name)):
        return OPS[type(node.ops[0])](ranks[node.left.id], ranks[node.comparators[0].id])
    raise ValueError("unsupported score mask")


def prove(fn):
    masks = {}
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in ("high_idx", "low_idx"):
                call = stmt.value
                if (not isinstance(call, ast.Call) or ast.unparse(call.func) != "np.flatnonzero"
                        or len(call.args) != 1 or call.keywords or name in masks):
                    raise ValueError("unsupported mask extraction")
                masks[name] = call.args[0]
    # An order-preserving relabeling of the three distinct-or-equal inputs
    # into {0,1,2} preserves every atom in this grammar, hence the whole mask.
    for s, lo, hi in itertools.product(range(3), repeat=3):
        if lo > hi:
            continue
        ranks = dict(ds=s, low_thresh=lo, high_thresh=hi)
        result = predicate(masks["high_idx"], ranks), predicate(masks["low_idx"], ranks)
        expected = (True, False) if s >= hi else (False, s >= lo)
        if result != expected:
            raise PartitionError((s, lo, hi, result, expected))


def verify():
    from unittest.mock import Mock
    import numpy as np

    text = (ROOT / "python/rattlecv/_imgproc.py").read_text(encoding="utf8")
    fn, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)
           and n.name == "bytetrack_associate"]
    prove(fn)
    source = ast.get_source_segment(text, fn)
    for old, new in [("ds >= high_thresh", "ds > high_thresh"),
                     ("ds >= low_thresh", "ds > low_thresh"),
                     ("ds < high_thresh", "ds <= high_thresh")]:
        if source.count(old) != 1:
            raise ValueError("missing threshold mutation")
        try:
            prove(ast.parse(source.replace(old, new)).body[0])
        except PartitionError:
            continue
        raise ValueError("threshold mutation survived")

    # Concrete composition witness, deliberately separate from the order proof.
    # The first assignment uses track 0. Local column 0 is global detection 1.
    def run(body):
        scope = {"_import_numpy": lambda: np, "hungarian": Mock(side_effect=[
            np.array([0, -1]), np.array([0])])}
        exec(compile(body, "<bytetrack-control>", "exec"), scope)
        a, b = (0, 0, 10, 10), (15, 0, 25, 10)
        return scope[fn.name]([a, b], [b, a], [0.1, 0.5])

    expected = ([(0, 1), (1, 0)], [], [])
    if run(source) != expected:
        raise ValueError("composition witness failed")
    for old, new, bad in [
        ("ti = unmatched_tracks[idx_pos]", "ti = idx_pos", ([(0, 1), (0, 0)], [], [])),
        ("matches.append((ti, int(high_idx[ci])))", "matches.append((ti, ci))",
         ([(0, 0), (1, 0)], [], [])),
        ("return matches, unmatched_tracks, unmatched_high", "return [], unmatched_tracks, unmatched_high",
         ([], [], [])),
    ]:
        if source.count(old) != 1 or run(source.replace(old, new)) != bad or bad == expected:
            raise ValueError("composition control failed: " + old)


if __name__ == "__main__":
    verify()
    print("ByteTrack order proof, three threshold mutations and three composition witnesses passed")
