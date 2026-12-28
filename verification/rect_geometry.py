"""Exact rectangle area identities by endpoint order, with symbolic gap lengths."""
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def orders():
    # Compress equal endpoints to a common rank. A strict gap at rank i
    # has arbitrary positive length, so ranks are never used as distances.
    for a, b, c, d in product(range(4), repeat=4):
        if a < b and c < d and {a, b, c, d} == set(range(max(b, d)+1)):
            yield (a, b, c, d)


def axis(bounds):
    a, b, c, d = bounds
    left, right = set(range(a, b)), set(range(c, d))
    overlap = set(range(max(a, c), min(b, d)))
    require(overlap == left & right, "overlap interval")
    return left, right, overlap


def geometry():
    ranks = list(orders())
    require(len(ranks) == 13, "incomplete endpoint partition")
    for x, y in product(ranks, repeat=2):
        # Monomial (i,j) means dx[i]*dy[j]. A rectangle's area
        # polynomial is the sum of its disjoint half-open cells.
        a, b, inter = [set(product(xs, ys)) for xs, ys in zip(axis(x), axis(y))]
        require(a and b and inter == a & b, "intersection polynomial")
        union = Counter(a)
        union.update(b)
        union.subtract(inter)  # keep negative coefficients visible
        require(dict(union) == dict(Counter(a | b)), "union polynomial")
        require(a <= union.keys() and b <= union.keys(), "positive union")
    max_area = (2**32-1)**2
    require(max_area < 2**64 and 2*max_area < 2**65
            and 2*max_area*(2**16-1) < 2**81 < 2**128, "product widths")


def link(spec):
    # Narrow source grammar. A change to any of the three definitions
    # requires a new derivation before the geometry result can be reused.
    definitions = {
        "rect32_inter": "(min ax2 bx2 - max ax1 bx1) * (min ay2 by2 - max ay1 by1)",
        "rect32_union": "(ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - rect32_inter ax1 ay1 ax2 ay2 bx1 by1 bx2 by2",
        "rect32_iou_above_spec": "ltb (rect32_union ax1 ay1 ax2 ay2 bx1 by1 bx2 by2 * p) (rect32_inter ax1 ay1 ax2 ay2 bx1 by1 bx2 by2 * q)",
    }
    for name, expr in definitions.items():
        params = " ax1 ay1 ax2 ay2 bx1 by1 bx2 by2"
        if name == "rect32_iou_above_spec":
            params += " p q"
        head = "\n" + name + params + " =\n"
        require(spec.count(head) == 1 and spec.split(head)[1].split("\n\n", 1)[0].strip() == expr, name)


def verify():
    spec = (ROOT / "vision/specs/Lib.antt").read_text(encoding="utf8")
    geometry()
    link(spec)
    for old, new, expected in [
        ("min ax2 bx2 - max ax1 bx1", "min ax2 bx2 - min ax1 bx1", "rect32_inter"),
        ("- rect32_inter ax1", "+ rect32_inter ax1", "rect32_union"),
        ("ltb (rect32_union", "leb (rect32_union", "rect32_iou_above_spec"),
    ]:
        require(spec.count(old) == 1, "ambiguous geometry mutation")
        try:
            link(spec.replace(old, new))
        except ValueError as error:
            require(str(error) == expected, "unrelated geometry rejection")
        else:
            raise ValueError("accepted a changed specification")


if __name__ == "__main__":
    verify()
    print("169 symbolic rectangle orders and three specification controls passed")
