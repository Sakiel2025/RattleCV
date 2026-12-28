"""Linux integration checks. These witnesses are not proof obligations."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

if __package__:
    from .rect_geometry import orders
else:
    from rect_geometry import orders

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import rattlecv as cv


def run():
    # All 13 x 13 order types with deliberately unequal gaps, embedded NULs
    # and maximal u32 endpoints. One worker is reused across the entire run.
    coords = (0, 257, 2**31, 2**32-1)
    count = 0
    with cv.ExtraWorker() as worker:
        for x, y in product(orders(), repeat=2):
            ax, bx, cx, dx = (coords[i] for i in x)
            ay, by, cy, dy = (coords[i] for i in y)
            a, b = (ax, ay, bx, by), (cx, cy, dx, dy)
            # Sum cells by set membership, independent of the min/max formula.
            areas = [0, 0]
            for i, j in product(range(3), repeat=2):
                left = ax <= coords[i] < bx and ay <= coords[j] < by
                right = cx <= coords[i] < dx and cy <= coords[j] < dy
                cell = (coords[i+1]-coords[i]) * (coords[j+1]-coords[j])
                if left or right:
                    areas[1] += cell
                if left and right:
                    areas[0] += cell
            ratio = Fraction(*areas)
            for p, q in [(0, 1), (1, 3), (65534, 65535), (65535, 65535)]:
                expected = ratio > Fraction(p, q)
                for route in (None, worker):
                    actual = cv.rect32_iou_above(a, b, p, q, worker=route)
                    if actual is not expected:
                        raise AssertionError((a, b, p, q, route, actual, expected))
                    count += 1
    print(f"op 42 Linux differential checks passed: {count}")


if __name__ == "__main__":
    run()
