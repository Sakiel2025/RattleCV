# Line clipping in binary64

For ordinary finite point pairs and positive integer image sizes, intersect
the closed parameter interval [0,1] with the four sets defined below. Use
Python float operations in their stated order. Inputs must admit finite
coordinate conversions, differences and box offsets. Only ordered ratios
are needed, including signed infinities. This is a numerical clipping
contract, not exact real arithmetic at nearly parallel edges.

For each axis with origin a, delta d = end - a and size s, the lower and
upper constraints are (-d,a) and (d,(s-1)-a). A pair (p,q) contributes:

* all parameters if abs(p) < 1e-12 and q >= 0, otherwise none when parallel
* [q/p, infinity) for a nonparallel negative p
* (-infinity, q/p] for a nonparallel positive p

Return False with the original points converted by int for an empty
intersection. Otherwise return True and evaluate both extreme parameters
in order, mapping each coordinate to int(round(a + t*d)) with separate
multiplication and addition and ties to even. A singleton is accepted.
Ordinary Python argument, indexing, conversion and arithmetic failures
propagate. No native implementation or alternate worker exists.

The induction invariant is that the current bounds represent exactly the
intersection of the processed sets with [0,1]. The loop starts there.
A parallel plane leaves it unchanged or terminates with the empty set.
For each nonparallel sign the checker restricts the residual syntax to
order comparisons and copies. A singleton admits three weak order types
for the new ratio, a proper interval five. They exhaust the cases because
every comparison depends only on order. Signed zeros compare equally and
produce the same final integer after rounding. Rejection is absorbing.
After four updates the remaining endpoints therefore satisfy the contract.
