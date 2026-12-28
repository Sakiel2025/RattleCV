# Image selector contracts

The domain is the fourteen exported integer constants. The consumer receives the
constant unchanged, with ordinary module bindings. After normal preprocessing,
the selector must choose exactly the specified computation for every input.
We specialize all equality and membership guards, respecting early returns,
independent drawing branches and mutually exclusive polygon branches. The
residual syntax must equal the independent expression over free input terms.
Each negative control substitutes another valid selector at the call boundary.

* CROSS draws horizontal then vertical diameters. TILTED_CROSS draws both
  diagonals with offset round(0.7071 r). STAR composes both in this order.
  DIAMOND visits top, right, bottom and left. SQUARE uses opposite corners.
  Triangles start at the named apex and visit the right then left base corner.
  Polygon edge i ends at (i+1) modulo the vertex count. Every operation threads
  the previous image and preserves color, thickness and worker.
* Histogram selectors choose centered correlation (zero for small denominator),
  first-histogram chi-square (skip bins at or below 1e-15), sum of minima,
  or square root of clamped one minus normalized Bhattacharyya coefficient
  (one for either small sum). The executable specification fixes all guards.
* On preprocessed Hu vectors I1 sums absolute reciprocal differences with
  zero substitution at magnitude at most 1e-12. I2 sums absolute differences.
  I3 takes the maximum absolute difference divided by the first magnitude
  floored at 1e-12, with zero for empty input.

These are constant-to-consumer contracts only. Rasterization, Hu preprocessing
and floating point accuracy of the operations remain separate obligations.
