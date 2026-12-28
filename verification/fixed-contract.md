# Fixed-width cvextra queries

The five queries here have a single subprocess path. The implementation uses
ordinary finite iterables, stable integer-index fields and a matching cvextra
build. Signature binding and conversion errors propagate. Each rectangle has
four unsigned 16-bit coordinates with both endpoints strictly increasing.
Detection records add unsigned 16-bit class ID and score in that order.
Validate each record separately before concatenation. Invalid widths, ranges
and rectangles raise ValueError. The denominator q is 1 through 65535.
A nonzero process exit raises RuntimeError. Unexpected reply types, sizes or
enumeration codes raise RuntimeError. Other subprocess errors propagate.

* giou_above and diou_above take a shifted numerator 0 <= p <= 2q.
  Return whether the corresponding generalized or distance IoU exceeds
  p/q - 1 strictly. Pack p as one unsigned 32-bit integer. If I, U, C are
  intersection, union and enclosing area, GIoU = I/U - (C-U)/C. Multiplying
  by positive U C q gives (I C + U U) q > U C p. DIoU = I/U - D/L where D
  and L are four times squared center distance and squared enclosing diagonal.
  Multiplying by U L q gives (I L + U L) q > U L p + U D q.
* soft_nms_score takes 0 <= p <= q. For equal classes and I q > U p
  return floor(score times (U-I) / U), otherwise return the candidate score.
* adaptive_classify takes 0 <= p <= q. The specification is the conservative
  one-cell grid decision in metrics/specs/Lib.antt. For p=q return keep.
  Otherwise suppress if the lower intersection bound times q exceeds the
  upper union bound times p. Keep if the upper intersection bound times q
  does not exceed the lower union bound times p. Otherwise return refine.
  This does not claim a probabilistic or real-coordinate classification.
* bilinear_q8 takes four unsigned bytes in row-major order and two integers
  in [0,256]. Return the half-up rounded convex combination using horizontal
  weights (256-fx, fx) and vertical weights (256-fy, fy), divided by 65536.

The byte proofs use the same standard library, process and stream assumptions
as the one-shot Rect32 route. All positive short-read partitions include the
terminal zero opcode. Acceptance requires the corresponding audited AnTT kernel,
the unmodified input digest, a matching public proof marker and the run's
selected cvextra artifact. Custom executables must meet the declared protocol.
