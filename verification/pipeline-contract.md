# Single-frame detection and suppression

For valid half-open boxes in original order, discard scores below minimum.
Visit the remaining indices by descending score, breaking ties by ascending
original index. Retain a box unless an already retained same-class box has
intersection over union strictly greater than p/q. Return retained original
indices in visit order as a Python list (detect) or a 1-D intp array (nms).

## Domain and encoding

Use the batch-contract.md unsigned word and threshold checks. One frame has
0..65535 rows, with strictly increasing endpoints, q positive and p at most q.
detect materializes its iterable once and delegates one Frame to encode.
nms requires integer (N,4) boxes and (N,) scores and optional classes. The
shape and type guards reject invalid arrays before transport. Signed arrays
are checked for negatives and types wider than two bytes for values above
65535. Narrower nonnegative integer types fit without truncation. Missing
classes give zero. Ill-shaped or reversed boxes raise ValueError, noninteger
array dtypes TypeError. Index protocol and unpacking errors propagate.

Both layouts use little-endian words [1,N,minimum,p,q] followed by 6N words.
In the NumPy view, row i column j has byte offset 10+12i+2j. The frame reader
has consumed 10+12i bytes on entry to iteration i, then consumes coordinates,
class and score in column order. Rect::try_new preserves coordinates since
its failure postcondition contradicts the guards. By induction the vector
after i iterations equals the first i source rows. A refill replaces only
exhausted input, sets pos to zero and increments once per returned byte,
including a refill between the two bytes of a word.

## From Output to the greedy result

Sorted covers every original index and bounds every entry. With N entries
this is a permutation. Before imposes descending scores and strict index
order on ties. Scores, High and Split give exactly the eligible prefix.
Gather gives the corresponding original detections. Intersection uses
truncated natural widths and heights, and union is positive for valid boxes.
Thus the cross product comparison in clash is equivalent to strict IoU,
including equality at p=q. Induct on prefix length. A true Decision excludes
all earlier retained clashes. A false Decision supplies such a witness.
These force the unique greedy mask at the next position. The emit recurrence
appends precisely its true positions mapped through the permutation.

## Response and assumptions

At most N words are emitted, each below N, so the single final 65535 cannot
be data. The one-shot decoders consume it exactly once. For an open, serialized
Linux x86-64 Worker, each successful send advances by k and shortens the
remaining suffix by k. Each receive appends to the used-byte prefix without
exceeding 2(N+1). EINTR preserves the invariant. Only an even prefix can
terminate and only the full response ends in the sentinel. The lock excludes
a subsequent request until this response returns. The returned count removes
the sentinel and intp represents every retained index. This includes N=0.

The source checker binds the reviewed routes and theorem statements and
checks finite word and capacity bounds. These arguments assume ordinary
Python, NumPy, ctypes and POSIX semantics, matching built binaries, unmodified
inputs and successful resources and I/O. Interrupted, closed or substituted
workers are outside the successful-return claim. The differential oracle
uses integer area sums and compares (p+q)I to p(A+B).
