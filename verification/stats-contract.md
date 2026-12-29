# Reductions, similarity and histogram lookup

Assume ordinary numeric arrays and NumPy's binary64 conversion, reduction,
broadcasting, boolean selection, norm and dot semantics. These are conditional
derivations of the public Python layer. They preserve the actual reduction
operations, without a claim of exact-real summation or a fixed BLAS order.

## Per-channel and per-axis maps

For HW the only channel is the image. For HWC define plane c by holding the
last index at c. sum_elems and mean compute binary64 sums or means of the
first min(C,4) planes. The loop invariant after each padding step is that
those entries remain unchanged and every appended entry is 0.0. The remaining
length to four decreases by one. Thus the returned tuple always has four
Python floats. A spatial nonzero mask selects exactly its true coordinates
in each plane. An all-zero supplied mask returns four zeros before indexing.
Unmasked empty means follow NumPy (NaN under ordinary settings).

norm optionally subtracts a broadcast second input before selection. A full
mask selects scalar entries and a spatial mask selects whole channel vectors.
Flattening the selected entries conceptually gives the domain for the maximum
absolute value, sum of absolute values or square root of sum of squares.
Empty selection returns 0.0. Modes other than INF and L1 take the L2 branch.

For reduce on a matrix, int(dim)==0 varies row k at fixed column and all
other dimensions select axis 1, varying column k at fixed row. Keeping the
reduced axis yields respectively (1,W) and (H,1). The four selectors map
to sum, mean, max and min. Other selectors raise ValueError. Empty maximum
and minimum errors propagate. Contiguous conversion preserves all coordinates.

## Similarity and bin addressing

For equal-length flattened inputs, centering both vectors subtracts their
means. Expanding the centered dot gives sum(xy)-sum(x)sum(y)/n in real
arithmetic. compute_ecc divides the centered dot by the product of the two
computed Euclidean norms when greater than 1e-12. Histogram correlation uses
the sum of centered products and square root of the product of centered sums
of squares with threshold 1e-15. Both return zero when that comparison fails.

For nonnegative equal-length histograms, chi-square sums (a-b)^2/a only
where a exceeds 1e-15. The inner selection supplies a safe denominator for
unused entries. Intersection sums the smaller bin of each pair. The fallback
including Bhattacharyya returns one for either mass at most 1e-15. Otherwise
divide the sum of square roots of nonnegative bin products by the square root
of the product of masses, subtract from one, clamp below at zero and take
the square root.

For calc_back_project use a nonempty histogram of length n and normalized
coordinates representable after truncation in int64. Subtract the low endpoint,
divide by max(1e-12, high-low) and multiply by n. Truncation followed by
clamping equals clamped floor: negative inputs select zero, nonnegative
inputs truncate toward their floor, and indices at or above n select n-1.
Each output therefore reads the corresponding flattened bin multiplied by
scale. Byte images use nearest-even rounding and saturation to a byte for
finite scaled values. Other numeric images retain binary64. Invalid array
conversion, index, mask, shape and arithmetic exceptions propagate.
