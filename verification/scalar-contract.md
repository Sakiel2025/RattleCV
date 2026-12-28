# Three scalar Python contracts

The domain is an unmodified, successfully imported package with normal
built-ins and sufficient resources. Invalid call signatures are rejected by
Python. No native backend, array dispatch, file access or worker is involved.

## get_optimal_dft_size

Convert the argument once with Python int, propagating conversion exceptions.
For every resulting integer n return the least 2^j with j a nonnegative integer
and 2^j >= n. This is RattleCV's radix-two convention. It makes no promise
that an array of that size can be allocated or transformed.

For n <= 1 the least admissible result is 1. Otherwise m = n - 1 is positive.
For k = bit_length(m), Python integer semantics gives
2^(k-1) <= m < 2^k. Adding one yields 2^(k-1) < n <= 2^k.
Every smaller nonnegative exponent produces at most 2^(k-1). The checker
derives the offset and output scale from the source AST, then checks both
endpoint inequalities for the entire symbolic interval. No bound on k is used.

## have_image_reader and have_image_writer

For built-in string filenames, return a Boolean indicating whether the suffix
after the last ASCII dot, lowercased with Python str.lower, is one of
png, jpg, jpeg, bmp, qoi, pnm, pgm, ppm, tif, tiff, exr, webp. Missing dots
and empty suffixes give false. Directory existence, file contents, and codec
success are outside these two extension predicates. No leading dot is
required before the basename. For other objects the implementation invokes
str once for the separator check and again if it succeeds. Conversion errors
propagate. The suffix law assumes stable string conversion.

The checker partitions the suffix space into one singleton per spelling and
the complement of their union. A last-dot split chooses the suffix even if
the prefix contains earlier dots. Case conversion preserves ASCII dots.
A separate dispatch check requires an encoder for each spelling and a
corresponding decoder branch for each format family. These are capability
queries only. No proof of imdecode, imencode or file contents is inferred.
