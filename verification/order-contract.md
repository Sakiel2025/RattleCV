# Axis order and first witnesses

Assume ordinary numeric arrays of positive rank, valid integer axes, and
axis indices representable by int32 for index results. Range checking also
accepts scalars. Assume NumPy sort order including its NaN equivalence classes,
stable argsort, argmin/argmax first-occurrence semantics, C-order argwhere
and the documented dtype conversions. These are conditional Python derivations.
They do not verify the underlying NumPy algorithms.

Fix every coordinate except the chosen axis. sort returns the ascending
multiset on that axis or its reverse. sort_idx returns an int32 permutation
in the same value order, stable on ties. In descending order write R(i)=n-1-i.
Flipping the input tags each item i by R(i). Stable ascending sort compares
values first and increasing R on ties. Reversing the resulting list therefore
orders values descending and equal values by increasing original i. Applying R
to each returned position retrieves its original index since R(R(i))=i.
Each step is a bijection. Empty axes yield empty permutations. No value
negation occurs, including at integer minima. For floating inputs descending
NaNs come first in source order. Tied signed zeros have equal rank.

For reduce_arg_min/max remove the selected axis. At each remaining coordinate
the NumPy primitive chooses the first minimizing/maximizing position (first
NaN on real floating slices containing NaN). The int32 cast preserves it under
the stated bound. Empty reduction axes raise ValueError. Invalid axis and
conversion exceptions propagate.

For check_range convert to binary64. With ordered non-NaN endpoints, the
complement of finite membership in [lower,upper) is nonfinite or below lower
or at least upper. The mask tests those conditions independently. any is
false exactly for an empty set of violations, including empty arrays. Otherwise
the first C-order coordinate from argwhere is the lexicographically least
witness. A scalar violation has coordinate (). NaN endpoints disable their
respective comparisons under IEEE semantics.
