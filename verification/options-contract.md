# Numerical option identifiers

These are dispatch contracts for the exported integer identifiers in
constants_spec.json. They concern successful selection, not array arithmetic,
I/O success or arbitrary replacements of the backend.

* REDUCE_SUM, REDUCE_AVG, REDUCE_MAX and REDUCE_MIN select respectively
  sum, arithmetic mean, maximum and minimum on the axis chosen by reduce.
  The reduced dimension is retained. The default is sum.
* CMP_EQ, CMP_GT, CMP_GE, CMP_LT, CMP_LE and CMP_NE select equality, greater,
  greater-or-equal, less, less-or-equal and inequality. Ordered comparisons
  with NaN are false and inequality is true. Equal signed zeros compare equal.
  The op 192 discriminator follows the opcode and precedes the pixel count.
  A true result is represented by 255, a false result by zero.
* ROTATE_90_CLOCKWISE, ROTATE_180 and ROTATE_90_COUNTERCLOCKWISE select
  the corresponding quarter, half or three-quarter clockwise turn. Quarter
  turns exchange dimensions and a half turn preserves them. Both uint8
  layouts and the uint16 planar layout must select the same direction.

The checker follows immutable integer bindings, argument expressions, word
positions and consumer branches. Standard integer and pack semantics and
unaltered transport of the header are preconditions of identifier mapping.
The separately audited kernel contracts supply the native meanings.
These checks do not certify the public image operators.
