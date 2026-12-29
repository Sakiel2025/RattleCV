# Public binary64 elementwise contracts

Ordinary numeric scalars and arrays convert to binary64. Conversion,
signature and incompatible-shape errors propagate. The operation supports
up to 16,777,216 output elements, including zero. Larger frames may fail
packing or be rejected by the CLI, terminating a worker. A missing second
operand supplies a zero array. The byte-stream and runtime scope of the
array contract applies. IEEE arithmetic is modeled with separate rounding.
Arithmetic NaN payloads are deliberately unspecified.

## Shape and addressing

Align argument shapes on the right, inserting leading unit axes. On each
axis the output dimension is the common length, or the other length when
one input length is one. This includes length zero paired with one. A
non-unit input uses the output coordinate, a unit input uses zero.
The two projections are in bounds for every output coordinate. Appending
an axis of extent d to a nonempty prefix with flat index j enumerates
j*d through j*d+d-1, in order, for both projections. Induction gives
one pair per output element, including repeated reads along broadcast
axes. A zero extent gives no reads. A scalar has one pair and is reshaped
back to rank zero. Contiguous conversion and flattening materialize those
two sequences. The checker pins the actual conversions and argument order
under standard array indexing and conversion semantics.

## Frame and theorem

The 32-byte little-endian header is u16 192, u16 operation, u32 n,
then three doubles. The first input starts at byte 32, the second at
32+8*n. Each reader iteration consumes eight bytes in increasing order
and reconstructs the original bit vector. The same argument in reverse
makes output byte 8*i+j byte j of element i. For n at the limit the
request uses 268435488 bytes. The native theorem applies to all n pairs.
Reshaping to the saved shape inverts the flat index above. No SIMD byte
or masked route is exposed by these seven wrappers.

* multiply uses scale times the rounded product of x and y.
* divide uses rounded scale times x divided by y only for abs(y)>1e-300.
  Unordered and equal-to-cutoff comparisons give positive zero.
* scale_add multiplies first and then adds the second input.
* magnitude takes the square root of the separately rounded sum of
  separately rounded squares. It is not a scaled hypot operation.
* sqrt returns the square root for positives and positive zero otherwise.
* patch_nans preserves self-equal samples and substitutes the supplied
  value for all other samples.
* compare_mask clamps the integer option to 0..5 and applies equality,
  greater, greater-or-equal, less, less-or-equal or inequality in order.
  The only output floats are exact 0 and 255 so uint8 conversion is exact.

The formula check reconstructs the branch tree including the binary64
cutoff bit patterns. Ten substitutions exercise mode, operand order,
representation and rounding order. Linux separately compares 100 cases.
