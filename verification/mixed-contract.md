# Mixed arithmetic contracts

The checked dispatch table in mixed_proof.py composes the array transport,
bitwise mask and binary64 contracts. The proof is conditional on their primitive
and runtime assumptions, including successful allocation and I/O. Inputs are
numeric arrays convertible as below. Scalar arguments become length-one arrays
via ascontiguousarray. All dimensions and bounds refer to those converted arrays.

* For add, subtract, absdiff, pixel_min and pixel_max, an explicit mask takes
  precedence. Apply the mask layout and byte restrictions in bitwise-contract.md.
  A missing second operand here aliases the first. At flat index i, mask[i//ch]
  selects the result below when nonzero and zero otherwise. The corresponding
  subcodes are 0, 1, 8, 6 and 7.
* Equal-shape uint8 pairs use byte lanes. Their functions are min(x+y,255),
  max(x-y,0), max(x,y)-min(x,y), min(x,y) and max(x,y). Natural subtraction
  truncates at zero. Modes 0 and 1 of op 104 select minimum and maximum.
  The length limit is 201326592. Subtraction, absolute difference and weighted
  blending require positive length. The other byte routes allow empty input.
* For equal-shape uint8 add_weighted, let Q(t) be round-to-nearest-even of
  binary64(t) times 256. With A,B,G the three signed i32 coefficients, output
  min(255,max(0,A*x+B*y+G+128)//256). For convert_scale_abs, convert input to
  int32 first and use min(255,(abs(A*x+B)+128)//256), up to 67108864 elements.
  The absolute intermediate is at most 2^62+2^31 for conversion and 511*2^31
  for blending, so adding 128 fits signed 64 bits. Coefficients must fit i32.
* Remaining binary pairs use float-contract.md broadcast indexing and size
  bound. Modes 0,1,4,5,6,7 implement addition, subtraction, absolute difference,
  strict min/max (right operand on ties or unordered) and separately rounded
  (alpha*x + beta*y) + gamma. For the first five, two byte inputs round to
  nearest even then clip to byte. A float32 left input with float32, uint8,
  int32 or int64 right input narrows the result to float32. Weighted blending
  narrows only for float32 left and float32 or uint8 right. Otherwise keep
  binary64. Because contiguous conversion promotes rank zero, a Python numeric
  scalar does not trigger the rank-zero byte cast.

For the six additional handlers the header consumes 6 bytes plus two for the
extremum mode or four per signed coefficient. Little-endian decoding recovers
each field at the same offset. For byte pairs, the two n-byte slices at offsets
h and h+n give x[i] and y[i]. For conversion the loop reads the four bytes at
h+4i through h+4i+3 in order. Thus after i reads its prefix equals the first i
converted elements, including the empty base case. Each guarded output has
length n. Instantiating the checked ElemSpec at any i<n gives the equations above.
Writing n bytes into the same C-order shape preserves that index. The masked
and floating cases inherit their indexing arguments from the two shared proofs.
The checker matches wrapper ASTs, handler bodies, theorem contracts and equations.
Linux differential witnesses supplement those checks. They do not prove NumPy,
the compiler or the operating system.
