# Variable-size byte arrays

Use ordinary uint8 ndarrays with stable storage, no dispatch overrides and
sufficient memory. Python argument binding and conversion errors propagate.
The Linux executable, worker ownership, selector and OS boundaries are those
of rect42-contract.md. Only the standard synchronous ExtraWorker or one-shot
subprocess is in scope. Neither wrapper selects shared memory or header I/O.

## Logical array and wire order

The array model uses the documented C-order index semantics of contiguous
conversion, byte export, byte views and scalar indexing as primitive operations.
For shape d, fold the coordinate digits in order starting at zero, replacing
k by k*d[j]+i[j]. The suffix of length one has unit stride. Inductively each
prefix selects a disjoint block of the product of the remaining dimensions.
Thus every logical coordinate occurs once, including when the original view
has negative, zero or non-unit strides. A scalar becomes a single byte and
a zero extent contributes no bytes. No numerical NumPy kernel is assumed.
The checker fixes the actual primitive calls and their order. This argument
is at API semantics level, not verification of NumPy's compiled implementation.

* swap_rb requires H,W in 1..8192 and exactly three channels. Otherwise
  raise ValueError. For i=y*W+x, export byte 3*i+c. The header is three
  little-endian u16 words (11,W,H). The product is at most 2^26. The
  selected theorem returns byte 3*i+(2-c) of the input at output 3*i+c.
  Contiguous output has the original shape and fresh storage.
* count_non_zero accepts at most 201326592 bytes including zero, else
  ValueError. Both wrappers reject other dtypes with ValueError. The header
  is u16 84 and little-endian u32 length. The empty prefix counts zero,
  and adding one uint8 increases the count exactly when it is positive.
  Induction gives the number of nonzero coordinates. The u64 response and
  little-endian output view are inverse byte representations. int is exact.

## Transport induction

Both headers occupy six bytes. For bytes sent or received the C bridge
advances from offset j by the actual positive transfer k at most length-j.
The checked buffer slice therefore preserves every earlier byte. Retry
events leave j unchanged. Only successful transfers return results.
The Python one-shot decoder requires the exact byte length before copying
into the contiguous byte view. Worker output uses the same writable extent.

After reading the header, a refill may already contain part of the body
and the stop word. Relative to the start of the body let base+pos=done.
Refilling only when exhausted resets pos to zero and base to done.
For every chunk the checker compares affine coefficients for both minima
of available bytes and remainder. The inner index k accesses exactly byte
done+k within both bounds. Each positive take reduces the remainder, and
when it reaches zero no further input is consumed. The scratch buffer
is resized before use and every byte is overwritten. The zero-length case
skips the loop. The next opcode is thus untouched. The shared proof binds
the main loop and byte reader. Finite Linux witnesses supplement this
argument and do not stand in for it.
