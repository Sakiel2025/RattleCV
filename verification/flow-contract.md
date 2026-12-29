# Optical flow file contract

Under ordinary buffered binary file and NumPy conversion semantics, represent
a finite-size H by W field of pairs by the four literal bytes PIEH, signed
32-bit little-endian width then height, and two little-endian binary32 words
per pixel in row order. Dimensions are nonnegative and at most 2147483647.
A zero extent is permitted. Assume representable shapes, adequate memory,
exclusive access and successful I/O. The writer returns None. Invalid rank,
component count and excessive dimensions raise ValueError before opening
the destination. Filesystem failures propagate. Writes are not atomic.

At (y,x,c) the scalar ordinal in contiguous HWC storage is 2(yW+x)+c, so
the byte interval begins at 12+8yW+8x+4c and has length four. Quotient and
remainder by two, then W, uniquely invert that ordinal for every existing
element. The empty case has no elements. Thus the intervals cover exactly
8WH bytes with neither gaps nor overlap. NumPy conversion to little-endian
float32 occurs before serialization. A round trip preserves those converted
bits, including signed zeros, without promising the original wider precision.

The reader checks the tag, complete dimensions and signs before allocating
payload storage. Initially the bytearray is the empty prefix and remaining
is 8WH. A successful iteration appends exactly the next k bytes, with
0 < k <= min(remaining,1048576), reducing remaining by k. This preserves
the prefix and length equations and strictly decreases a natural number.
EOF with a positive remainder raises ValueError. At zero the payload is exact
and suffix bytes have not been requested. The reshape uses the same ordinal
and copy gives owned storage. Bad magic and short dimensions raise ValueError.
The AST checker binds the reviewed read/write rules and checks address and
loop coefficients. Differential cases include an independently encoded pair,
all its truncations, zero dimensions and a multichunk noncontiguous field.
