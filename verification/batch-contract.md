# Batch interface contracts

## command

Return a fresh argument list without starting a process. A defined RATTLECV_BIN
is used verbatim, including the empty string. Otherwise a non-Windows package
binary takes priority over the checkout binary. On Windows a drive-letter
checkout maps to the corresponding lowercase drive under /mnt. Launch through
wsl.exe with the selected distribution, defaulting to Ubuntu-24.04 only when
RATTLECV_WSL is absent. File and path operations use normal pathlib semantics
and uncaught exceptions propagate. This is a command builder, not a guarantee
that the selected file exists or is trusted.

## encode

The domain is finite, stable sized frame and row sequences in iteration order,
with the declared length equal to the number of elements. A frame unpacks as
rows, minimum, numerator, denominator. Each row unpacks into six integer-index
values. Fields and counts must fit unsigned 16 bits. Denominator must be
positive, numerator at most the denominator, and both endpoint pairs strictly
increasing. Shape unpacking, length and index errors propagate. Out-of-range
values, invalid ratios and invalid rectangles raise ValueError. Validate the
frame count first, then the threshold, row count and minimum for each frame,
then each row in order. No prefix is returned on failure.

The immutable byte result consists of the frame count, followed for each frame
by its row count, minimum, numerator and denominator, then the ordered rows
of x1, y1, x2, y2, class ID and score. Every word is low byte first. For F
frames and R total rows the length is 2 + 8F + 12R. Empty sequences are valid.
There is no sentinel in this request. No detection or response claim is made.

The checker derives the append terms from the two nested source loops. In the
free monoid of byte strings, the empty prefix is the base case. Each row step
extends an arbitrary prefix by exactly the six symbolic words. Each frame
step appends exactly the header and that row fold. This gives the asserted
concatenation and length by nested induction. Each bit has a distinct symbolic
label. Decoding the emitted bytes in the CLI field order must recover every
label. The checker assumes standard Python integer, iterator, pack, bytearray
and built-in semantics, no monkey-patching, and sufficient resources.
