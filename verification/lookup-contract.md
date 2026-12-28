# Lookup tables and closed range masks

Map every uint8 sample through a table, or mark the pixels whose channels
all lie inside closed bounds. The byte stream argument and runtime scope
in array-contract.md apply: ordinary uint8 arrays, contiguous conversion,
the standard synchronous ExtraWorker or one-shot subprocess, no dispatch
overrides. Returned arrays have fresh storage. Conversion and packing
exceptions propagate.

lut converts both arguments to contiguous arrays and requires uint8 for
each, else ValueError. A table of shape 3x256, or 256x3 read in transposed
order, together with an HxWx3 image selects the planar route. Entry [v, c]
of a 256x3 table then serves channel c. The pixel count is at most
67108864, else ValueError. An empty image returns an empty array of the
same shape without IPC. Otherwise the header holds little-endian opcode
193 and the u32 pixel count, followed by the 768 table bytes in
channel-major order and the 3*n image bytes. For pixel i and channel c
the theorem gives dst[3*i+c] = lut3[256*c + src[3*i+c]]. The native route
rejects counts above 67108864 before allocating.

Any other table is flattened in C order and must hold exactly 256 entries,
else ValueError. The image needs 1 through 201326592 bytes, else
ValueError. The header holds opcode 82 and the u32 byte count, followed by
the 256 table bytes and the n image bytes. The theorem gives dst[i] =
table[src[i]] for every i below n. The output has the converted image's
shape. Every sample is below 256 by its type, so no table access leaves
the table. The native route rejects a zero or oversized count and reads
the table into a fresh local buffer.

in_range accepts a uint8 HW, HWx1 or HxWx3 array with both sides in
1..8192. Another dtype raises TypeError, another shape or size
ValueError. Bounds pass through int. A single channel takes element 0 of
an indexable object or converts the object as a whole; three channels
require elements 0, 1 and 2 of both bounds. All six values must lie in
0..255, else ValueError. The result is a new HW uint8 array whatever the
input layout. The 20-byte header holds opcode 81, the u32 pixel count, the
u16 channel count 1 or 3 and six u16 bounds in the order lo0, lo1, lo2,
hi0, hi1, hi2, followed by the contiguous sample bytes. The native route
rejects zero pixels, more than 67108864 pixels, any other channel count
and any bound above 255 before reading samples. The theorem returns 255
exactly when lo_c <= src_c <= hi_c holds for every channel of the pixel,
both comparisons inclusive, and 0 otherwise. An empty interval yields a
zero mask and a single value matches only that value.

The native reader obtains tables and samples through the chunked helpers
of array-contract.md, so short reads cannot shift a byte. The kernel
theorems fix every output byte and the scratch output is overwritten in
full, hence worker reuse cannot expose earlier contents. Frame lengths
are at most 20+3*67108864+2, 264+201326592+2 and 774+3*67108864+2 bytes.

The checker pins the Python wrappers _check_u8_hw_or_hwc, in_range and
lut and the three native routes as source texts, verifies the table
address division for all 768 entries, and checks the 6, 8, 20 and 22 byte
fixed prefixes against every positive read partition. Five mutations
cover a dropped transpose, swapped bounds on the wire, a short planar
table, a wrong channel offset and an open interval. Linux exercises 114
cases with all 256 sample values on both transports.
