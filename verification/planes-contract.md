# Plane transformations and thresholding

Accept ordinary native uint8 and uint16 HW or HWC images with 1, 3 or 4
channels and width and height in 1 through 8192. Reject other layouts or
out-of-range dimensions with ValueError and unsupported dtypes with
TypeError. Integer arguments follow Python index conversion. Rotation,
flip and threshold reject booleans. Shape validation, contiguous conversion,
worker lifetime and OS assumptions follow the joined array, header and
planar contracts. Results have fresh storage and preserve dtype and rank.

## Index maps

Use destination coordinates (x,y) with original dimensions W,H. Horizontal
and vertical flips reverse one coordinate, replacing u by L-1-u. Negative
flip reverses both via rotation code 1. Codes 0 and 2 swap dimensions.
The source coordinates for clockwise, half-turn and counterclockwise are
(y,H-1-x), (W-1-x,H-1-y) and (W-1-y,x). The checker generates row-major
source indices from the same axis and reversal data used in the bijection
proof. A coordinate and its slack L-1-u are nonnegative. Reversal exchanges
them and swapping axes permutes pairs. Checking the four basis vectors
therefore proves the linear inverse and bounds on arbitrary shapes.
The HWC3 relation preserves all channel offsets. Invalid rotation codes fail.

For a crop, require positive extents contained in the image and nonnegative
origin. The explicit stride is in elements. After contiguous conversion
the input has H*W*C elements. The bounds stride >= W*C and H*stride <=
H*W*C force stride = W*C. Padded explicit strides are rejected, even for
a view of padded storage. For 0 <= x < rw and 0 <= c < C set k=x*C+c.
Substitution into the kernel formula yields (ry+y)*stride+(rx+x)*C+c.
Since rx+rw <= W and ry+rh <= H the last address is below H*stride.

Threshold accepts values in the input dtype range. At each element return
maxval if and only if sample > threshold, otherwise zero. Equality maps to
zero. Default maxval is 255 for both types. Out-of-range values fail.

## Wire representation

Grayscale flips use 13/14 and rotations 25. Interleaved RGB uses 45/46.
Word-plane operations use 60 with subcodes 2 through 6. Cropping uses 39
or 60 subcode 1. Threshold uses 15 or 41, with shared inner 15 for eligible
byte planes. Paired little-endian byte indices 2*i and 2*i+1 cover each
word once; all output extents fit in 32 bits. Per-plane requests preserve
channel order by induction on concatenation. Restoring the last channel
axis inverts the input permutation. Header, one-shot and shared memory
transfers reuse the existing source-checked transport lemmas.

Eight mutations target route, signed argument position and index errors.
Linux checks 1,440 combinations of dtype, shape, transport and operation.
