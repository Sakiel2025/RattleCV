# Marker dictionary selector contracts

Each supported selector must reach the same dictionary builder in both
generation and detection under ordinary bindings and unmodified detector
state. The returned side length and number of distinct bounded bit patterns
must match the name. Distinct IDs must remain distinguishable under four
rotations in the absence of noise. Enumerate all unordered ID pairs and all
relative rotations. Rotating both operands is a permutation of bit positions
and preserves Hamming distance. Replacing the last word with a rotated first
word must violate the separation predicate.

The 5x5 and 6x6 minima are 3 and 6. Thus unique correction by minimum distance
is guaranteed for at most one and two bit errors respectively, assuming exact
grid extraction. This does not establish detection accuracy, compatibility
with external dictionaries or the correctness of the rendering algorithm.
The 6x6 implementation uses a 32-bit state, so the four highest bits are zero.

The 4x4 selector is excluded. Its 50 distinct unrotated words include exactly
one cross-ID rotation collision. For a 96-pixel square, rotating marker 1
counterclockwise by 90 degrees yields marker 17 byte for byte. The Linux
detector returned 17 on that rotated image. There is no unique orientation-
independent decoding for those two printed patterns. Preserve this finding
until a versioned replacement or explicit ambiguity policy is available.
