# Image layout and channel maps

These are conditional derivations for ordinary numeric NumPy images, HW or
HWC. Assume NumPy indexing, assignment, dtype promotion, array construction,
copy and contiguous conversion semantics. No native worker is involved. The
checker matches the complete function ASTs to these reviewed rules, checks
coordinate identities and rejects a changed rule for each export. The arguments
below supply the general index reasoning. NumPy itself is a trusted primitive.

## Channel coordinates

At pixel (y,x), split returns one plane per increasing third-axis coordinate.
The list comprehension visits each integer in [0,C) once. Its basic slice
reads exactly (y,x,c), so extract_channel selects the same plane after int
conversion and Python negative-index normalization. Contiguous conversion
preserves coordinates and may alias storage. HW split returns one independent
copy. Merge stacks the input planes on a new last axis. By stack semantics,
output (y,x,c) reads input c at (y,x) converted to the common dtype. Hence
merging the split of a nonempty-channel HWC image recovers its values. HW
acquires a final singleton dimension. No inverse claim applies to an empty
plane sequence, which stack rejects.

Insert starts with a destination copy. Only the selected normalized channel
gets the broadcast source converted to the destination dtype. All other
coordinates retain the original destination. For mix, enumerate planes by
image then channel, counting HW once. Each list construction extends the
prefix by precisely that image's count. By induction plane number k therefore
selects the unique interval containing k in the cumulative counts. Negative
indices count from the end, including source -1. There is no zero-fill code.

For each destination plane, before processing any pairs its contents equal
the original. An unrelated pair leaves it unchanged. A matching pair replaces
it with the indicated source, independently of prior writes because every
destination was copied before the loop. Induction gives last matching pair
wins, including repeated indices and overlapping inputs. Return a list for
list or tuple destinations and a single array otherwise. An odd mapping
length or out-of-range index raises IndexError. Failed writes affect only
private copies. Incompatible broadcast or dtype assignment errors propagate.

## Spatial coordinates

For hconcat use widths, for vconcat heights. Prefix sums partition the
concatenated axis into half-open intervals. Zero lengths contribute empty
intervals. At coordinate prefix+local, concatenation subtracts that prefix,
preserving every other axis. The selected value converts to the common dtype.
An empty sequence or incompatible remaining shapes raises ValueError.

For repeat with nonnegative integer-converted counts, output height and width
are ny*H and nx*W. Division with remainder gives a unique tile and local
coordinate (y mod H, x mod W) at each output position. All trailing repeat
factors are one. A zero extent yields no positions. For transpose the HW
reversal and HWC permutation both invert to (x,y) with channel unchanged.
Contiguous conversion preserves those values without promising a fresh copy.
Conversion, dimension and allocation errors propagate from the primitives.
No higher-rank image conventions are claimed.
