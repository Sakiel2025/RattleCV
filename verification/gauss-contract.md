# Gaussian 3 by 3 public contract

Use the image domain and transport assumptions of the planar and gray
contracts. The input is uint8 HW or HWC with 1, 3 or 4 channels and
dimensions from 1 through 8192. The layout and dtype errors are those of
the shared image validator. The output has fresh uint8 storage and the
same shape. Border IDs are 0 (constant), 1 (replication) and 2 (reflection
without repeating the edge). Unsupported IDs and out-of-range border
values on the configurable path raise ValueError. Packing conversions
can also fail. Replication ignores the supplied border value.

For each channel take the outer product of (1,2,1) with itself. Sum the
nine weighted samples, add eight once, and divide by sixteen rounding
down. The sum lies between zero and 4080 so the result is a byte. Each
axis is either inside, one below zero, or one above the last coordinate.
Constant padding replaces the sample if either axis is outside. Replication
clamps. Reflection at the left selects 1 and at the right selects length-2,
except on a singleton axis where both select 0. These cases exhaust all
offsets and axis sizes. The checker constructs all three stencil equations
from the outer product and checks the border predicates and coordinate maps.

Replication on HWC3 selects op 47 mode 0 or shared inner 49. Replication on
other layouts selects op 22 using the planar helper. The other boundaries
use one op 59 per plane with width, height, border ID and value in that
order. Each frame consumes exactly W*H bytes after its header and returns
W*H bytes. Induction over the channel count concatenates the independent
replies. Moving the leading channel axis back restores index (y,x,c).
The joined checks include the planar dispatch and shared memory proofs.

The Linux reference applies horizontal then vertical integer weights
without intermediate rounding. It covers 216 combinations including
singleton axes and fallback when shared capacity is too small.
