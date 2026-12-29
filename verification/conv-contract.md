# Integer 3 by 3 correlation

On little-endian Linux accept ordinary uint8 HW or HWC1 images with
both dimensions in 3..8192. A non-byte image raises TypeError. Other
invalid layouts or sizes raise ValueError. Interpret the nine signed
int16 coefficients in C order after conversion, propagating conversion
errors. Other element counts raise ValueError before sending.

For each interior output pixel (y,x), sum input[y+r-1,x+c-1] times
kernel[3*r+c] for r,c in 0..2. No kernel reversal is performed. Set all
border outputs to zero. Return signed int32 with the original shape.
The absolute value of every partial sum is bounded by 9*255*32768,
strictly below 2^31. Interior offsets are within the image. Every
linear index below H*W has unique coordinates by division by W.

The shared array and lookup proofs bind shape validation, byte extraction,
transport and result storage. Opcode 17 is followed by width and height
as unsigned 16-bit words, then nine signed 16-bit words and H*W bytes.
The checked reader reverses little-endian packing. At output iteration i
the accumulated prefix has 4*i bytes. The four increasing byte indices
append the signed two's complement representation of exactly dst[i].
The one-shot byte view and worker destination both recover those words
on the declared platform. Adding a singleton channel changes no addresses.

Four substitutions target signedness, response byte order, kernel index
and zero border. Linux compares both transports to an independent int64
reference using nine basis filters, signed extrema and asymmetric weights.
