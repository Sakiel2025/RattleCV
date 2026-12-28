# Planar 3x3 neighbourhood operators

box_blur_3x3, sobel_mag_3x3, erode_3x3 and dilate_3x3 filter each plane of
a uint8 HW, HWx1, HxWx3 or HxWx4 image with a 3x3 window and return a
fresh array of the input shape. Another dtype raises TypeError, another
shape or a side outside 1..8192 ValueError; box_blur_3x3 also requires
both sides at least 3. The array model and byte stream scope of
array-contract.md apply.

Borders replicate the edge sample: each offset of the window is clamped to
the image. For pixel (x, y) with clamped neighbours xm, xp, ym, yp and
rows r0, r1, r2 the pinned specifications give

* erode_3x3: the minimum of the nine samples, dilate_3x3: the maximum;
* sobel_mag_3x3: min(|gx| + |gy|, 255) where gx is the difference of the
  weighted columns [1, 2, 1] at xp and xm, gy the difference of the
  weighted rows at yp and ym, both as absolute values;
* box_blur_3x3: the sum of the nine samples divided by 9 for interior
  pixels, the original sample on the border.

The checker transcribes these formulas and compares them with the window
definition on small images of varying bytes, also for the interleaved
HWC3 formulas of erode_3x3 and dilate_3x3, where channel c reads byte
(row + column) * 3 + c and combines the nine samples alike. Every value
lies in 0..255. The kernel theorems are bound by exact source comparison:
Pixels dst w (w * h) (spec src w h) for the gray kernels
box_blur_3x3_image, sobel_mag_3x3_gray and the SIMD erode_3x3_simd_gray
and dilate_3x3_simd_gray, and PixelsHwc3Val for erode_3x3_hwc3 and
dilate_3x3_hwc3.

A planar request holds one frame per plane in channel order. Each frame is
the six-byte header u16 opcode, u16 W, u16 H followed by the plane bytes
in C order, that is byte (y*W + x)*C + p of the image at index y*W + x.
Plane p of HxWxC uses opcode 16 for box_blur_3x3, 27 for sobel_mag_3x3, 23
for erode_3x3 and 24 for dilate_3x3. Each native route rejects zero or
oversized dimensions, or dimensions below 3 for op 16, reads exactly W*H
bytes, allocates W*H output bytes, calls the kernel and writes all of them
before the main loop reads the next opcode. The replies therefore arrive
in plane order and fill one contiguous buffer: reply byte p*H*W + y*W + x
is result byte (y*W + x)*C + p. The stream lemma is checked for one to
four planes of 1, 4, 9 and 16 bytes, with and without the zero opcode of
the one-shot frame.

With a worker and a two-dimensional image _planar_op sends the same frame
through the header transport of gray-contract.md, or through shared memory
when the worker admits it: the control frame carries the opcode as inner
opcode and u16 W, u16 H as parameters. Inner opcodes 22, 23, 24, 27 and 52
share one pinned native block that reads W*H bytes from the input offset,
runs the matching kernel and writes W*H bytes before the acknowledgement.
The HWC3 paths of erode_3x3 and dilate_3x3 send one frame with opcode 47,
u16 W, u16 H and u16 mode 1 or 2 and the interleaved image bytes, through
the one-shot subprocess or the header transport. Mode 0 selects the
Gaussian kernel and is rejected above 2. Transport assumptions are those of
gray-contract.md; the shared-memory route is not selected for these HWC3
frames.

Sixteen mutations cover the planar header and parameters, the box side
limit, the opcode of each operator, a substituted kernel in each of the
byte stream, HWC3 and shared-memory routes, a changed divisor, saturation
level, erosion and dilation formula, and a detached box theorem. The
transport checker adds its six. Linux exercises 345 cases over the three
transports with one, three and four channels, reversed views, every
operator against an independent padded-window reference, and rejected
inputs.
