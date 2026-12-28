# RGB to grayscale

Convert a uint8 HxWx3 image to a fresh HW uint8 array with the BT.601 luma.
For pixel i the output is (77*R + 150*G + 29*B + 128) / 256 in natural
number arithmetic, where R, G, B are the contiguous bytes 3*i, 3*i+1 and
3*i+2. The weights are 0.299, 0.587 and 0.114 rounded to multiples of
1/256 and sum to one. The largest numerator is 256*255+128, hence the
quotient is at most 255 and the addition of 128 rounds halfway values up.
Other dtypes, other channel counts, non-three-dimensional inputs and
sides outside 1..8192 raise ValueError. The pixel count is at most
67108864, the byte count at most 201326592. The array model, byte stream
argument and runtime scope of array-contract.md apply.

Three shipped transports carry the same request. The one-shot subprocess
frame holds u16 10, u16 W, u16 H, the 3*W*H image bytes and the zero
opcode. The native route shared with op 11 and pinned by array-contract.md
rejects zero or oversized dimensions before reading 3*n bytes, allocates n
output bytes, calls rgb_to_gray_image and writes all of them. The kernel
theorem fixes every output byte as specs.bt601_gray of the input, and the
pixel lemma gives the quotient and the range. The image theorem is bound
to this text by an exact source comparison.

A standard ExtraWorker has no shared region, so its has_shm is false and
the wrapper calls exchange_hdr_into with the same six header bytes as a
separate segment. rcv_exchange_hdr_bytes is the reviewed poll loop of
rcv_exchange_bytes with a two-segment send: while fewer than six bytes
are sent the pointer addresses the header at offset sent, afterwards the
body at offset sent-6. Each transfer starts at concatenation index sent
and stops at the end of its segment, so every partition into positive
transfers delivers header then body unchanged. The receive half is
textually the reviewed loop. The checker enumerates both segments up to
length six. Each pointer is the data address of its own owner and is
paired with that owner's byte extent, in prototype order.

A worker created with shared memory admits the image when
can_use_shm(3*W*H, W*H) holds: the aligned input length plus the output
length fits the region. The wrapper copies the image to [0, 3*W*H), sends
the control frame u16 90, u16 10, u16 descriptor, u32 0, u32 out_off and
the parameters u16 W, u16 H, where out_off is the next multiple of 64, and
reads the output from [out_off, out_off+W*H). The two regions are disjoint
and the guard inside the copy is the same inequality, so a selected
transfer never raises for lack of space. The copy precedes the frame and
the output is read after the two-byte acknowledgement, both under the
worker lock. Inner opcode 10 of op 90 requires a descriptor at least 3,
rejects zero or oversized dimensions, reads 3*w*h bytes from the input
offset, calls the same kernel and writes w*h bytes to the output offset
before acknowledging zero. Both native loops offer the slice from done to
n_bytes at file position offset+done and advance done by each positive
transfer; every composition into positive transfers covers the buffer
once, in order. The wrapper ignores the acknowledgement value.

Assumptions are ordered socket I/O, the memfd descriptor keeping its
number in the child through pass_fds, mmap slice copies, CPython ctypes,
the matching library and executable, no concurrent writer to the region,
and the allocation pinned by worker_proof.py. The standard worker is
covered by the first two transports only.

Seven mutations cover swapped dimensions on both worker routes, a wrong
one-shot opcode, a substituted kernel in the byte stream and in the shared
route, a changed luma weight and a detached image theorem. The transport
checker adds six: a shifted body pointer, exchanged header lengths, a
dropped alignment, a wrong output slice and a dropped offset in each native
loop. Linux exercises 84 cases over all three transports, including every
byte value in each channel position and an image too large for the region.
