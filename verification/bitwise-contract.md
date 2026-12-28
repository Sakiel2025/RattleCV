# Public bitwise operations

On ordinary uint8 arrays of equal shape, apply AND, OR, XOR or bitwise
complement independently to each byte. The returned array has fresh
storage and the same shape after contiguous conversion. The byte stream
argument and runtime scope in array-contract.md apply. NumPy scalar inputs
become one-element arrays. For NOT there is no second public operand.

Unmasked inputs require 1 through 201326592 bytes. The header contains
little-endian opcode 80, u32 byte count and u16 mode 0, 1, 2 or 3. Modes
below 3 consume two byte arrays. Mode 3 consumes only one. The native
scratch operand then has the required length but arbitrary contents.
The universal output theorem for mode 3 is 255 minus the first byte
independently of that operand. Thus worker reuse does not affect NOT.

A mask is converted to contiguous uint8. Use either one mask value per
element (ch=1) or, for HWC inputs and HW masks, one per pixel (ch=C).
The valid native domain is 1 through 67108864 mask entries and 1 through
4 channels. The u16 156, u32 n, u16 ch, u16 suboperation header is followed
by two n*ch operand buffers and n mask bytes. NOT duplicates the first
operand, which is ignored by its formula in the second position. For
masked binary operations the current helper also substitutes the first
operand when passed None. Suboperations 2 through 5 correspond in order
to unmasked modes 0 through 3. For each pixel i and 0 <= c < ch the byte
index i*ch+c has quotient i. Zero mask entries give zero, all others give
the unmasked operation. The theorem fixes every output byte, including
the vector tail. Frame length is at most 10+9*67108864.

Python rejects bad operand types, mismatched shapes, invalid mask shapes
and invalid unmasked lengths with ValueError. Conversion and packing
exceptions propagate. Out-of-domain masked sizes are not validated before
IPC. An invalid header can terminate the worker, so callers must not rely
on worker reuse, or on a reply for zero-size buffers. No successful
computation for those sizes is claimed. Runtime and fault assumptions
are those for the byte array and rectangle contracts.

Each public entry is checked against a wrong mode and each masked formula
against a substituted identity. The native proof additionally requires
the four audited SIMD negative controls. Linux exercises 168 cases.
