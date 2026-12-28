# Optional u16 rectangle public contracts

The input is a finite ordinary four-element rectangle (x1,y1,x2,y2)
with strictly increasing endpoints. All fields are unsigned 16-bit integers.
The two scaled dimensions for unmapping must be positive. The signature,
integer conversion, packing errors and iterable exceptions follow Python
argument binding and little-endian struct.pack. A malformed extent or zero
scale causes the CLI to reject the request and exit with code 2. The one-shot
wrapper raises RuntimeError. A persistent client observes transport failure
and must discard the worker. These calls do not promise worker recovery.
The synchronized Linux worker, program selection, runtime, OS and fault
conditions are those in rect42-contract.md. An arbitrary replacement worker
is outside the guarantee. The wrappers trust the shipped response framing.

Clipping preserves the lower endpoints and takes the minimum of each upper
endpoint and the corresponding image dimension. Unmapping each axis uses
min(original, floor(max(0, coordinate - padding) * original / scaled)).
Return None exactly when either resulting interval has nonpositive length.
Otherwise return the four resulting integers in input order.

The input layout is a little-endian opcode, four coordinate words, then
width and height for 30 or x/y padding, scaled width/height and original
width/height for 31. The checked reader and constructor preserve this order.
The constructor cannot return None on a valid rectangle. The return theorem
fixes all Some coordinates. The Rect invariant excludes Some on an empty
result, and the None implication excludes None on a nonempty result.

For each nonempty result, byte zero is one and the remaining bytes are low
then high for each coordinate. Empty results are nine zeros. The fixed
slice removes only the tag. The shared proof checks worker ownership and
process selection. This check specializes stream partitions to 14 and 22
bytes plus optional shutdown, and checks all send/receive prefix pairs for
nine-byte responses. Each operation rejects both a corrupted high byte and
a shifted decode slice in addition to its audited kernel negative control.
