# Morphology selector contracts

For valid inputs and ordinary module bindings, OPEN selects erosion followed
by dilation, CLOSE reverses them, GRADIENT subtracts erosion from dilation,
TOPHAT subtracts opening from the input and BLACKHAT subtracts the input
from closing. Subtraction selects unsigned saturated op 71. Both specialized
and repeated general helpers are checked. HITMISS selects signed-kernel
op 136 independently of those helpers. These are selection obligations only.

Op 94 receives the shape followed by width and height. At each integer
coordinate let a and b be the floor half-width and half-height. RECT selects
all cells, CROSS selects x=a or y=b, and ELLIPSE selects exactly cells with
((x-a)b)^2 + ((y-b)a)^2 <= (ab)^2. The degenerate axes follow the same
inequality. Exhaust all 3 x 63 x 63 mask results on the Linux worker.
Swap each selector with another valid mode and require a different route.
The tests do not establish the full array or IPC contracts of the operators.
