# Color conversion selectors

All 27 exported COLOR_ integers must select the requested operation in
cvt_color under ordinary package bindings. For arbitrary image and worker
arguments the selected expression must match the route derived from the
source and destination names. Successful import and standard integer
semantics are assumed. This contract ends at selection of the operation.

For the three HSV, LAB and YCrCb pairs use RGB as the intermediate layout.
Reverse red and blue before a BGR source conversion or after a destination
BGR conversion. Grayscale conversion ignores input alpha. Appending alpha
uses 255 and preserves the first three channels. Removing alpha keeps those
channels. Gray expansion replicates the plane three times. HLS and XYZ use
op 196 with forward and inverse modes 0, 1 and 2, 3 respectively.

The checker specializes the consumer with integer values from the verified
bindings and compares the residual syntax with the generated route. For
extended conversions it reduces the literal lookup table, checks the CLI
mode forwarding and identifies the native branches by guards and arithmetic
terms. Each selector has a distinct misrouting control. The selected callees,
array primitives, transport and numerical conversion accuracy remain separate
operator obligations. No color operator is credited by this check.
