# Exact Rect32 IoU public contract

The public function accepts two finite ordinary coordinate iterables and
two integer-index thresholds. Normalize both tuples before shape checks.
Each tuple must have length four. Apply operator.index to all coordinates
in argument order and then to p and q. A conversion exception propagates.
The unsigned 32-bit coordinates must satisfy x1 < x2 and y1 < y2.
The threshold must satisfy 0 <= p <= q <= 65535 and q > 0.
Shape and numerical domain errors raise ValueError before any exchange.
Signature errors follow Python argument binding.

For the half-open rectangles, let I and U denote area of intersection and
union. On success the returned Python bool is true exactly when I/U > p/q.
The symbolic area argument, positivity and cross multiplication are in
[the geometry derivation](trusted_base.md#8-rectangle-geometry).
The Rattle constructor postcondition preserves all four fields on success
and excludes failure for the strict inequalities. The AnTT postcondition
relates the production Boolean to the strict comparison of products.

## Composition

The guard normalizer establishes the preconditions of the integer packer.
Packing produces 38 ordered bytes. The one-shot route appends the stop word.
The worker route passes the same 38 bytes with output capacity one. A
synchronized worker receives no subsequent request until the preceding
reply has completed. Every successful bridge transfer extends the correct
prefix and cannot consume the next request. Every positive short-read
partition reconstructs the same request. The CLI reads opcode 42, which
cannot be intercepted by an earlier branch. The two constructor argument
lists and fraction words have the original free bits. A valid fraction
cannot take the CLI rejection branch. The single response byte encodes
the kernel Boolean. On the one-shot route the next word terminates the
loop. On the worker route the input cursor is at the next request boundary.
The response validator has two accepting byte values and rejects other
types, lengths and bytes with RuntimeError. A nonzero process exit raises
RuntimeError before decoding. A closed worker raises RuntimeError. Negative
bridge status initiates cleanup and raises OSError if cleanup completes.
Exceptions during startup, I/O or cleanup propagate. No liveness guarantee
is made for an unresponsive OS or peer.

## Preconditions and evidence

Use standard Python and ctypes, successful imports without rebinding,
ordinary bytes or bytearray replies, a correctly built executable and bridge
from the audited sources, and standard ordered Linux stream and subprocess
semantics. The checked worker is the shipped ExtraWorker, initialized with
a synchronized exclusive socket. For a custom worker or replacement binary
the protocol is an explicit precondition. An arbitrary malicious reply of
the right shape cannot be authenticated. No arbitrary-worker guarantee is
claimed. The finite transport model concerns safety and functional results
on successful transfers. Fault observations are separately classified.
The source checkers are restricted translators, not a general proof of
the Python runtime, C compiler or operating system.

The full-run auditor requires the kernel negative control, the wrapper
checks, both real Linux paths, exact revision, executable and bridge hashes,
and the joined proof digest. The tested cvextra must be byte-identical to
the independently collected verified binary. Artifact identity is scoped
to that run, not to an arbitrary later installation.
