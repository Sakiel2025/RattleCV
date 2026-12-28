# Capability and registry contracts

These public queries share the fixed, readable JSON snapshot and cache semantics
of [the registry proof](registry-contract.md). Assume normal Python imports,
standard library behavior, stable environment observations during each call,
sufficient resources and a drive-letter project root for the Windows fallback.

## nonfree_enabled

A nonempty RATTLECV_NONFREE_BIN selects only that candidate. A slash-prefixed
Windows override is a WSL command. Other overrides require a regular file.
Without an override, prefer an existing non-Windows package binary and then
a local build. On Windows the local build must exist and is invoked through
WSL. A file probe raising OSError counts as absent. The distribution defaults
to Ubuntu-24.04 when RATTLECV_WSL is unset.

Without a command the answer is false. Otherwise send the four bytes 01 00
00 00 once, capturing the reply with timeout 5 seconds. Return true exactly
for exit status zero and stdout equal to the eight bytes RCVNF001. OSError
and SubprocessError (including timeout) during that call yield false. Other
exceptions propagate. This checks protocol compatibility, never authenticity
or the correctness of any algorithm in an external executable.

## algorithm_info

For a built-in string key absent from the registry, raise KeyError with the
unknown name before any capability probe. For a present key, return a deep
copy of its JSON object, with name replaced by the key, nonfree_backend_enabled
replaced by the handshake result, and available equal to the handshake result
if requires_nonfree is true, otherwise true. A missing flag means false.
All other fields are preserved. Nested arrays and objects must not alias the
cache. The query propagates loading, copying and uncaught probe errors.
Invalid signatures fail at Python argument binding.

The verifier uses a restricted source translator and independent decision
tables. Abstract observations are arbitrary Booleans. Paths and access to
real binaries are not evaluated. JSON values are trees of plain containers
and immutable leaves, for which standard deepcopy gives a disjoint copy of
every mutable node. No conclusion about patent status is derived.
