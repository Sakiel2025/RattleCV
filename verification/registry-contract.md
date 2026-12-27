# Stable registry query

For a successfully imported package with a fixed readable UTF-8 registry, the entries
are an ordered finite map from string keys to JSON objects with string kind,
distribution_status and maturity fields. Arguments are optional keyword-only built-in
strings or None. Return a new list of exactly those keys satisfying all selected
equalities, in registry order. None imposes no condition. Unknown filter values and
an empty registry are valid. No backend probe or registry mutation is permitted.
Invalid calls fail at Python signature binding. On a cache miss, opening and parsing
errors propagate. A successful load stores the snapshot. A cache hit reuses it.

## Derivation

The checker accepts a small Python fragment. It verifies the loader's initialization,
read branch, assignment after successful parsing, and return of the cache. For a
stable file both branches yield the same map. It translates the loop body to a
sequence of pure skip guards followed by emission of the current key. For each
filter introduce two Boolean variables, one for presence and one for equality.
The checker exhausts all 64 valuations, including those unreachable for a particular
registry. A step emits exactly when every present filter matches.

The empty output satisfies the prefix invariant before iteration. Each accepted step
either preserves the previously selected prefix or extends it by the current key.
The restricted grammar forbids any other writes, reorderings, early exits or second
emissions. Iteration consumes one item per step from a finite ordered dictionary,
so this proves the result by induction for arbitrary registry lengths.

The trusted base consists of the restricted translator, Python parsing, import and
built-in string, dictionary, list, path and JSON semantics. Assume a normal unmodified
package, no external monkey-patching, a stable registry file and sufficient resources.
Registry content quality and the behavior of other functions are outside this query.
The negative controls invert the status comparison, use the wrong guard for maturity
and attempt to emit an entry instead of its key.
