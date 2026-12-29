# Accumulation on binary64 arrays

Assume ordinary numeric scalars or arrays and the conversion, worker, I/O and
NaN assumptions of float-contract.md. Every individual broadcast result,
including a temporary product, must fit the op 192 limit. Each call allocates
a new output, so even aliased sources and destination are read without mutation.
The result is a fresh float64 array. Conversion and incompatible broadcast
errors propagate, including failure of the second broadcast after a product.

Write +, - and * for separate binary64 operations. At each broadcast coordinate
the required results are

* accumulate: dst + src
* accumulate_square: dst + (1 * (src * src))
* accumulate_product: dst + (1 * (src1 * src2))
* accumulate_weighted: (((1 - a) * dst) + (a * src)) + positive zero,
  where a is float(alpha). The final addition matters for negative zero.

The checker translates the straight-line wrapper AST into expression trees.
Leaves denote converted inputs. Mode 0 uses the checked arith_sample sum.
The default multiply applies mode 2 with unit scale. Mode 7 uses the checked
two-product addition and bias. Substitution of assigned intermediates gives
the four trees above without reassociation. By induction on right-aligned axes,
projecting through the product shape preserves source indices. A singleton
source always selects zero. Otherwise the intermediate and output have that
same extent and both projections are identity. A zero output extent has no
coordinates. Applying this per axis proves the pointwise equations for all
ranks. Signed zeros are compared explicitly and NaN payloads are unspecified.

The shared Rattle proofs and negative controls cover sums, products and
weighted blending. Four independent wrapper mutations alter operands or
weights. Linux checks include overflow, cancellation, shared storage, empty
dimensions, both broadcast failure stages and persistent worker reuse.
