# Python geometry and tensor coordinates

These derivations assume standard NumPy conversion, linear algebra, array
indexing and rounding behavior. They bind the actual Python expressions,
including operation order and fallback thresholds. Exact algebra identifies
the intended formulas. It does not imply exact floating-point inversion,
numerical stability near singularity or a uniform error bound.

* images_from_blob on NCHW enumerates precisely 0 through N-1. The transpose
  sends source axes C,H,W to H,W,C, so result i at (y,x,c) reads (i,c,y,x).
  Contiguous conversion preserves dtype and may share memory. Empty batches
  return an empty list.
* invert_affine_transform interprets six binary64 values in row order as
  [A|b]. Solving y=Ax+b gives x=A^-1 y-A^-1 b. The checker expands the two
  adjugate products symbolically. The numerical result concatenates NumPy's
  inverse and the negated product of that same inverse with b. A detected
  singular matrix propagates LinAlgError.
* sampson_distance augments the first two coordinates of each point by one.
  For residual r=y^T F x, termwise differentiation gives the first two entries
  of F x and F^T y. The squared gradient norm D is accumulated in that order.
  The first-order squared correction r²/D follows by projecting onto the
  gradient direction. The implementation returns zero unless computed D
  exceeds 1e-15. This is a thresholded approximation to geometric error.
* reproject_image_to_3d converts a rank-two disparity map to binary64. Only
  native int16 uses Q4 scaling by 1/16. Default xy meshgrid gives column x
  and row y at (y,x). Each row of Q multiplies (x,y,d,1) in left-associated
  order. Divide the first three components by the fourth when its absolute
  value exceeds 1e-12, otherwise by one. Stacking last and narrowing produces
  H by W by 3 float32, including empty spatial dimensions.

Use numeric arrays with the stated shapes. Indexing, conversion and reshape
failures propagate. The proof checks four altered programs and the Linux
witnesses compare against scalar addressing, closed forms, residual changes
and independent homogeneous matrix products.
