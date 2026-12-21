# How coordinate rounding affects IoU

[![中文](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](quantization.md) · [Project home](../README.md)

## A sharp universal bound

Consider two axis-aligned, nondegenerate boxes with half-open intervals. Measure coordinates in units of grid spacing Δ. Round each endpoint to the nearest integer, breaking ties to even. First suppose both rounded boxes remain nondegenerate. Since both IoUs lie in [0, 1], their absolute difference is at most 1.

For 0 < ε < 1/2, take A = [0, 1/2+ε) × [0, 1) and B = [1/2−ε, 1) × [0, 1). Their intersection has width 2ε and their union has width 1. Both boxes round to the unit square. The error is 1−2ε, which approaches 1 as ε tends to zero. Multiplying all coordinates by Δ gives the same conclusion at any grid spacing. This supremum over real inputs does not predict the typical error on detections.

## A bound for a particular pair

The common area factor Δ² cancels in IoU. In grid units, each endpoint moves by at most 1/2. A minimum or maximum of endpoints also moves by at most 1/2, so a difference between them moves by at most 1. This applies both to box dimensions and to signed intersection spans.

For example, compute the signed horizontal span d = min(r₁, r₂) − max(l₁, l₂) from rounded coordinates. The true nonnegative width lies between

    d⁻ = max(0, d−1)
    d⁺ = max(0, d+1)

Multiply lower widths by lower heights and upper widths by upper heights to obtain bounds on areas A, B and intersection I. Since the union U = A + B − I contains each box, we have

    U⁻ = max(A⁻, B⁻, A⁻ + B⁻ − I⁺)
    U⁺ = A⁺ + B⁺ − I⁻
    L = I⁻ / U⁺
    H = min(1, I⁺ / U⁻) if U⁻ > 0, otherwise 1

The true union is positive, hence L ≤ IoU ≤ H. If the rounded IoU is J, its absolute error is at most max(|J−L|, |H−J|). This conservative interval can be wide because it ignores correlations between areas. It remains valid for the true IoU even when rounding collapses a box. In that case there is no need to compute J. The integer Rattle interface requires nondegenerate boxes.

## Adaptive decisions

For a strict threshold p/q with q > 0 and 0 ≤ p ≤ q, suppress if I⁻q > U⁺p. Continue to the next retained box if I⁺q ≤ U⁻p or p = q. Otherwise refine this comparison.

Each stored binary64 coordinate has an exact fractional representation with a power-of-two denominator. Scale all coordinates by the largest denominator and compare Iq with Up using arbitrary-precision integers. Equality does not suppress. This recovers the exact decision for the stored coordinates, subject to earlier detector rounding.

Induct on stable score order. The first eligible candidate survives. If earlier retained indices agree with the exact algorithm, both methods visit the same earlier same-class boxes. Every interval decision and every refined decision agrees with exact comparison. The next decision therefore agrees as well. This proves equality of the ordered result for fixed score rounding, filtering and tie rules. Score quantization is a separate source of error.

The [implementation](../python/adaptive.py) requires nonnegative coordinates, power-of-two scaling and a grid fitting in u16. A span is bounded by 65,536, an area by 2³² and a union by 2³³. Multiplying by a u16 threshold component stays below 2⁴⁹, within signed 64-bit arithmetic. The Numba scan pauses for ambiguous comparisons and resumes after Python resolves them. Floating-point and fixed-grid modes serve as controls.

This argument is supported by [rational differential tests](../python/test_adaptive.py). See the [verification guide](verification.en.md) for the separate AnTT proof boundary.
