# RealOkuboAlgebras.jl

```@meta
CurrentModule = RealOkuboAlgebras
```

The Okubo algebra over the real numbers, in pure Julia with no dependencies beyond `Base`.

Over ℝ there are exactly two Okubo algebras up to isomorphism: the **compact** one
(the pseudo-octonions) and the **split** one. This package is about those two real forms.
It deliberately does not treat the general case over ℂ or other fields.

!!! note "Current status (v0.1.0)"
    Only the compact form is implemented. The split form is planned.

## What it is

The compact real Okubo algebra is the 8-dimensional space of 3×3 traceless Hermitian
matrices with the product

```math
X * Y = \mu\, XY + \nu\, YX - \tfrac{1}{3}\operatorname{Tr}(XY)\, I,
\qquad \mu = \tfrac{3 + i\sqrt{3}}{6},\quad \nu = \overline{\mu}.
```

Elements are coefficient vectors of length 8 in the Gell-Mann basis λ₁, …, λ₈.

It is a symmetric composition algebra: the norm `N(x) = Tr(X²)/6` is positive definite and
multiplicative, and the algebra satisfies the Okubo identity `(x*y)*x = x*(y*x) = N(x) y`.
It is flexible and Lie-admissible, but it has no identity element and is not alternative,
associative, or commutative. Its automorphism group is `PSU(3) = SU(3)/ℤ₃`, which is where
the connection to the Gell-Mann matrices and the SU(3) of QCD comes from.

## Installation

```julia
using Pkg
Pkg.add("RealOkuboAlgebras")
```

## Quick start

```jldoctest
julia> using RealOkuboAlgebras

julia> x = Float64.(1:8 .== 1);        # λ₁

julia> y = Float64.(1:8 .== 2);        # λ₂

julia> okubo_norm(x)
0.3333333333333333

julia> composition_holds(x, y)        # N(xy) == N(x) N(y), within tolerance
true

julia> is_flexible(x, y)              # (xy)x == x(yx), within tolerance
true
```

Other functions: [`multiply`](@ref) gives the product in the Okubo algebra,
[`polar`](@ref) is the polar form `N(x+y) - N(x) - N(y) = Tr(XY)/3`, and
[`to_matrix`](@ref) / [`from_matrix`](@ref) convert between coefficient vectors and
3×3 traceless Hermitian matrices.

## Exact arithmetic

Floating point can only check identities approximately (`≈`). The [`Q3`](@ref) type gives exact
arithmetic in ℚ(i, √3), where √3 is kept symbolically, so identities can be checked with `==`:

```jldoctest
julia> using RealOkuboAlgebras

julia> okubo_norm(exact_vector(1:8 .== 8)) == Q3(1//3)
true
```

## Design choices

  - **Base only.** No `LinearAlgebra` or other packages. Small helpers stand in for `tr` and `I`.
  - **`okubo_norm`, not `norm`.** This avoids clashing with `LinearAlgebra.norm`. The Okubo
    norm is defined algebraically (`Tr(X²)/6`), not as a matrix or vector norm.
  - **Generic in the scalar type**, so the same code runs in `Float64` and in exact `Q3`.

## API reference

```@autodocs
Modules = [RealOkuboAlgebras]
```
