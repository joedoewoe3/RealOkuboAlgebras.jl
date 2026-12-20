# RealOkuboAlgebras.jl

```@meta
CurrentModule = RealOkuboAlgebras
```

The Okubo algebra over the real numbers, in pure Julia with no dependencies beyond `Base`.

Over ℝ there are exactly two Okubo algebras up to isomorphism: the **compact** one
(the pseudo-octonions) and the **split** one. This package is about those two real forms.
It deliberately does not treat the general case over ℂ or other fields.

!!! note "Current status (v0.2.1)"
    Only the compact form is implemented. The split form is planned.

## What it is

The compact real Okubo algebra is the 8-dimensional space of 3×3 traceless Hermitian
matrices with the product

```math
X * Y = \mu\, XY + \nu\, YX - \tfrac{1}{3}\operatorname{Tr}(XY)\, I,
\qquad \mu = \tfrac{3 + i\sqrt{3}}{6},\quad \nu = \overline{\mu}.
```

Elements can be written as coefficient vectors of length 8 in the Gell-Mann basis
λ₁, …, λ₈, or stored as their 3×3 traceless Hermitian matrix in the
[`CompactOkubo{T}`](@ref) type (see below).

It is a symmetric composition algebra: the norm `N(x) = Tr(X²)/6` is positive definite and
multiplicative, and the algebra satisfies the Okubo identity `(x*y)*x = x*(y*x) = N(x) y`,
and `N(xy) = N(x)N(y)`.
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

## `CompactOkubo{T}`: elements as a type

[`CompactOkubo{T}`](@ref) stores an element as its 3×3 traceless Hermitian matrix, with
`T = Q3` (exact) or `T = ComplexF64`. On this type, `*` is the Okubo product, and
[`okubo_coordinates`](@ref) gives back the 8 Gell-Mann coordinates. Because the compact
algebra is a division algebra, `\` and `/` solve `a * x == b` and `x * a == b`:

```math
a \backslash b = \frac{b * a}{N(a)}, \qquad b / a = \frac{a * b}{N(a)}.
```

```jldoctest
julia> using RealOkuboAlgebras

julia> a = CompactOkubo(exact_vector([1, 2, 0, 0, 0, 0, 0, 3]));   # 8 Gell-Mann coordinates

julia> b = CompactOkubo(exact_vector([0, 1, 5, 0, 1, 0, 0, 1]));

julia> typeof(a)
CompactOkubo{Q3}

julia> okubo_norm(a) == Q3(14//3)
true

julia> x = a \ b;              # (b*a)/N(a), solves a * x == b

julia> a * x == b
true

julia> (b / a) * a == b        # b / a = (a*b)/N(a), solves x * a == b
true

julia> (a * b) * a == a * (b * a)   # flexible
true
```

There is deliberately no `inv` and no `^`. The algebra has no identity element, so there is
nothing for an inverse to satisfy, and it is not power-associative: `x^2 * x^2` and
`x * (x * x^2)` can differ, so a fourth power would depend on the bracketing. Both throw an
`ArgumentError` instead of returning something misleading.

```jldoctest
julia> using RealOkuboAlgebras

julia> a = CompactOkubo(exact_vector([1, 2, 0, 0, 0, 0, 0, 3]));

julia> try inv(a) catch e; e isa ArgumentError end
true

julia> try a^2 catch e; e isa ArgumentError end
true

julia> x2 = a * a;  x2 * x2 == a * (a * x2)   # the two bracketings of the fourth power differ
false
```

## Examples: Testable Okubo Algebra Facts

### Which elements are power-associative?

Linearizing the Okubo identity `(a * b) * a = N(a) b` gives the **polarized symmetric
composition identity**:

```math
(a * b) * c + (c * b) * a = B(a, c)\, b, \qquad B(a, c) = N(a + c) - N(a) - N(c).
```

Here `B(a, c)` is [`polar`](@ref)`(a, c)`. We can use this identity to find the exact
power-associative subset inside the algebra. Set `a = b = X` and `c = X * X`. Since
`((X * X) * X) * X = (N(X) X) * X = N(X) (X * X)`, the identity becomes:

```math
(X * X) * (X * X) + N(X)\,(X * X) = B(X, X * X)\, X.
```

For `CompactOkubo{Q3}` elements, both identities hold with exact `==` for every `X`:

```jldoctest
julia> using RealOkuboAlgebras

julia> a = CompactOkubo(exact_vector([1, 2, 0, 0, 0, 0, 0, 3]));

julia> b = CompactOkubo(exact_vector([0, 1, 5, 0, 1, 0, 0, 1]));

julia> c = CompactOkubo(exact_vector([2, 0, -1, 1, 0, 3, 0, 0]));

julia> (a * b) * c + (c * b) * a == polar(a, c) * b
true

julia> X = a;  X2 = X * X;

julia> X2 * X2 + okubo_norm(X) * X2 == polar(X, X2) * X
true
```

Now impose fourth-power associativity. Since `X * (X * (X * X)) = N(X) (X * X)`, the two
bracketings of the fourth power agree precisely when

```math
(X * X) * (X * X) = N(X)\,(X * X).
```

Substituting this into the identity above eliminates square roots altogether:

```math
2\,N(X)\,(X * X) = B(X, X * X)\, X.
```

For `X ≠ 0` (so `N(X) > 0`), this says `X * X` is a scalar multiple of `X`. Taking norms of
`X * X = λ X` gives `N(X)² = λ² N(X)`, so `λ = ±√N(X)`. Therefore, for `X ≠ 0`:

> `X` generates an associative subalgebra ⟺ `dim⟨X⟩ = 1` ⟺ `X * X = ±√N(X) X`.

Generic elements fail this condition, while elements like `λ₈` (and its scaled idempotent
`E = -√3 λ₈ = diag(-1, -1, 2)`, which satisfies `E * E == E`) satisfy it exactly:

```jldoctest
julia> using RealOkuboAlgebras

julia> X = CompactOkubo(exact_vector([1, 2, 0, 0, 0, 0, 0, 3]));

julia> X2 = X * X;  2 * okubo_norm(X) * X2 == polar(X, X2) * X     # generic element fails
false

julia> L8 = CompactOkubo(exact_vector([0, 0, 0, 0, 0, 0, 0, 1]));  # λ₈

julia> L8_2 = L8 * L8;

julia> 2 * okubo_norm(L8) * L8_2 == polar(L8, L8_2) * L8
true

julia> L8_2 == Q3(0, -1//3, 0, 0) * L8                             # -(1/√3) λ₈ = -√N(λ₈) λ₈
true

julia> E = CompactOkubo([Q3(0), Q3(0), Q3(0), Q3(0), Q3(0), Q3(0), Q3(0), Q3(0, -1, 0, 0)]);

julia> okubo_norm(E) == Q3(1) && E * E == E                        # exact idempotent
true
```

## Design choices

  - **Base only.** No `LinearAlgebra` or other packages. Small helpers stand in for `tr` and `I`.
  - **`okubo_norm`, not `norm`.** This avoids clashing with `LinearAlgebra.norm`. The Okubo
    norm is defined algebraically (`Tr(X²)/6`), not as a matrix or vector norm.
  - **Generic in the scalar type**, so the same code runs in `Float64` and in exact `Q3`.

## API reference

## Changes

### v0.2.1
- Optimized `_okubo_norm_matrix` and `_okubo_product`.
- Switched `Q3` from `Rational{BigInt}` to `Rational{Int128}`, cutting allocations roughly 3× and speeding up performance roughly 4×.
- Added the testable Okubo algebra examples to the documentation.

```@autodocs
Modules = [RealOkuboAlgebras]
```
