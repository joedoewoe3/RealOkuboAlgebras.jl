# RealOkuboAlgebras.jl

```@meta
CurrentModule = RealOkuboAlgebras
```

The Okubo algebra over the real numbers, in pure Julia with no dependencies beyond `Base`.

Over ℝ there are exactly two Okubo algebras up to isomorphism: the **compact** one
(the pseudo-octonions) and the **split** one. This package is about those two real forms.
It deliberately does not treat the general case over ℂ or other fields.

!!! note "Current status (v0.3.1)"
    Both real forms are implemented, as [`CompactOkubo{T}`](@ref) and [`SplitOkubo{T}`](@ref).
    Elements are now these types rather than bare coefficient vectors, so code written for
    v0.2.x that passed vectors to [`okubo_norm`](@ref) or used `multiply` needs to wrap its
    vectors in `CompactOkubo(...)` and use `*` for the product.

## What it is

The compact real Okubo algebra is the 8-dimensional space of 3×3 traceless Hermitian
matrices with the product

```math
X * Y = \mu\, XY + \nu\, YX - \tfrac{1}{3}\operatorname{Tr}(XY)\, I,
\qquad \mu = \tfrac{3 + i\sqrt{3}}{6},\quad \nu = \overline{\mu}.
```

Elements are stored as their 3×3 traceless Hermitian matrix in the
[`CompactOkubo{T}`](@ref) type, and can be built from 8 coefficients in the Gell-Mann basis
λ₁, …, λ₈ (see below).

It is a symmetric composition algebra: the norm `N(x) = Tr(X²)/6` is positive definite and
multiplicative, and the algebra satisfies the Okubo identity `(x*y)*x = x*(y*x) = N(x) y`,
and `N(xy) = N(x)N(y)`.
It is flexible and Lie-admissible, but it has no identity element and is not alternative,
associative, or commutative. Its automorphism group is `PSU(3) = SU(3)/ℤ₃`, which is where
the connection to the Gell-Mann matrices and the SU(3) of QCD comes from.

The split form uses the same product on the 3×3 traceless J-Hermitian matrices
(`X† = J X J`, with `J = diag(1, 1, −1)`), stored in [`SplitOkubo{T}`](@ref). Its norm has
signature (4, 4), so it has isotropic elements and zero divisors.

## Installation

```julia
using Pkg
Pkg.add("RealOkuboAlgebras")
```

## Quick start

```jldoctest
julia> using RealOkuboAlgebras

julia> x = CompactOkubo(1, 0, 0, 0, 0, 0, 0, 0);   # λ₁, from 8 Gell-Mann coordinates

julia> y = CompactOkubo(0, 1, 0, 0, 0, 0, 0, 0);   # λ₂

julia> okubo_norm(x)
0.3333333333333333

julia> composition_holds(x, y)        # N(xy) == N(x) N(y), within tolerance
true

julia> is_flexible(x, y)              # (xy)x == x(yx), within tolerance
true
```

Other functions: `*` is the product in the Okubo algebra,
[`polar`](@ref) is the polar form `N(x+y) - N(x) - N(y) = Tr(XY)/3`, and
[`to_matrix`](@ref) / [`from_matrix`](@ref) convert between coefficient vectors and
3×3 traceless Hermitian matrices.

## Exact arithmetic

Floating point can only check identities approximately (`≈`). The [`Q3`](@ref) type gives exact
arithmetic in ℚ(i, √3), where √3 is kept symbolically, so identities can be checked with `==`:

```jldoctest
julia> using RealOkuboAlgebras

julia> okubo_norm(CompactOkubo{Q3}(exact_vector(1:8 .== 8))) == Q3(1//3)
true
```

## `CompactOkubo{T}`: elements as a type

[`CompactOkubo{T}`](@ref) stores an element as its 3×3 traceless Hermitian matrix, with
`T = Q3` (exact) or `T = ComplexF64`. On this type, `*` is the Okubo product, and
[`okubo_coordinates`](@ref) gives back the 8 Gell-Mann coordinates as an `NTuple{8}`
(use `collect(...)` if you want a vector). Because the compact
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

## `SplitOkubo{T}`: the split real form

[`SplitOkubo{T}`](@ref) stores an element of the split real Okubo algebra as its 3×3 traceless
J-Hermitian matrix (`X† = J X J`, with `J = diag(1, 1, −1)`), with `T = Q3` or `T = ComplexF64`.
It is constructed like [`CompactOkubo{T}`](@ref), from 8 real coordinates, but in the basis
λ₁, λ₂, λ₃, iλ₄, iλ₅, iλ₆, iλ₇, λ₈, and it uses the same Okubo product.

The norm `N(X) = Tr(X²)/6` is `+1/3` on λ₁, λ₂, λ₃ and λ₈, and `−1/3` on iλ₄, …, iλ₇, so it
is indefinite, with signature (4, 4). Because of that, the split form has **isotropic**
elements (`x ≠ 0` with `N(x) = 0`) and **zero divisors** (nonzero `x`, `y` with `x * y = 0`),
neither of which the compact form has. Division `a \ b` and `b / a` still solves `a * x == b`
and `x * a == b` whenever `N(a) ≠ 0`, including when `N(a) < 0`; otherwise it throws a
`DivideError`.

```jldoctest
julia> using RealOkuboAlgebras

julia> r = Q3(0, 1, 0, 0);                     # √3

julia> x = SplitOkubo{Q3}(1, 0, 0, 1, 0, 0, 0, 0)    # λ₁ + iλ₄
SplitOkubo{Q3}([1, 0, 0, 1, 0, 0, 0, 0])

julia> [okubo_norm(SplitOkubo{Q3}(ntuple(k -> k == j ? 1 : 0, 8))) == Q3(j in (4, 5, 6, 7) ? -1//3 : 1//3) for j in 1:8]
8-element Vector{Bool}:
 1
 1
 1
 1
 1
 1
 1
 1

julia> okubo_norm(x) == Q3(0)                  # 1/3 + (−1/3)
true

julia> is_isotropic(x)
true
```

The zero-divisor pair, and division by an isotropic element:

```jldoctest
julia> using RealOkuboAlgebras

julia> r = Q3(0, 1, 0, 0);

julia> x = SplitOkubo{Q3}(1, 0, 0, 1, 0, 0, 0, 0);

julia> y = SplitOkubo{Q3}(-Q3(1//2), r/2, 0, 1, 0, 0, 0, 0)
SplitOkubo{Q3}([-1//2, (1//2)√3, 0, 1, 0, 0, 0, 0])

julia> y * x == zero(x)                       # two nonzero elements, product zero
true

julia> is_zero_divisor_pair(y, x)
true

julia> try x \ y catch e; e isa DivideError end
true

julia> try y / x catch e; e isa DivideError end
true

julia> a = SplitOkubo{Q3}(0, 0, 0, 1, 0, 0, 0, 0);   # iλ₄, N(a) = −1/3 < 0

julia> b = SplitOkubo{Q3}(1, 2, 0, 0, 1, 0, 0, 3);

julia> a * (a \ b) == b && (b / a) * a == b   # division works for negative norms too
true
```

## `AbstractRealOkubo{T}` and the bits-type design

[`CompactOkubo{T}`](@ref) and [`SplitOkubo{T}`](@ref) share the abstract supertype
[`AbstractRealOkubo{T}`](@ref). Both store their 3×3 matrix as a column-major `NTuple{9,T}`
in the field `data`, so `Q3`, `CompactOkubo{Q3}`, `SplitOkubo{Q3}` and their `ComplexF64`
versions are immutable bits types, and the product, norm, polar form, division and
[`okubo_coordinates`](@ref) allocate nothing. `X.matrix` builds a fresh `Matrix{T}` copy when
one is wanted.

```jldoctest
julia> using RealOkuboAlgebras

julia> CompactOkubo{Q3} <: AbstractRealOkubo{Q3}, SplitOkubo{Q3} <: AbstractRealOkubo{Q3}
(true, true)

julia> isbitstype(Q3), isbitstype(CompactOkubo{Q3}), isbitstype(SplitOkubo{Q3})
(true, true, true)

julia> typeof(okubo_coordinates(CompactOkubo{Q3}(1, 2, 0, 0, 0, 0, 0, 3)))
NTuple{8, Q3}
```

## Identity checks

The algebraic checks live together in `IdentitiesCheck.jl` and dispatch on
[`AbstractRealOkubo`](@ref), so they work for both forms: [`composition_holds`](@ref),
[`okubo_identity_holds`](@ref), [`polarized_identity_holds`](@ref), [`is_flexible`](@ref),
[`is_bilinear_symmetric`](@ref), [`is_symmetric_composition`](@ref),
[`is_lie_admissible`](@ref), [`is_power_associative`](@ref), [`is_idempotent`](@ref), the
witnesses [`is_noncommutative`](@ref), [`is_nonassociative`](@ref) and
[`is_nonalternative`](@ref), and, mainly for the split form, [`is_isotropic`](@ref) and
[`is_zero_divisor_pair`](@ref). They compare exactly for `Q3` and within a tolerance for
`ComplexF64`.

```jldoctest
julia> using RealOkuboAlgebras

julia> a = SplitOkubo{Q3}(1, 2, 0, 0, 1, 0, 0, 3);

julia> b = SplitOkubo{Q3}(0, 1, 5, 0, 1, 0, 0, 1);

julia> c = SplitOkubo{Q3}(2, 0, -1, 1, 0, 3, 0, 0);

julia> composition_holds(a, b), is_flexible(a, b), is_lie_admissible(a, b, c)
(true, true, true)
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
  - **Generic in the scalar type**, so the same code runs in `ComplexF64` and in exact `Q3`.
  - **Bits types.** Elements are immutable `NTuple{9,T}` values, so arithmetic allocates nothing.

## API reference

## Changes

### v0.3.1
- Made `hash` agree with `isequal` for `Q3`, `CompactOkubo{T}` and `SplitOkubo{T}`, so `Set`, `Dict` keys and `unique` behave correctly.
- `Q3` values with no √3 part now compare equal to, and hash like, the matching `Integer`, `Rational` or `Complex` number (for example, `Q3(1) == 1` and `hash(Q3(1)) == hash(1)`). `isequal` follows Base's convention for signed zeros, so `isequal(Q3(0), -0.0)` is `false`.
- For `ComplexF64` elements, `0.0` and `-0.0` entries now hash alike, matching `==`, and `NaN` entries are `isequal` to each other.

### v0.3.0
- Added [`SplitOkubo{T}`](@ref), the split real Okubo algebra, with isotropic elements and zero divisors.
- Added the [`AbstractRealOkubo{T}`](@ref) supertype of `CompactOkubo{T}` and `SplitOkubo{T}`.
- Reworked the backend around column-major `NTuple{9,T}` storage, making the element types immutable bits types.
- Moved the algebraic checks into `IdentitiesCheck.jl`, shared by both forms, and added `is_isotropic` and `is_zero_divisor_pair`.
- `okubo_coordinates` now returns an `NTuple{8}` instead of a `Vector`, and the old vector-level API (`multiply`, and functions taking coefficient vectors) was removed.

### v0.2.1
- Optimized `_okubo_norm_matrix` and `_okubo_product`.
- Switched `Q3` from `Rational{BigInt}` to `Rational{Int128}`, cutting allocations roughly 3× and speeding up performance roughly 4×.
- Added the testable Okubo algebra examples to the documentation.

```@autodocs
Modules = [RealOkuboAlgebras]
```
