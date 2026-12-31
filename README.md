# RealOkuboAlgebras.jl

[![CI](https://github.com/joedoewoe3/RealOkuboAlgebras.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/joedoewoe3/RealOkuboAlgebras.jl/actions/workflows/CI.yml)

The Okubo algebra over the real numbers, in pure Julia with no dependencies beyond `Base`.

Over ℝ there are exactly two Okubo algebras up to isomorphism: the **compact** one
(the pseudo-octonions) and the **split** one. This package is about those two real forms.
It deliberately does not treat the general case over ℂ or other fields.

> **Current status (v0.3.1):** both real forms are implemented, as `CompactOkubo{T}` and
> `SplitOkubo{T}`. Elements are now these types rather than bare coefficient vectors,
> so code written for v0.2.x that passed vectors to `okubo_norm` or used `multiply`
> needs to wrap its vectors in `CompactOkubo(...)` and use `*` for the product.

## What it is

The compact real Okubo algebra is the 8-dimensional space of 3×3 traceless Hermitian
matrices with the product

```
X * Y = μ XY + ν YX - (1/3) Tr(XY) I,    μ = (3 + i√3)/6,  ν = conj(μ)
```

Elements are stored as their 3×3 matrix, and can be built from 8 coefficients in the
Gell-Mann basis λ₁, …, λ₈.

It is a symmetric composition algebra: the norm N(x) = Tr(X²)/6 is positive definite and
multiplicative, and the algebra satisfies the Okubo identity (x*y)*x = x*(y*x) = N(x) y.
It is flexible and Lie-admissible, but it has no identity element and is not alternative,
associative, or commutative. Its automorphism group is PSU(3) = SU(3)/ℤ₃, which is where
the connection to the Gell-Mann matrices and the SU(3) of QCD comes from.

The split form uses the same product on the 3×3 traceless J-Hermitian matrices
(X† = J X J, with J = diag(1, 1, −1)). Its norm has signature (4, 4), so it has isotropic
elements and zero divisors (see `SplitOkubo{T}` below).

## Usage

```julia
using RealOkuboAlgebras

x = CompactOkubo(1, 0, 0, 0, 0, 0, 0, 0)   # λ₁, from 8 Gell-Mann coordinates
y = CompactOkubo(0, 1, 0, 0, 0, 0, 0, 0)   # λ₂

x * y                          # product in the Okubo algebra
okubo_norm(x)                  # 1/3
composition_holds(x, y)        # N(xy) == N(x) N(y), within tolerance
is_flexible(x, y)              # (xy)x == x(yx), within tolerance
polar(x, y)                    # N(x+y) - N(x) - N(y) = Tr(XY)/3
```

## Exact arithmetic

Floating point can only check identities approximately (`≈`). The `Q3` type gives exact
arithmetic in ℚ(i, √3), where √3 is kept symbolically, so identities can be checked with `==`:

```julia
okubo_norm(CompactOkubo{Q3}(exact_vector(1:8 .== 8))) == Q3(1//3)   # true, exactly
```

## `CompactOkubo{T}`: elements as a type

`CompactOkubo{T}` wraps a 3×3 traceless Hermitian matrix, with `T = Q3` (exact) or
`ComplexF64`. Then `*` is the Okubo product, and because the compact algebra is a
division algebra, `\` and `/` solve `a*x == b` and `x*a == b`:

```julia
a = CompactOkubo(exact_vector([1, 2, 0, 0, 0, 0, 0, 3]))   # 8 Gell-Mann coordinates
b = CompactOkubo(exact_vector([0, 1, 5, 0, 1, 0, 0, 1]))
typeof(a)                      # CompactOkubo{Q3}

okubo_norm(a) == Q3(14//3)     # true, exactly 14/3
x = a \ b                      # (b*a)/N(a):  solves a * x == b
a * x == b                     # true, exactly
(b / a) * a == b               # b / a = (a*b)/N(a): solves x * a == b
```

There is deliberately no `inv` and no `^`: the algebra has no identity element, and it is
not power-associative (`x^2 * x^2 != x * (x * x^2)`), so both throw an `ArgumentError`
instead of returning something misleading. `Q3` is a field, so it also supports `/` and `inv`.

## `SplitOkubo{T}`: the split real form

`SplitOkubo{T}` is built the same way, from 8 real coordinates, but in the basis
λ₁, λ₂, λ₃, iλ₄, iλ₅, iλ₆, iλ₇, λ₈. The norm is +1/3 on λ₁, λ₂, λ₃, λ₈ and −1/3 on
iλ₄, …, iλ₇, so it is indefinite (signature (4, 4)). Because of that, the split form has
isotropic elements (x ≠ 0 with N(x) == 0) and zero divisors, which the compact form never has.
Division still works whenever N(a) ≠ 0, including when N(a) < 0; otherwise `\` and `/`
throw a `DivideError`.

```julia
r = Q3(0, 1, 0, 0)                                   # √3
x = SplitOkubo{Q3}(1, 0, 0, 1, 0, 0, 0, 0)           # λ₁ + iλ₄
y = SplitOkubo{Q3}(-Q3(1//2), r/2, 0, 1, 0, 0, 0, 0)

is_isotropic(x)                # true: x != 0 but N(x) == 0
y * x == zero(x)               # true: two nonzero elements with product zero
is_zero_divisor_pair(y, x)     # true

okubo_norm(SplitOkubo{Q3}(0, 0, 0, 1, 0, 0, 0, 0)) == Q3(-1//3)   # iλ₄ has negative norm

a = SplitOkubo{Q3}(0, 0, 0, 1, 0, 0, 0, 0)           # N(a) = -1/3 < 0
b = SplitOkubo{Q3}(1, 2, 0, 0, 1, 0, 0, 3)
a * (a \ b) == b               # true: division works for negative norms too
try x \ b catch e; e isa DivideError end   # true: cannot divide by an isotropic element
```

## `AbstractRealOkubo{T}` and the bits-type design

`CompactOkubo{T}` and `SplitOkubo{T}` share the abstract supertype
`AbstractRealOkubo{T}`. Both store their 3×3 matrix as a column-major `NTuple{9,T}` in the
field `data`, so `Q3`, `CompactOkubo{Q3}` and `SplitOkubo{Q3}` (and their `ComplexF64`
versions) are immutable bits types, and the product, norm, polar form, division and
`okubo_coordinates` allocate nothing. `X.matrix` builds a fresh `Matrix{T}` copy when one
is wanted, and `okubo_coordinates(X)` returns the 8 real coordinates as an `NTuple{8}`.

```julia
CompactOkubo{Q3} <: AbstractRealOkubo{Q3}   # true
SplitOkubo{Q3} <: AbstractRealOkubo{Q3}     # true
isbitstype(SplitOkubo{Q3})                  # true
a = CompactOkubo{Q3}(1, 2, 0, 0, 0, 0, 0, 3)
okubo_coordinates(a)                        # an NTuple{8,Q3}; use collect(...) for a vector
```

## Identity checks

The algebraic checks live together in `IdentitiesCheck.jl` and work on both forms through
`AbstractRealOkubo`: `composition_holds`, `okubo_identity_holds`,
`polarized_identity_holds`, `is_flexible`, `is_bilinear_symmetric`,
`is_symmetric_composition`, `is_lie_admissible`, `is_power_associative` and
`is_idempotent`, the witnesses `is_noncommutative`, `is_nonassociative` and
`is_nonalternative`, and, for the split form, `is_isotropic` and `is_zero_divisor_pair`.
They compare exactly for `Q3` and within a tolerance for `ComplexF64`.

## Design choices

- **Base only.** No `LinearAlgebra` or other packages. Small helpers stand in for `tr` and `I`.
- **`okubo_norm`, not `norm`.** This avoids clashing with `LinearAlgebra.norm`. The Okubo
  norm is defined algebraically (Tr(X²)/6), not as a matrix or vector norm.
- **Generic in the scalar type**, so the same code runs in `ComplexF64` and in exact `Q3`.
- **Bits types.** Elements are immutable `NTuple{9,T}` values, so arithmetic allocates nothing.

## Tests

The test suite checks the composition and Okubo identities in `ComplexF64` (to machine
precision) and exactly in `Q3`, for both `CompactOkubo` and `SplitOkubo`, plus the lack of
an identity element, Lie-admissibility, the polar form, positive definiteness of the compact
norm, the (4, 4) signature, isotropic elements and zero divisors of the split form, that the
algebra is not alternative, associative, or commutative, and that the hot-path operations
allocate nothing.

```julia
using Pkg; Pkg.test("RealOkuboAlgebras")
```

## License

MIT. See [LICENSE](LICENSE).
