# RealOkuboAlgebras.jl

[![CI](https://github.com/joedoewoe3/RealOkuboAlgebras.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/joedoewoe3/RealOkuboAlgebras.jl/actions/workflows/CI.yml)

The Okubo algebra over the real numbers, in pure Julia with no dependencies beyond `Base`.

Over ℝ there are exactly two Okubo algebras up to isomorphism: the **compact** one
(the pseudo-octonions) and the **split** one. This package is about those two real forms.
It deliberately does not treat the general case over ℂ or other fields.

> **Current status (v0.1.0):** only the compact form is implemented. The split form is planned.

## What it is

The compact real Okubo algebra is the 8-dimensional space of 3×3 traceless Hermitian
matrices with the product

```
X * Y = μ XY + ν YX - (1/3) Tr(XY) I,    μ = (3 + i√3)/6,  ν = conj(μ)
```

Elements are coefficient vectors of length 8 in the Gell-Mann basis λ₁, …, λ₈.

It is a symmetric composition algebra: the norm N(x) = Tr(X²)/6 is positive definite and
multiplicative, and the algebra satisfies the Okubo identity (x*y)*x = x*(y*x) = N(x) y.
It is flexible and Lie-admissible, but it has no identity element and is not alternative,
associative, or commutative. Its automorphism group is PSU(3) = SU(3)/ℤ₃, which is where
the connection to the Gell-Mann matrices and the SU(3) of QCD comes from.

## Usage

```julia
using RealOkuboAlgebras

x = Float64.(1:8 .== 1)        # λ₁
y = Float64.(1:8 .== 2)        # λ₂

multiply(x, y)                 # product in the Okubo algebra
okubo_norm(x)                  # 1/3
composition_holds(x, y)        # N(xy) == N(x) N(y), within tolerance
is_flexible(x, y)              # (xy)x == x(yx), within tolerance
polar(x, y)                    # N(x+y) - N(x) - N(y) = Tr(XY)/3
```

## Exact arithmetic

Floating point can only check identities approximately (`≈`). The `Q3` type gives exact
arithmetic in ℚ(i, √3), where √3 is kept symbolically, so identities can be checked with `==`:

```julia
okubo_norm(exact_vector(1:8 .== 8)) == Q3(1//3)   # true, exactly
```

## Design choices

- **Base only.** No `LinearAlgebra` or other packages. Small helpers stand in for `tr` and `I`.
- **`okubo_norm`, not `norm`.** This avoids clashing with `LinearAlgebra.norm`. The Okubo
  norm is defined algebraically (Tr(X²)/6), not as a matrix or vector norm.
- **Generic in the scalar type**, so the same code runs in `Float64` and in exact `Q3`.

## Tests

The test suite checks the composition and Okubo identities in `Float64` (to machine
precision) and exactly in `Q3`, plus the lack of an identity element, Lie-admissibility,
PSU(3) automorphisms, the polar form, positive definiteness, and that the algebra is not
alternative, associative, or commutative.

```julia
using Pkg; Pkg.test("RealOkuboAlgebras")
```

## License

MIT. See [LICENSE](LICENSE).
