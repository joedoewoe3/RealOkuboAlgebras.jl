"""
    RealOkuboAlgebras

The compact real Okubo algebra (pseudo-octonions): the 8-dimensional real vector
space of 3×3 traceless Hermitian matrices with product

    X * Y = μ X Y + ν Y X - (1/3) Tr(X Y) I,   μ = (3 + i√3)/6,  ν = conj(μ).

Elements are coefficient vectors of length 8 in the Gell-Mann basis λ₁,…,λ₈.
The composition norm N(x) = Tr(X²)/6 is positive definite (each basis element
has norm 1/3).  The algebra is flexible and satisfies the Okubo identity
(x*y)*x = x*(y*x) = N(x) y; it is Lie-admissible, has no identity element, and
is not alternative, associative, or commutative.  Its automorphism group is
PSU(3) = SU(3)/ℤ₃.

This package is deliberately pure Julia `Base`/`Core`: there is no dependency
on `LinearAlgebra` or any other package.  Small internal helpers `_tr` and
`_eye` stand in for `LinearAlgebra.tr` and `I`.

Conventions kept from the earlier `okubo.py` / `okubo.jl` sources:
  * same function names (`multiply`, `norm`, `is_flexible`, `composition_holds`, …);
  * `norm(c) = real(Tr(X²))/6`; `from_matrix` takes the real part of Tr(M λᵢ)/2;
  * tolerances follow NumPy's `allclose`/`isclose` (atol as in the Python, rtol = 1e-5);
  * Julia is 1-based: the structure-constant table is stored as
    `table[i, j, k]` = coefficient of eₖ in eᵢ * eⱼ.

Every function is generic in the scalar type, and the type `Q3` gives exact
arithmetic in ℚ(i, √3), so identities can be checked with zero rounding error.
`norm` is deliberately NOT exported, so a later `using LinearAlgebra` in the
same session cannot clash with `LinearAlgebra.norm`; use `okubo_norm` or
`RealOkuboAlgebras.norm`.
"""
module RealOkuboAlgebras

export gell_mann_matrices, BASIS, MU, NU, to_matrix, from_matrix, multiply, okubo_norm,
       is_flexible, composition_holds, basis_multiplication_table, Q3, exact_vector, polar

# ----------------------------------------------------------------------------
# Pure-Base stand-ins for LinearAlgebra.tr and I
# ----------------------------------------------------------------------------
"""Trace of a square matrix: sum of the diagonal.  Replaces `LinearAlgebra.tr`."""
_tr(A::AbstractMatrix) = sum(A[i, i] for i in axes(A,1))

"""
    _eye(T, n)

`n × n` identity matrix of eltype `T`.  Replaces `Matrix{T}(I, n, n)`.
"""
function _eye(::Type{T}, n::Integer) where {T}
    Id = zeros(T, n, n)
    @inbounds for i in 1:n
        Id[i, i] = one(T)
    end
    return Id
end

# ----------------------------------------------------------------------------
# Exact scalar field ℚ(i, √3):  a + b√3 + i(c + d√3)
# ----------------------------------------------------------------------------
"""
    Q3(a, b, c, d)

Exact number `a + b√3 + i(c + d√3)` with `Rational{BigInt}` parts.
Supports `+ - *`, `conj`, `real`, `imag`, `==`, and conversion to `ComplexF64`.
"""
struct Q3 <: Number
    a::Rational{BigInt}
    b::Rational{BigInt}
    c::Rational{BigInt}
    d::Rational{BigInt}
end
Q3(a::Real) = Q3(a, 0, 0, 0)
Q3(x::Q3) = x
Base.zero(::Type{Q3}) = Q3(0)
Base.one(::Type{Q3}) = Q3(1)
Base.zero(::Q3) = Q3(0)
Base.one(::Q3) = Q3(1)
Base.:+(x::Q3, y::Q3) = Q3(x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d)
Base.:-(x::Q3, y::Q3) = Q3(x.a - y.a, x.b - y.b, x.c - y.c, x.d - y.d)
Base.:-(x::Q3) = Q3(-x.a, -x.b, -x.c, -x.d)
function Base.:*(x::Q3, y::Q3)
    # (p + i q)(r + i s) with p = a+b√3, q = c+d√3, etc.; (u+v√3)(w+z√3) = (uw+3vz) + (uz+vw)√3
    m(u, v, w, z) = (u * w + 3 * v * z, u * z + v * w)
    pr = m(x.a, x.b, y.a, y.b); qs = m(x.c, x.d, y.c, y.d)
    ps = m(x.a, x.b, y.c, y.d); qr = m(x.c, x.d, y.a, y.b)
    Q3(pr[1] - qs[1], pr[2] - qs[2], ps[1] + qr[1], ps[2] + qr[2])
end
Base.conj(x::Q3) = Q3(x.a, x.b, -x.c, -x.d)
Base.real(x::Q3) = Q3(x.a, x.b, 0, 0)
Base.imag(x::Q3) = Q3(x.c, x.d, 0, 0)
Base.:(==)(x::Q3, y::Q3) = x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d
Base.iszero(x::Q3) = iszero(x.a) && iszero(x.b) && iszero(x.c) && iszero(x.d)
Base.promote_rule(::Type{Q3}, ::Type{<:Union{Integer,Rational}}) = Q3
Base.convert(::Type{Q3}, x::Union{Integer,Rational}) = Q3(x)
Base.convert(::Type{Q3}, x::Q3) = x
Base.ComplexF64(x::Q3) = ComplexF64(Float64(x.a) + Float64(x.b) * sqrt(3.0),
                                    Float64(x.c) + Float64(x.d) * sqrt(3.0))
Base.Float64(x::Q3) = (iszero(x.c) && iszero(x.d)) ? Float64(x.a) + Float64(x.b) * sqrt(3.0) :
                      throw(InexactError(:Float64, Float64, x))
Base.Float32(x::Q3) = Float32(Float64(x))
Base.ComplexF32(x::Q3) = ComplexF32(ComplexF64(x))

Base.abs(x::Q3) = abs(ComplexF64(x))           # only for display / tolerance use
Base.show(io::IO, x::Q3) = print(io, "Q3(", x.a, " + ", x.b, "√3 + i(", x.c, " + ", x.d, "√3))")

"Exact vector of 8 coefficients (each converted to `Q3`)."
exact_vector(v) = Q3.(collect(v))

# scalar constants per type
_inv_sqrt3(::Type{ComplexF64}) = complex(1 / sqrt(3))      # Python: 1/np.sqrt(3)
_inv_sqrt3(::Type{Q3}) = Q3(0, 1 // 3, 0, 0)               # √3/3
_mu(::Type{ComplexF64}) = (3 + 1im * sqrt(3)) / 6          # Python: (3 + 1j*np.sqrt(3))/6
_mu(::Type{Q3}) = Q3(1 // 2, 0, 0, 1 // 6)                 # 1/2 + i√3/6
_scalar(::Type{<:Real}) = ComplexF64
_scalar(::Type{<:Complex}) = ComplexF64
_scalar(::Type{Q3}) = Q3

# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
"""
    gell_mann_matrices(T=ComplexF64)

Return the 8 Gell-Mann matrices as a vector of 3×3 matrices with eltype `T`
(`ComplexF64` matches the original floating-point code; `Q3` gives exact matrices).
"""
function gell_mann_matrices(::Type{T}=ComplexF64) where {T}
    o, z = one(T), zero(T)
    i = T === Q3 ? Q3(0, 0, 1, 0) : T(im)
    l1 = T[z o z; o z z; z z z]
    l2 = T[z -i z; i z z; z z z]
    l3 = T[o z z; z -o z; z z z]
    l4 = T[z z o; z z z; o z z]
    l5 = T[z z -i; z z z; i z z]
    l6 = T[z z z; z z o; z o z]
    l7 = T[z z z; z z -i; z i z]
    l8 = _inv_sqrt3(T) .* T[o z z; z o z; z z -2o]
    return [l1, l2, l3, l4, l5, l6, l7, l8]
end

const BASIS = gell_mann_matrices(ComplexF64)
const MU = _mu(ComplexF64)
const NU = conj(MU)
const BASIS_EXACT = gell_mann_matrices(Q3)
const MU_EXACT = _mu(Q3)
const NU_EXACT = conj(MU_EXACT)

_basis(::Type{ComplexF64}) = BASIS
_basis(::Type{Q3}) = BASIS_EXACT
_munu(::Type{ComplexF64}) = (MU, NU)
_munu(::Type{Q3}) = (MU_EXACT, NU_EXACT)

"Convert coefficient vector (8,) to 3×3 Hermitian traceless matrix."
function to_matrix(coeffs::AbstractVector)
    T = _scalar(eltype(coeffs))
    B = _basis(T)
    return sum(coeffs[i] * B[i] for i in 1:8)
end

"""
Extract coefficient vector from a traceless Hermitian matrix, using Tr(λᵢλⱼ) = 2δᵢⱼ.
(The imaginary part of each trace is silently discarded and the input is not
checked for being Hermitian/traceless.)
"""
function from_matrix(M::AbstractMatrix{T}) where {T}
    B = _basis(T)
    return T === Q3 ? [real(_tr(M * B[i])) * (1 // 2) for i in 1:8] :
                      [real(_tr(M * B[i])) / 2 for i in 1:8]
end

"Okubo product of two elements given by their coefficient vectors."
function multiply(c1::AbstractVector, c2::AbstractVector)
    X = to_matrix(c1)
    Y = to_matrix(c2)
    T = eltype(X)
    μ, ν = _munu(T)
    t = _tr(X * Y)
    third = T === Q3 ? Q3(1 // 3) : 1.0 / 3
    prod_mat = μ * (X * Y) + ν * (Y * X) - third * t * _eye(T, 3)
    return from_matrix(prod_mat)
end

"Composition norm: n(x) = (1/6) Tr(x²). Positive definite on the compact real algebra."
function okubo_norm(c::AbstractVector)
    X = to_matrix(c)
    return eltype(X) === Q3 ? real(_tr(X * X)) * Q3(1 // 6) : real(_tr(X * X)) / 6.0
end


# NumPy semantics: isclose(a, b) ⇔ |a - b| ≤ atol + rtol*|b|  (rtol default 1e-5)
_isclose(a, b; atol, rtol=1e-5) = abs(a - b) <= atol + rtol * abs(b)

"Check flexibility identity x*(y*x) = (x*y)*x  (NumPy allclose semantics, rtol=1e-5)."
function is_flexible(c1, c2; tol=1e-10)
    left = multiply(c1, multiply(c2, c1))
    right = multiply(multiply(c1, c2), c1)
    eltype(left) === Q3 && return left == right
    return all(_isclose.(left, right; atol=tol))
end

"Check n(x*y) ≈ n(x)*n(y)  (NumPy isclose semantics, rtol=1e-5)."
function composition_holds(c1, c2; tol=1e-8)
    a = okubo_norm(multiply(c1, c2)); b = okubo_norm(c1) * okubo_norm(c2)
    a isa Q3 && return a == b
    return _isclose(a, b; atol=tol)
end

"""
Return the 8×8×8 structure constants: eᵢ * eⱼ = Σₖ table[i,j,k] eₖ
(Gell-Mann basis, 1-based indices).
"""
function basis_multiplication_table(::Type{T}=Float64) where {T}
    table = zeros(T === Q3 ? Q3 : Float64, 8, 8, 8)
    for i in 1:8
        ei = zeros(T === Q3 ? Q3 : Float64, 8); ei[i] = one(eltype(ei))
        for j in 1:8
            ej = zeros(eltype(ei), 8); ej[j] = one(eltype(ej))
            table[i, j, :] = multiply(ei, ej)
        end
    end
    return table
end

# ----------------------------------------------------------------------------
# Extras
# ----------------------------------------------------------------------------
"Okubo identity residual: returns ((x*y)*x - n(x) y, x*(y*x) - n(x) y)."
function okubo_identity_residual(x, y)
    n = okubo_norm(x)
    return multiply(multiply(x, y), x) .- n .* y, multiply(x, multiply(y, x)) .- n .* y
end

"Polar form of the norm: n(x, y) = n(x+y) - n(x) - n(y) = (1/3) Tr(XY)."
polar(x, y) = okubo_norm(x .+ y) - okubo_norm(x) - okubo_norm(y)

function demo()
    println("RealOkuboAlgebras (compact real Okubo algebra) ready.")
    println("μ = ", MU)
    println("Norm of basis elements: ", [okubo_norm(Float64.(1:8 .== i)) for i in 1:8])
    x = [1, 0, 0, 0, 0, 0, 0, 0]  # λ1
    y = [0, 1, 0, 0, 0, 0, 0, 0]  # λ2
    println("λ1 * λ2 = ", multiply(x, y))
    println("Composition holds: ", composition_holds(x, y))
    println("Flexible: ", is_flexible(x, y))
end

end # module
