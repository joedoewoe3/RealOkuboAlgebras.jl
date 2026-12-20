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
  * same function names (`multiply`, `okubo_norm`, `is_flexible`, `composition_holds`, …);
  * `okubo_norm(c) = real(Tr(X²))/6`; `from_matrix` takes the real part of Tr(M λᵢ)/2;
  * tolerances follow NumPy's `allclose`/`isclose` (atol as in the Python, rtol = 1e-5);
  * Julia is 1-based: the structure-constant table is stored as
    `table[i, j, k]` = coefficient of eₖ in eᵢ * eⱼ.

Every function is generic in the scalar type, and the type `Q3` gives exact
arithmetic in ℚ(i, √3), so identities can be checked with zero rounding error.
The norm is named `okubo_norm` (not `norm`), so a later `using LinearAlgebra`
in the same session cannot clash with `LinearAlgebra.norm`.

"""
module RealOkuboAlgebras

export gell_mann_matrices, OKUBO_BASIS, to_matrix, from_matrix, multiply, okubo_norm,
       is_flexible, composition_holds, basis_multiplication_table, Q3, exact_vector, polar,
       CompactOkubo, okubo_coordinates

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

Exact number `a + b√3 + i(c + d√3)` with `Rational{Int128}` parts.
Supports `+ - * /`, `inv`, `conj`, `real`, `imag`, `==`, and conversion to `ComplexF64`.
Division is exact: it is a field.
"""
struct Q3 <: Number
    a::Rational{Int128}
    b::Rational{Int128}
    c::Rational{Int128}
    d::Rational{Int128}
end
Q3(a::Real) = Q3(a, 0, 0, 0)
Q3(x::Q3) = x
Q3(z::Complex{<:Union{Integer,Rational}}) = Q3(real(z), 0, imag(z), 0)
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

"""
    inv(x::Q3)

Exact inverse in ℚ(i, √3).  Write x = p + iq with p, q ∈ ℚ(√3).  Then
1/x = (p - iq)/(p² + q²), and p² + q² = u + v√3 is inverted by multiplying by
its √3-conjugate: 1/(u + v√3) = (u - v√3)/(u² - 3v²).
Throws `DivideError` for `x == 0`.
"""
function Base.inv(x::Q3)
    iszero(x) && throw(DivideError())
    u = x.a^2 + 3 * x.b^2 + x.c^2 + 3 * x.d^2        # p² + q² = u + v√3
    v = 2 * (x.a * x.b + x.c * x.d)
    den = u^2 - 3 * v^2                               # nonzero since √3 is irrational
    s = Q3(u // den, -v // den, 0, 0)                 # 1/(p² + q²)
    return conj(x) * s
end
Base.:/(x::Q3, y::Q3) = x * inv(y)
Base.conj(x::Q3) = Q3(x.a, x.b, -x.c, -x.d)
Base.real(x::Q3) = Q3(x.a, x.b, 0, 0)
Base.imag(x::Q3) = Q3(x.c, x.d, 0, 0)
Base.:(==)(x::Q3, y::Q3) = x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d
Base.iszero(x::Q3) = iszero(x.a) && iszero(x.b) && iszero(x.c) && iszero(x.d)
Base.promote_rule(::Type{Q3}, ::Type{<:Union{Integer,Rational}}) = Q3
Base.convert(::Type{Q3}, x::Union{Integer,Rational}) = Q3(x)
Base.convert(::Type{Q3}, z::Complex{<:Union{Integer,Rational}}) = Q3(z)
Base.convert(::Type{Q3}, x::Q3) = x
Base.ComplexF64(x::Q3) = ComplexF64(Float64(x.a) + Float64(x.b) * sqrt(3.0),
                                    Float64(x.c) + Float64(x.d) * sqrt(3.0))
Base.Float64(x::Q3) = (iszero(x.c) && iszero(x.d)) ? Float64(x.a) + Float64(x.b) * sqrt(3.0) :
                      throw(InexactError(:Float64, Float64, x))
Base.Float32(x::Q3) = Float32(Float64(x))
Base.ComplexF32(x::Q3) = ComplexF32(ComplexF64(x))

Base.abs(x::Q3) = abs(ComplexF64(x))           # only for display / tolerance use
Base.show(io::IO, x::Q3) = print(io, "Q3(", x.a, " + ", x.b, "√3 + i(", x.c, " + ", x.d, "√3))")

"""
    exact_vector(v)

Exact vector of 8 coefficients (each converted to `Q3`).
"""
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

const OKUBO_BASIS = gell_mann_matrices(ComplexF64)
const MU = _mu(ComplexF64)
const NU = conj(MU)
const BASIS_EXACT = gell_mann_matrices(Q3)
const MU_EXACT = _mu(Q3)
const NU_EXACT = conj(MU_EXACT)

_basis(::Type{ComplexF64}) = OKUBO_BASIS
_basis(::Type{Q3}) = BASIS_EXACT
_munu(::Type{ComplexF64}) = (MU, NU)
_munu(::Type{Q3}) = (MU_EXACT, NU_EXACT)

"""
    to_matrix(coeffs::AbstractVector)

Convert coefficient vector (8,) to 3×3 Hermitian traceless matrix.
"""
function to_matrix(coeffs::AbstractVector)
    T = _scalar(eltype(coeffs))
    B = _basis(T)
    return sum(coeffs[i] * B[i] for i in 1:8)
end

"""
    from_matrix(M::AbstractMatrix{T}) where {T}

Extract coefficient vector from a traceless Hermitian matrix, using Tr(λᵢλⱼ) = 2δᵢⱼ.
(The imaginary part of each trace is silently discarded and the input is not
checked for being Hermitian/traceless.)
"""
function from_matrix(M::AbstractMatrix{T}) where {T}
    B = _basis(T)
    return T === Q3 ? [real(_tr(M * B[i])) * (1 // 2) for i in 1:8] :
                      [real(_tr(M * B[i])) / 2 for i in 1:8]
end

# The Okubo product of two traceless Hermitian matrices (shared by `multiply` and
# `CompactOkubo`): X * Y = μ XY + ν YX - (1/3) Tr(XY) I.
function _okubo_product(X::AbstractMatrix{T}, Y::AbstractMatrix{T}) where {T}
    μ, ν = _munu(T)
    XY = X * Y
    t = _tr(XY)
    third = T === Q3 ? Q3(1 // 3) : 1.0 / 3
    return μ * XY + ν * (Y * X) - third * t * _eye(T, 3)
end

# N(X) = Re Tr(X²) / 6, exact (a `Q3`) when the matrix is over `Q3`.
function _okubo_norm_matrix(X::AbstractMatrix{T}) where {T}
    diag_sum = X[1,1] * X[1,1] + X[2,2] * X[2,2] + X[3,3] * X[3,3]
    off_sum  = X[1,2] * X[2,1] + X[1,3] * X[3,1] + X[2,3] * X[3,2]
    trX2 = diag_sum + off_sum + off_sum
    return T === Q3 ? real(trX2) * Q3(1 // 6) : real(trX2) / 6.0
end

"""
    multiply(c1::AbstractVector, c2::AbstractVector)

Okubo product of two elements given by their coefficient vectors.
"""
multiply(c1::AbstractVector, c2::AbstractVector) =
    from_matrix(_okubo_product(to_matrix(c1), to_matrix(c2)))

"""
    okubo_norm(c::AbstractVector)

Composition norm: n(x) = (1/6) Tr(x²). Positive definite on the compact real algebra.
"""
okubo_norm(c::AbstractVector) = _okubo_norm_matrix(to_matrix(c))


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
    basis_multiplication_table()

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
"""
    okubo_identity_residual(x, y)

Okubo identity residual: returns ((x*y)*x - n(x) y, x*(y*x) - n(x) y).
"""
function okubo_identity_residual(x, y)
    n = okubo_norm(x)
    return multiply(multiply(x, y), x) .- n .* y, multiply(x, multiply(y, x)) .- n .* y
end

"""
    polar(x, y)

Polar form of the norm: n(x, y) = n(x+y) - n(x) - n(y) = (1/3) Tr(XY).
"""
polar(x, y) = okubo_norm(x + y) - okubo_norm(x) - okubo_norm(y)

# ----------------------------------------------------------------------------
# CompactOkubo{T}: an element of the compact algebra, stored as its 3×3 matrix
# ----------------------------------------------------------------------------
"""
    CompactOkubo{T}

An element of the compact real Okubo algebra: a 3×3 traceless Hermitian matrix with
entries of type `T`, where `T` is `Q3` (exact, in ℚ(i, √3)) or `ComplexF64`.

    X = CompactOkubo(exact_vector([1, 0, 0, 0, 0, 0, 0, 0]))   # CompactOkubo{Q3}, from 8 Gell-Mann coordinates
    X = CompactOkubo([1.0 0 0; 0 -1 0; 0 0 0] .+ 0im)         # CompactOkubo{ComplexF64}, from a matrix

The constructor checks that the matrix is traceless and Hermitian (exactly for `Q3`,
to a relative tolerance `tol` for floats).  Then `X * Y` is the Okubo product, and,
because the algebra is a division algebra, `a \\ b` solves `a * x == b` and `b / a`
solves `x * a == b` (see the methods below).

There is no identity, hence no `inv`, and the algebra is not power-associative, hence
no `^`: both throw an error rather than guess.
"""
struct CompactOkubo{T}
    matrix::Matrix{T}
    function CompactOkubo{T}(M::AbstractMatrix; check::Bool=true, tol::Real=1e-10) where {T}
        (T === Q3 || T === ComplexF64) ||
            throw(ArgumentError("CompactOkubo{T} needs T = Q3 or ComplexF64, got T = $T"))
        size(M) == (3, 3) || throw(DimensionMismatch("expected a 3×3 matrix, got $(size(M))"))
        A = Matrix{T}(M)                       # converts, and copies so we never alias the input
        check && _check_traceless_hermitian(A, tol)
        return new{T}(A)
    end
end

# exact for Q3; for floats, entries must agree to `tol` relative to the largest entry
_small(x::Q3, scale, tol) = iszero(x)
_small(x, scale, tol) = abs(x) <= tol * scale

function _check_traceless_hermitian(A::AbstractMatrix, tol)
    scale = maximum(abs, A)
    _small(_tr(A), scale, tol) || throw(ArgumentError("matrix is not traceless"))
    for i in 1:3, j in i:3
        _small(A[i, j] - conj(A[j, i]), scale, tol) ||
            throw(ArgumentError(i == j ? "matrix is not Hermitian (diagonal entry ($i,$i) is not real)" :
                                         "matrix is not Hermitian (entry ($i,$j) ≠ conj of entry ($j,$i))"))
    end
    return A
end

# From a matrix: the scalar type is picked as for coordinate vectors (`Q3` stays `Q3`).
CompactOkubo(M::AbstractMatrix{T}; kw...) where {T} = CompactOkubo{_scalar(T)}(M; kw...)

# From 8 real coordinates in the Gell-Mann basis (reuses `to_matrix`).
function CompactOkubo{T}(c::AbstractVector) where {T}
    length(c) == 8 || throw(DimensionMismatch("expected 8 coordinates, got $(length(c))"))
    return CompactOkubo{T}(to_matrix(T === Q3 ? Q3.(c) : Float64.(c)); check=false)
end
CompactOkubo(c::AbstractVector) = CompactOkubo{_scalar(eltype(c))}(c)

# Change scalar type, e.g. CompactOkubo{ComplexF64}(X) for an exact X.
CompactOkubo{T}(X::CompactOkubo) where {T} = CompactOkubo{T}(X.matrix)

"""
    okubo_coordinates(X::CompactOkubo)

The 8 Gell-Mann coordinates of `X` (exact `Q3` values if `X isa CompactOkubo{Q3}`).
"""
okubo_coordinates(X::CompactOkubo) = from_matrix(X.matrix)

# --- the algebra product, norm and division -----------------------------------
# The product and norm are the same ones `multiply` / `okubo_norm` use on vectors.
Base.:*(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} =
    CompactOkubo{T}(_okubo_product(X.matrix, Y.matrix); check=false)

"""
    okubo_norm(X::CompactOkubo)

Composition norm N(X) = Tr(X²)/6; a `Q3` (exactly real) for `CompactOkubo{Q3}`, a `Float64` otherwise.
"""
okubo_norm(X::CompactOkubo) = _okubo_norm_matrix(X.matrix)

# a \ b solves a * x = b.   Okubo identity: (a*x)*a = N(a) x, so x = (b*a)/N(a).
function Base.:\(a::CompactOkubo{T}, b::CompactOkubo{T}) where {T}
    n = okubo_norm(a)
    iszero(n) && throw(DivideError())          # compact form: only a == 0 has N(a) == 0
    return (b * a) / n
end

# b / a solves x * a = b.   Okubo identity: a*(x*a) = N(a) x, so x = (a*b)/N(a).
function Base.:/(b::CompactOkubo{T}, a::CompactOkubo{T}) where {T}
    n = okubo_norm(a)
    iszero(n) && throw(DivideError())
    return (a * b) / n
end

# --- vector-space operations (real scalars only) ------------------------------
_scal(::Type{ComplexF64}, s::Real) = ComplexF64(s)
_scal(::Type{Q3}, s::Union{Integer,Rational,Q3}) = Q3(s)
_scal(::Type{T}, s) where {T} =
    throw(ArgumentError("cannot scale a CompactOkubo{$T} by a $(typeof(s)); use a real scalar"))

# (Scaling is checked, so a `Q3` scalar with a nonzero imaginary part is rejected.)
Base.:*(s::Number, X::CompactOkubo{T}) where {T} = CompactOkubo{T}(_scal(T, s) .* X.matrix)
Base.:*(X::CompactOkubo, s::Number) = s * X
Base.:/(X::CompactOkubo{T}, s::Number) where {T} = CompactOkubo{T}(X.matrix ./ _scal(T, s))
Base.:+(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} = CompactOkubo{T}(X.matrix + Y.matrix; check=false)
Base.:-(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} = CompactOkubo{T}(X.matrix - Y.matrix; check=false)
Base.:-(X::CompactOkubo{T}) where {T} = CompactOkubo{T}(-X.matrix; check=false)
Base.zero(::Type{CompactOkubo{T}}) where {T} = CompactOkubo{T}(zeros(T, 3, 3); check=false)
Base.zero(::CompactOkubo{T}) where {T} = zero(CompactOkubo{T})
Base.iszero(X::CompactOkubo) = all(iszero, X.matrix)

Base.:(==)(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} = X.matrix == Y.matrix
# `≈` without LinearAlgebra: compare the largest entry of X - Y with the size of X and Y.
function Base.isapprox(X::CompactOkubo{T}, Y::CompactOkubo{T};
                       atol::Real=0, rtol::Real=sqrt(eps(Float64))) where {T}
    T === Q3 && return X == Y
    d = maximum(abs, X.matrix - Y.matrix)
    return d <= max(atol, rtol * max(maximum(abs, X.matrix), maximum(abs, Y.matrix)))
end

# --- operations that do NOT exist in this algebra -----------------------------
Base.inv(::CompactOkubo) = throw(ArgumentError(
    "inv is not defined: the Okubo algebra has no identity element, so there is nothing for an inverse to equal. " *
    "To solve a*x == b use `a \\ b`; to solve x*a == b use `b / a`."))
Base.:^(::CompactOkubo, ::Number) = throw(ArgumentError(
    "X^n is not defined: the Okubo algebra is not power-associative, so X^4 would depend on the bracketing. " *
    "Use explicit products: X*X, and X*(X*X) (equal to (X*X)*X by flexibility)."))

# --- display ----------------------------------------------------------------
_rat(q) = isinteger(q) ? string(numerator(q)) : string(q)
# "√3", "-√3", "2√3", "(1//3)√3"
_coef(q, sym) = q == 1 ? sym : q == -1 ? "-" * sym : (isinteger(q) ? _rat(q) : "(" * _rat(q) * ")") * sym
function _show_coord(x::Q3)
    terms = String[]
    iszero(x.a) || push!(terms, _rat(x.a))
    iszero(x.b) || push!(terms, _coef(x.b, "√3"))
    iszero(x.c) || push!(terms, _coef(x.c, "i"))
    iszero(x.d) || push!(terms, _coef(x.d, "√3i"))
    return isempty(terms) ? "0" : join(terms, " + ")
end
_show_coord(x) = repr(x)

function Base.show(io::IO, X::CompactOkubo{T}) where {T}
    print(io, "CompactOkubo{", T, "}([", join((_show_coord(c) for c in okubo_coordinates(X)), ", "), "])")
end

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
