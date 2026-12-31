# ==============================================================================
# SplitOkubo.jl — the split real Okubo algebra on the NTuple{9,T} backend
# Include FIFTH, after CompactOkubo.jl.
# Core algebra only: identity test predicates live in IdentitiesCheck.jl.
# ==============================================================================

"""
    SplitOkubo{T} <: AbstractRealOkubo{T}

An element of the split real Okubo algebra: a 3×3 traceless J-Hermitian matrix
(`X† = J X J` with `J = diag(1, 1, -1)`) with entries of type `T` (`Q3` or
`ComplexF64`), stored as a column-major `NTuple{9,T}` in the field `data`.
It is an immutable bits type.

Real coordinates are taken in the basis `λ1, λ2, λ3, i·λ4, i·λ5, i·λ6, i·λ7, λ8`,
so the norm has signature (4, 4): `N = +1/3` on λ₁, λ₂, λ₃, λ₈ and `-1/3` on
`i·λ₄, i·λ₅, i·λ₆, i·λ₇`. The Okubo product is the same formula as for `CompactOkubo`.

Unlike the compact form, the split form has isotropic elements (`N(x) == 0`
with `x != 0`) and zero divisors. Division `a \\ b` and `b / a` therefore
requires `N(a) != 0` and throws `DivideError` otherwise.
"""
struct SplitOkubo{T} <: AbstractRealOkubo{T}
    data::NTuple{9,T}
end

@inline function Base.getproperty(X::SplitOkubo{T}, s::Symbol) where {T}
    s === :matrix && return _mat(getfield(X, :data))
    return getfield(X, s)
end
Base.propertynames(::SplitOkubo) = (:data, :matrix)

"A fresh 3×3 `Matrix{T}` copy of the element (same as `X.matrix`)."
Base.Matrix(X::SplitOkubo{T}) where {T} = _mat(getfield(X, :data))

# ------------------------------------------------------------------------------
# Constructors
# ------------------------------------------------------------------------------

# From a 3×3 matrix (checked for traceless + J-Hermitian unless `check=false`).
function SplitOkubo{T}(M::AbstractMatrix; check::Bool=true, tol::Real=1e-10) where {T}
    _check_scalar_type(T, "SplitOkubo")
    t = _tup9(T, M)
    check && _check_traceless_J_hermitian(t, tol)
    return SplitOkubo{T}(t)
end
SplitOkubo(M::AbstractMatrix{S}) where {S} = SplitOkubo{_scalar(S)}(M)

# From 8 real coordinates in the split basis.
function SplitOkubo{T}(c::AbstractVector) where {T}
    _check_scalar_type(T, "SplitOkubo")
    return SplitOkubo{T}(_split_gell_mann_tuple(T, c))
end
SplitOkubo(c::AbstractVector) = SplitOkubo{_scalar(eltype(c))}(c)

function SplitOkubo{T}(c::NTuple{8}) where {T}
    _check_scalar_type(T, "SplitOkubo")
    return SplitOkubo{T}(_split_gell_mann_tuple(T, c))
end
SplitOkubo(c::NTuple{8}) = SplitOkubo{_infer_scalar(c...)}(c)

function SplitOkubo{T}(c1::Number, c2::Number, c3::Number, c4::Number,
                      c5::Number, c6::Number, c7::Number, c8::Number) where {T}
    _check_scalar_type(T, "SplitOkubo")
    return SplitOkubo{T}(_split_gell_mann_tuple(T, c1, c2, c3, c4, c5, c6, c7, c8))
end
SplitOkubo(c1::Number, c2::Number, c3::Number, c4::Number,
           c5::Number, c6::Number, c7::Number, c8::Number) =
    SplitOkubo{_infer_scalar(c1, c2, c3, c4, c5, c6, c7, c8)}(c1, c2, c3, c4, c5, c6, c7, c8)

SplitOkubo{T}(X::SplitOkubo) where {T} =
    (_check_scalar_type(T, "SplitOkubo"); SplitOkubo{T}(_tup9(T, getfield(X, :data))))
Base.convert(::Type{SplitOkubo{T}}, X::SplitOkubo) where {T} = SplitOkubo{T}(X)
Base.convert(::Type{SplitOkubo{T}}, X::SplitOkubo{T}) where {T} = X
Base.promote_rule(::Type{SplitOkubo{Q3}}, ::Type{SplitOkubo{ComplexF64}}) = SplitOkubo{ComplexF64}
Base.promote_rule(::Type{SplitOkubo{ComplexF64}}, ::Type{SplitOkubo{Q3}}) = SplitOkubo{ComplexF64}

# ------------------------------------------------------------------------------
# Algebra product, norm, polar form and division
# ------------------------------------------------------------------------------

"The Okubo product `X * Y = μ X Y + ν Y X - (1/3) Tr(X Y) I` (same formula as `CompactOkubo`)."
@inline Base.:*(X::SplitOkubo{T}, Y::SplitOkubo{T}) where {T} =
    SplitOkubo{T}(_tokubo_product(getfield(X, :data), getfield(Y, :data)))

"Norm N(X) = Tr(X²)/6; signature (4, 4) on the split algebra. A `Q3` for `SplitOkubo{Q3}`, a `Float64` otherwise."
@inline okubo_norm(X::SplitOkubo) = _tokubo_norm(getfield(X, :data))

"Polar form of the norm: `N(X + Y) - N(X) - N(Y) = Tr(X Y)/3`, computed directly with zero allocations."
@inline polar(X::SplitOkubo{T}, Y::SplitOkubo{T}) where {T} =
    real(_ttr_prod(getfield(X, :data), getfield(Y, :data))) * _third(T)

# a \ b solves a * x = b: x = (b*a)/N(a). Needs N(a) != 0, which fails both for
# a == 0 and for nonzero isotropic a (zero divisors).
@inline function Base.:(\)(a::SplitOkubo{T}, b::SplitOkubo{T}; tol::Real=1e-10) where {T}
    n = okubo_norm(a)
    _norm_is_zero(n, a, tol) && throw(DivideError())
    return SplitOkubo{T}(_tdiv(_tokubo_product(getfield(b, :data), getfield(a, :data)), n))
end

# b / a solves x * a = b: x = (a*b)/N(a). Needs N(a) != 0.
@inline function Base.:/(b::SplitOkubo{T}, a::SplitOkubo{T}; tol::Real=1e-10) where {T}
    n = okubo_norm(a)
    _norm_is_zero(n, a, tol) && throw(DivideError())
    return SplitOkubo{T}(_tdiv(_tokubo_product(getfield(a, :data), getfield(b, :data)), n))
end

# ------------------------------------------------------------------------------
# Vector-space operations (real scalars only)
# ------------------------------------------------------------------------------

@inline Base.:*(s::Number, X::SplitOkubo{T}) where {T} =
    SplitOkubo{T}(_tscale(_real_scal(T, s), getfield(X, :data)))
@inline Base.:*(X::SplitOkubo, s::Number) = s * X
@inline Base.:/(X::SplitOkubo{T}, s::Number) where {T} =
    SplitOkubo{T}(_tdiv(getfield(X, :data), _real_scal(T, s)))

@inline Base.:+(X::SplitOkubo{T}, Y::SplitOkubo{T}) where {T} =
    SplitOkubo{T}(_tadd(getfield(X, :data), getfield(Y, :data)))
@inline Base.:-(X::SplitOkubo{T}, Y::SplitOkubo{T}) where {T} =
    SplitOkubo{T}(_tsub(getfield(X, :data), getfield(Y, :data)))
@inline Base.:-(X::SplitOkubo{T}) where {T} = SplitOkubo{T}(_tneg(getfield(X, :data)))

Base.zero(::Type{SplitOkubo{T}}) where {T} = SplitOkubo{T}(_tzero(T))
Base.zero(::SplitOkubo{T}) where {T} = zero(SplitOkubo{T})
@inline Base.iszero(X::SplitOkubo) = _tiszero(getfield(X, :data))
Base.eltype(::Type{SplitOkubo{T}}) where {T} = T
Base.eltype(::SplitOkubo{T}) where {T} = T

@inline Base.:(==)(X::SplitOkubo{T}, Y::SplitOkubo{T}) where {T} =
    getfield(X, :data) == getfield(Y, :data)

@inline Base.isapprox(X::SplitOkubo{T}, Y::SplitOkubo{T};
                      atol::Real=0, rtol::Real=sqrt(eps(Float64))) where {T} =
    _tisapprox(getfield(X, :data), getfield(Y, :data); atol=atol, rtol=rtol)

# ------------------------------------------------------------------------------
# Coordinates
# ------------------------------------------------------------------------------

"""
    okubo_coordinates(X::SplitOkubo) -> NTuple{8}

The 8 real split coordinates of `X` (coefficients of `λ1, λ2, λ3, i·λ4, i·λ5,
i·λ6, i·λ7, λ8`) as a tuple, with zero allocations.
"""
@inline okubo_coordinates(X::SplitOkubo) = _split_gell_mann_coords_tuple(getfield(X, :data))

# ------------------------------------------------------------------------------
# Operations that do NOT exist in this algebra
# ------------------------------------------------------------------------------

Base.inv(::SplitOkubo) = throw(ArgumentError(
    "inv is not defined: the Okubo algebra has no identity element, so there is nothing for an inverse to equal. " *
    "To solve a*x == b use `a \\ b`; to solve x*a == b use `b / a` (possible only when N(a) != 0)."))
Base.:^(::SplitOkubo, ::Number) = throw(ArgumentError(
    "X^n is not defined: the Okubo algebra is not power-associative, so X^4 would depend on the bracketing. " *
    "Use explicit products: X*X, and X*(X*X) (equal to (X*X)*X by flexibility)."))

# ------------------------------------------------------------------------------
# Display
# ------------------------------------------------------------------------------

function Base.show(io::IO, X::SplitOkubo{T}) where {T}
    print(io, "SplitOkubo{", T, "}([", join((_show_coord(c) for c in okubo_coordinates(X)), ", "), "])")
end
