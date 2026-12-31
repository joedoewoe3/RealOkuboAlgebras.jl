# ==============================================================================
# CompactOkubo.jl — the compact real Okubo algebra on the NTuple{9,T} backend
# Include FOURTH, after tuplebackend.jl, Q3.jl and gell_mann.jl.
# Core algebra only: identity test predicates live in IdentitiesCheck.jl.
# ==============================================================================

"""
    CompactOkubo{T} <: AbstractRealOkubo{T}

An element of the compact real Okubo algebra: a 3×3 traceless Hermitian matrix
with entries of type `T` (`Q3` for exact arithmetic in ℚ(i, √3), or `ComplexF64`),
stored as a column-major `NTuple{9,T}` in the field `data`. It is an immutable
bits type, so arithmetic on it allocates nothing.

    X = CompactOkubo(1, 0, 0, 0, 0, 0, 0, 0)          # CompactOkubo{ComplexF64}, 8 Gell-Mann coordinates
    X = CompactOkubo{Q3}(exact_vector([1, 0, 0, 0, 0, 0, 0, 0]))
    X = CompactOkubo([1.0 0 0; 0 -1 0; 0 0 0] .+ 0im)  # from a 3×3 matrix

`X.data` is the raw tuple; `X.matrix` builds a fresh `Matrix{T}` copy for
convenience. `X * Y` is the Okubo product
`X * Y = μ X Y + ν Y X - (1/3) Tr(X Y) I`, `a \\ b` solves `a * x == b` and
`b / a` solves `x * a == b`.

There is no identity, hence no `inv`, and the algebra is not power-associative,
hence no `^`: both throw an `ArgumentError` rather than guess.
"""
struct CompactOkubo{T} <: AbstractRealOkubo{T}
    data::NTuple{9,T}
end

# Scalar types supported by the algebra types.
_check_scalar_type(::Type{T}, name) where {T} =
    (T === Q3 || T === ComplexF64) ||
    throw(ArgumentError("$name{T} needs T = Q3 or ComplexF64, got T = $T"))

# Scalar type inferred from coordinate types: Q3 if any coordinate is a Q3,
# otherwise ComplexF64 (as `_scalar` does for vectors).
_infer_scalar(xs...) = ComplexF64
_infer_scalar(x::Q3, xs...) = Q3
_infer_scalar(x, xs...) = _infer_scalar(xs...)

# ------------------------------------------------------------------------------
# Properties: `X.data` (tuple, zero allocation) and `X.matrix` (fresh Matrix)
# ------------------------------------------------------------------------------

@inline function Base.getproperty(X::CompactOkubo{T}, s::Symbol) where {T}
    s === :matrix && return _mat(getfield(X, :data))
    return getfield(X, s)
end
Base.propertynames(::CompactOkubo) = (:data, :matrix)

"A fresh 3×3 `Matrix{T}` copy of the element (same as `X.matrix`)."
Base.Matrix(X::CompactOkubo{T}) where {T} = _mat(getfield(X, :data))

# ------------------------------------------------------------------------------
# Constructors
# ------------------------------------------------------------------------------

# From a 3×3 matrix (checked for traceless + Hermitian unless `check=false`).
function CompactOkubo{T}(M::AbstractMatrix; check::Bool=true, tol::Real=1e-10) where {T}
    _check_scalar_type(T, "CompactOkubo")
    t = _tup9(T, M)
    check && _check_traceless_hermitian(t, tol)
    return CompactOkubo{T}(t)
end
CompactOkubo(M::AbstractMatrix{S}) where {S} = CompactOkubo{_scalar(S)}(M)

# From 8 real Gell-Mann coordinates.
function CompactOkubo{T}(c::AbstractVector) where {T}
    _check_scalar_type(T, "CompactOkubo")
    return CompactOkubo{T}(_gell_mann_tuple(T, c))
end
CompactOkubo(c::AbstractVector) = CompactOkubo{_scalar(eltype(c))}(c)

function CompactOkubo{T}(c::NTuple{8}) where {T}
    _check_scalar_type(T, "CompactOkubo")
    return CompactOkubo{T}(_gell_mann_tuple(T, c))
end
CompactOkubo(c::NTuple{8}) = CompactOkubo{_infer_scalar(c...)}(c)

function CompactOkubo{T}(c1::Number, c2::Number, c3::Number, c4::Number,
                        c5::Number, c6::Number, c7::Number, c8::Number) where {T}
    _check_scalar_type(T, "CompactOkubo")
    return CompactOkubo{T}(_gell_mann_tuple(T, c1, c2, c3, c4, c5, c6, c7, c8))
end
CompactOkubo(c1::Number, c2::Number, c3::Number, c4::Number,
             c5::Number, c6::Number, c7::Number, c8::Number) =
    CompactOkubo{_infer_scalar(c1, c2, c3, c4, c5, c6, c7, c8)}(c1, c2, c3, c4, c5, c6, c7, c8)

# Change scalar type, e.g. CompactOkubo{ComplexF64}(X) for an exact X.
CompactOkubo{T}(X::CompactOkubo) where {T} =
    (_check_scalar_type(T, "CompactOkubo"); CompactOkubo{T}(_tup9(T, getfield(X, :data))))
Base.convert(::Type{CompactOkubo{T}}, X::CompactOkubo) where {T} = CompactOkubo{T}(X)
Base.convert(::Type{CompactOkubo{T}}, X::CompactOkubo{T}) where {T} = X
Base.promote_rule(::Type{CompactOkubo{Q3}}, ::Type{CompactOkubo{ComplexF64}}) = CompactOkubo{ComplexF64}
Base.promote_rule(::Type{CompactOkubo{ComplexF64}}, ::Type{CompactOkubo{Q3}}) = CompactOkubo{ComplexF64}

@inline _tup9(::Type{T}, t::NTuple{9}) where {T} =
    ntuple(k -> convert(T, @inbounds(t[k])), Val(9))

# ------------------------------------------------------------------------------
# Algebra product, norm, polar form and division
# ------------------------------------------------------------------------------

"The Okubo product `X * Y = μ X Y + ν Y X - (1/3) Tr(X Y) I`."
@inline Base.:*(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} =
    CompactOkubo{T}(_tokubo_product(getfield(X, :data), getfield(Y, :data)))

"Composition norm N(X) = Tr(X²)/6; a `Q3` (exactly real) for `CompactOkubo{Q3}`, a `Float64` otherwise."
@inline okubo_norm(X::CompactOkubo) = _tokubo_norm(getfield(X, :data))

"""
    polar(X, Y)

Polar form of the norm: `N(X + Y) - N(X) - N(Y) = Tr(X Y)/3`.
Computed directly from `Tr(X Y)`, with zero allocations.
"""
@inline polar(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} =
    real(_ttr_prod(getfield(X, :data), getfield(Y, :data))) * _third(T)

# Is the divisor's norm zero? Exact for Q3; compact form: only a == 0 has N(a) == 0.
@inline _norm_is_zero(n, a::AbstractRealOkubo{Q3}, tol) = iszero(n)
@inline _norm_is_zero(n, a::AbstractRealOkubo, tol) =
    _small(n, max(_tscale_ref(getfield(a, :data))^2, 1.0), tol)

# a \\ b solves a * x = b.   Okubo identity: (a*x)*a = N(a) x, so x = (b*a)/N(a).
@inline function Base.:(\)(a::CompactOkubo{T}, b::CompactOkubo{T}) where {T}
    n = okubo_norm(a)
    iszero(n) && throw(DivideError())
    return CompactOkubo{T}(_tdiv(_tokubo_product(getfield(b, :data), getfield(a, :data)), n))
end

# b / a solves x * a = b.   Okubo identity: a*(x*a) = N(a) x, so x = (a*b)/N(a).
@inline function Base.:/(b::CompactOkubo{T}, a::CompactOkubo{T}) where {T}
    n = okubo_norm(a)
    iszero(n) && throw(DivideError())
    return CompactOkubo{T}(_tdiv(_tokubo_product(getfield(a, :data), getfield(b, :data)), n))
end

# ------------------------------------------------------------------------------
# Vector-space operations (real scalars only)
# ------------------------------------------------------------------------------

# Scaling by a Q3 scalar requires the scalar to be real (the algebra is real).
@inline function _real_scal(::Type{T}, s) where {T}
    c = _scal(T, s)
    isreal(c) || throw(ArgumentError("cannot scale by a non-real scalar $s; use a real scalar"))
    return c
end

@inline Base.:*(s::Number, X::CompactOkubo{T}) where {T} =
    CompactOkubo{T}(_tscale(_real_scal(T, s), getfield(X, :data)))
@inline Base.:*(X::CompactOkubo, s::Number) = s * X
@inline Base.:/(X::CompactOkubo{T}, s::Number) where {T} =
    CompactOkubo{T}(_tdiv(getfield(X, :data), _real_scal(T, s)))

@inline Base.:+(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} =
    CompactOkubo{T}(_tadd(getfield(X, :data), getfield(Y, :data)))
@inline Base.:-(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T} =
    CompactOkubo{T}(_tsub(getfield(X, :data), getfield(Y, :data)))
@inline Base.:-(X::CompactOkubo{T}) where {T} = CompactOkubo{T}(_tneg(getfield(X, :data)))

Base.zero(::Type{CompactOkubo{T}}) where {T} = CompactOkubo{T}(_tzero(T))
Base.zero(::CompactOkubo{T}) where {T} = zero(CompactOkubo{T})
@inline Base.iszero(X::CompactOkubo) = _tiszero(getfield(X, :data))
Base.eltype(::Type{CompactOkubo{T}}) where {T} = T
Base.eltype(::CompactOkubo{T}) where {T} = T

@inline function Base.:(==)(X::CompactOkubo{T}, Y::CompactOkubo{T}) where {T}
    getfield(X, :data) == getfield(Y, :data)
end

@inline Base.isapprox(X::CompactOkubo{T}, Y::CompactOkubo{T};
                      atol::Real=0, rtol::Real=sqrt(eps(Float64))) where {T} =
    _tisapprox(getfield(X, :data), getfield(Y, :data); atol=atol, rtol=rtol)

# ------------------------------------------------------------------------------
# Coordinates
# ------------------------------------------------------------------------------

"""
    okubo_coordinates(X) -> NTuple{8}

The 8 real Gell-Mann coordinates of `X` as a tuple (exact `Q3` values if
`X isa CompactOkubo{Q3}`), with zero allocations. Use `collect(...)` for a vector.
"""
@inline okubo_coordinates(X::CompactOkubo) = _gell_mann_coords_tuple(getfield(X, :data))

# ------------------------------------------------------------------------------
# Operations that do NOT exist in this algebra
# ------------------------------------------------------------------------------

Base.inv(::CompactOkubo) = throw(ArgumentError(
    "inv is not defined: the Okubo algebra has no identity element, so there is nothing for an inverse to equal. " *
    "To solve a*x == b use `a \\ b`; to solve x*a == b use `b / a`."))
Base.:^(::CompactOkubo, ::Number) = throw(ArgumentError(
    "X^n is not defined: the Okubo algebra is not power-associative, so X^4 would depend on the bracketing. " *
    "Use explicit products: X*X, and X*(X*X) (equal to (X*X)*X by flexibility)."))

# ------------------------------------------------------------------------------
# Display
# ------------------------------------------------------------------------------

function Base.show(io::IO, X::CompactOkubo{T}) where {T}
    print(io, "CompactOkubo{", T, "}([", join((_show_coord(c) for c in okubo_coordinates(X)), ", "), "])")
end
