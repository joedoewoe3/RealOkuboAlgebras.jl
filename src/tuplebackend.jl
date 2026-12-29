# ==============================================================================
# tuplebackend.jl — Pure-Base 3×3 NTuple{9,T} backend for RealOkuboAlgebras.jl
# Q3-independent. Include this FIRST, before Q3.jl.
#
# Column-major layout matching Julia's Matrix{T}:
#   t = (M11, M21, M31,  M12, M22, M32,  M13, M23, M33)
#   linear index k = i + 3 * (j - 1)
# ==============================================================================

# ------------------------------------------------------------------------------
# Section 1: Layout & conversions
# ------------------------------------------------------------------------------

@inline _tget(t::NTuple{9,T}, i::Int, j::Int) where {T} =
    @inbounds t[i + 3 * (j - 1)]

function _tup9(::Type{T}, M::AbstractMatrix) where {T}
    size(M) == (3, 3) || throw(DimensionMismatch("expected a 3×3 matrix, got $(size(M))"))
    @inbounds return (
        convert(T, M[1, 1]), convert(T, M[2, 1]), convert(T, M[3, 1]),
        convert(T, M[1, 2]), convert(T, M[2, 2]), convert(T, M[3, 2]),
        convert(T, M[1, 3]), convert(T, M[2, 3]), convert(T, M[3, 3]),
    )
end

function _mat(t::NTuple{9,T}) where {T}
    M = Matrix{T}(undef, 3, 3)
    @inbounds for k in 1:9
        M[k] = t[k]
    end
    return M
end

@inline function _tzero(::Type{T}) where {T}
    z = zero(T)
    return (z, z, z, z, z, z, z, z, z)
end

@inline function _teye(::Type{T}) where {T}
    z = zero(T)
    o = one(T)
    return (o, z, z, z, o, z, z, z, o)
end

# Pure-Base Matrix stand-ins (used by public AbstractMatrix helpers)
_tr(A::AbstractMatrix) = sum(A[i, i] for i in axes(A, 1))

function _eye(::Type{T}, n::Integer) where {T}
    Id = zeros(T, n, n)
    @inbounds for i in 1:n
        Id[i, i] = one(T)
    end
    return Id
end

# ------------------------------------------------------------------------------
# Section 2: Pure 3×3 tuple linear algebra
# ------------------------------------------------------------------------------

@inline _tadd(A::NTuple{9,T}, B::NTuple{9,T}) where {T} = map(+, A, B)
@inline _tsub(A::NTuple{9,T}, B::NTuple{9,T}) where {T} = map(-, A, B)
@inline _tneg(A::NTuple{9,T}) where {T} = map(-, A)
@inline _tiszero(A::NTuple{9,T}) where {T} = all(iszero, A)

@inline _tscale(s, A::NTuple{9,T}) where {T} = (
    s * A[1], s * A[2], s * A[3],
    s * A[4], s * A[5], s * A[6],
    s * A[7], s * A[8], s * A[9],
)

@inline _tdiv(A::NTuple{9,T}, s) where {T} = (
    A[1] / s, A[2] / s, A[3] / s,
    A[4] / s, A[5] / s, A[6] / s,
    A[7] / s, A[8] / s, A[9] / s,
)

@inline _ttrans(A::NTuple{9,T}) where {T} = (
    A[1], A[4], A[7],
    A[2], A[5], A[8],
    A[3], A[6], A[9],
)

@inline _tadj(A::NTuple{9,T}) where {T} = (
    conj(A[1]), conj(A[4]), conj(A[7]),
    conj(A[2]), conj(A[5]), conj(A[8]),
    conj(A[3]), conj(A[6]), conj(A[9]),
)

@inline function _tmmul(A::NTuple{9,T}, B::NTuple{9,T}) where {T}
    return (
        A[1] * B[1] + A[4] * B[2] + A[7] * B[3],
        A[2] * B[1] + A[5] * B[2] + A[8] * B[3],
        A[3] * B[1] + A[6] * B[2] + A[9] * B[3],
        A[1] * B[4] + A[4] * B[5] + A[7] * B[6],
        A[2] * B[4] + A[5] * B[5] + A[8] * B[6],
        A[3] * B[4] + A[6] * B[5] + A[9] * B[6],
        A[1] * B[7] + A[4] * B[8] + A[7] * B[9],
        A[2] * B[7] + A[5] * B[8] + A[8] * B[9],
        A[3] * B[7] + A[6] * B[8] + A[9] * B[9],
    )
end

@inline _ttr(A::NTuple{9,T}) where {T} = A[1] + A[5] + A[9]

@inline function _ttr_prod(A::NTuple{9,T}, B::NTuple{9,T}) where {T}
    return (A[1] * B[1] + A[5] * B[5] + A[9] * B[9]) +
           (A[4] * B[2] + A[2] * B[4] +
            A[7] * B[3] + A[3] * B[7] +
            A[8] * B[6] + A[6] * B[8])
end

@inline function _ttr_sq(A::NTuple{9,T}) where {T}
    diag_sum = A[1] * A[1] + A[5] * A[5] + A[9] * A[9]
    off_sum  = A[4] * A[2] + A[7] * A[3] + A[8] * A[6]
    return diag_sum + off_sum + off_sum
end

@inline function _tmaxabs(A::NTuple{9,T}) where {T}
    m = abs(A[1])
    @inbounds for k in 2:9
        v = abs(A[k])
        if v > m
            m = v
        end
    end
    return m
end

# ------------------------------------------------------------------------------
# Section 3: Tolerances & separated matrix checks
# (Q3.jl adds 1-line dispatches for _small, _tscale_ref, and _tisapprox.)
# ------------------------------------------------------------------------------

@inline _small(x, scale, tol) = abs(x) <= tol * scale
@inline _tscale_ref(t::NTuple{9,T}) where {T} = _tmaxabs(t)

# NumPy-style scalar closeness: |a - b| <= atol + rtol * |b|
@inline _isclose(a, b; atol, rtol=1e-5) = abs(a - b) <= atol + rtol * abs(b)

@inline function _tisapprox(A::NTuple{9,T}, B::NTuple{9,T};
                            atol::Real=0, rtol::Real=sqrt(eps(Float64))) where {T}
    d = _tmaxabs(_tsub(A, B))
    return d <= max(atol, rtol * max(_tmaxabs(A), _tmaxabs(B)))
end

function _check_traceless(t::NTuple{9,T}, tol; scale=_tscale_ref(t)) where {T}
    _small(_ttr(t), scale, tol) || throw(ArgumentError("matrix is not traceless"))
    return t
end

function _check_hermitian(t::NTuple{9,T}, tol; scale=_tscale_ref(t)) where {T}
    @inbounds for i in 1:3, j in i:3
        _small(_tget(t, i, j) - conj(_tget(t, j, i)), scale, tol) ||
            throw(ArgumentError(
                i == j ?
                    "matrix is not Hermitian (diagonal entry ($i,$i) is not real)" :
                    "matrix is not Hermitian (entry ($i,$j) ≠ conj of entry ($j,$i))"
            ))
    end
    return t
end

# Gale: _check_J_hermitian(t::NTuple{9,T}, tol; scale=_tscale_ref(t)) lives right here
#
# J-Hermitian for the split form, J = diag(1, 1, -1):  X† = J X J.
#   diagonals (1,1), (2,2), (3,3) real;
#   (1,2)/(2,1) Hermitian:      t[1,2] ==  conj(t[2,1]);
#   (1,3)/(3,1), (2,3)/(3,2) anti-Hermitian: t[i,3] == -conj(t[3,i]).
function _check_J_hermitian(t::NTuple{9,T}, tol; scale=_tscale_ref(t)) where {T}
    @inbounds for i in 1:3
        _small(_tget(t, i, i) - conj(_tget(t, i, i)), scale, tol) ||
            throw(ArgumentError("matrix is not J-Hermitian (diagonal entry ($i,$i) is not real)"))
    end
    _small(_tget(t, 1, 2) - conj(_tget(t, 2, 1)), scale, tol) ||
        throw(ArgumentError("matrix is not J-Hermitian (entry (1,2) ≠ conj of entry (2,1))"))
    @inbounds for i in 1:2
        _small(_tget(t, i, 3) + conj(_tget(t, 3, i)), scale, tol) ||
            throw(ArgumentError("matrix is not J-Hermitian (entry ($i,3) ≠ -conj of entry (3,$i))"))
    end
    return t
end

@inline function _check_traceless_hermitian(t::NTuple{9,T}, tol) where {T}
    scale = _tscale_ref(t)
    _check_traceless(t, tol; scale)
    _check_hermitian(t, tol; scale)
    return t
end

@inline function _check_traceless_J_hermitian(t::NTuple{9,T}, tol) where {T}
    scale = _tscale_ref(t)
    _check_traceless(t, tol; scale)
    _check_J_hermitian(t, tol; scale)
    return t
end

# ------------------------------------------------------------------------------
# Section 4: Scalar-type trait defaults & Okubo core ops on tuples
# (Zero `T === Q3 ? ... : ...` ternaries: Q3.jl simply adds methods for Q3.)
# ------------------------------------------------------------------------------

_scalar(::Type{<:Real})    = ComplexF64
_scalar(::Type{<:Complex}) = ComplexF64

_scal(::Type{ComplexF64}, s::Real) = ComplexF64(s)
_scal(::Type{T}, s) where {T} =
    throw(ArgumentError("cannot scale by a $(typeof(s)) for scalar type $T; use a real scalar"))

@inline _imag_unit(::Type{ComplexF64}) = ComplexF64(0.0, 1.0)
@inline _inv_sqrt3(::Type{ComplexF64}) = ComplexF64(1.0 / sqrt(3.0), 0.0)
@inline _half(::Type{ComplexF64})      = 0.5
@inline _third(::Type{ComplexF64})     = 1.0 / 3.0
@inline _sixth(::Type{ComplexF64})     = 1.0 / 6.0
@inline _inv_2sqrt3(::Type{ComplexF64}) = 0.5 / sqrt(3.0)
@inline _mu(::Type{ComplexF64})        = ComplexF64(0.5, sqrt(3.0) / 6.0)
@inline _munu(::Type{ComplexF64})      = (ComplexF64(0.5, sqrt(3.0) / 6.0), ComplexF64(0.5, -sqrt(3.0) / 6.0))

@inline function _tokubo_product(A::NTuple{9,T}, B::NTuple{9,T}) where {T}
    μ, ν = _munu(T)
    AB = _tmmul(A, B)
    BA = _tmmul(B, A)
    c = _third(T) * _ttr(AB)
    return (
        μ * AB[1] + ν * BA[1] - c,
        μ * AB[2] + ν * BA[2],
        μ * AB[3] + ν * BA[3],
        μ * AB[4] + ν * BA[4],
        μ * AB[5] + ν * BA[5] - c,
        μ * AB[6] + ν * BA[6],
        μ * AB[7] + ν * BA[7],
        μ * AB[8] + ν * BA[8],
        μ * AB[9] + ν * BA[9] - c,
    )
end

@inline _tokubo_norm(A::NTuple{9,T}) where {T} = real(_ttr_sq(A)) * _sixth(T)

# Generic display helpers (Q3.jl adds _show_coord(::Q3))
_rat(q) = isinteger(q) ? string(numerator(q)) : string(q)
_coef(q, sym) = q == 1 ? sym : q == -1 ? "-" * sym :
    (isinteger(q) ? _rat(q) : "(" * _rat(q) * ")") * sym
_show_coord(x) = repr(x)

# ------------------------------------------------------------------------------
# Section 5: Common supertype of the real Okubo element types
# ------------------------------------------------------------------------------

"""
    AbstractRealOkubo{T}

Common supertype of `CompactOkubo{T}` (traceless Hermitian matrices) and
`SplitOkubo{T}` (traceless J-Hermitian matrices, J = diag(1, 1, -1)).
Both store their 3×3 matrix as a column-major `NTuple{9,T}` in the field `data`,
use the same Okubo product and norm, and share the identity checks in
`IdentitiesCheck.jl`.
"""
abstract type AbstractRealOkubo{T} end
