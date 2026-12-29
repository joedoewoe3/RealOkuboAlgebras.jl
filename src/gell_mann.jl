# ==============================================================================
# gell_mann.jl — Gell-Mann basis & direct 8-coordinate <-> NTuple{9,T} bridge
# Shared by CompactOkubo and SplitOkubo. Include this THIRD, right after Q3.jl.
# ==============================================================================

"""
    gell_mann_matrices(T=ComplexF64)

Return the 8 Gell-Mann matrices as a vector of 3×3 matrices with eltype `T`
(`ComplexF64` for floating-point; `Q3` for exact arithmetic).
"""
function gell_mann_matrices(::Type{T}=ComplexF64) where {T}
    o, z = one(T), zero(T)
    i = _imag_unit(T)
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
const MU          = _mu(ComplexF64)
const NU          = conj(MU)
const BASIS_EXACT = gell_mann_matrices(Q3)
const MU_EXACT    = _mu(Q3)
const NU_EXACT    = conj(MU_EXACT)

_basis(::Type{ComplexF64}) = OKUBO_BASIS
_basis(::Type{Q3})         = BASIS_EXACT

# ------------------------------------------------------------------------------
# Direct zero-allocation coordinate <-> NTuple{9,T} constructors / extractors
# ------------------------------------------------------------------------------

"""
    _gell_mann_tuple(T, c1, c2, c3, c4, c5, c6, c7, c8) -> NTuple{9,T}

Build the column-major 3×3 tuple for `Σ_{k=1}^8 c_k λ_k` directly, with no
intermediate basis-matrix sum. Works for both real coordinates (CompactOkubo)
and signed/complex coordinates (SplitOkubo).
"""
@inline function _gell_mann_tuple(::Type{T}, c1, c2, c3, c4, c5, c6, c7, c8) where {T}
    k1 = convert(T, c1); k2 = convert(T, c2)
    k3 = convert(T, c3); k4 = convert(T, c4)
    k5 = convert(T, c5); k6 = convert(T, c6)
    k7 = convert(T, c7); k8 = convert(T, c8)
    imT = _imag_unit(T)
    s8  = _inv_sqrt3(T) * k8
    ic2 = imT * k2
    ic5 = imT * k5
    ic7 = imT * k7
    return (
        k3 + s8,   k1 + ic2,  k4 + ic5,
        k1 - ic2, -k3 + s8,   k6 + ic7,
        k4 - ic5,  k6 - ic7, -(s8 + s8),
    )
end

@inline function _gell_mann_tuple(::Type{T}, c::AbstractVector) where {T}
    length(c) == 8 || throw(DimensionMismatch("expected 8 coordinates, got $(length(c))"))
    @inbounds return _gell_mann_tuple(T, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])
end

@inline function _gell_mann_tuple(::Type{T}, c::NTuple{8}) where {T}
    return _gell_mann_tuple(T, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])
end

"""
    _gell_mann_coords_tuple(t::NTuple{9,T}) -> NTuple{8}

Extract the 8 Gell-Mann coordinates `Re(Tr(M λ_k)) / 2` directly from a
column-major 3×3 tuple with zero allocations.
"""
@inline function _gell_mann_coords_tuple(t::NTuple{9,T}) where {T}
    h = _half(T)
    s = _inv_2sqrt3(T)
    return (
        real(t[4] + t[2]) * h,
        imag(t[2] - t[4]) * h,
        real(t[1] - t[5]) * h,
        real(t[7] + t[3]) * h,
        imag(t[3] - t[7]) * h,
        real(t[8] + t[6]) * h,
        imag(t[6] - t[8]) * h,
        real(t[1] + t[5] - (t[9] + t[9])) * s,
    )
end

# ------------------------------------------------------------------------------
# Public Matrix-level wrappers (backed by the direct tuple helpers)
# ------------------------------------------------------------------------------

"Convert coefficient vector (8,) to 3×3 traceless Hermitian matrix."
function to_matrix(coeffs::AbstractVector)
    T = _scalar(eltype(coeffs))
    return _mat(_gell_mann_tuple(T, coeffs))
end

"""
Extract coefficient vector from a traceless Hermitian matrix, using Tr(λᵢλⱼ) = 2δᵢⱼ.
"""
function from_matrix(M::AbstractMatrix{T}) where {T}
    c = _gell_mann_coords_tuple(_tup9(T, M))
    return [c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]]
end

# ------------------------------------------------------------------------------
# Split form: basis λ1, λ2, λ3, i·λ4, i·λ5, i·λ6, i·λ7, λ8 (traceless J-Hermitian)
# ------------------------------------------------------------------------------

"""
    _split_gell_mann_tuple(T, c1, c2, c3, c4, c5, c6, c7, c8) -> NTuple{9,T}

Build the column-major 3×3 tuple for
`c1 λ1 + c2 λ2 + c3 λ3 + c4 (i λ4) + c5 (i λ5) + c6 (i λ6) + c7 (i λ7) + c8 λ8`
directly, with zero allocations. For real coefficients this is a traceless
J-Hermitian matrix (J = diag(1, 1, -1)). Equivalent to
`_gell_mann_tuple(T, c1, c2, c3, i*c4, i*c5, i*c6, i*c7, c8)`.
"""
@inline function _split_gell_mann_tuple(::Type{T}, c1, c2, c3, c4, c5, c6, c7, c8) where {T}
    k1 = convert(T, c1); k2 = convert(T, c2)
    k3 = convert(T, c3); k4 = convert(T, c4)
    k5 = convert(T, c5); k6 = convert(T, c6)
    k7 = convert(T, c7); k8 = convert(T, c8)
    imT = _imag_unit(T)
    s8  = _inv_sqrt3(T) * k8
    ic2 = imT * k2
    ic4 = imT * k4
    ic6 = imT * k6
    return (
        k3 + s8,   k1 + ic2,  ic4 - k5,
        k1 - ic2, -k3 + s8,   ic6 - k7,
        ic4 + k5,  ic6 + k7, -(s8 + s8),
    )
end

@inline function _split_gell_mann_tuple(::Type{T}, c::AbstractVector) where {T}
    length(c) == 8 || throw(DimensionMismatch("expected 8 coordinates, got $(length(c))"))
    @inbounds return _split_gell_mann_tuple(T, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])
end

@inline function _split_gell_mann_tuple(::Type{T}, c::NTuple{8}) where {T}
    return _split_gell_mann_tuple(T, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])
end

"""
    _split_gell_mann_coords_tuple(t::NTuple{9,T}) -> NTuple{8}

Extract the 8 real split coordinates `(c1, …, c8)` (coefficients of
λ1, λ2, λ3, i·λ4, i·λ5, i·λ6, i·λ7, λ8) from a column-major 3×3 tuple, with zero
allocations. The input is not checked for being traceless J-Hermitian.
"""
@inline function _split_gell_mann_coords_tuple(t::NTuple{9,T}) where {T}
    h = _half(T)
    s = _inv_2sqrt3(T)
    return (
        real(t[4] + t[2]) * h,
        imag(t[2] - t[4]) * h,
        real(t[1] - t[5]) * h,
        imag(t[7] + t[3]) * h,
        real(t[7] - t[3]) * h,
        imag(t[8] + t[6]) * h,
        real(t[8] - t[6]) * h,
        real(t[1] + t[5] - (t[9] + t[9])) * s,
    )
end
