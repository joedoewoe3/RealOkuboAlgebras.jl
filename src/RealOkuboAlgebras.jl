module RealOkuboAlgebras

include("tuplebackend.jl")
include("Q3.jl")
include("gell_mann.jl")
include("CompactOkubo.jl")
include("SplitOkubo.jl")
include("IdentitiesCheck.jl")

# Element equality treats signed zeros as equal in one or both complex entry components. 
_hashpart(x::Float64) = iszero(x) ? 0.0 : x
_hashentry(z::ComplexF64) = complex(_hashpart(real(z)), _hashpart(imag(z)))
function Base.hash(x::Union{CompactOkubo{ComplexF64}, SplitOkubo{ComplexF64}}, h::UInt)
    return hash(map(_hashentry, x.data), hash(typeof(x), h))
end
# isequal: signed zeros equal (like ==), NaN equal to NaN (like isequal). Matches hash.
function Base.isequal(x::T, y::T) where {T<:Union{CompactOkubo{ComplexF64}, SplitOkubo{ComplexF64}}}
    return isequal(map(_hashentry, x.data), map(_hashentry, y.data))
end

export AbstractRealOkubo
export Q3
export exact_vector
export gell_mann_matrices
export OKUBO_BASIS
export BASIS_EXACT
export MU
export NU
export MU_EXACT
export NU_EXACT
export to_matrix
export from_matrix
export SplitOkubo
export CompactOkubo
export okubo_norm
export polar
export okubo_coordinates
export is_flexible
export composition_holds
export okubo_identity_holds
export polarized_identity_holds
export is_bilinear_symmetric
export is_symmetric_composition
export is_lie_admissible
export is_noncommutative
export is_nonassociative
export is_nonalternative
export is_power_associative
export is_idempotent
export is_isotropic
export is_zero_divisor_pair





end #module RealOkuboAlgebras