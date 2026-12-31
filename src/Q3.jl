# ==============================================================================
# Q3.jl — Exact scalar field ℚ(i, √3): a + b√3 + i(c + d√3)
# Include this SECOND, right after tuplebackend.jl.
# ==============================================================================

"""
    Q3(a, b, c, d)

Exact number `a + b√3 + i(c + d√3)` with `Rational{Int128}` parts (a bits type).
Supports `+ - * /`, `inv`, `conj`, `real`, `imag`, `isreal`, `==`, and conversion
to `ComplexF64`/`Float64`. Division is exact: it is a field.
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
Base.one(::Type{Q3})  = Q3(1)
Base.zero(::Q3)       = Q3(0)
Base.one(::Q3)        = Q3(1)

@noinline Base.:+(x::Q3, y::Q3) = Q3(x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d)
@noinline Base.:-(x::Q3, y::Q3) = Q3(x.a - y.a, x.b - y.b, x.c - y.c, x.d - y.d)
@noinline Base.:-(x::Q3)        = Q3(-x.a, -x.b, -x.c, -x.d)

@noinline function Base.:*(x::Q3, y::Q3)
    # (p + i q)(r + i s) with p = a+b√3, q = c+d√3; (u+v√3)(w+z√3) = (uw+3vz) + (uz+vw)√3
    m(u, v, w, z) = (u * w + 3 * v * z, u * z + v * w)
    pr = m(x.a, x.b, y.a, y.b)
    qs = m(x.c, x.d, y.c, y.d)
    ps = m(x.a, x.b, y.c, y.d)
    qr = m(x.c, x.d, y.a, y.b)
    return Q3(pr[1] - qs[1], pr[2] - qs[2], ps[1] + qr[1], ps[2] + qr[2])
end

"""
    inv(x::Q3)

Exact inverse in ℚ(i, √3). Write x = p + iq with p, q ∈ ℚ(√3). Then
1/x = (p - iq)/(p² + q²), and p² + q² = u + v√3 is inverted by multiplying by
its √3-conjugate: 1/(u + v√3) = (u - v√3)/(u² - 3v²).
Throws `DivideError` for `x == 0`.
"""
@inline function Base.inv(x::Q3)
    iszero(x) && throw(DivideError())
    u = x.a^2 + 3 * x.b^2 + x.c^2 + 3 * x.d^2
    v = 2 * (x.a * x.b + x.c * x.d)
    den = u^2 - 3 * v^2
    s = Q3(u // den, -v // den, 0, 0)
    return conj(x) * s
end

@inline Base.:/(x::Q3, y::Q3)   = x * inv(y)
@inline Base.conj(x::Q3)        = Q3(x.a, x.b, -x.c, -x.d)
@inline Base.real(x::Q3)        = Q3(x.a, x.b, 0, 0)
@inline Base.imag(x::Q3)        = Q3(x.c, x.d, 0, 0)
@inline Base.isreal(x::Q3)      = iszero(x.c) && iszero(x.d)
@inline Base.:(==)(x::Q3, y::Q3) = x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d
@inline Base.iszero(x::Q3)      = iszero(x.a) && iszero(x.b) && iszero(x.c) && iszero(x.d)


# Integer, rational, and complex valued keys compare hashes to non √3-valued keys
function Base.hash(x::Q3, h::UInt)
    if iszero(x.b) && iszero(x.d)
        return hash(complex(x.a, x.c), h)
    end 
    return hash((x.a, x.b, x.c, x.d), h)
end

Base.:(==)(x::Q3, y::Real) = iszero(x.b) && iszero(x.c) && iszero(x.d) && x.a == y
Base.:(==)(y::Real, x::Q3) = x == y
Base.:(==)(x::Q3, z::Complex) = iszero(x.b) && iszero(x.d) && x.a == real(z) && x.c == imag(z)
Base.:(==)(z::Complex, x::Q3) = x == z

# Julia Base hashes 0.0 and -0.0 differently and isequal treats them as unequal. Q3 will match this behavior for consistency..
_negzero(y) = iszero(y) && signbit(y)
Base.isequal(x::Q3, y::AbstractFloat) = x == y && !_negzero(y)
Base.isequal(y::AbstractFloat, x::Q3) = isequal(x, y)
Base.isequal(x::Q3, z::Complex{<:AbstractFloat}) = x == z && !_negzero(real(z)) && !_negzero(imag(z))
Base.isequal(z::Complex{<:AbstractFloat}, x::Q3) = isequal(x, z)

Base.promote_rule(::Type{Q3}, ::Type{<:Union{Integer,Rational}}) = Q3
Base.convert(::Type{Q3}, x::Union{Integer,Rational}) = Q3(x)
Base.convert(::Type{Q3}, z::Complex{<:Union{Integer,Rational}}) = Q3(z)
Base.convert(::Type{Q3}, x::Q3) = x

Base.ComplexF64(x::Q3) = ComplexF64(Float64(x.a) + Float64(x.b) * sqrt(3.0),
                                    Float64(x.c) + Float64(x.d) * sqrt(3.0))
Base.Float64(x::Q3) = isreal(x) ? Float64(x.a) + Float64(x.b) * sqrt(3.0) :
                                  throw(InexactError(:Float64, Float64, x))
Base.Float32(x::Q3) = Float32(Float64(x))
Base.ComplexF32(x::Q3) = ComplexF32(ComplexF64(x))

Base.abs(x::Q3) = abs(ComplexF64(x))           # only for display / tolerance use
Base.show(io::IO, x::Q3) = print(io, "Q3(", x.a, " + ", x.b, "√3 + i(", x.c, " + ", x.d, "√3))")

"Exact vector of 8 coefficients (each converted to `Q3`)."
exact_vector(v) = Q3.(collect(v))

# ------------------------------------------------------------------------------
# Q3 dispatches for tuplebackend.jl traits
# ------------------------------------------------------------------------------

@inline _small(x::Q3, scale, tol) = iszero(x)
@inline _tscale_ref(::NTuple{9,Q3}) = 0
@inline _tisapprox(A::NTuple{9,Q3}, B::NTuple{9,Q3}; kw...) = (A == B)

_scalar(::Type{Q3}) = Q3
_scal(::Type{Q3}, s::Union{Integer,Rational,Q3}) = Q3(s)

@inline _imag_unit(::Type{Q3})  = Q3(0, 0, 1, 0)
@inline _inv_sqrt3(::Type{Q3})  = Q3(0, 1 // 3, 0, 0)       # √3 / 3
@inline _half(::Type{Q3})       = Q3(1 // 2)
@inline _third(::Type{Q3})      = Q3(1 // 3)
@inline _sixth(::Type{Q3})      = Q3(1 // 6)
@inline _inv_2sqrt3(::Type{Q3}) = Q3(0, 1 // 6, 0, 0)       # √3 / 6 = 1 / (2√3)
@inline _mu(::Type{Q3})         = Q3(1 // 2, 0, 0, 1 // 6)  # 1/2 + i√3/6
@inline _munu(::Type{Q3})       = (Q3(1 // 2, 0, 0, 1 // 6), Q3(1 // 2, 0, 0, -1 // 6))

function _show_coord(x::Q3)
    terms = String[]
    iszero(x.a) || push!(terms, _rat(x.a))
    iszero(x.b) || push!(terms, _coef(x.b, "√3"))
    iszero(x.c) || push!(terms, _coef(x.c, "i"))
    iszero(x.d) || push!(terms, _coef(x.d, "√3i"))
    return isempty(terms) ? "0" : join(terms, " + ")
end
