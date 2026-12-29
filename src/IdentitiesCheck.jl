# ==============================================================================
# IdentitiesCheck.jl — algebraic identity / property tests for both real forms
# Include LAST, after CompactOkubo.jl and SplitOkubo.jl.
# Every predicate dispatches on AbstractRealOkubo, so it works for CompactOkubo
# and SplitOkubo, exactly for Q3 and with tolerances for ComplexF64.
# ==============================================================================

# Comparisons: exact `==` for Q3, approximate for floating point.
@inline _ok_eq(a::Q3, b::Q3, tol) = a == b
@inline _ok_eq(a::Real, b::Real, tol) = _isclose(a, b; atol=tol)
@inline _ok_eq(X::AbstractRealOkubo{Q3}, Y::AbstractRealOkubo{Q3}, tol) = X == Y
@inline _ok_eq(X::AbstractRealOkubo, Y::AbstractRealOkubo, tol) = isapprox(X, Y; atol=tol)

# Is an element zero? Exact for Q3, tolerance relative to a reference scale for floats.
@inline _ok_iszero(X::AbstractRealOkubo{Q3}, tol, scale) = iszero(X)
@inline _ok_iszero(X::AbstractRealOkubo, tol, scale) =
    _small(_tmaxabs(getfield(X, :data)), max(scale, 1.0), tol)
@inline _ok_scale(X::AbstractRealOkubo, Y::AbstractRealOkubo) =
    max(_tscale_ref(getfield(X, :data)), _tscale_ref(getfield(Y, :data)))

# Commutator [x, y] = x*y - y*x
@inline _comm(x::AbstractRealOkubo, y::AbstractRealOkubo) = x * y - y * x

"Check N(x*y) == N(x) N(y) (composition)."
composition_holds(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-8) =
    _ok_eq(okubo_norm(x * y), okubo_norm(x) * okubo_norm(y), tol)

"Check the Okubo identity (x*y)*x == x*(y*x) == N(x) y."
okubo_identity_holds(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-10) =
    _ok_eq((x * y) * x, okubo_norm(x) * y, tol) && _ok_eq(x * (y * x), okubo_norm(x) * y, tol)

"Check the polarized identity (a*b)*c + (c*b)*a == polar(a, c) b."
polarized_identity_holds(a::AbstractRealOkubo, b::AbstractRealOkubo, c::AbstractRealOkubo; tol=1e-10) =
    _ok_eq((a * b) * c + (c * b) * a, polar(a, c) * b, tol)

"Check flexibility x*(y*x) == (x*y)*x."
is_flexible(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-10) =
    _ok_eq(x * (y * x), (x * y) * x, tol)

"Check symmetry of the polar form: polar(x, y) == polar(y, x)."
is_bilinear_symmetric(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-10) =
    _ok_eq(polar(x, y), polar(y, x), tol)

"""
Check that the composition is symmetric: polar(x*y, z) == polar(x, y*z),
together with composition N(x*y) == N(x) N(y) and the Okubo identity.
"""
is_symmetric_composition(x::AbstractRealOkubo, y::AbstractRealOkubo, z::AbstractRealOkubo; tol=1e-10) =
    _ok_eq(polar(x * y, z), polar(x, y * z), tol) &&
    composition_holds(x, y; tol=tol) && okubo_identity_holds(x, y; tol=tol)

"""
Check Lie-admissibility on the triple (x, y, z): the commutator [x, y] = x*y - y*x
satisfies the Jacobi identity [x, [y, z]] + [y, [z, x]] + [z, [x, y]] == 0.
"""
function is_lie_admissible(x::AbstractRealOkubo, y::AbstractRealOkubo, z::AbstractRealOkubo; tol=1e-10)
    J = _comm(x, _comm(y, z)) + _comm(y, _comm(z, x)) + _comm(z, _comm(x, y))
    return _ok_iszero(J, tol, _ok_scale(x, y) * _ok_scale(x, z) * _ok_scale(y, z))
end

"True if x*y != y*x for this pair (a witness of noncommutativity)."
is_noncommutative(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-10) =
    !_ok_eq(x * y, y * x, tol)

"True if (x*y)*z != x*(y*z) for this triple (a witness of nonassociativity)."
is_nonassociative(x::AbstractRealOkubo, y::AbstractRealOkubo, z::AbstractRealOkubo; tol=1e-10) =
    !_ok_eq((x * y) * z, x * (y * z), tol)

"True if a left or right alternative law fails: x*(x*y) != (x*x)*y or (y*x)*x != y*(x*x)."
is_nonalternative(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-10) =
    !_ok_eq(x * (x * y), (x * x) * y, tol) || !_ok_eq((y * x) * x, y * (x * x), tol)

"""
Check power-associativity of the element x: x*x is a real multiple of x
(equivalently x² = ±√N(x) x on the compact form), so all powers of x are
unambiguous.
"""
function is_power_associative(x::AbstractRealOkubo{T}; tol=1e-10) where {T}
    iszero(x) && return true
    c = okubo_coordinates(x)
    d = okubo_coordinates(x * x)
    k = 1
    m = abs(real(c[1]))
    for j in 2:8
        if abs(real(c[j])) > m
            m = abs(real(c[j])); k = j
        end
    end
    r = real(d[k]) / real(c[k])
    for j in 1:8
        _ok_eq(real(d[j]), r * real(c[j]), tol) || return false
    end
    return true
end

"Check x*x == x (and x != 0)."
is_idempotent(x::AbstractRealOkubo; tol=1e-10) = !iszero(x) && _ok_eq(x * x, x, tol)

"Check that x is isotropic: x != 0 but N(x) == 0 (possible only in the split form)."
function is_isotropic(x::AbstractRealOkubo{T}; tol=1e-10) where {T}
    iszero(x) && return false
    n = okubo_norm(x)
    return _norm_is_zero(n, x, tol)
end

"Check that (x, y) is a zero-divisor pair: x != 0, y != 0, and x*y == 0."
function is_zero_divisor_pair(x::AbstractRealOkubo, y::AbstractRealOkubo; tol=1e-10)
    (iszero(x) || iszero(y)) && return false
    return _ok_iszero(x * y, tol, _ok_scale(x, y)^2)
end
