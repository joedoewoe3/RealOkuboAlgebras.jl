# Test script for the reorganized v0.2.2 modules (pure Base + stdlib Test).
using RealOkuboAlgebras, Test, Random

#include("../src/tuplebackend.jl")
#include("../src/Q3.jl")
#include("../src/gell_mann.jl")
#include("../src/CompactOkubo.jl")
#include("../src/SplitOkubo.jl")
#include("../src/IdentitiesCheck.jl")

const rng = Xoshiro(20261221)
# Named functions (not closures) so @allocated measures only the operation itself.
_op_mul(x, y) = x * y
_op_add(x, y) = x + y
_op_sub(x, y) = x - y
_op_neg(x, y) = -x
_op_scale(x, y) = 2 * x
_op_data(x, y) = x.data
_op_ldiv(x, y) = x \ y
_op_norm(x, y) = okubo_norm(x)
_op_coords(x, y) = okubo_coordinates(x)
_op_rdiv(x, y) = y / x
randc() = ntuple(_ -> randn(rng), 8)
randq() = ntuple(_ -> Q3(rand(rng, -9:9) // rand(rng, 1:5), rand(rng, -3:3) // rand(rng, 1:4), 0, 0), 8)

const Ed = ComplexF64[-1 0 0; 0 -1 0; 0 0 2]
basis(A, j) = A(ntuple(k -> k == j ? 1 : 0, 8))
sqrt3q = Q3(0, 1, 0, 0)

@testset "Equal values work as hash keys" begin
    function check_keys(a, b)
        @test isequal(a, b)
        @test hash(a) == hash(b)
        @test hash(a, UInt(42)) == hash(b, UInt(42))
        # Avoid converting the keys to a common type before testing them.
        @test length(unique(Any[a, b])) == 1
        @test length(Set(Any[a, b])) == 1
        @test get(Dict{Any,Int}(a => 1), b, 0) == 1
        @test get(Dict{Any,Int}(b => 1), a, 0) == 1
    end

    for r in (0, 1, -5, 1//2, -3//7)
        check_keys(Q3(r), r)
    end
    check_keys(Q3(0, 1, 2, 3), Q3(0, 1, 0, 0) + Q3(0, 0, 2, 3))
    for T in (CompactOkubo, SplitOkubo)
        x = T{Q3}(1, 0, 0, 0, 0, 0, 0, 0)
        check_keys(x, T(Matrix(x)))
        check_keys(okubo_norm(x), okubo_norm(x))
        z = zero(T{ComplexF64})
        check_keys(z, -z)
        y = T{ComplexF64}(1, 0, 0, 0, 0, 0, 0, 0)
        check_keys(y, -(z - y))
    end
end
@testset "isequal/hash contract across types" begin
    # Q3 against plain Julia numbers: equal values must hash the same, both directions.
    plain = Any[0, 1, -2, 1//2, -3//4, 0.0, -0.0, 0.5, -0.75, 1.0, 1 + 2im, 0.5 - 0.75im,
                complex(0.0, -0.0), complex(-0.0, 1.0), sqrt(3.0)]
    qs = [Q3(a, 0, c, 0) for a in (0, 1, -2, 1//2, -3//4) for c in (0, 2, -3//4)]
    append!(qs, [Q3(0, 1, 0, 0), Q3(1, 1, 1, 1)])
    for q in qs, k in plain
        @test isequal(q, k) == isequal(k, q)
        isequal(q, k) && @test hash(q) == hash(k)
        @test length(Set(Any[q, k])) == (isequal(q, k) ? 1 : 2)
    end
    # Spot checks: the cases the grid is built around.
    @test isequal(Q3(1), 1.0) && isequal(Q3(1, 0, 2, 0), 1 + 2im)
    @test Q3(0) == -0.0 && isequal(Q3(0), 0.0) && !isequal(Q3(0), -0.0)
    @test !isequal(Q3(0, 1, 0, 0), sqrt(3.0))    # √3 is exact, the float is not

    for T in (CompactOkubo, SplitOkubo)
        # NaN: never ==, but isequal to itself and one Set entry.
        ZZ = T{ComplexF64}([NaN for _ in 1:8])
        @test ZZ != ZZ
        @test isequal(ZZ, ZZ) && hash(ZZ) == hash(ZZ)
        @test length(Set([ZZ, ZZ])) == 1

        # Signed zeros: an element doesn't depend on the sign of a zero entry.
        z = zero(T{ComplexF64})
        @test isequal(z, -z) && hash(z) == hash(-z)

        # Different scalar types are different elements.
        @test !isequal(T{Q3}(1, 2, 3, 4, 5, 6, 7, 8), T{ComplexF64}(1, 2, 3, 4, 5, 6, 7, 8))

        # Random exact elements: isequal implies equal hashes; copies collapse in a Set.
        for _ in 1:200
            c = rand(-3:3, 8)
            X = T{Q3}(c...); Y = T{Q3}(copy(c)...)
            @test isequal(X, Y) && hash(X) == hash(Y)
            @test length(Set([X, Y])) == 1
        end
    end
    @test !isequal(CompactOkubo{Q3}(1, 0, 0, 0, 0, 0, 0, 0), SplitOkubo{Q3}(1, 0, 0, 0, 0, 0, 0, 0))
end


# ---------------------------------------------------------------- bits & backend
@testset "bits types and backend" begin
    @test isbitstype(Q3)
    @test isbitstype(CompactOkubo{Q3})
    @test isbitstype(CompactOkubo{ComplexF64})
    @test isbitstype(SplitOkubo{Q3})
    @test isbitstype(SplitOkubo{ComplexF64})
    @test CompactOkubo{Q3} <: AbstractRealOkubo{Q3}
    @test SplitOkubo{ComplexF64} <: AbstractRealOkubo{ComplexF64}

    # split coordinate helpers: exact round trip in Q3, ~1 ulp in ComplexF64
    for _ in 1:20
        c = randq()
        t = RealOkuboAlgebras._split_gell_mann_tuple(Q3, c)
        @test RealOkuboAlgebras._split_gell_mann_coords_tuple(t) == c
        @test t == RealOkuboAlgebras._gell_mann_tuple(Q3, c[1], c[2], c[3], Q3(0,0,1,0)*c[4], Q3(0,0,1,0)*c[5],
                                   Q3(0,0,1,0)*c[6], Q3(0,0,1,0)*c[7], c[8])
        RealOkuboAlgebras._check_traceless_J_hermitian(t, 1e-10)
        @test RealOkuboAlgebras._split_gell_mann_tuple(Q3, collect(c)) == t
        @test RealOkuboAlgebras._split_gell_mann_tuple(Q3, c) == t
        cf = randc()
        tf = RealOkuboAlgebras._split_gell_mann_tuple(ComplexF64, cf)
        @test all(isapprox.(RealOkuboAlgebras._split_gell_mann_coords_tuple(tf), cf; atol=1e-14))
        @test all(isapprox.(RealOkuboAlgebras._split_gell_mann_coords_tuple(RealOkuboAlgebras._split_gell_mann_tuple(ComplexF64, collect(cf))), cf; atol=1e-14))
        cq = randq()
        @test RealOkuboAlgebras._gell_mann_coords_tuple(RealOkuboAlgebras._gell_mann_tuple(Q3, cq)) == cq
    end
    c = randq()
    alloc_split_rt(c) = @allocated RealOkuboAlgebras._split_gell_mann_coords_tuple(
                        RealOkuboAlgebras._split_gell_mann_tuple(Q3, c))
alloc_split_rt(c); @test alloc_split_rt(c) == 0
end

# ---------------------------------------------------------------- allocations
function _measure_alloc(f, x, y)
    f(x, y); f(x, y)
    return @allocated f(x, y)
end
@testset "zero allocations" begin
    for A in (CompactOkubo, SplitOkubo), coords in (randq, randc)
        x = A(coords()); y = A(coords())
        ops = ("*" => _op_mul, "+" => _op_add, "-" => _op_sub,
               "unary -" => _op_neg, "okubo_norm" => _op_norm,
               "polar" => polar, "okubo_coordinates" => _op_coords,
               "scalar *" => _op_scale, "x.data" => _op_data,
                "\\" => _op_ldiv, "/" => _op_rdiv)
        for (name, f) in ops
            a = _measure_alloc(f, x, y)
            println(rpad(string(typeof(x)), 28), " ", rpad(name, 18), " allocated = ", a)
            @test a == 0
        end
    end
end

# ---------------------------------------------------------------- shared checks
function common_algebra_tests(A, coords; exact)
    x = A(coords()); y = A(coords()); z = A(coords())
    @test x + y == y + x
    @test (x + y) - y == x || (!exact && isapprox((x + y) - y, x))
    @test x + (-x) == zero(x)
    @test iszero(zero(A{typeof(x.data[1])}))
    @test 2 * x == x + x
    @test x * 2 == 2 * x
    @test (x / 2) * 2 == x || (!exact && isapprox((x / 2) * 2, x))
    @test eltype(x) == typeof(x.data[1])
    @test eltype(typeof(x)) == typeof(x.data[1])
    @test Matrix(x) == x.matrix
    @test size(x.matrix) == (3, 3)
    @test x.matrix == transpose(conj.(x.matrix)) || A === SplitOkubo
    @test A(x.matrix) == x
    @test A(collect(okubo_coordinates(x))) == x || (!exact && isapprox(A(collect(okubo_coordinates(x))), x))
    @test A(okubo_coordinates(x)) == x || (!exact && isapprox(A(okubo_coordinates(x)), x))
    @test occursin(string(nameof(A)), sprint(show, x))
    @test_throws ArgumentError inv(x)
    @test_throws ArgumentError x^2
    @test_throws ArgumentError (im * x)
    # polar equals the polarized definition of the norm
    for _ in 1:10
        u = A(coords()); v = A(coords())
        p = okubo_norm(u + v) - okubo_norm(u) - okubo_norm(v)
        @test exact ? polar(u, v) == p : isapprox(polar(u, v), p; atol=1e-12)
        @test exact ? polar(u, v) == polar(v, u) : isapprox(polar(u, v), polar(v, u))
    end
    # identities
    for _ in 1:10
        u = A(coords()); v = A(coords()); w = A(coords())
        @test composition_holds(u, v)
        @test okubo_identity_holds(u, v)
        @test polarized_identity_holds(u, v, w)
        @test is_flexible(u, v)
        @test is_bilinear_symmetric(u, v)
        @test is_symmetric_composition(u, v, w)
        @test is_lie_admissible(u, v, w)
    end
    @test is_noncommutative(x, y)
    @test is_nonassociative(x, y, z)
    @test is_nonalternative(x, y)
    @test !is_idempotent(zero(x))
    @test !is_isotropic(zero(x))
    @test !is_zero_divisor_pair(zero(x), y)
    # conversions
    xq = A(randq())
    @test A{ComplexF64}(xq) isa A{ComplexF64}
    @test convert(A{ComplexF64}, xq) == A{ComplexF64}(xq)
    @test promote_type(A{Q3}, A{ComplexF64}) == A{ComplexF64}
end

# ---------------------------------------------------------------- CompactOkubo
for (label, coords, exact) in (("Q3", randq, true), ("ComplexF64", randc, false))
    @testset "CompactOkubo{$label}" begin
        A = CompactOkubo
        common_algebra_tests(A, coords; exact)
        x = A(coords())
        @test typeof(x) == (exact ? CompactOkubo{Q3} : CompactOkubo{ComplexF64})
        @test typeof(CompactOkubo(coords())) == typeof(x)
        @test CompactOkubo(collect(coords())) isa CompactOkubo
        # constructor inference
        @test CompactOkubo(1, 0, 0, 0, 0, 0, 0, 0) isa CompactOkubo{ComplexF64}
        @test CompactOkubo(Q3(1), 0, 0, 0, 0, 0, 0, 0) isa CompactOkubo{Q3}
        @test CompactOkubo((1, 0, 0, 0, 0, 0, 0, 0)) isa CompactOkubo{ComplexF64}
        # validation errors
        @test_throws ArgumentError CompactOkubo(ComplexF64[1 0 0; 0 1 0; 0 0 1])          # trace 3
        @test_throws ArgumentError CompactOkubo(ComplexF64[0 1 0; 0 0 0; 0 0 0])          # not Hermitian
        @test_throws ArgumentError CompactOkubo(ComplexF64[im 0 0; 0 -im 0; 0 0 0])       # imaginary diagonal
        @test_throws DimensionMismatch CompactOkubo(zeros(ComplexF64, 2, 2))
        @test_throws DimensionMismatch CompactOkubo(zeros(8 + 1))
        @test_throws ArgumentError CompactOkubo{Float64}(zeros(3, 3))
        # basis norms +1/3
        for j in 1:8
            n = okubo_norm(basis(A{exact ? Q3 : ComplexF64}, j))
            @test exact ? n == Q3(1//3) : isapprox(n, 1/3)
        end
        # division
        u = A(coords()); v = A(coords())
        @test u * (u \ v) == v || (!exact && isapprox(u * (u \ v), v))
        @test (v / u) * u == v || (!exact && isapprox((v / u) * u, v))
        @test_throws DivideError zero(u) \ v
        @test_throws DivideError v / zero(u)
        # idempotent E = -√3 λ8 = diag(-1, -1, 2)
        E = exact ? CompactOkubo{Q3}(0, 0, 0, 0, 0, 0, 0, -sqrt3q) :
                    CompactOkubo(0, 0, 0, 0, 0, 0, 0, -sqrt(3))
        @test is_idempotent(E)
        @test is_power_associative(E)
        @test exact ? okubo_norm(E) == Q3(1) : isapprox(okubo_norm(E), 1)
        @test ComplexF64.(E.matrix) == Ed
        @test is_power_associative(basis(typeof(E), 8))
        @test !is_power_associative(x)
        @test !is_isotropic(x)
        @test !is_zero_divisor_pair(u, v)
    end
end

# ---------------------------------------------------------------- SplitOkubo
for (label, coords, exact) in (("Q3", randq, true), ("ComplexF64", randc, false))
    @testset "SplitOkubo{$label}" begin
        A = SplitOkubo
        T = exact ? Q3 : ComplexF64
        common_algebra_tests(A, coords; exact)
        x = A(coords())
        @test typeof(x) == A{T}
        @test SplitOkubo(1, 0, 0, 0, 0, 0, 0, 0) isa SplitOkubo{ComplexF64}
        @test SplitOkubo(Q3(1), 0, 0, 0, 0, 0, 0, 0) isa SplitOkubo{Q3}
        # X† == J X J
        M = x.matrix
        JMJ = [M[1,1] M[1,2] -M[1,3]; M[2,1] M[2,2] -M[2,3]; -M[3,1] -M[3,2] M[3,3]]
        @test exact ? transpose(conj.(M)) == JMJ : isapprox(transpose(conj.(M)), JMJ)
        # validation errors
        @test_throws ArgumentError SplitOkubo(ComplexF64[1 0 0; 0 1 0; 0 0 1])           # trace 3
        H = ComplexF64[0 0 1; 0 0 0; 1 0 0]                                              # λ4: Hermitian, not J-Hermitian
        @test_throws ArgumentError SplitOkubo(H)
        @test_throws ArgumentError CompactOkubo(basis(SplitOkubo{ComplexF64}, 4).matrix) # and iλ4 is not Hermitian
        @test_throws ArgumentError SplitOkubo(ComplexF64[im 0 0; 0 -im 0; 0 0 0])
        @test_throws ArgumentError SplitOkubo(ComplexF64[0 1 0; 0 0 0; 0 0 0])
        @test_throws DimensionMismatch SplitOkubo(zeros(ComplexF64, 4, 4))
        err = try; SplitOkubo(H); catch e; e; end
        @test occursin("J-Hermitian", err.msg)
        # signature (4, 4)
        for j in 1:8
            n = okubo_norm(basis(A{T}, j))
            want = j in (4, 5, 6, 7) ? -1//3 : 1//3
            @test exact ? n == Q3(want) : isapprox(n, Float64(want))
        end
        # isotropic elements and zero divisors (exact in Q3; same numbers as floats)
        e(k, v) = T <: Q3 ? Q3(v) : ComplexF64(v)
        s3 = exact ? sqrt3q : ComplexF64(sqrt(3))
        iso_x = A{T}(1, 0, 0, 1, 0, 0, 0, 0)
        iso_y = A{T}(e(1, -1//2), s3 / 2, 0, 1, 0, 0, 0, 0)
        iso_y2 = A{T}(e(1, -1//2), -s3 / 2, 0, 1, 0, 0, 0, 0)
        @test is_isotropic(iso_x)
        @test is_isotropic(iso_y)
        @test !iszero(iso_x)
        @test is_zero_divisor_pair(iso_y, iso_x)          # iso_y * iso_x == 0
        @test iszero(iso_y * iso_x) || (!exact && isapprox(iso_y * iso_x, zero(iso_x)))
        @test is_zero_divisor_pair(iso_x, iso_y2)         # iso_x * iso_y2 == 0
        @test !is_zero_divisor_pair(iso_x, iso_y)
        println("zero-divisor pair (", label, "): ", iso_y, " * ", iso_x, " = ", iso_y * iso_x)
        # division: works for N(a) > 0 and N(a) < 0
        pos = basis(A{T}, 1); neg = basis(A{T}, 4); v = A(coords())
        @test Float64(okubo_norm(pos)) > 0 && Float64(okubo_norm(neg)) < 0
        for a in (pos, neg, A(coords()))
            @test a * (a \ v) == v || (!exact && isapprox(a * (a \ v), v; atol=1e-12))
            @test (v / a) * a == v || (!exact && isapprox((v / a) * a, v; atol=1e-12))
        end
        @test_throws DivideError zero(v) \ v
        @test_throws DivideError v / zero(v)
        @test_throws DivideError iso_x \ v
        @test_throws DivideError v / iso_x
        @test_throws DivideError iso_y \ v
        # idempotent E = -√3 λ8 also lives in the split form
        E = A{T}(0, 0, 0, 0, 0, 0, 0, exact ? -sqrt3q : -sqrt(3))
        @test is_idempotent(E)
        @test is_power_associative(E)
        @test ComplexF64.(E.matrix) == Ed
        @test !is_power_associative(x)
        # the same product formula as the compact form on the shared diagonal part
        Ec = exact ? CompactOkubo{Q3}(0, 0, 0, 0, 0, 0, 0, -sqrt3q) : CompactOkubo(0, 0, 0, 0, 0, 0, 0, -sqrt(3))
        @test E.matrix == Ec.matrix
        @test (E * E).matrix == (Ec * Ec).matrix || !exact && isapprox((E * E).matrix, (Ec * Ec).matrix)
    end
end

# mixed scalar types are not silently mixed
@testset "mixed scalar types" begin
    @test_throws MethodError CompactOkubo{Q3}(1, 0, 0, 0, 0, 0, 0, 0) * CompactOkubo(1.0, 0, 0, 0, 0, 0, 0, 0)
end

println("done")
