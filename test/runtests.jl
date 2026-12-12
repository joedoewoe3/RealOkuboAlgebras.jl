# Tests for RealOkuboAlgebras.  Run via:  julia --project=... -e 'using Pkg; Pkg.test()'
using RealOkuboAlgebras, Test, Random


# Default trial counts (the original script also accepted these as CLI args).
const NF = 10_000   # floating-point trials
const NE = 300      # exact ℚ(i,√3) trials
rng = MersenneTwister(20261023)

randx() = randn(rng, 8)
# exact random element: rational coefficients, some with a √3 part
randq() = [Q3(rand(rng, -9:9) // rand(rng, 1:5), rand(rng, 0:1) * rand(rng, -3:3) // rand(rng, 1:4), 0, 0) for _ in 1:8]
mx(v) = maximum(abs, v)

# ----------------------------------------------------------------------------
# Pure-Base stand-ins for the LinearAlgebra symbols the original tests used.
# (adjoint `A'` and matrix multiply `A * B` are already in Base.)
# ----------------------------------------------------------------------------
_tr(A::AbstractMatrix) = sum(A[i, i] for i in axes(A, 1))

function _eye(::Type{T}, n::Integer) where {T}
    Id = zeros(T, n, n)
    @inbounds for i in 1:n
        Id[i, i] = one(T)
    end
    return Id
end

_dot(u, v) = sum(conj(a) * b for (a, b) in zip(u, v))
_euclid(v) = sqrt(sum(abs2, v))

"""3×3 determinant.  Replaces `LinearAlgebra.det` for the SU(3) lift."""
function _det3(A)
    a11, a12, a13 = A[1, 1], A[1, 2], A[1, 3]
    a21, a22, a23 = A[2, 1], A[2, 2], A[2, 3]
    a31, a32, a33 = A[3, 1], A[3, 2], A[3, 3]
    return a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)
end

"""Square unitary factor Q via modified Gram–Schmidt.  Replaces `qr(A).Q * I(n)`."""
function _qr_Q(A::AbstractMatrix)
    n = size(A, 1)
    Q = Matrix{eltype(A)}(undef, n, n)
    for j in 1:n
        v = A[:, j]
        for i in 1:j-1
            qi = view(Q, :, i)
            v = v .- _dot(qi, v) .* qi
        end
        Q[:, j] = v ./ _euclid(v)
    end
    return Q
end

"""Solve the square system `A * x = b` by Gaussian elimination with partial pivoting."""
function _solve(A::AbstractMatrix, b::AbstractVector)
    n = length(b)
    size(A) == (n, n) || throw(DimensionMismatch("A must be $n × $n"))
    M = hcat(float.(A), float.(b))
    @inbounds for k in 1:n
        p, amax = k, abs(M[k, k])
        for i in k+1:n
            if abs(M[i, k]) > amax
                amax = abs(M[i, k]); p = i
            end
        end
        if p != k
            for j in k:n+1
                M[k, j], M[p, j] = M[p, j], M[k, j]
            end
        end
        piv = M[k, k]
        for i in k+1:n
            f = M[i, k] / piv
            for j in k:n+1
                M[i, j] -= f * M[k, j]
            end
        end
    end
    x = similar(b, float(eltype(b)))
    @inbounds for i in n:-1:1
        s = M[i, n+1]
        for j in i+1:n
            s -= M[i, j] * x[j]
        end
        x[i] = s / M[i, i]
    end
    return x
end

"""Least-squares solve via the normal equations.  Replaces `A \\ b` for tall A."""
_lstsq(A, b) = _solve(A' * A, A' * b)

@testset "Okubo algebra" begin
    # ---------------- what okubo.py itself checks -----------------
    @testset "Python demo checks" begin
        @test RealOkuboAlgebras.MU ≈ 0.5 + 0.28867513459481287im
        @test all((okubo_norm(Float64.(1:8 .== i))) ≈ (1/3) for i in 1:8)
        x = [1, 0, 0, 0, 0, 0, 0, 0]; y = [0, 1, 0, 0, 0, 0, 0, 0]
        @test multiply(x, y) ≈ [0, 0, -1/sqrt(3), 0, 0, 0, 0, 0]
        @test composition_holds(x, y)
        @test is_flexible(x, y)
        @test all(_tr(B * C) ≈ 2 * (i == j) for (i, B) in enumerate(OKUBO_BASIS), (j, C) in enumerate(OKUBO_BASIS))
    end

    # ---------------- floating point, NF random pairs -----------------
    @testset "Float64 random ($NF pairs)" begin
        e_comp = e_flex = e_ok1 = e_ok2 = e_herm = e_tr = 0.0; nfalse = 0
        I3 = _eye(ComplexF64, 3)
        for _ in 1:NF
            x, y = randx(), randx()
            xy = multiply(x, y); yx = multiply(y, x)
            nx = okubo_norm(x)
            e_comp = max(e_comp, abs(okubo_norm(xy) - nx * okubo_norm(y)) / (nx * okubo_norm(y)))
            a = multiply(xy, x); b = multiply(x, yx)
            e_flex = max(e_flex, mx(a - b) / (nx * mx(y)))
            e_ok1 = max(e_ok1, mx(a - nx * y) / (nx * mx(y)))
            e_ok2 = max(e_ok2, mx(b - nx * y) / (nx * mx(y)))
            # raw product matrix is Hermitian and traceless (so from_matrix loses nothing)
            X, Y = to_matrix(x), to_matrix(y)
            P = RealOkuboAlgebras.MU * X * Y + RealOkuboAlgebras.NU * Y * X - _tr(X * Y) / 3 * I3
            e_herm = max(e_herm, mx(P - P') / mx(P)); e_tr = max(e_tr, abs(_tr(P)) / mx(P))
            nfalse += !composition_holds(x, y) + !is_flexible(x, y)
        end
        println("Float64, $NF random pairs (relative errors):")
        println("  max |N(xy)-N(x)N(y)|/(N(x)N(y))      = ", e_comp)
        println("  max |(xy)x - x(yx)| / (N(x)|y|)      = ", e_flex)
        println("  max |(xy)x - N(x)y| / (N(x)|y|)      = ", e_ok1)
        println("  max |x(yx) - N(x)y| / (N(x)|y|)      = ", e_ok2)
        println("  max anti-Hermitian part / trace of raw product = ", e_herm, " / ", e_tr)
        println("  composition_holds/is_flexible returned false: ", nfalse, " times")
        @test max(e_comp, e_flex, e_ok1, e_ok2, e_herm, e_tr) < 1e-12
        @test nfalse == 0
    end

    # ---------------- exact arithmetic in ℚ(i,√3) -----------------
    @testset "Exact ℚ(i,√3) ($NE pairs)" begin
        fails = Dict(:comp => 0, :flex => 0, :okubo => 0, :real => 0)
        for _ in 1:NE
            x, y = randq(), randq()
            xy = multiply(x, y); yx = multiply(y, x); nx = okubo_norm(x)
            fails[:comp] += okubo_norm(xy) != nx * okubo_norm(y)
            a = multiply(xy, x); b = multiply(x, yx)
            fails[:flex] += a != b
            fails[:okubo] += (a != nx .* y) + (b != nx .* y)
            fails[:real] += any(z -> !iszero(z.c) || !iszero(z.d), xy)   # product stays real
        end
        println("Exact, $NE random pairs: identity failures = ", fails, "  (0 = holds exactly)")
        @test all(==(0), values(fails))
        # exact demo product: λ1*λ2 = -(√3/3) λ3
        @test multiply(exact_vector([1,0,0,0,0,0,0,0]), exact_vector([0,1,0,0,0,0,0,0]))[3] == Q3(0, -1//3, 0, 0)
        @test all(okubo_norm(exact_vector(1:8 .== i)) == Q3(1//3) for i in 1:8)
    end

    # ---------------- no identity element -----------------
    @testset "No identity element" begin
        T = basis_multiplication_table()           # T[i,j,k]: e_i*e_j = Σ_k T[i,j,k] e_k
        # left identity e:  Σ_i e_i T[i,j,k] = δ_jk  (64 equations, 8 unknowns)
        A_left = reshape(permutedims(T, (2, 3, 1)), 64, 8); b = vec(_eye(Float64, 8))
        A_right = reshape(permutedims(T, (1, 3, 2)), 64, 8)   # Σ_j e_j T[i,j,k] = δ_ik
        rl = _lstsq(A_left, b); rr = _lstsq(A_right, b)
        resl = _euclid(A_left * rl - b); resr = _euclid(A_right * rr - b)
        println("Least-squares residual for a left identity  = ", resl)
        println("Least-squares residual for a right identity = ", resr, "  (√8 = ", sqrt(8), ")")
        @test resl > 1 && resr > 1
    end

    # ---------------- further structure -----------------
    @testset "Other properties" begin
        e_lie = e_alt = e_ass = e_com = e_aut = e_pol = 0.0; minN = Inf
        for _ in 1:2000
            x, y, z = randx(), randx(), randx()
            br(a, b) = multiply(a, b) - multiply(b, a)
            e_lie = max(e_lie, mx(br(br(x, y), z) + br(br(y, z), x) + br(br(z, x), y)))      # Lie-admissible
            e_alt = max(e_alt, mx(multiply(multiply(x, x), y) - multiply(x, multiply(x, y)))) # NOT alternative
            e_ass = max(e_ass, mx(multiply(multiply(x, y), z) - multiply(x, multiply(y, z)))) # NOT associative
            e_com = max(e_com, mx(multiply(x, y) - multiply(y, x)))                            # NOT commutative
            e_pol = max(e_pol, abs(polar(x, y) - real(_tr(to_matrix(x) * to_matrix(y))) / 3))
            minN = min(minN, okubo_norm(x) / real(_dot(x, x)))
            # PSU(3) = SU(3)/ℤ₃ automorphism: X ↦ U X U† for U ∈ SU(3)
            # (the center ℤ₃ acts trivially by conjugation, so this is a PSU(3) action)
            Q = _qr_Q(randn(rng, ComplexF64, 3, 3)); U = Q / _det3(Q)^(1/3)
            g(v) = from_matrix(U * to_matrix(v) * U')
            e_aut = max(e_aut, mx(g(multiply(x, y)) - multiply(g(x), g(y))))
        end
        println("Jacobi residual of commutator (Lie-admissible, want ~0): ", e_lie)
        println("PSU(3) conjugation automorphism residual (want ~0):      ", e_aut)
        println("polar form vs Tr(XY)/3 residual (want ~0):                ", e_pol)
        println("min N(x)/|x|² over samples (positive definite; exact = 1/3): ", minN)
        println("max |(xx)y - x(xy)| (non-alternative, want ≫0): ", e_alt)
        println("max |(xy)z - x(yz)| (non-associative, want ≫0): ", e_ass)
        println("max |xy - yx|       (non-commutative, want ≫0): ", e_com)
        @test e_lie < 1e-10 && e_aut < 1e-10 && e_pol < 1e-10
        @test minN ≈ 1/3
        @test e_alt > 0.1 && e_ass > 0.1 && e_com > 0.1
    end
    @testset "Float32 conversions of Q3" begin
        @test Float32(Q3(1//3)) isa Float32
        @test Float32(Q3(1//3)) == Float32(1/3)
        @test ComplexF32(Q3(1, 0, 2, 0)) isa ComplexF32
        @test_throws InexactError Float32(Q3(0, 0, 1, 0))
    end
end

# ----------------------------------------------------------------------------
# Q3 division and the CompactOkubo{T} element type
# ----------------------------------------------------------------------------
@testset "Q3 division" begin
    randq3() = Q3(rand(rng, -9:9) // rand(rng, 1:5), rand(rng, -9:9) // rand(rng, 1:5),
                  rand(rng, -9:9) // rand(rng, 1:5), rand(rng, -9:9) // rand(rng, 1:5))
    @test inv(Q3(0, 1, 0, 0)) == Q3(0, 1//3, 0, 0)                # 1/√3 = √3/3
    @test inv(Q3(0, 0, 1, 0)) == Q3(0, 0, -1, 0)                  # 1/i = -i
    @test inv(Q3(2)) == Q3(1//2)
    @test Q3(1) / Q3(1, 1, 0, 0) == Q3(-1//2, 1//2, 0, 0)         # 1/(1+√3) = (√3-1)/2
    @test Q3(3) / 2 == Q3(3//2) && 2 / Q3(0, 1, 0, 0) == Q3(0, 2//3, 0, 0)   # Int/Rational mix
    @test Q3(1//2) + 1 == Q3(3//2) && Q3(2) == 2
    @test_throws DivideError inv(Q3(0))
    @test_throws DivideError Q3(1) / Q3(0)
    bad = 0
    for _ in 1:NE
        x, y = randq3(), randq3()
        iszero(x) && continue
        bad += (x * inv(x) != Q3(1)) + (inv(x) * x != Q3(1)) + ((y / x) * x != y) + (inv(inv(x)) != x)
    end
    @test bad == 0                    # exact: field identities for NE random elements
end

@testset "CompactOkubo" begin
    E(v) = CompactOkubo(exact_vector(v))
    F(v) = CompactOkubo(Float64.(v))
    # approximate comparison for floats, using the package's own ≈ on CompactOkubo
    @testset "Construction and display" begin
        X = E([1, 2, 0, 0, 0, 0, 0, 3])
        @test X isa CompactOkubo{Q3}
        @test F(1:8) isa CompactOkubo{ComplexF64}
        @test okubo_coordinates(X) == exact_vector([1, 2, 0, 0, 0, 0, 0, 3])
        @test CompactOkubo{Q3}([1, 2, 0, 0, 0, 0, 0, 3]) == X           # Int coordinates accepted
        @test okubo_coordinates(F(1:8)) ≈ 1:8
        @test CompactOkubo(X.matrix) == X                               # round trip through the matrix
        @test CompactOkubo{ComplexF64}(X) ≈ F([1, 2, 0, 0, 0, 0, 0, 3])
        @test string(typeof(X)) == "CompactOkubo{Q3}"
        @test sprint(show, X) == "CompactOkubo{Q3}([1, 2, 0, 0, 0, 0, 0, 3])"
        @test sprint(show, E(1:8 .== 8)) == "CompactOkubo{Q3}([0, 0, 0, 0, 0, 0, 0, 1])"
        @test occursin("CompactOkubo{ComplexF64}", sprint(show, F(1:8)))
        # validation: traceless and Hermitian
        @test_throws ArgumentError CompactOkubo(Q3.([1 0 0; 0 0 0; 0 0 0]))                 # trace 1
        @test_throws ArgumentError CompactOkubo(Q3.([0 1 0; 0 0 0; 0 0 0]))                 # not Hermitian
        @test_throws ArgumentError CompactOkubo(Q3.([0 Q3(0,0,1,0) 0; Q3(0,0,1,0) 0 0; 0 0 0]))  # i vs conj(i)
        @test_throws ArgumentError CompactOkubo([1.0 0 0; 0 0 0; 0 0 0])                     # float trace 1
        @test_throws ArgumentError CompactOkubo([0 1.0im 0; 1.0im 0 0; 0 0 0])               # float not Hermitian
        @test CompactOkubo([1.0 0 0; 0 -1.0 0; 0 0 0]) isa CompactOkubo{ComplexF64}
        @test CompactOkubo([0 1+1im 0; 1-1im 0 0; 0 0 0]) isa CompactOkubo{ComplexF64}
        @test_throws DimensionMismatch CompactOkubo(zeros(2, 2))
        @test_throws DimensionMismatch CompactOkubo(zeros(7))
        @test_throws ArgumentError CompactOkubo{Float64}(zeros(3, 3))
    end

    @testset "Product agrees with multiply on vectors" begin
        for _ in 1:50
            x, y = randq(), randq()
            @test okubo_coordinates(CompactOkubo(x) * CompactOkubo(y)) == multiply(x, y)
            @test okubo_norm(CompactOkubo(x)) == okubo_norm(x)
            xf, yf = randx(), randx()
            @test okubo_coordinates(F(xf) * F(yf)) ≈ multiply(xf, yf)
            @test okubo_norm(F(xf)) ≈ okubo_norm(xf)
        end
        # λ1 * λ2 = -(√3/3) λ3, exactly
        @test E(1:8 .== 1) * E(1:8 .== 2) == CompactOkubo(exact_vector([0, 0, 0, 0, 0, 0, 0, 0])) + (-Q3(0, 1//3, 0, 0)) * E(1:8 .== 3)
        @test okubo_norm(E(1:8 .== 1)) == Q3(1//3)
        @test okubo_norm(E(1:8 .== 1)) isa Q3
        @test okubo_norm(F(1:8 .== 1)) ≈ 1/3
    end

    @testset "Exact identities ($NE random triples)" begin
        fails = Dict(:okubo_l => 0, :okubo_r => 0, :flex => 0, :comp => 0, :ldiv => 0, :rdiv => 0,
                     :ldiv_formula => 0, :rdiv_formula => 0, :bilinear => 0)
        for _ in 1:NE
            a, b, c = E(randq()), E(randq()), E(randq())
            iszero(a) && continue
            n = okubo_norm(a)
            fails[:okubo_l] += (a * b) * a != n * b                    # (x*y)*x = N(x) y
            fails[:okubo_r] += a * (b * a) != n * b                    # x*(y*x) = N(x) y
            fails[:flex]    += (a * b) * a != a * (b * a)
            fails[:comp]    += okubo_norm(a * b) != n * okubo_norm(b)
            fails[:ldiv]    += a * (a \ b) != b                        # a*x = b  =>  x = a \ b
            fails[:rdiv]    += (b / a) * a != b                        # x*a = b  =>  x = b / a
            fails[:ldiv_formula] += a \ b != (b * a) / n
            fails[:rdiv_formula] += b / a != (a * b) / n
            fails[:bilinear] += a * (b + 2 * c) != a * b + 2 * (a * c)
        end
        println("CompactOkubo{Q3}, $NE random triples: failures = ", fails, "  (0 = holds exactly)")
        @test all(==(0), values(fails))
    end

    @testset "Float64 identities ($(NF ÷ 10) random pairs)" begin
        bad = 0
        for _ in 1:NF÷10
            a, b = F(randx()), F(randx())
            n = okubo_norm(a)
            bad += !((a * b) * a ≈ n * b) + !(a * (b * a) ≈ n * b) + !(okubo_norm(a * b) ≈ n * okubo_norm(b)) +
                   !(a * (a \ b) ≈ b) + !((b / a) * a ≈ b)
        end
        @test bad == 0
    end

    @testset "Division edge cases" begin
        a, b = E([1, 0, 0, 0, 0, 0, 0, 1]), E([0, 2, 1, 0, 0, 0, 0, 0])
        @test a \ b isa CompactOkubo{Q3}
        @test a \ b != b / a            # the two divisions differ: the algebra is not commutative
        z = zero(a)
        @test iszero(z) && z == zero(CompactOkubo{Q3}) && z == a - a
        @test a \ z == z && z / a == z   # 0 is the only solution of a*x = 0
        @test_throws DivideError z \ a   # zero has norm 0, so it cannot divide
        @test_throws DivideError a / z
        @test_throws DivideError zero(F(1:8)) \ F(1:8)
        @test_throws DivideError F(1:8) / zero(F(1:8))
    end

    @testset "Scalars and vector-space operations" begin
        a, b = E([1, 2, 0, 0, 0, 0, 0, 3]), E([0, 1, 5, 0, 1, 0, 0, 1])
        @test okubo_coordinates(a + b) == exact_vector([1, 3, 5, 0, 1, 0, 0, 4])
        @test okubo_coordinates(a - b) == exact_vector([1, 1, -5, 0, -1, 0, 0, 2])
        @test -a == (-1) * a && a * 2 == 2 * a == a + a
        @test (3 * a) / 3 == a && a / 2 == (1//2) * a
        @test Q3(0, 1, 0, 0) * a / Q3(0, 1, 0, 0) == a             # scaling by √3 and back, exactly
        @test okubo_norm(2 * a) == 4 * okubo_norm(a)
        @test_throws ArgumentError Q3(0, 0, 1, 0) * a              # i * X is not Hermitian
        @test_throws ArgumentError (1 + 1im) * F(1:8)
        @test 0.5 * F(1:8) ≈ F((1:8) ./ 2)
        @test F(1:8) / 2 ≈ F((1:8) ./ 2)
        @test CompactOkubo{ComplexF64}(a) isa CompactOkubo{ComplexF64}
        # a copy of the input matrix is stored, so later changes to it do not leak in
        M = copy(a.matrix); c = CompactOkubo(M); M[1, 1] = Q3(99); @test c == a
    end

    @testset "inv and ^ are deliberately undefined" begin
        a = E([1, 2, 0, 0, 0, 0, 0, 3])
        @test_throws ArgumentError inv(a)
        @test_throws ArgumentError inv(F(1:8))
        @test_throws ArgumentError a^2
        @test_throws ArgumentError a^-1
        @test_throws ArgumentError a^3
        @test_throws ArgumentError F(1:8)^4
        msg = try a^4; "" catch e; e.msg end
        @test occursin("power-associative", msg)
        # ...and the reason: x^2 * x^2 and x * (x * x^2) really differ
        x2 = a * a
        @test x2 * x2 != a * (a * x2)
        @test (a * a) * a == a * (a * a)       # cubes are fine, by flexibility
    end

    @testset "polar form" begin
        # polar(X, Y) = N(X+Y) - N(X) - N(Y) = Tr(XY)/3, now also for CompactOkubo
        for _ in 1:50
            X, Y = E(randq()), E(randq())
            @test polar(X, Y) == RealOkuboAlgebras._tr(X.matrix * Y.matrix) / 3   # exact
            Xf, Yf = F(randx()), F(randx())
            @test polar(Xf, Yf) ≈ RealOkuboAlgebras._tr(Xf.matrix * Yf.matrix) / 3
        end
        a, b = E([1, 2, 0, 0, 0, 0, 0, 3]), E([0, 1, 5, 0, 1, 0, 0, 1])
        @test polar(a, b) isa Q3
        @test polar(a, a) == 2 * okubo_norm(a)                 # polar(a, a) = 2 N(a)
        @test polar(exact_vector([1, 2, 0, 0, 0, 0, 0, 3]), exact_vector([0, 1, 5, 0, 1, 0, 0, 1])) == polar(a, b)
    end
end
