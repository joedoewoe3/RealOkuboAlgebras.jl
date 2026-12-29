# Two copies of A₂⁴ inside E₈, using exact Gell-Mann coordinates.
# From the package root run julia --project=. examples/OkuboTriangles.jl
# In the REPL, checks = include("examples/OkuboTriangles.jl");
using RealOkuboAlgebras: CompactOkubo, Q3, okubo_norm

let
    # Corradetti, arXiv:2605.09333v2, (3.2), (3.5) and Table 5.
    # Fano labels follow Corradetti & Marrani, arXiv:2608.27762 (7)-(11):
    # (e1,...,e7) = (i,j,l,k,kl,jl,il). Use these labels consistently.
    # Columns of the change of basis are written here as Gell-Mann vectors.
    # The anchor e0 maps to diag(-1,-1,2), and -e1 to the matrix with
    # zero diagonal and all six off-diagonal entries equal to one.
    C = CompactOkubo{Q3}
    r = Q3(0,1,0,0)
    h, t = 1//2, r/2
    e0 = C(Q3[0,0,0,0,0,0,0,-r])
    e1 = C(Q3[-1,0,0,-1,0,-1,0,0])
    e2 = C(Q3[-1,0,0,h,-t,h,-t,0])
    e3 = C(Q3[0,-r,0,0,0,0,0,0])
    e4 = C(Q3[1,0,0,-h,-t,-h,-t,0])
    e5 = C(Q3[0,0,1,h,t,-h,-t,0])
    e6 = C(Q3[0,0,-1,-h,t,h,-t,0])
    e7 = C(Q3[0,0,-1,1,0,-1,0,0])
    F = [e0,e1,e2,e3,e4,e5,e6,e7]
    B(x,y) = okubo_norm(x+y) - okubo_norm(x) - okubo_norm(y)
    @assert all(B(F[i],F[j]) == Q3(i==j ? 2 : 0) for i in 1:8, j in 1:8)

    # Independent check on the coordinates. Encode octonion basis products
    # by signed indices into F, then compare the Petersson rule with all 64
    # products evaluated by the package's own * method.
    lines = ((1,2,4),(1,3,7),(2,3,6),(4,3,5),(6,1,5),(5,2,7),(7,4,6))
    table = zeros(Int,8,8)
    for i in 1:8
        table[i,1] = table[1,i] = i
        i > 1 && (table[i,i] = -1)
    end
    for (a,b,c) in lines, (i,j,k) in ((a,b,c),(b,c,a),(c,a,b))
        table[i+1,j+1] = k+1
        table[j+1,i+1] = -(k+1)
    end
    perm = [1,3,-5,4,-2,-8,-6,7]
    tau(i) = sign(i)*perm[abs(i)]
    bar(i) = i == 1 ? 1 : -i
    for i in 1:8, j in 1:8
        a,b = tau(bar(i)),tau(tau(bar(j)))
        k = sign(a)*sign(b)*table[abs(a),abs(b)]
        @assert F[i]*F[j] == (k>0 ? F[k] : -F[-k])
    end

    # Corradetti's p0,...,p7, paired into four A2 components.
    P = [e0, (-e0+e5-e6-e7)/2, (-e2+e4+e5+e6)/2, (-e1+e2-e3-e4)/2,
         (e2+e3+e5+e7)/2, (e1-e2-e3-e4)/2, (e1+e2+e6-e7)/2, (-e1-e2+e3-e4)/2]
    triangle(x,y) = [x,y,-x-y]
    signed(V) = vcat(V,[-x for x in V])
    LA = [triangle(P[i],P[i+1]) for i in 1:2:7]
    isidem(x) = x*x == x
    counts(T) = [count(isidem,signed(row)) for row in T]
    @assert counts(LA) == [3,0,0,0]
    # On the last three hexagons the image of squaring is a 3-cycle.
    # Starting from x*x also handles a triangle oriented with the opposite sign.
    for row in LA[2:4]
        u = row[1]*row[1]
        v = u*u
        w = v*v
        @assert u != v && w*w == u && all(y in signed(row) for y in (u,v,w))
    end
    x,y,z = LA[2]
    @assert x*x == z && z*z == y && y*y == x
    println("L_A idempotents per hexagon: ", counts(LA))
    println("Second triangle under squaring: p2 -> -p2-p3 -> p3 -> p2")

    # Enumerate the E8 roots directly. Axial roots have one coordinate ±1.
    # The other roots have four coordinates ±1/2 in F. The four half-integral
    # basis vectors in (3.2) give the binary supports below (0-based F labels).
    # XOR enumerates their sums modulo integral coordinates.
    masks = (0x1e,0x95,0x53,0xe1)  # 1234, 0247, 0146, 0567
    roots = signed(F)
    for bits in 1:15
        mask = 0
        for j in 1:4
            isodd(bits >> (j-1)) && (mask = xor(mask,Int(masks[j])))
        end
        count_ones(mask) == 4 || continue
        support = [F[i+1] for i in 0:7 if isodd(mask >> i)]
        for signs in 0:15
            push!(roots, sum(isodd(signs >> (j-1)) ? -support[j] : support[j]
                             for j in 1:4)/2)
        end
    end
    @assert length(roots) == 240 && all(okubo_norm(x)==Q3(1) for x in roots)
    @assert all(roots[i] != roots[j] for i in 1:240 for j in 1:i-1)
    I = filter(isidem, roots)
    @assert length(I) == 12
    left = copy(I)
    T = Vector{C}[]
    while !isempty(left)
        u = popfirst!(left)
        pair = filter(v -> B(u,v)==Q3(-1), left)
        @assert length(pair)==2 && pair[1]+pair[2] == -u
        push!(T, [u; pair])
        filter!(v -> !(v in pair), left)
    end
    @assert counts(T)==[3,3,3,3]
    println("E8 roots: ",length(roots),"   Idempotents: ",length(I))
    println("Idempotents per hexagon in their span: ",counts(T))

    # Test all six roots in each plane, including the antipodes. The Gram
    # blocks are [2 -1; -1 2]. Closure on signed roots implies Z-span closure.
    function check_frame(frame)
        R = signed(vcat(frame...))
        @assert all(x in roots for x in R)
        for i in 1:4, j in 1:4, k in 1:3, m in 1:3
            @assert B(frame[i][k],frame[j][m]) == Q3(i!=j ? 0 : k==m ? 2 : -1)
        end
        @assert all(x*y in R for x in R, y in R)
        R
    end
    RA,RT = check_frame(LA),check_frame(T)
    shared = filter(x -> x in RT, RA)
    @assert length(shared)==6 && all(x in signed(LA[1]) for x in shared)

    @assert all(x in shared for x in T[1])

    # The 144 ordered products, classified without assuming commutativity.
    totals = zeros(Int,3)
    for i in 1:4, j in 1:4, u in T[i], v in T[j]
        w = u*v
        if u == v
            @assert w == u
            totals[1] += 1
        elseif i==j
            @assert w == -u-v
            totals[2] += 1
        else
            @assert -w in I && !(w in I)
            totals[3] += 1
        end
    end
    @assert totals == [12,24,108]
    println("Ordered products (self, same triangle distinct, cross): ",totals)
    println("Shared signed roots: ",length(shared),"   All checks passed.")
    # Explore checks.LA[2], checks.T, checks.shared, checks.roots in the REPL.
    (; LA, T, P, F, roots, idempotents=I, shared, totals)
end
