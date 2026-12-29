# Reconstruct the E₆ roots by sums and the six outer groups by products.
# From the package root run julia --project=. examples/OkuboMixedProducts.jl
# The first example supplies an independent list of 240 roots for comparison.
using RealOkuboAlgebras: Q3, okubo_norm

let
    data = include(joinpath(@__DIR__, "OkuboTriangles.jl"))
    function mixed_products(data)
        # Each frame shares its first hexagon with the other. Take just the
        # nine idempotents on the left, since (-x)*y == x*(-y).
        U = vcat(data.T[2:4]...)
        V = [s*y for row in data.LA[2:4] for y in row for s in (1,-1)]
        P = [x*y for x in U for y in V]
        Q = [y*x for x in U for y in V]
        B(x,y) = okubo_norm(x+y) - okubo_norm(x) - okubo_norm(y)

        # Split the reference roots using only the shared A₂ and the norm.
        E6 = [z for z in data.roots if all(a -> iszero(B(z,a)), data.LA[1])]
        arms = [z for z in data.roots if z ∉ E6 && z ∉ data.shared]
        @assert length(E6) == 72 && length(data.shared) == 6

        # For sums take both signs on both sides. Each new root occurs
        # three times among the pairs whose sum has composition norm one.
        signedU = vcat(U, [-x for x in U])
        sums = [x+y for x in signedU for y in V if okubo_norm(x+y) == Q3(1)]
        mixed = [z for z in E6 if z ∉ signedU && z ∉ V]
        @assert length(signedU) == length(V) == 18
        @assert all(z in E6 for z in vcat(signedU,V))
        @assert length(mixed) == 36 && length(sums) == 108
        @assert all(z -> count(==(z),sums) == 3, mixed)
        println("E6 = 18 + 18 + 36 roots. Each mixed root has three sums.")

        # Test the two multiplication orders separately.
        @assert length(U)==9 && length(V)==18 && length(P)==length(Q)==length(arms)==162
        @assert all(z -> count(==(z),P)==1 && count(==(z),Q)==1, arms)
        @assert all(P[i]!=Q[i] for i in eachindex(P))
        # Group by exact inner products. Use equality for all algebra elements.
        # Convert only the labels -1,0,1 to Int for convenient indexing.
        function label(t)
            k = findfirst(j -> t == Q3(j), (-1,0,1))
            @assert k !== nothing
            k - 2
        end
        labels = [map(a -> label(B(x,a)), data.LA[1]) for x in P]
        @assert all(sort(w)==[-1,0,1] for w in labels)
        directions = unique(labels)
        sizes = [count(==(d),labels) for d in directions]
        @assert sizes == fill(27,6)
        println("Both orders cover each of the 162 outside roots once.")
        println("Commuting pairs: 0 of 162. Group sizes: ", sizes)
        (; U, V, P, Q, E6, arms, labels, directions, sizes, mixed, sums, triangles=data)
    end
    mixed_products(data)
end
