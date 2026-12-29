# Two ways to find triangles inside E₈

Run the full example from the repository root. The second script runs the first
one automatically. Both use the compact real algebra with exact Q3 coordinates.

```sh
julia --project=. examples/OkuboMixedProducts.jl
```

## Start with three elements

Start Julia with `julia --project=.` in the repository root. To explore just
the first example, try the same squaring operation on two triangles.

```julia
checks = include("examples/OkuboTriangles.jl");
a, b, c = checks.T[2]
(a*a == a, b*b == b, c*c == c)  # (true, true, true)

x, y, z = checks.LA[2]
(x*x == z, z*z == y, y*y == x)  # (true, true, true)
```

Each triangle and its negatives form a six-root hexagon. Both arrangements
have four orthogonal hexagons with the same Gram blocks. Squaring fixes
three corners in every hexagon of `T`. In `LA`, only the first hexagon
contains idempotents. The two arrangements share that hexagon.

## Compare sums and products

```julia
result = include("examples/OkuboMixedProducts.jl");
length(result.mixed)           # 36
result.sizes                   # [27, 27, 27, 27, 27, 27]
result.P[1] == result.Q[1]     # false
checks = result.triangles;
```

The script enumerates the 240 roots independently to check the results.
The shared hexagon gives six roots. Its orthogonal complement contains 72
roots of E₆. Each arrangement contributes 18 of them. Taking sums of
composition norm one across the two sets gives the remaining 36.

For products, take nine idempotents from `T` outside the shared plane and
all 18 signed roots from the other three hexagons of `LA`. The 162 products
cover each remaining E₈ root once. Reversing the factors changes every
answer and gives the same set. The script groups these roots by their
three inner products with the shared triangle.

These are exhaustive checks for the particular embeddings in the scripts.
The assertions use exact equality. No external data or extra packages are needed.

## Mathematical conventions

- [Corradetti, Integral elements of Okubo algebra and the E₈-lattice](https://arxiv.org/abs/2605.09333v2), equations (3.2) and (3.5), gives the lattice bases.
- [Corradetti and Marrani, Integral Orders for the Okubo Algebra and Idempotent Geometries of the E₈ Lattice](https://arxiv.org/abs/2608.27762), equations (7)–(11), specifies the Fano ordering used here. The first script verifies all 64 ordered basis products against the package.
