# RigorousUlam2D.jl

```@meta
CurrentModule = RigorousUlam2D
```

The computations of Section 6 ("Examples") and Theorem E of Pacifico, Bioni Liberalquino, Nisoli,
*Stationary densities of random maps with additive BV noise: existence, regularity and certified
Ulam approximation*: for a map of the two-torus with additive uniform noise, a computed stationary
density on a uniform grid and a certified upper bound on its L¹ distance from the stationary density.
The data behind the paper's table are on Harvard Dataverse,
[doi:10.7910/DVN/2OTJ8O](https://doi.org/10.7910/DVN/2OTJ8O).

```@docs
RigorousUlam2D
```

## Installation

The package is not registered.  It needs Julia 1.13 or later, and some of its dependencies are
pinned to commits of their repositories, so work in a clone, with the environment of the
repository:

```bash
git clone https://github.com/orkolorko/RigorousUlam2D.jl
cd RigorousUlam2D.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Notation

As in the paper: `Var` is the isotropic total variation and `var₁`, `var₂` the variations in the
coordinate directions; the code computes only the latter (`coordinate_variations`).  The grid side
`δ` of the paper is `h` in the code, and the noise square of side `ξ` is given by its half-width
`a = ξ/2`.

## Where to start

The stages, in the order a run goes through them, are listed in the [API reference](api.md); the
drivers that chain them and write the records are in `bench/` and `paper/` of the repository,
and the worked examples, one per map, are the pages that follow (`docs/literate/`).
