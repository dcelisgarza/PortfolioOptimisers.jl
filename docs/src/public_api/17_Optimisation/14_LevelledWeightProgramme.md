```@meta
Description = "Levelled weight programme, public API of PortfolioOptimisers.jl: divides_by_target."
```

# Levelled weight programme

A [`JuMPWeightFinaliser`](@ref) whose objective divides by the input weights gives the limit of its answer for a book with an asset of exactly zero risk. An objective of your own states that it divides with a method of the function below.

```@docs
divides_by_target
```
