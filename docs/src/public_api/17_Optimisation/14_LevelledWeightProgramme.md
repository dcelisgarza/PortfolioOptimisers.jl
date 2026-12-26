```@meta
Description = "Levelled weight programme, public API of PortfolioOptimisers.jl: divides_by_target, penalty_level."
```

# Levelled weight programme

A [`JuMPWeightFinaliser`](@ref) whose objective divides by the input weights gives the limit of its answer for a book with an asset of exactly zero risk. An objective of your own states that it divides with a method of [`divides_by_target`](@ref). A place of the penalty of your own states its level with a method of [`penalty_level`](@ref).

```@docs
divides_by_target
penalty_level
```
