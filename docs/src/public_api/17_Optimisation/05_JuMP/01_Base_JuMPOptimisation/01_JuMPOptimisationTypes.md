```@meta
Description = "JuMP optimisation types, public API of PortfolioOptimisers.jl: AbstractCustomJuMPConstraint, VecJuMPConstr, AbstractCustomJuMPObjective, VecJuMPObj, …"
```

# JuMP optimisation types

```@docs
AbstractCustomJuMPConstraint
VecJuMPConstr
AbstractCustomJuMPObjective
VecJuMPObj
BoundBigM
Num_BoundBigM
JuMPOptimisationSolution
add_custom_objective_term!
add_custom_constraint!
needs_previous_weights(::AbstractCustomJuMPConstraint)
needs_previous_weights(::AbstractCustomJuMPObjective)
```
