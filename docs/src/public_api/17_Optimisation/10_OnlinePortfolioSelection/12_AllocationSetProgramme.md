```@meta
Description = "Allocation Set programme, public API of PortfolioOptimisers.jl: set_allocation_set_constraints!, set_divergence_objective!, project."
```

# Allocation Set programme

`set_allocation_set_constraints!` adds the constraints of a `ProgrammeAllocationSet` to a JuMP model, in the order a JuMP optimiser adds them. The model is the projection of a raw step onto the set of allowed weights. A follow-the-leader rule adds the same constraints to the optimisation it solves again at each period, through a private function that registers them under other names, so the rule keeps its own constraints and gains those of the set. When the projection does not solve, the rule keeps the weights it had after the price moves of the period, so it trades nothing in that period. `set_divergence_objective!` sets the objective of a projection programme, and a deviation of your own for a `JuMPWeightFinaliser` calls it.

```@docs
PortfolioOptimisers.set_allocation_set_constraints!
PortfolioOptimisers.set_divergence_objective!
PortfolioOptimisers.project(::PortfolioOptimisers.AbstractProjectionGeometry, ::PortfolioOptimisers.AbstractAllocationSet, ::AbstractVector, ::AbstractVector, ::Nothing, ::PortfolioOptimisers.Option{<:PortfolioOptimisers.ProjectionStep})
PortfolioOptimisers.project(::PortfolioOptimisers.AbstractProjectionGeometry, ::Tuple, ::AbstractVector, ::AbstractVector, ::PortfolioOptimisers.Option{<:PortfolioOptimisers.ProjectionStep})
```
