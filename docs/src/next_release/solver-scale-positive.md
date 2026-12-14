```@meta
Description = "The scales of a JuMP model are finite and positive, and a scale that is zero, negative or not finite now raises a DomainError."
```

# [The scales of a JuMP model are positive](@id migration-next-solver-scale-positive)

Each row of a JuMP model has the form `sc * (e) <= 0`, and the objective is multiplied by `so`. A negative `sc` turned each row `e <= 0` into `e >= 0`, and a zero `sc` turned each row into `0 <= 0`. A negative `so` turned a minimisation into a maximisation, and a zero `so` removed the objective. The solver then returned weights for another problem, with no error. The calls below returned a value in the previous release and now raise a `DomainError`:

- **`JuMPOptimiser` and `ProgrammeAllocationSet`** with an `sc` or an `so` that is zero, negative, `NaN` or infinite.
- **`JuMPEntropyPooling`** with an `sc1` or an `so` that is zero or infinite, or with an infinite `sc2`, which put an infinite coefficient in the objective. A negative or `NaN` value already raised.
- **`OptimEntropyPooling`** with an `sc1` that is zero or infinite. A negative or `NaN` value already raised.
- **`JuMPWeightFinaliser` and `DiscreteAllocation`** with an `sc` or an `so` that is infinite. A zero, negative or `NaN` value already raised.

Write a finite positive scale. The default of `sc`, `so` and `sc1` is one. A zero `sc2` keeps its meaning: it drops the fixed rows of the earlier stages of a staged entropy pooling.
