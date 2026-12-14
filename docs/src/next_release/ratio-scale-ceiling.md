```@meta
Description = "The default big-M constant of a ratio reads the bounds of each weight, and a concentration form gets the inputs of the ceiling of k in its slot ss."
```

# [The default big-M constant of a ratio reads the bounds of each weight](@id migration-next-ratio-scale-ceiling)

Before, the default big-M constant of a mixed-integer `MaximumRatio` came from a ceiling on the scale `k` that read the returns, the covariance, the rate and the size of the book. It did not read a `Turnover`, the trade bounds of a `BudgetCosts` or small weight bounds. When these held every book at a small excess return, the gate rows cut every book, and the solver reported the model infeasible. A stated `ss` solved the same model.

Now the ceiling also reads the largest excess return that a book of these bounds can earn. When that return is below the estimate, the ceiling rises to match it, and the model solves. With no such bound, the ceiling is the same number as before.

The ceiling is now computed only when a gate reads it: a model with no mixed-integer rows, or with a stated `ss`, does not compute it.

The change that a call can meet:

- A custom form of `AbstractConcentrationAlgorithm` gets, in its slot `ss`, a big-M constant, `nothing`, or the inputs of the ceiling of a variable `k`. A method of `PortfolioOptimisers.set_concentration_rows!` whose `ss` has the type `Option{<:Number}` has no method for the third value. Leave `ss` untyped, and pass it to `declare_mip_gate!` as it is.
