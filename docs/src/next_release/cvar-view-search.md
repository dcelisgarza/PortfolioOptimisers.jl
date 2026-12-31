```@meta
Description = "The conditional value at risk views of MeucciEntropyPoolingPrior hold on every scale of the returns, and views that cannot all hold raise an error."
```

# [The conditional value at risk views hold at every scale](@id migration-next-cvar-view-search)

[`MeucciEntropyPoolingPrior`](@ref) searches for the value at risk of each view on a conditional value at risk. The search now works in units of the worst loss of each asset, and it is a [`ConditionalValueatRiskNewtonEntropyPooling`](@ref) by default. Before, the stopping rule was an absolute number in the unit of the returns. A set of two views on the returns of a bond, a thousand times smaller than those of a stock, could miss a target by 10 % with no error.

## Numbers that move with no error

- **Two or more views** now hold within about `1e-7` of the worst loss of the asset, and most missed by `1e-5` before. When a view lowers the conditional value at risk, more than one posterior can meet it. The search now compares them, so the posterior can have a smaller divergence than before.
- **One view** moves by about the same small amount. It moves by more when the old search returned a posterior that was not the nearest one to the prior.
- **Each other view of either entropy pooling prior** can move within the tolerance of the inner solve. Each row now has a norm of its own. Before, one norm divided the rows of a call, and a variance view on a bond beside one on a stock could miss by 24 %.

The old searches stay. For one view and for more views, they are:

```julia
using PortfolioOptimisers: Optim

MeucciEntropyPoolingPrior(; sets, cvar_views,
                          ds_opt = ConditionalValueatRiskEntropyPooling(),
                          dm_opt = OptimEntropyPooling(;
                                                       args = (Optim.Fminbox(),
                                                               Optim.Options(;
                                                                             outer_x_abstol = 1e-4,
                                                                             x_abstol = 1e-4))))
```

## Calls that now raise

- **Views that the search does not meet together** raise an `ErrorException`, also when the search itself ends with success. Before, the estimator returned a posterior that missed them. To get the posterior at the largest share of the way to the targets, with a warning, set the new field `on_infeasible`:

  ```julia
  MeucciEntropyPoolingPrior(; sets, cvar_views, on_infeasible = TargetLineFallback())
  ```

  To accept a larger miss, for example with a loose `opt`, give the rule a tolerance, as a fraction of the worst loss: `InfeasibleViewRefusal(; tol = 1e-3)`.
- **A view set of any family that no posterior meets** raises an `ErrorException` under an [`OptimEntropyPooling`](@ref) when a value of the dual proves it. Before, the solve ran on, and it could return a posterior with almost all of its mass on a few observations.

## The unit of `dm_opt`

The variable of the search of an [`OptimEntropyPooling`](@ref) in `dm_opt` is now the value at risk over the worst loss of the asset. So an absolute tolerance of its `Optim.Options`, such as `x_abstol`, is a fraction of that loss. To keep the old meaning, divide the tolerance by the worst loss. A tolerance of the `ds_opt` search has the same unit.

## The order of the fields

`MeucciEntropyPoolingPrior` has the new field `on_infeasible` between `opt` and `diagnose`. A call with keywords does not change. A call with positional arguments needs the new argument.
