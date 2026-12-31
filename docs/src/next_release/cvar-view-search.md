```@meta
Description = "The conditional value at risk views of MeucciEntropyPoolingPrior hold on every scale of the returns, and views that cannot all hold raise an error."
```

# [The conditional value at risk views hold at every scale](@id migration-next-cvar-view-search)

[`MeucciEntropyPoolingPrior`](@ref) searches for the value at risk of each view on a conditional value at risk. The search now works in units of the worst loss of each asset, and it is a [`ConditionalValueatRiskNewtonEntropyPooling`](@ref) by default. Before, the stopping rule was an absolute number in the unit of the returns. A set of two views on the returns of a bond, a thousand times smaller than those of a stock, could miss a target by 10 % with no error.

## Numbers that move with no error

- **Two or more views** now hold within about `1e-7` of the worst loss of the asset, and most missed by `1e-5` before. When a view lowers the conditional value at risk, more than one posterior can meet it. The search now compares them, so the posterior can have a smaller divergence than before.
- **One view** moves by about the same small amount. It moves by more when the old search returned a posterior that was not the nearest one to the prior.
- **Each other view of either entropy pooling prior** can move. Each row now has a norm of its own. Before, one norm divided the rows of a call, and a variance view on a bond beside one on a stock could miss by 24 %.
- **A staged fit with views on more than two kinds of moment** moves by more. A later stage holds the moments of the earlier stages with a penalty of weight `slack_pen`, and that weight now applies to each row over its own norm. On 12 simulated panels with mean, variance and correlation views and the default `OptimEntropyPooling`, the variance views missed their targets by 1 % to 7 % before, and by at most 0.03 % now. The weights moved by at most 5 % in total. When the fixed moments and the views cannot all hold, the penalty shares the miss between the rows in another way than before.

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

The rule of `on_infeasible` reads their posterior too. On 60 random sets of two or three views, this `dm_opt` missed a target by more than the default `tol` in 9, by up to 17 % of the worst loss. Such a set now raises.

## Calls that now raise

- **Views that the search does not meet together** raise an `ErrorException`, also when the search itself ends with success. Before, the estimator returned a posterior that missed them. To get the posterior at the largest share of the way to the targets, with a warning, set the new field `on_infeasible`:

  ```julia
  MeucciEntropyPoolingPrior(; sets, cvar_views, on_infeasible = TargetLineFallback())
  ```

  To accept a larger miss, for example with a loose `opt`, give the rule a tolerance, as a fraction of the worst loss: `InfeasibleViewRefusal(; tol = 1e-3)`.
- **A view set of any family that no posterior meets** raises an `ErrorException` under an [`OptimEntropyPooling`](@ref) when a value of the dual proves it. Before, the solve ran on, and it could return a posterior with almost all of its mass on a few observations. This includes views that state one fact two times with rounded numbers, such as `"A == 0.0123"`, `"B == 0.0211"` and `"A + B == 0.0335"`. Remove the view that the others already give, or give the exact sum.

## The fields that limit the search

Every count of the new search is a field of [`ConditionalValueatRiskNewtonEntropyPooling`](@ref): `max_iters`, `start_iters` and `starts` for the solves and the starts, `max_halvings` for a step that goes away from the views, and `neighbours` for the losses that the search tries beside a solution. The stopping rule of each inner solve stays in the `args` of `opt`.

## The unit of `dm_opt`

The variable of the search of an [`OptimEntropyPooling`](@ref) in `dm_opt` is now the value at risk over the worst loss of the asset. So an absolute tolerance of its `Optim.Options`, such as `x_abstol`, is a fraction of that loss. To keep the old meaning, divide the tolerance by the worst loss. A tolerance of the `ds_opt` search has the same unit.

## The order of the fields

`MeucciEntropyPoolingPrior` has the new field `on_infeasible` between `opt` and `diagnose`. A call with keywords does not change. A call with positional arguments needs the new argument.
