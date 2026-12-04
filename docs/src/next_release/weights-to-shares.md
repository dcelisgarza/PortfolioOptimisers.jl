```@meta
Description = "Migration notes: a Pipeline turns its weights into share counts with a WeightsToShares step, and its context has an allocation slot"
```

# [A Pipeline turns its weights into share counts](@id migration-next-weights-to-shares)

A `WeightsToShares` step at the end of a `Pipeline` turns the target weights of the optimisation step into share counts at the last price, so one `fit` goes from price data to share counts. These changes can reach code that you wrote for the previous release.

| Previous release | This release |
| --- | --- |
| `PipelineContext` has seven slots and seven type parameters, with `opt` last | It has eight of each, with the slot `allocation` after `opt`. `PIPELINE_SLOTS` holds `:allocation` too |
| A positional call of `PipelineContext` passes seven arguments | It passes eight. The keyword constructor takes `allocation = nothing` |
| `PipelineResult` has the fields `names`, `results` and `ctx`, and three type parameters | It also has the field `mws` and a fourth type parameter. The three-argument positional form still works, with `mws = nothing` |
| A bare `GreedyAllocation` or `DiscreteAllocation` in `steps` writes the `:opt` slot | It writes the `:allocation` slot, and runs as `WeightsToShares(; alg = it)` |
| A `PipelineStep` that wraps a `GreedyAllocation` or a `DiscreteAllocation` declares `writes = :opt` | It declares `writes = :allocation`. `writes = :opt` raises an `ArgumentError` |
| The internal check `assert_opt_last` | `assert_terminal_order`, which also places the allocation step |

`res.w` is still the target weights, and `res.ctx.allocation` holds the allocation result. `mws` is the weights source that `predict` scores, and `nothing` when no allocation step ran.

A pipeline with an allocation step reads prices, so `fit`, `cross_val_predict`, `search_cross_validation` and `partial_fit!` refuse returns data with an `ArgumentError`. Its `predict` and its `cross_val_predict` score the realised weights of the share counts by default, `mws = RealisedWeights()`. The weights that a walk-forward threads into the next fold follow the scored weights. Write `WeightsToShares(; mws = TargetWeights())` to score the target weights.

The previous release:

```julia
res = fit(Pipeline(; steps = (PricesToReturns(), MeanRisk())), prices)
fai = FiniteAllocationInput(res.ctx.opt;
                            prices = values(prices.X)[end, :], cash = 1e4)
alc = optimise(GreedyAllocation(), fai)
```

This release:

```julia
res = fit(Pipeline(;
                   steps = (PricesToReturns(), MeanRisk(),
                            WeightsToShares(; cash = 1e4))), prices)
alc = res.ctx.allocation
```

- **A positional call** of `PipelineContext` with seven arguments raises a `MethodError`. Add `nothing` for the slot `allocation`, or use the keyword constructor.
- **A method** that names all the type parameters of `PipelineContext` or of `PipelineResult` names one more.
- **A step that wraps an allocator** in a `PipelineStep` declares `writes = :allocation`.
