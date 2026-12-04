```@meta
Description = "Migration notes: a Pipeline turns its weights into share counts with a WeightsToShares step, and its context has an allocation slot"
```

# [A Pipeline turns its weights into share counts](@id migration-next-weights-to-shares)

A `WeightsToShares` step at the end of a `Pipeline` turns the target weights of the optimisation step into share counts at the last price, so one `fit` goes from price data to share counts. Three things that a caller can see change.

| Previous release | This release |
| --- | --- |
| `PipelineContext` has seven slots, `opt` last | `PipelineContext` has eight slots, with `allocation` after `opt`. `PIPELINE_SLOTS` follows |
| A bare `GreedyAllocation` or `DiscreteAllocation` in `steps` writes the `:opt` slot | It writes the `:allocation` slot, and runs as `WeightsToShares(; alg = it)` |
| The internal check `assert_opt_last` | `assert_terminal_order`, which also places the allocation step |
| `PipelineResult` has the fields `names`, `results` and `ctx` | It also has `mws`, the weights source that `predict` scores, `nothing` when no allocation ran |

`res.w` is still the target weights. A positional call of `PipelineContext` passes eight arguments, and the keyword constructor takes `allocation = nothing`. A pipeline with an allocation step refuses returns data, because returns hold no price.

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
