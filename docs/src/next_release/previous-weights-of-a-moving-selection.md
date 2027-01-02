```@meta
Description = "A Pipeline whose selection moves threads the previous weights by name and holds the rest in cash."
```

# [The previous weights of a selection that moves](@id migration-next-previous-weights-of-a-moving-selection)

These changes reach a walk-forward over a [`Pipeline`](@ref) that has a step which selects assets and a part which reads the previous weights. An optimiser alone, and a `Pipeline` that keeps every asset, give the same results as before.

**Each previous weight goes to its asset by name.** The fold loop read the weights of the last fold by position. When the selection moved, a [`Turnover`](@ref), a turnover fee, a [`WeightsTracking`](@ref) or a [`PreviousWeights`](@ref) read the weight of another asset, or raised a `BoundsError`. The loop now gives one weight for each asset of the input data, with a zero at each asset that the last fold did not hold. The results of such a run change.

**[`PreviousWeights`](@ref) keeps the assets that remain, and puts the rest in cash.** It does not rescale the weights. When no asset of the previous book remains, the fit fails, and the fallback `fb` answers. State a fallback:

```julia
pipe = Pipeline(;
                steps = (ScoreSelector(; score = SCM(), rule = RankRule(; best = 10)),
                         PreviousWeights(; fb = InverseVolatility())))
```

A solver leaves a very small weight on an asset that it does not hold, and such a rest is no holding. The fit fails when the assets that remain hold at most the share `tol` of the gross weight. With `tol = nothing`, which is the default, the number type of the weights gives the share, about `1.2e-4` for `Float64`. State a larger share when the tolerance of your solver is looser than `1e-8`:

```julia
PreviousWeights(; tol = 1e-3, fb = InverseVolatility())
```

Only a selection step has this effect. A cluster of a [`NestedClustered`](@ref) or an asset subset in which the book holds nothing holds zeros, as before. A `w` of zeros is a book in cash, and the head holds it.

**The context of a schedule and `predict` take the weights over the input data.** A function in a [`TimeDependent`](@ref) schedule reads `ctx.w_prev` with one weight for each asset of `ctx.rd`. The keyword `w_prev` of `predict(res, data)` on a [`PipelineResult`](@ref) takes one weight for each asset of `data`, and not one for each asset that the steps keep:

```julia
#! Before: the weights of the assets that the fitted steps keep.
predict(res, rd; wd = SelfFinancingDrift(), w_prev = w[kept])

#! Now: the weights of each asset of `rd`.
predict(res, rd; wd = SelfFinancingDrift(), w_prev = w)
```
