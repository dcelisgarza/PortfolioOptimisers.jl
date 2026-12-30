---
status: accepted
---

# A fixed-weight combination is its own estimator, not a `Stacking` with a fixed outer optimiser

## Context

A user who holds several fitted portfolios, or several whole pipelines, wants one portfolio that
holds them in fixed proportions: three windows of one optimiser, a strategy and its hedge, a book
on paper and a book that trades. `Stacking(; opti, opto = EqualWeighted(), scale)` gives that mean
on one shared universe. The measurement of #2519 (parity folder `blend2518`, `measure2519.jl`)
found that it reproduces the fixed mean to `1.4e-17`, and found three costs:

- `Stacking` fits a prior on the returns of the call, builds the synthetic returns of each member,
  and solves the outer problem. The mean reads none of them. At `N = 12`, `T = 500`, `K = 5`,
  `Stacking` took 163 µs and 117 KB. The mean took 0.16 µs and 320 B. At `N = 500`, `T = 2520`,
  `Stacking` took 52 ms and 13.8 MB.
- `Stacking` reads each member by position on the assets of the call. A member over 8 of 12 assets
  raised a `DimensionMismatch`.
- `Stacking` holds no pipeline, because a meta-optimiser views its inner optimisers at a subset of
  the assets, and the universe of a pipeline is fitted state.

## Decision

**`Blend` is an optimisation estimator of its own, with the Result `BlendResult`.** It holds the
weighted mean of the weights of its members, and `Stacking` does not change.

| Item | Rule |
| --- | --- |
| Members | An optimisation estimator, a `Blend` among them, an optimisation Result, a `Pipeline`, a `PipelineResult`, a finite allocation Result and a schedule of optimisers. A frontier is refused. |
| The universe | The assets of the call. A member whose weights carry names, a `Pipeline` or a `PipelineResult`, is put on them by name. A bare Result is read by position, and a wrong length names `fit(Pipeline(; steps = [opt]), rd)`. |
| An asset outside the call | The redistribution rule `wr` of `AbstractWeightRedistributionAlgorithm` moves the weight inside the member. `nothing`, or a side with no other asset in the call, leaves it as cash with a warning, and `strict` raises. The check compares the sum of each side before and after the rule. |
| The weights of a member | `mws`: `TargetWeights()` or `RealisedWeights()`, a new root `AbstractWeightsSource` above the Previous-Weights Source family. The field is bound to the root, and a method refuses `DriftedWeights()`, because a member has no fold behind it. A source of the user joins through the methods that the `# Interfaces` section of the root names. |
| The weight of a member | `scale`, the Combination Weight. A zero entry turns the member off, and it is not fitted. |
| A failed member | `min_solved`, as on the other meta-optimisers. |
| After the mean | `wb` and `wf`, through `finalise_weight_bounds`. |
| What it reads | Returns alone, as `PreviousWeights`: no prior and no coverage cut. `pr` is the returns of the call. |
| Pipelines | `optimise(blend, rd)` fits a `Pipeline` that starts from returns, and refuses one that starts from prices with the remedy `fit(Pipeline(; steps = [PricesToReturns(), blend]), prices)`. As the optimisation step of a `Pipeline`, the step fits each member `Pipeline` on the Data Slot that its first step reads. The methods for pipelines live in `src/21_Pipeline` (ADR 0028). |
| The online step | Two routes, as #2532 decided. **The host route**, the default, follows ADR 0142: the `Blend` is a host of its members. Each member steps by its own rule: an estimator by its own `partial_fit!`, a `Pipeline` by its own route, a nested `Blend` by recursion, and a Result is held. A member with a zero `scale` steps too. The `Blend` keeps the Fold Context of a head that holds no prior (ADR 0137), and `optimise(blend)` with no returns equals the batch `Blend` whose members are the read-outs of the members, over every row folded. A schedule of `members` or of one member is refused, because it swaps a member that holds a state. A `Pipeline` member that starts from prices is refused, and so is a view of a `Pipeline` member that folded on its fold route. **The refit route**, `Online(blend; max_history)`, is a head that holds no prior of ADR 0137: one buffer of the returns, a `PipelineBufferState` as for `Online(pipe)`, no member folds, and the read-out is the batch `Blend` over the buffer. A schedule on the members passes, and an `Online` member is refused. On both routes the read-out is pure, so `min_solved` applies at each read-out, and `fb` receives the rows of the read-out as in batch. |
| The kept candidates of a search | `Blend(res; v, ranks, scale, pred, kwargs...)` equals `Blend(; members = (pred ? res.rank_predictions : res.ranked)[v][ranks], scale = candidate_weights(scale, res.rank_scores[v][ranks], ranks, n), kwargs...)`, as `FiniteAllocationInput(res; ...)` reads a Result (#2521). `scale` takes `nothing` (equal, the default), a vector, or a rule of `AbstractCandidateWeightAlgorithm`, which runs once. The `Blend` keeps no search Result. |
| Prediction members | A member can be a cross-validation prediction. `predict(blend, rd; wd, pws, fa, store_weight_path, strict)` blends one fold of each member at a time: the `Blend` of the held fold Results, predicted over the rows of the fold, equal to `cross_val_predict` of that `Blend` on the same split. The members are all predictions or none is, and they cover the same folds. `optimise` refuses a prediction of many folds, and reads a single fold as a held Result with the names of its assets. A fold records no training rows, so `predict` refuses `fb` and a `ScoreWeightBounds`. It runs no fold loop, so it refuses a schedule, and `cross_val_predict` of the `Blend` of the held fold Results resolves one. |

## Considered options

- **`Stacking` with a fixed outer optimiser.** Rejected: it pays a prior fit and the synthetic
  returns that the mean never reads, about a thousand times the cost of the mean, and it holds
  neither a member over another universe nor a pipeline. A `Stacking` that learnt both would carry
  two meanings in one type, one of which ignores most of its fields.
- **A `scale`-only path inside `Stacking`, `opto = nothing`.** Rejected for the same reason: the
  fields `pe`, `cv`, `scorer` and `pcol` mean nothing on that path, and the type cannot refuse them.
- **A function `blend(results, a)` on fitted Results.** Rejected: it is not an estimator, so it
  takes no part in a fold, a search, a pipeline or a fallback chain.

- **`predict(blend, rd, cv)`, with the scheme of the members.** Rejected: the members carry their
  folds, so the scheme repeats them, and a prediction of a pipeline from prices or of a
  `MultipleRandomised` path does not index the returns by the rows of the scheme. The keywords of
  `predict` on a Result state the evaluation, and the timestamps of a fold find its rows.
- **`predict` resolves each schedule of the `Blend` at each fold of the members.** Rejected: a
  fold records its test rows alone, so a callable schedule that reads `train_idx` has no rows to
  read, and the folds of a path of a combinatorial population are not the folds of the split that
  `cross_val_predict` indexes. `predict` refuses a schedule, and `cross_val_predict` of the `Blend`
  of the held fold Results resolves one in its own fold loop.
- **The mean of the return series of the members.** Rejected: it applies no `wb`, no `wf` and no
  fee, and it does not drift as one portfolio.

## Consequences

- The Combination Weight has two readers. `Stacking` multiplies it into the answer of the outer
  optimiser. `Blend` is that product with no outer optimiser.
- `members` holds Results: optimisation, pipeline, finite allocation and prediction Results. ADR
  0106 keeps a partial-fit state as the one Result that an estimator holds as its state, and that
  exception stays closed. A member Result is no state. It is the Result in place of an estimator
  that `.github/instructions/julia-source-code.instructions.md` § *Estimator, Algorithm, and Result
  Roles* admits, as the bound `OptE_Opt` of `Stacking.opti` and of each `fb` admits it. The `Blend`
  reads its weights, and no fit or step writes it.
- A `Pipeline` member is the one place where a meta-optimiser holds a pipeline. `port_opt_view` of a
  `Pipeline` still raises. `Blend` keeps the member unchanged in its own view, because it reads the
  names of the member.
- The budget of the mean is the mean of the budgets of the members. The sum of each side is not kept
  when an asset is long in one member and short in another (case 2 of `measure2519.jl`).

## Amendment (2026-12-30): the rule of an asset outside the call reads the levels of the member (#3081)

A member can hold an asset of zero risk alone, and that asset can be outside the call. No other asset
of the member then holds a weight, so the rule `wr` found no receiver, and the whole member stayed
as cash. The Weight Levels of the member state the ratios of its other assets.

1. **The answer is the limit of the rule as each risk of zero goes to zero**
   (`redistribute_levelled_weights`). The lowest level of the masked assets holds their mass, and the
   lowest level of the other assets of the side is what a rule reads as held. A rule with `rtol = 0`
   reads each level as held, so an `EvenRedistribution(; rtol = 0)` gives an equal part to each
   asset with a ratio. The maintainer ruled this on 2026-12-30.
2. **The rule moves the weights and their levels in one step.** The mix of the members reads the new
   levels, and not the levels of the book before the move.
3. **A finite allocation reads the levels in the same way** for an asset with no price, through the
   last field `wl` of `FiniteAllocationInput`. The constructor on a result fills it. Weights that the
   caller states have no levels, so each of their zeros is a true zero.

`nothing`, a plain function and a rule of a user keep their answer. A realised book states no levels.
