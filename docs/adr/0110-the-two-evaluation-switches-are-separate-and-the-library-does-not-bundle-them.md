---
status: accepted
---

# The two evaluation switches are separate, and the library does not bundle them

## Context

A backtest reads a fold in two places, and each place holds a question the library had answered
once and for all.

**The first question is what a fold's return series means.** `calc_net_returns(w, X, fees)`
returned `X * w` net of fees on every observation. That is the reading the optimiser maximises,
and it is the right reading of the decision. It is not the reading of a fund: a fund buys the
weights once, and each position then grows at its own return, so the weights it holds move away
from the weights it chose. The gap is real money on a long fold.

**The second question is which weights the next fold starts from.** `fold_loop` threaded the
previous fold's *target* weights, so `Turnover`, `TurnoverEstimator`, `WeightsTracking`,
`TurnoverRiskMeasure` and the turnover fee all measured the change in the decision. A fund does
not trade the change in the decision. It trades the distance from what it holds to what it now
wants, and that distance is larger, because the holdings moved while the decision stood still.

The oracle computes the drifted series too, and it answers both questions with one
flag. Turning that flag on makes a fold report the drifted series **and** carry its held weights
into the next fold. The two answers arrive together, and there is no way to take one without the
other.

Two further facts shaped the answer, and each was measured rather than assumed.

- **A drifted fold adds no cross-fold dependency.** The drift reads one fold's own weights and
  one fold's own asset returns. It is a function of a fold, so it does not make a fold wait for
  its predecessor.
- **Threading the held weights does make a fold wait, and that wait already existed.** A run whose
  optimiser reads previous weights is sequential today, whatever the source of those weights is.
  `needs_previous_weights` decides it, and it reads the optimiser, not the scheme.

So the bundle costs something the split does not: bundling makes the first switch inherit the
second switch's sequential run.

## Decision

**The two questions are two switches, and each one is a field of its own.**

| Switch | Field | Off (`nothing`) | On |
| --- | --- | --- | --- |
| Weight Drift | `wd::Option{<:AbstractWeightDrift}` | `X * w` net of fees | the wealth ratio of the drifted holdings |
| Previous-Weights Source | `pws::Option{<:AbstractPreviousWeightsSource}` | the previous fold's target weights | the previous fold's held weights |

`nothing` on either switch is the library's original behaviour, so every number a caller has
today is unmoved until that caller sets a field.

**Each switch reaches the schemes that can read it, and no others.** `wd` is a flat field on
`KFold`, `CombinatorialCrossValidation`, `IndexWalkForward` and `DateWalkForward`. `pws` is a
flat field on the two walk-forwards alone, because a `KFold` fold and a combinatorial fold carry
no history: each of their folds is independent, so there is no previous fold whose held weights
could be read. `MultipleRandomised` and the two search estimators inherit both through their
inner `cv`. A switch that a scheme cannot honour is therefore absent from that scheme, rather
than present and refused.

**The drift is a cumulative product, and the held weights are one step beyond the last row of the
path.** Position values are `cumprod(1 .+ R; dims = 1) .* transpose(w)`, the wealth of an
observation is the sum of that row, and the return of an observation is the ratio of two
successive wealths. The weights held *through* observation `t` are the position values of `t`
divided by the wealth of `t`, and the weights carried *forward* are one step beyond the last
observation, which is what the next fold starts from.

**A fold that drifts carries a Held Weights record, and a fold that does not carries nothing.**
`HeldWeightsResult` holds the fold's asset returns, the held weights, the drift form that ran and
the weight path when the scheme asked for it. It rides in an `Option`-bound `hw` field on
`PredictionResult`, so a consumer that needs the path serves the fold that carries a record and
refuses the fold that does not, separated by dispatch rather than by an `isnothing` branch.

**The one-off cost has a clock of its own, and it is a third switch on a third type.** `Fees` and
`FeesEstimator` carry `fa::Option{<:AbstractFeeAmortisation}`, which names where the two fixed
charges `fl` and `fs` land on a return series. `nothing` charges them one time, on the first
observation, and the two leaves name the two clocks: `FirstObservationFees` is the word for that
default, and `AmortisedFees` spreads them evenly instead. It reaches no other term, because `l`,
`s` and `tn` are rates per period and charge on every observation, and it carries no count,
because every site that charges a fee knows the count it charges over and hands it in. The rule
and the shape of every fee verb are settled by
[#898](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/898). The schemes carry a
field of the same name, which overrides the fee's clock for a fold's realised series and reaches
the fit not at all; ADR 0122 records it, and the second leaf exists because a `nothing` there
means *inherit* rather than *first observation*. The switch is orthogonal to both evaluation
switches: a caller can drift without amortising, and amortise without drifting.

## Consequences

- **A drifted run stays parallel.** `needs_previous_weights` did not move, and neither switch
  reaches it. A caller who wants the fund's reading of the return series pays no run-time for it.
  Under the bundle the same caller would pay a sequential run.
- **Four settings exist where the oracle has two.** Off/off is the decision's
  reading. On/off reads the fund's series while it measures the change in the decision. Off/on is
  the setting a caller reaches for when the trades matter and the series does not. On/on is the
  fund's reading of both.
- **A turnover cap means what the caller thinks it means only when the source is on.** With the
  source off, the cap binds the change in the decision, and the trade the fund places is that
  change plus the drift. With the source on, the cap binds the trade.
- **The weight path is rebuilt, not stored, by default.** The record carries the drift form that
  ran, so the rebuild is bit-identical to the store. `store_weight_path` on the scheme turns the
  eager store on for a caller who reads the path many times.
- **A ruined member is dropped, and a ruined single vector raises.** A drifted wealth that reaches
  zero or turns negative has no return series, so the drift refuses to form one. Under a
  population the failing member takes an `OptimisationFailure` retcode and the existing filters
  drop it; a single weight vector is a population of one, so it raises `NonPositiveWealthError`.
- **The reproduction is exact.** With both switches on, the library reproduces the oracle's return series, held weights and executed turnover at the oracle's own
  tolerance, at any panel size.

## Alternatives considered

- **One flag for both questions, as the oracle has.** Refused. It is one
  switch fewer to explain and two capabilities fewer to offer, and it makes a drifted run
  sequential for a dependency the drift does not have.
- **One typed block carrying both axes, held as one field on every scheme.** Refused after it was
  first accepted. The block would have to ride on `KFold` and on the combinatorial scheme, where
  half of it can never be honoured, so the type would promise a capability the scheme does not
  have. Flat fields let each scheme carry only the switches it can read.
- **A field on every optimisation estimator rather than on the scheme.** Refused. It would go on
  sixteen or more structs and on `Pipeline`, and a Result-side read is not universal, because a
  naive optimisation result carries no fee field at all.
- **Two `Bool` fields.** Refused. The drift needs to name *which* drift ran, so that a rebuild of
  the path is bit-identical, and a `false` beside a stated form is a state that means nothing.
- **A new fee type for the smoothed charge, beside the existing one.** Refused on a measured
  cost: 201 `Option{<:Fees}` type bounds across 29 files would have had to widen. A field on the
  two existing fee types moves no bound.

## Amendment (2026-10-07)

**An unset Previous-Weights Source follows the Weight Drift.** The two switches stay two fields,
and each one stays `nothing` by default. But `pws = nothing` no longer means *the target weights*
on its own. It means *follow `wd`*: the target weights when `wd` is `nothing`, and
`DriftedWeights(wd)` when `wd` is set. `resolve_previous_weights_source` applies the rule, and
the three timeline schemes call it in `fold_evaluation`, so every route to the fold loop reads the
resolved source.

The reason is consistency. If the series drifts, the fund holds the drifted weights at the end of
the fold, so the trade it places next is `w_new - w_drifted`. A turnover charged against the
targets while the series drifts, or the reverse, prices a trade that no one placed. So the two
consistent pairs are (no drift, targets) and (drift, drifted weights). Under the old default, `wd`
alone gave an inconsistent pair: the turnover cases of `test_11b` stood `3.5e-3` from the oracle,
which carries one flag for the consistent drifted pair.

**The mixed pairs stay one keyword away.** A new leaf, `TargetWeights()`, states the target weights
explicitly, and an explicit `pws` overrides the rule. `wd` with `pws = TargetWeights()` drifts the
series and measures the change in the decision. That separates the turnover of the decision from
the turnover the fund executes, which is the one use the mixed pairs keep. The resolution maps
`TargetWeights()` to `nothing`, the target read of the fold loop, so no reader of the source grows
a third arm.

This changes the numbers of a run that sets `wd`, sets no `pws`, and reads previous weights. The
first consequence above still holds. Such a run was sequential already, because its optimiser reads
previous weights. A run whose optimiser reads no previous weights stays parallel, and its numbers do
not move. The table of the decision now reads
"Off (`nothing`): follows `wd`" for `pws`. Recorded by #1518, from row R102 of #1416.

## Amendment (2026-10-28)

**`DriftedWeights` carries no Weight Drift.** It was `DriftedWeights(; wd = SelfFinancingDrift())`,
and it is now a singleton, `DriftedWeights()`, like `TargetWeights()`. The field had one reader,
`held_weights_drift`, and only in the setting where the scheme drifts nothing. When the scheme
set `wd`, the `wd` of the scheme ran, and the field of the source had no effect. So
`wd = A, pws = DriftedWeights(; wd = B)` dropped `B` with no warning. That is a state that means
nothing, which is the reason this ADR gave to refuse two `Bool` fields.

A scheme that drifts nothing and threads the held weights now computes them under
`SelfFinancingDrift()`, the old default of the field, so no number moves. `held_weights_drift` is
now `public`. Its fallback on `AbstractPreviousWeightsSource` gives `SelfFinancingDrift()`. A
source that drifts its held weights in another way is a new sibling of `TargetWeights` and
`DriftedWeights`, with its own method. The four settings are:

| `wd` of the scheme | `pws` of the scheme | Return series | The next fold starts from | Drift that runs |
| --- | --- | --- | --- | --- |
| `nothing` | `nothing` or `TargetWeights()` | the target weights | the target weights | none |
| `SelfFinancingDrift()` | `nothing` or `DriftedWeights()` | the drifted holdings | the held weights | the `wd` of the scheme |
| `SelfFinancingDrift()` | `TargetWeights()` | the drifted holdings | the target weights | the `wd` of the scheme |
| `nothing` | `DriftedWeights()` | the target weights | the held weights | `SelfFinancingDrift()` |

The docstring of `AbstractPreviousWeightsSource` holds the same table, and the schemes link it.
Recorded by [#1860](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1860), under
ADR 0222.

## Amendment (2026-12-29): the rule that follows the Weight Drift has a name (#2923)

The amendment of 2026-10-07 gave `pws = nothing` the meaning *follow `wd`*. That rule is now
`DriftDependentWeights()`, the default of `pws`, and the slot refuses `nothing`. It is a rule and not a
Previous-Weights Source: called with the Weight Drift, it returns `TargetWeights()` when the
scheme has none, and `DriftedWeights()` otherwise. The numbers of every pair stay the same. The rows of
the tables above that read `nothing` for `pws` read `DriftDependentWeights()`. `wd` keeps
`nothing`, because a scheme with no drift skips a step.
