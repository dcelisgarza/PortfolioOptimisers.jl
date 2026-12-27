---
status: accepted
---

# An optimiser forwards to its prior alone, and a read-out reconstitutes the carrier and runs the batch path

## Context

[Map #861](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/861) lifts every layer above
the moments onto the online seam. [ADR 0106](0106-a-partial-fit-state-is-the-one-result-an-estimator-holds.md)
fixed where a Partial Fit State lives,
[ADR 0107](0107-the-update-seam-has-two-verbs-and-a-view-slices-by-asset-and-drops-by-observation.md)
fixed its two verbs, and
[ADR 0136](0136-a-prior-folds-and-carries-the-buffer-is-owned-once-and-a-cap-is-either-a-scenario-cap-or-a-window.md)
put the prior family on it: a prior folds and carries, and the returns are owned once, at the
bottom of the chain. [Issue #867](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/867)
decided the optimiser layer, and
[issue #1007](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1007) built it.

An optimiser is the layer where the seam meets everything that is not a moment. A `JuMPOptimiser`
holds a prior, a solver, weight bounds, budgets, cardinalities, turnover, fees, tracking, `N`
return terms and `M` risk measures each with its own uncertainty set; a `HierarchicalOptimiser`
holds a clustering estimator beside its prior; a meta-optimiser holds inner optimisers of its own.
Two facts about that layer decided the shape. `_optimise(sr::SubsetResampling, rd)` hands each
subset `port_opt_view(rd, idx)` — a view of the **caller's `ReturnsResult`**, not of the outer
prior's result — and every meta-optimiser does the same. And every `UniverseSets` constraint
resolves **by asset name**, which lives in `rd.nx`; a `LowOrderPrior` carries `X` and no names. A
read-out that handed the batch path a bare matrix would hand its inner optimisers an empty panel
and its constraint estimators no names.

### What the oracle does

Its optimiser's `partial_fit` folds *and* solves in one call — its own docstring says the problem
is solved fresh on each call — so a warm-up of `T` observations costs it `T` solves, and a failed
solve strands an estimator whose state has advanced past the last answer it can give, which is why
it refuses an estimator chain as a fallback and falls back to the previous weights alone. Its
observation flows straight into `prior_estimator.partial_fit(X, y)`, and everything downstream
reads the buffer the prior result carries; the names ride on the estimator, pinned at the first
call.

### What #968 left on the table

Issue #867 §3 specified one `ReturnsBufferState` holding every per-observation column of the carrier,
carried by `EmpiricalPrior` as pass-through columns it never reads. #968 landed before that
correction and built the prior's states without it — a `PriorCarryState` holding the rows, a
`SampleBufferState` for a refit, and at first a `FactorSampleBufferState` for a prior whose batch
verb requires `F`, which [#1013](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1013)
folded back into the one buffer — and the prior's step keeps the arity of its batch verb,
`partial_fit!(pe, x, f = nothing)`, with no slot for a benchmark or a timestamp. So the
pass-through columns have no home at the prior layer, and the state #867 named has to live
somewhere else.

## Decision

### Two verbs and one forward

`partial_fit!(opt, rd)` folds the observations of a carrier and returns the estimator; it solves
nothing. `optimise(opt)` with no returns reads the state out and solves once. The step **forwards
the observations to the prior alone**, in the prior's own arity — `X` and `F` verbatim, with a
missing `F` refused by name at the door when the prior's estimator tree requires one, and the
active mask of a time-varying Asset Panel as the keyword the prior's step takes — and to nothing
else. What the prior does with `F` is its tree's decision, not the optimiser's: the tree records
it, drops it, or takes what it is given, exactly as its batch verb does
([ADR 0136](0136-a-prior-folds-and-carries-the-buffer-is-owned-once-and-a-cap-is-either-a-scenario-cap-or-a-window.md)). Every optimiser has a `pe`, the three
meta-optimisers included, so one named forward per family reaches the whole library and the rule
for every optimiser added later is stated once: **an optimiser forwards the observation to its
prior and to nothing else, and everything it holds beside the prior takes its ordinary batch fit at
read-out, from the reconstituted carrier.**

The arity mirrors each layer's batch verb. The optimiser's is `optimise(opt, rd::ReturnsResult)`,
so its step takes a carrier — one row for a step of a walk-forward, a block for a warm-up — and
unpacks it on the way down. A JuMP head forwards to the `JuMPOptimiser` it holds and a
hierarchical head to its `HierarchicalOptimiser`, because the bundle is what holds the prior.

### The read-out reconstitutes the carrier and runs the batch path

`optimise(opt)` rebuilds a complete `ReturnsResult` from the state, swaps the folded prior for its
read-out `prior(pe)` — a Prior Result, which the batch path does not refit, so the solve reads the
prior's exact fold and the step stays quadratic in the assets — drops the state, and calls
`optimise(opt′, rd′)`. The clustering estimator, the constraint estimators, all `N + M` uncertainty
sets and a meta-optimiser's inner optimisers are therefore identical to batch **by construction**,
from one carrier and with no state of their own. No uncertainty set gains a method; the oracle
reaches the same place by recomputing its one online set from the prior result on every call.

The read-out is **pure**. The state moves at `partial_fit!` and nothing else writes it, so
`optimise(opt)` is callable any number of times for the same answer, and a failed solve leaves the
state where the last fold put it. The ordinary fallback chain therefore walks unchanged: each
fallback is handed the reconstituted carrier and fits from it as it would from the caller's, and
`factory(res, fb)` records the chain. The oracle's refusal of an estimator chain rests on a
premise — a state advanced past the last answer it can give — that splitting the verbs removed.

The fold-less entry `optimise(opt)` is now one method on the root, chosen by dispatch on the
host's `cache`. A host that has taken a step is read out; a host whose prior is already a result
is handed back with an empty carrier, which is the entry it has always had; any other host is
refused by name. The nine per-family `optimise` signatures that defaulted `rd` to an empty carrier
lose the default, because a default argument is a second one-argument method that would shadow the
read-out.

### The Fold Context lives on the host, and the returns stay owned once

The state #867 named is a `ReturnsBufferState`, and it lives in a `cache` field on the eight hosts
that hold a prior or read the observations directly: `JuMPOptimiser`, `HierarchicalOptimiser`,
`InverseVolatility`, `NestedClustered`, `Stacking`, `SubsetResampling`, `EqualWeighted` and
`RandomWeighted`. It carries what the prior does not: the benchmark column as a
`SampleBufferState` of its own, a single-column benchmark and the timestamps as plain vectors,
the factor column as a `SampleBufferState` **only when the prior's tree never reads it**, and the
context pinned by the first step and checked at every step after it — `nx`, `nf`, `nb` and a
static Asset Panel. The returns stay **owned once, by the prior**; the context reads them out of
the prior's own buffer through `prior_returns_buffer`, which walks a wrapping prior down to the
prior that holds the rows. `F` is owned once on the same terms: a prior whose tree reads it —
`needs_factor_returns` answering `true` or `nothing` — records it inside its own Sample Buffer
beside the rows, and the read-out reads it back through that buffer's `factor_buffer`; only where
the tree answers `false` does the context keep the column, because the prior then holds nothing
to read it from. Only `EqualWeighted` and `RandomWeighted`, which hold no prior but derive the
Coverage Universe of their own window, keep the rows and the factor column in their context,
because with no prior beneath them they are the bottom of the chain and ADR 0136's rule is
unbent.

The context takes its cap from the prior's buffer, so a wrapper's `max_history` windows the whole
carrier and the read-out's rows line up with the prior's. `Online` therefore wraps the **prior**,
never the host; wrapping a host that holds a prior is refused by name, and the two prior-less
heads take the wrapper and seed a context carrying its cap.

A time-varying Asset Panel is never pinned. Its active mask rides into the returns buffer beside
the rows it explains — the prior's buffer, or the head's own — and the read-out rebuilds the panel
from it. A static panel is context and is pinned like the names.

### What the step refuses, and why

Six refusals, each an `ArgumentError` naming the field or the type.

- **A finite allocation.** `DiscreteAllocation` and `GreedyAllocation` convert a weight vector
  and prices into share counts and read no returns window, so they have no online step and need
  none; the message names `optimise(da, w, p)`.
- **A `TimeDependent` on `pe`, and a schedule of optimisers.** A schedule swaps the estimator that
  carries the state, and a member that never saw the folded rows cannot be handed them. A fold
  loop resolves the schedule before it steps. Every *other* schedule passes: `wb`, `bgt`, `lt`,
  `card` and their siblings hold values, and the read-out runs the batch path with whatever the
  schedule currently holds.
- **A Prior Result in `pe`.** It has no state to fold into; it is batch configuration, and the
  fold-less entry still serves it.
- **An implied-volatility surface.** The prior's step folds the returns and the factors alone, so
  a step carrying `iv` would fold a covariance that reads the surface without it and read out an
  answer a batch fit would not give. The refusal is loud where the alternative was silent.
- **A time-varying Panel Field.** A time-varying field's rows are sample, and the seam's buffers
  hold numbers, so the step has nowhere to keep a categorical or a tensor field and the read-out
  could not rebuild the panel. The masks-only panel of the ingestion layer passes.
- **An estimation mask narrower than the active mask.** The exact folds of the moment layer take
  an active mask and no estimation mask, and only the two regime-adjusted families read one, so an
  estimation universe narrower than the active one cannot be honoured online. The reconstituted
  panel carries the active mask as both.

**No frontier refusal.** A frontier read-out is an ordinary frontier over the observations folded
so far, which is meaningful; what has no meaning is turnover *across* those frontiers, and that is
[#1004](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1004)'s, in batch and online
alike. **No previous-weights threading.** The loop threads them and the step does not, which is the
oracle line for line and correct today for every non-frontier optimiser.

## Considered options

1. **Widen the prior's state to the `ReturnsBufferState` #867 §3 drew** — one state, on the
   prior, holding every column. Rejected because #968 had landed three prior states with the
   prior's batch arity, and the prior's step has no slot for a benchmark or a timestamp: the
   pass-through columns would have to travel a verb whose signature is `prior(pe, X, F, pnl)`, and
   every one of the three states, every wrapper seed and every family that narrows its `cache`
   would have to move.
2. **Hand the batch path a bare matrix at read-out.** Rejected by the two facts in the context:
   the meta-optimisers view the caller's carrier and the constraints resolve by name.
3. **Fold and solve in one verb, as the oracle does.** Rejected: a warm-up of `T` observations
   is `T` solves, and a failed solve strands the state, which forces the oracle's refusal of
   an estimator chain.
4. **The context on the head rather than on the bundle** — `MeanRisk.cache` rather than
   `JuMPOptimiser.cache`. Rejected: fourteen hosts instead of eight, and the bundle is what holds
   the prior the step forwards to.
5. **Forward the estimation mask, and let a plain member refuse it.** Rejected: the refusal would
   be a `MethodError` from the moment layer on the first row where the masks differ, mid-run.

## Consequences

- The seam's shape holds at a third layer, unbent: `cov(ce, X)` / `partial_fit!(ce, x)` … `cov(ce)`;
  `prior(pe, rd)` / `partial_fit!(pe, rd₁)` … `prior(pe)`; `optimise(opt, rd)` /
  `partial_fit!(opt, rd₁)` … `optimise(opt)`. After `t` observations, `optimise(opt)` equals
  `optimise(opt, rd[1:t])` — exactly for the carrier the read-out rebuilds, and to the moment
  layer's own tolerance for the weights. `test/test_24b_optimiser_partial_fit.jl` pins the three
  identities of #867 §10.
- Eight hosts gain a `cache` field that `show_fields` hides, so no doctest moves. `factory` carries
  it and `port_opt_view` slices it, because a fold loop hands a folded optimiser through both.
- The `pe` slot of the six prior-holding hosts admits an `Online`, through the `Onl` alias ADR
  0136 introduced for the prior hosts, and the optimisers write the `update_online_estimator`
  recursion that reaches it; the two wrapping priors write the same recursion for the prior they
  embed, so a wrapper two levels down is seeded at warm-up.
- `iv`, a time-varying Panel Field and a narrowed estimation mask do not travel the step, and each
  is refused by name. Carrying any of them is a decision for a later ticket of map #861, and the
  refusals mark where it lands.
- `F` is held once. A factor prior under `Online` records it in its own buffer and the context
  keeps none; a prior that never reads it leaves the column to the context. The read-out's `rd′.F`
  therefore comes from whichever of the two owns it, and `returns_result` reads the prior's buffer
  when the context holds no factor column. #1013 replaced the duplicate this bullet used to
  record.

## Amendment (2026-09-18)

**A read-out is one of two kinds, and the reconstitution this ADR fixed is the first.**
[ADR 0155](0155-an-online-portfolio-selection-head-is-a-naive-optimiser-whose-batch-verb-is-a-causal-pass-and-whose-read-out-is-its-own-recursion.md)
brings in the first optimiser whose read-out is not a batch fit: an online portfolio selection
head updates its allocation from each realised price relative through a one-step rule, fits no
moment and solves no programme, and the state it holds *is* the answer. There is nothing to
reconstitute, because no batch fit over the folded rows would produce the weights it holds.

An optimiser's read-out is therefore one of two kinds, and which one is the family's to declare:

- A **reconstitution**, as decided above: the read-out rebuilds the carrier from the state,
  swaps the folded prior for its read-out, and runs the batch path, so everything beside the prior
  is identical to batch by construction and the identity `optimise(opt) == optimise(opt, rd[1:t])`
  holds to the moment layer's tolerance. Every host this ADR named takes it.
- A **recursion**: the read-out reads the allocation the state holds, wraps it in a Result, and
  runs no batch path. The family's batch verb is defined as the same causal pass the online step
  takes — the rule applied to every row in order from the start weights — so the identity holds
  **exactly**, both arms taking the same sequence of single-row updates. Such a state holds no
  column buffer, only the recursion's carriers, the pinned Fold Context and the timestamps, and
  it refuses `merge_states` because an online update is not a sufficient statistic for its block.

The rule that an optimiser forwards the observation to its prior and to nothing else is unchanged
where a prior is held: a recursive head that reads a forecast off a prior forwards the observation
to that prior *and* folds its own recursion, and everything else it holds still takes its
ordinary batch treatment at read-out. The sentence in `GLOSSARY.md`'s *Fold Context* entry that
nothing above the prior takes a step of its own now names the recursion as the one thing that
does.

## Amendment (2026-10-12)

**A fallback under a reconstitution fits its own prior from the rebuilt carrier, and steps not
at all.** [#1633](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1633) asked whether
a fallback estimator at a read-out should take the carried prior of the optimiser it replaces, or
fit its own prior over the folded rows. The decision above already hands each fallback the
reconstituted carrier, and #1633 keeps that rule after it weighed two other options.

- **Step the fallback beside the optimiser.** Rejected. A carry fold is exact (ADR 0136), so a
  batch fit over the held window gives the prior that a stepped fallback would carry. The step
  would cost a fold at every row for a fallback that runs only when a solve fails, where the batch
  fit costs one fit on the failed read-out alone.
- **Hand the fallback the carried prior of the optimiser.** Rejected. The prior of a fallback is
  its own configuration, and a different estimator from the prior of the optimiser in general, so
  the substitution would change what the fallback computes and say nothing.

A fallback therefore sees the window the optimiser holds: every folded row under an uncapped
carry, and the last `max_history` rows under `Online(pe; max_history)`. An `Online` in a fallback
stays refused at the entry of the online arm, because nothing steps it.
`test/test_24c_online_fold_loop.jl` locks the rule: an estimator fallback answers a failed step
as it answers the batch fold.

An Online Portfolio Selection head has no carrier to rebuild, so its fallback cannot take this
route. [ADR 0155](0155-an-online-portfolio-selection-head-is-a-naive-optimiser-whose-batch-verb-is-a-causal-pass-and-whose-read-out-is-its-own-recursion.md)
carries the amendment that steps it.

## Amendment (2026-10-12, #1632)

**An implied-volatility surface travels the step, in the buffer that holds the returns**
([#1632](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1632)). The refusal of `iv`
above is withdrawn for every optimiser. `iv` holds one value for each observation and asset, as the
returns and the masks do, so `SampleBufferState` records it beside them, under the same offset, count
and cap. `ivpa` has no observation axis, so the first append pins it, as `vcat` of two returns
carriers already pins it, and a later step with another `ivpa` is refused by name.

- **No statistic of the regression folds.** The regression of `ImpliedVolatility` reads windows
  that end at the last observation, so a new row moves every window. The oracle has no online fit of
  its implied covariance either: its online step raises `TypeError` for it. So the read-out refits the
  regression over the rows of the buffer, and the online answer equals the batch answer over the same
  rows.
- **One place holds it.** The buffer that holds the returns holds the surface: the prior's buffer on
  the refit, the carried buffer of `EmpiricalPrior` on its carry, and the Fold Context's own `X` for a
  head with no prior. No predicate and no ownership flag are needed, because the surface goes where
  the returns go. The call with no data of a refit gives `iv` and `ivpa` to the batch verb. The carry
  of `EmpiricalPrior` gives them to a member that it refits, and a member that folds never reads them.
  `returns_result` gives them back, so the clustering and every other member above the prior read the
  surface as they read it in batch.
- **The carry of `CrossSectionalFactorPrior` carries it twice.** Its Descriptors read the carried
  panel rows, as the batch Descriptors read the returns data, so the carried rows hold `iv` beside
  the returns and the first step pins `ivpa`
  ([#1647](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1647)). Its buffer records
  them too, so `returns_result` gives them to every member above the prior.
- **Two folds still refuse it, by name.** The exact folds that keep numbers alone, the step of a
  covariance estimator in `covariance_forecast_evaluation` and the step of an online portfolio
  selection, refuse it in `step_active_mask`.
- **A gap in the surface.** The panel method of `ImpliedVolatility` excludes an asset whose surface
  has a gap from the Coverage Universe, and the refit calls that method, so it gives the batch answer
  for a gapped surface too. The carry of `EmpiricalPrior` refits a member through its plain method,
  which reads no panel. That plain method now refuses a gap in `iv` as it refuses a gap in `X`, so the
  carry fails by name where it would have answered for an asset that the batch fit does not price.
  That the carry refits through the plain method at all is
  [#1639](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1639).

## Amendment (2026-10-12, #1645, #1646 and #1651)

- **The prior folds `X - B` under `brt`, and the context keeps the raw rows.** The batch prior
  reads `X - B` under `brt = true`, and the step folded the raw `rd`. So the prior folded `X`, and
  online weights differed from batch weights with no error
  ([#1645](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1645)). `fold_returns` now
  gives the prior `prior_step_returns(rd, brt)`, which holds `X - B` in `X`, and the Fold Context
  keeps the raw rows beside the buffer of the prior
  ([#1651](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1651)). So `returns_result`
  rebuilds the raw `rd`, and the identity "the rebuilt `ReturnsResult` equals `rd[1:t]` field by
  field" holds under every value of `brt`. Each reader above the prior subtracts the benchmark
  itself under `brt`, as in batch (ADR 0204).
- **The head of an online portfolio selection carries `iv`.** Its rows buffer is now a
  `ReturnsBufferState` that owns the returns, so it records the surface beside the rows, and
  `step_active_mask` no longer refuses `iv`. The step of a covariance estimator in
  `covariance_forecast_evaluation` refuses it itself, because its exact fold keeps numbers alone
  ([#1646](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1646), ADR 0204).

## Amendment (2026-11-23)

**A member above the prior keeps a state of its own** (#2169, built in #2174). The decision of
this ADR still holds for the observations: `partial_fit!(opt, rd)` folds them into the prior
alone, and `optimise(opt)` with no returns runs the batch path. A `SpectralSeriation` in the
field `ser` of HRP or Schur adds one more state, which is not a statistic of the observations:
the coordinates and the order of its last fit, a `SpectralSeriationState` in its `cache`.

- The online arm of a walk-forward writes it after the fit of each fold, through
  `carry_fold_state(est, pred)`. The generic method returns `est`, so every other estimator is
  unchanged. The next fold views the state onto its Investable Mask, projects the coordinates
  onto its own eigenspace and breaks a tie by the order, as the `partial_fit` of the oracle
  does.
- The state is over the universe of the estimator, with `NaN` at an asset that the last fit
  did not order, so an asset can leave and come back.
- `merge_states` refuses two states, because the memory is not a sufficient statistic.
- An ordinary walk-forward fits each fold from the configuration, so it keeps no memory, as in
  the oracle. `partial_fit!(ser, X)` is the step of the memory outside an optimiser.

## Amendment (2026-12-03, #2513)

**A read-out over a window that covers no asset refits the prior in the batch path.** The read-out
puts `prior(pe)` in the place of the folded prior. The carry of `EmpiricalPrior` read a mean and a
covariance that were `NaN` at every asset when every asset had a gap in the folded rows, and the
positive definite repair of that matrix raised a LAPACK error that named no cause. Batch and online
then differed: the batch prior refuses such a window with `IsEmptyError`, and the solve turns that
refusal into an `OptimisationFailure` (ADR 0117, amendment of #2503).

- **The carry read refuses as the batch prior does.** A folded member has no reduction to the
  Coverage Universe, so its estimate is `NaN` off that universe. The read refuses a mean or a
  covariance with no finite entry with the `IsEmptyError` of `coverage_sentinel`
  (`assert_carry_covers_an_asset`), when every row that the members folded covers no asset. A
  member in its own warm-up is `NaN` over a covered window, and the batch prior passes that
  estimate on. The `PriorCarryState` records the Coverage Universe of every folded row (`cmsk`,
  `fold_coverage`, #2547), because a buffer with a cap keeps fewer rows than the members fold. The shape form of `matrix_processing_block!` repairs nothing on
  a matrix with no finite diagonal entry, as a plain folded covariance answers `NaN` there. The
  matrix form returns such a matrix as it is too (#2551), so a covered window of one row gives
  the same `NaN` estimate in the batch fit and in the carry read.
- **The read-out refits on that refusal alone.** `read_folded_prior` catches the `IsEmptyError` of
  the read and leaves the folded estimator in `pe`. The batch path then fits it over the rebuilt
  carrier, which holds every folded observation, and a batch fit reads no partial-fit state. So the
  solve meets the refusal of the batch fit inside `optimise`, the fallback chain runs, and the
  online walk-forward holds the same folds as the batch expanding walk-forward. A read that covers
  an asset is unchanged, and it costs no time and no byte more.
- **A read that prices no asset of a covered window gives a prior result that prices none
  (#2582, #2587).** The read of a Cross-Sectional Factor Prior gives the `NaN` estimate when no
  asset is investable at its latest observation, as the batch prior does (ADR 0115, amendment of
  #2559). A prior that a user writes can still raise `NoInvestableAssetError` from its read. A
  refit cannot reach that refusal, because the rebuilt carrier holds no Panel Field. So
  `read_folded_prior` puts a `LowOrderPrior` with `NaN` at every entry in `pe`. The solve meets
  the `NoInvestableAssetError` of `investable_mask` inside `optimise`, and the fallback chain
  runs, as in the batch solve over the same window.

## Amendment (2026-12-22, #2861)

[#2861](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2861) lets the fold loop take a schedule
on `pe` and a schedule of optimisers: it fits a new entry again from the rows of the fold. The refusal
in *What the step refuses, and why* stays for a step taken by hand. The amendment of
that date to
[ADR 0140](0140-a-walk-forward-declares-its-fold-fit-and-the-online-arm-threads-the-estimator-from-a-cold-start.md)
holds the rule.

## Amendment (2026-12-24, #3070): the step takes an estimation mask that differs from the active mask

The refusal of *An estimation mask narrower than the active mask* is withdrawn. Three facts changed
after the decision. The fold of a regime-adjusted covariance takes both masks. The state of a refit
records both. An `EmpiricalPrior` can hold, in `me`, a prior that reads the estimation mask.

- **The carry of `EmpiricalPrior` records the mask that a member reads.** `reads_estimation_mask(est)`
  answers from the tree, as the other questions of the step do. A Descriptor that reads the market
  return is a reader, because the mean of that return runs over the estimation universe. The field `mask_record` of the prior
  states the rule. `nothing`, the default, records the estimation mask only when a member that the call
  with no data fits again reads it, so a plain prior stores one mask, as before. A covariance that folds
  keeps what it read, and stores no mask either. `RecordEstimationMask()` records it at each step.
- **A covariance folds the masks of its batch fit.** `fold_mask_keywords` gives them, for the carry
  and for the step of `covariance_forecast_evaluation`.
- **The step of an optimiser records the mask for the optimisers that the head holds.** `optimise(opt)`
  gives the rebuilt panel to the fallback of a head and to the inner optimisers of a meta-optimiser.
  Each fits a prior of its own, and that prior can read the estimation mask.
  `members_read_estimation_mask` asks the head, because the bundle of a JuMP head or of a hierarchical
  head does not see the fallback. When the answer is `true`, the step sets
  `RecordEstimationMask()` on a prior that folds the raw returns. A context that keeps the raw rows
  records the mask itself. That is the case under `ExcessSource()`, for a head with no prior and for a
  `Blend`. A head with no such member pays one question.
- **A schedule that is a function counts as a reader.** `TimeDependent(ctx -> opt)` gives its value at
  the fold, after the step. No code can find out which estimator it gives. So the step records the mask,
  and the cost is one stored mask. The other answer, `false`, gave the resolved member a copy of the active
  mask, and thus a wrong universe with no message. A vector schedule answers for each entry.
- **A `Pipeline` asks each step that does not own the rows.** `fit(pipe)` with no data runs them all over
  the rebuilt returns data, before the owner and after it. A step answers at each depth: a nested
  `Pipeline` for its own steps, a `Blend` for its members, and the scorer of a selector for its optimiser
  and its grid. A callable step gets the whole context, so it counts as a reader too. An optimiser that owns the rows gets the answer beside that of its own
  members.
- **A carry read refuses only for a plain member.** The amendment of #2513 refused every mean and
  covariance with no finite entry over rows that cover no asset. A mask-aware member takes the whole
  window, and its batch fit refuses none (ADR 0117). On a day with no listed asset, an exponentially
  weighted prior thus gave `NaN` in batch, and its read raised an `IsEmptyError`.
  `refuses_empty_coverage` asks the member, through `reads_active_mask`, which now answers for the
  expected returns and the co-moments too. The read of a `HighOrderPriorEstimator` refuses the same
  rows for a plain co-moment, and gives the `NaN` estimate of its batch fit for each other cause.
- **No other field reads the mask.** A clustering estimator and an uncertainty set get the returns with
  no panel, in batch and online.
- **The head of an online portfolio selection refuses the mask.** Its buffer records the active mask
  alone, and its rule reads that buffer at each row. So it refuses a mask that a member of the rule
  or the Allocation Set of the fold reads, with the batch fit as the cure. A fee reads no mask. Its fallback steps itself, and gets both masks.
  A fallback that holds a Step Schedule (#2861) does not step. The head keeps its rows, with the
  estimation mask when an entry can read it.

The other form was a record of both masks at each step. A plain prior would then store a second mask
of the whole stream that nothing reads. A refusal of a member that reads an unrecorded mask was the
first form of the step of an optimiser. The head can answer before it folds, so the step records the
mask, and no call fails. Option 5 above does not return: each member gets the masks that
its own batch fit reads, so no plain member meets a keyword that it does not take.
