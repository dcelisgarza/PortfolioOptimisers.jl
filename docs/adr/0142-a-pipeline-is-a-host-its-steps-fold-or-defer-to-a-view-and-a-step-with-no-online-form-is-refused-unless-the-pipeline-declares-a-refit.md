---
status: accepted
---

# A Pipeline is a host: its steps fold or defer to a view, and a step with no online form is refused unless the Pipeline declares a refit

## Context

[Map #861](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/861) wants every layer
above the moments to take the online step, and the `Pipeline` is the outermost one. The fold loop's
online arm exists
([ADR 0140](0140-a-walk-forward-declares-its-fold-fit-and-the-online-arm-threads-the-estimator-from-a-cold-start.md)):
a walk-forward that declares `ff = OnlineStep()` warms one estimator up, folds each fold's new rows
into it, and hands the callback a `Fold` whose `train` is `nothing`, *the estimator holds its
window*. The optimiser takes that step
([ADR 0137](0137-an-optimiser-forwards-to-its-prior-alone-and-a-read-out-reconstitutes-the-carrier-and-runs-the-batch-path.md)):
`partial_fit!(opt, rd)` forwards to the prior alone, and `optimise(opt)` with no returns rebuilds
the carrier from a Fold Context and runs the ordinary batch path, so every consumer above the
prior is batch by construction. The search takes it
([ADR 0141](0141-a-search-scores-every-candidate-through-the-one-fold-loop-online-and-batch-alike.md)).
The Pipeline refuses it at its three doors by name, pending
[#872](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/872), which decided what a
fold with no training window means to a Pipeline's `fit`.

A Pipeline differs from an optimiser in one respect: **steps run before the row owner and change
the rows it folds.** Its preprocessing steps and its selectors are fitted on the window and
replayed, and the batch expanding walk-forward refits every one of them every fold
(`fit_and_predict(pipe, data; train_idx, …)` calls `fit(pipe, data_train)`, `03_Pipeline.jl:983`),
so the universe a selector picks and the values a fill writes both move fold to fold. The oracle
of the map is that the online run equals that batch run fold for fold. Four measurements shaped
the decision.

1. **What each fitted state does when refitted over one more row** sorts the steps into three
   classes. `PricesToReturns` reads rows `t - 1` and `t` and holds nothing; `PriceGapFill` with
   `CarriedPrice()` or a constant seeds `obs[end]` or the constant and carries the last observed
   price forward within the span (`08_PriceGapFill.jl:260`, `:300`); `MissingDataFilter`'s row
   filter at its default `row_thr = 1.0` drops nothing. These are **row-local**: a longer window
   leaves every earlier row's transform unchanged. `MissingDataFilter`'s column filter fits `nx`,
   the columns whose missing share is at most `col_thr` (`09_PriceFilters.jl:116`), and the three
   asset selectors fit `nx`, the columns kept (`13_AssetSelection.jl:173`). These are
   **universe-only**: a longer window changes which columns survive and nothing else.
   `PriceGapFill` with `MeanValue()`, `MedianValue()` or a function fits a per-asset statistic
   over the window (`:263`) and re-prices every earlier gap when the window grows; `MissingDataFilter`
   with `row_thr < 1` drops a price row whose missing share *among the fitted columns* exceeds
   the threshold, so a row kept at `t` is dropped at `t + 1` when a column leaves, and the returns
   either side of it move. These are **window-valued**: no state folded at `t` can be corrected,
   so no exact online form exists.
2. **A populated state is viewable by asset.** `test_08p_regime_partial_fit.jl:240` pins
   `cov(port_opt_view(cv, i)) == cov(Covariance(), X[:, i])` on a state folded over every column,
   and `ReturnsBufferState`, `PriorCarryState` and `SampleBufferState` each carry
   `port_opt_view`. A state fitted on the full universe, viewed to a column set and read out, is
   the batch fit over that column set — which is what
   [#866](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/866)'s *a state lives on
   the full universe and never re-slices* needs to serve a universe that moves.
3. **The optimiser's `pe` is dead configuration in a Pipeline with a prior step.**
   `inject_context` routes `ctx.prior` into the optimiser's `pe` before the step runs
   (`03_Pipeline.jl:629`), so the optimiser's own prior is never fitted there. The row owner of a
   Pipeline is therefore not fixed by the optimiser's type but by the steps.
4. **The oracle refuses every Pipeline.** It raises
   `TypeError("Pipeline is not supported")` in `online_predict`, `online_score` and
   `OnlineGridSearch` (`model_selection/_online/_validation.py:862`), because scikit-learn 1.9.0's
   `Pipeline` defines no `partial_fit`; no selector of the oracle has one; and the width of
   every online estimator is pinned at the first call. A caller of the oracle cannot run a
   Pipeline online, and the oracle never meets a re-selection between two steps. Any route here
   adds capability and removes none.

Two earlier rulings of the map pull apart on the window-valued class.
[#704](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/704): *a host folds every
member that folds and runs the batch verb over its own rows for every member that does not, so a
caller writes the estimator they would write in batch.*
[#870](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/870): *refused at the door by
name rather than run as a refit in silence, because a caller who declared the step would otherwise
read a batch answer as an online one.* And
[#865](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/865) fixed that *the `Online`
wrapper is the declaration that seeds a refit buffer*, whose cap
[#997](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/997) made the window.

## Decision

**A Pipeline is a host.** `partial_fit!(pipe, data::Prices_RR)` walks the steps in order, hands
each the new rows and takes back what it emits, and returns the rebuilt Pipeline, as every host
does. `fit(pipe)` with no data reads it out, mirroring `optimise(opt)`, and
`fit_and_predict(pipe, data; train_idx = nothing, test_idx)` is the fold loop's door. The read-out
returns an ordinary `PipelineResult`, so `predict`, `assert_universe_aligned` and the search
consume it unchanged. Its arity mirrors the batch verb's: `fit(pipe, data)` takes a carrier, and
so does the step.

**The row owner is found by a walk, not chosen.** It is the prior step when there is one, because
`inject_context` overrides the optimiser's `pe` with it; else the optimiser step, which is then a
host of ADR 0137 and carries its own Fold Context; else a prior-less head, the bottom of its own
chain. The Pipeline holds a Fold Context of its own — `cache::ReturnsBufferState`, the benchmark
and timestamp columns and the static panel — **only when a prior step owns the rows**, because
then no host below it holds them. The Fold Context takes the owner's cap, as ADR 0137's do.

**Each step before the row owner takes the step in the form its class allows.**

- A **row-local** step folds. `PricesToReturns`, `PriceGapFill` and `MissingDataFilter` gain
  `cache::Option{<:AbstractPartialFitState} = nothing` and an online form of their own, and read
  out to today's Results. The form is one verb, `partial_fit_transform(step, block)`, which
  folds the block and **emits** the block its transform gives it, because the two halves are
  inseparable — the first return of a new block is computed from the last price row the step
  kept, so a fold that returned the step alone could not hand the Pipeline the rows the owner
  folds. `partial_fit!(step, block)` is that verb's first element, and the read-out is
  `fit_preprocessing(step)` with no data. `PricesToReturns` keeps the last price row as a
  one-row carrier, so the span, the panel and the implied volatilities of the row ride with it,
  and under `CatchUpGapReturn` the last observed price of every series column — the assets, the
  factors and the benchmark, which the conversion treats alike — and emits the new return rows
  exactly; `PriceGapFill` keeps the carry per column and emits the filled rows;
  `MissingDataFilter` keeps the missing count per column and the row count, passes every row
  through, and defers its column filter to the read-out. The state lives on the step, as
  ADR 0106 places every Partial Fit State, so a step's online form is tested alone against its
  batch fit as every moment's is, and a caller's own preprocessing estimator joins the host route
  by writing three methods: the transform, the data-less read-out, and `supports_partial_fit`
  answering `true`.
- A **universe-only** step folds nothing and defers. A selector's `partial_fit!` is the identity
  on the rows. At read-out the step's batch verb runs over the owner's carried rows, its Result is
  applied to `ctx.returns` as today (`apply_fitted_step`), and the *owner's state* is viewed to
  the columns that survive through `port_opt_view` before it is read out. The rows are therefore
  folded on the Pipeline's input universe at warm-up width, and a universe that moves between two
  steps is expressed as a view, never by re-slicing a state and never by freezing the selection.
  A selector re-ranks per step exactly as the batch loop re-fits it per fold.
- A **window-valued** step, or any step that writes a Data Slot before the row owner and has no
  online form — `PriceGapFill` with a statistic fill, `MissingDataFilter` with `row_thr < 1`,
  `PricesToReturns` under a caller's own Gap Return algorithm, a callable `PipelineStep` writing
  `:prices` or `:returns`, a nested `Pipeline` writing one, a caller's preprocessing estimator
  without a transform — **is refused at warm-up by name**, and the message names both routes:
  give the step a `partial_fit_transform`, or declare a refit with `Online(pipe)`. The predicate
  is `supports_partial_fit`, reused by its readers' meaning, which reads a type and a field; the
  library configurations answer `false` by the fill's type, by `row_thr`, and by the algorithm's
  type.

**`Online(pipe; max_history = w)` is the declared refit.** It seeds an input-carrier buffer into
`pipe.cache`, folds no member, and reads out by `fit(pipe, buffer)`, so it is exact for every
configuration at batch cost, and with a cap it is a rolling Pipeline online, equal to the rolling
batch walk-forward. The state's type is the route: a `ReturnsBufferState` in `pipe.cache` is the
host route's Fold Context, an input-carrier buffer is the refit route. This is one stated exception
to ADR 0137's *`Online` wraps the prior, never the host*: the reason there was two copies of the
rows under two caps, and under the refit route no member folds, so there is one copy and one cap.
An `Online` member below an `Online(pipe)` is refused by name, extending `Online(::Online)`'s
refusal (`15_Online.jl:1289`) to the tree, because a wrapper below the refit has no fold to seed
and its cap would be silently ignored. An `Online(pe)` inside an **unwrapped** Pipeline is the
ordinary host-route case: the owner's window is the Pipeline's, and its Fold Context takes the
owner's cap.

**A capped owner behind a row-local step is refused on the host route.** The owner's window is
counted in the owner's rows, and every row-local step folds a state that reaches across that
window's front edge: `PricesToReturns` keeps the last price row, so the window's first return is
computed from a price the window never held; `PriceGapFill(CarriedPrice())` keeps the last price
it ever saw, so a gap at the window's front is filled from before the window, where the rolling
batch fit under [#1068](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1068)'s rule
seeds nothing; `MissingDataFilter` counts over every block folded. Measured on
[#1076](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1076) with `test_24f`'s
price fixture and asset 2 gapped over rows `5:40`, against
`IndexWalkForward(w + p, t; purged_size = p)` with `w = 60`: fold 2's batch fit drops asset 2 (its
window rows `21:40` are `NaN`) and the capped host route keeps it (rows `5:40` were filled from
row 4 at fold 1); folds 3 and 4, with the gap outside the window and six assets on both sides,
differ by `max |Δw|` of `6.2e-3` and `9.5e-4`, the one extra return `PricesToReturns` computes at
the window's front. So the configuration equals no batch scheme, and `assert_online_entry` refuses
it by name, reading the cap through `step_online_cap` and pointing at both spellings: the rolling
window through a Pipeline is `Online(pipe; max_history = w)`, and the uncapped owner is the
expanding one. A capped owner on returns input, or behind universe-only steps alone, stays on the
host route, because the read-out refits a universe-only step over the owner's capped rows. The
Scenario Cap is untouched: `max_scenarios` promises no window (ADR 0136).

A plain Pipeline handed a scheme with `ff = OnlineStep()` takes the host route with no wrapper; the
refusal reaches the window-valued configurations and the unknown data-slot steps alone.
`Online(pipe)` takes the two `cross_val_predict` doors, the contiguous and the multiple-randomised,
and is not a search root: a search's lenses address the pipeline's steps, not a wrapper's.

**The read-out restricts a price-level Result to the surviving assets.** The batch fit of
`PriceGapFill` and `MissingDataFilter` is made over the columns an earlier column filter left, and
the online form folds every input column, so `fit(pipe)` reads each such Result out restricted to
the assets surviving the steps before it; the per-step Results then equal the batch fold's exactly,
and a fitted pipeline replays on a test window as the batch one does.

**The `PipelineContext` is not threaded.** The read-out is a fit, and the context is that fit's
blackboard, built per read-out; the ticket's third question collapses.

### What the step refuses

- A state at entry anywhere in the steps — the Pipeline's `cache`, a step's `cache` — by name,
  `online_entry_state` walking the steps. The loop starts cold (ADR 0140).
- A `TimeDependent` optimiser step **only when the optimiser is the row owner**, at warm-up, as
  `assert_stateless_schedule` refuses a schedule on a stateful field one layer down. When a prior
  step precedes it, the schedule swaps a stateless step and composes: the prior step owns the
  rows, the Pipeline holds the Fold Context, and the optimiser's `pe` is overridden. The
  `PricesToReturns → EmpiricalPrior → TimeDependent([…])` Pipeline of the time-dependent example
  runs online unchanged.
- A window-valued step and an unknown data-slot step, as above.
- An `Online` member below an `Online(pipe)`, as above.
- A capped owner behind a row-local step, as above.
- A `TrainTestSplit` and a finite allocation, as today: `assert_no_holdout` refuses the first at
  every cross-validation door, and the arm's type bound excludes the second.

A nested Pipeline step writing a Data Slot before the row owner is refused at warm-up by name,
pointing at flattening its steps and at `Online(pipe)`: the build did not recurse into one, because
its rows would have to be emitted through a walk that stops at an owner two layers down, and the
Pipeline's `fit` has no such door today. A callable or a constraint, uncertainty-set or phylogeny
step writing a derived slot runs at read-out over the reconstituted context, holds no state and is
refused nowhere. A callable reading `:prices` at read-out finds the slot empty and is refused by
`require_slot`'s own message, because the price rows are not reconstituted — the owner holds
returns.

### What the build measured

Four facts, found on the way and recorded here rather than left to be found again.

1. **`PriceGapFill(CarriedPrice())` is row-local under any span.** The batch fit records the last
   observed training price per column and the training window's last timestamp, and the replay
   writes the seed only onto an observation after that timestamp (ADR 0130 § *Names*, issue
   #1068). A gap inside the span **before** a column's first observed price is therefore not
   filled on the training window, whatever the window's length, and it is filled on a later window
   from a price that precedes it. The online form takes the same rule: a column the state has not
   priced has no seed, so a gap that opens its first block stays a gap, and a block folded after a
   state is seeded with the carried price. The two agree at every step, on the ingestion layer's
   span and on a caller-declared one alike.
2. **The prior's state must have an asset view for a re-selection to be expressed as one.** Every
   library prior slices its state through `port_opt_view`; a caller's prior whose state has no
   view reads out over the full universe, and the read-out refuses it by name, pointing at putting
   the universe steps after the prior.
3. **The Pipeline's multiple-randomised path never handed `fold_loop` its scheme**, so a Pipeline
   under `MultipleRandomised(cv; ff = OnlineStep())` would have run the batch arm in silence had
   the door not refused a Fold Fit. The path now passes the scheme, as the optimiser's does, and
   the online arm runs per path over the path's asset view of the data.
4. **The rows reach the owner as a `ReturnsResult` or not at all.** A prices pipeline whose
   steps convert nothing before the owner is refused by name at the first step, where the batch
   fit refuses it at `require_slot`.

### The identities the build pins

1. `partial_fit!` over rows `1:t` then `fit(pipe)` equals `fit(pipe, data[1:t])` step for step —
   the filter's and the selector's `nx`, the fill's seeds, the prior — and in weights at
   ADR 0137's tolerances.
2. Each row-local online form alone against its batch fit, exactly: the conversion, the carried
   fill, the missing counts.
3. A re-selection between two steps: a selector that picks `{A, B}` at step `t` and `{A, C}` at
   step `t + 1` reaches the batch fold's weights, and the state was never re-sliced.
4. `IndexWalkForward(w, t; ff = OnlineStep())` over a gapped panel with a listing and a delisting,
   through a JuMP optimiser and a hierarchical optimiser, and with a `TimeDependent` optimiser
   step after a prior step, equals `expand_train = true` fold for fold — the map's closing test,
   through the Pipeline.
5. `Online(pipe; max_history = w)` equals the rolling batch walk-forward with warm-up
   `w + purged_size`, and `Online(pipe)` equals the unwrapped host route. On the same fixture with
   asset 2 gapped over rows `5:40`, the refit route drops asset 2 at fold 2 as the rolling batch
   fit does, and a capped owner behind universe-only steps alone on returns input equals the
   rolling batch walk-forward on the host route.
6. Every refusal, by message, the capped owner behind each row-local step and on an optimisation
   owner's prior included.
7. The Pipeline's search door lifts its refusal and picks the batch candidate (ADR 0141's
   identity).

## Considered options

1. **The Pipeline is a host (chosen).** Row-local steps fold, universe steps defer to a view, the
   row owner folds, the read-out runs the batch tail. The destination holds in the Pipeline as in
   every other layer, the moments fold at `O(N²)`, and a schedule composes after a prior step.
   Costs three per-type online forms at the price level and a `cache` on `Pipeline`.
2. **The Pipeline is a refit member.** `partial_fit!` appends the input carrier to one buffer and
   `fit(pipe)` is `fit(pipe, buffer)`. Exact everywhere with no census, at batch cost for every
   step. Rejected as the *only* route because it makes the Pipeline the one layer where the
   destination's rule does not hold — `Pipeline(PricesToReturns(), EmpiricalPrior(), MeanRisk())`
   would refit the prior every step while `MeanRisk(; pe = EmpiricalPrior())` folds it — and it
   holds two copies of the rows when the prior carries. It survives as the declared route,
   `Online(pipe)`.
3. **Freeze the selection at warm-up.** Diverges from the batch expanding walk-forward, which
   refits the selector every fold; out by the oracle. The glossary's *Universe Policy* replays a
   fitted universe from a fold's training window onto its test window, not from one fold onto the
   next.
4. **Re-slice the state to the new selection.** An asset that joins has no history; out by #866.
5. **Fall back to the refit automatically** for a window-valued step. #704's host rule verbatim,
   and nothing refuses. Rejected because a caller who declared `OnlineStep()` would read a batch
   refit under an online banner, which #870 refused by name; because the Pipeline would become a
   second row owner unasked; and because a caller who wants a window needs `Online(pipe)` anyway,
   so the automatic switch is the declared route plus a hidden one.
6. **Refuse the window-valued class with no refit route.** A predicate and a message, no price
   buffer, no `Online(::Pipeline)`. Rejected because two configurations of released steps would
   have no online step at all, and a search grid holding `PriceGapFill(MeanValue())` would refuse
   a candidate at its warm-up.
7. **One Pipeline-level state** holding every step's replay values beside the Fold Context.
   Rejected because the Pipeline would hold state that belongs to its members and know each
   member's internals — the leak ADR 0106's field bound exists to prevent — and a caller's own
   step could not join without a method on the Pipeline.
8. **Fold through an unknown data-slot step as if row-local**, applying the warm-up's fitted
   object to the new rows. Rejected as silently wrong for a window-valued transform and as the
   freeze of option 3 in another place.
9. **Window the row-local states with the owner's cap**, so that a capped owner behind a
   row-local step reaches the rolling batch fit. Rejected because it cannot be exact: the fill and
   the conversion write their rows at fold time, and the owner's buffer already holds them, so
   dropping a carry older than the window later cannot un-fill a row the window's batch fit leaves
   `NaN`, and the filter, which runs after the fill, counts the filled rows it was handed whatever
   window its counts keep. Reaching the batch fit means re-running every step over the window's
   raw input, which is the refit `Online(pipe; max_history = w)` already is.
10. **Document the capped host route as its own configuration**, equal to no batch scheme, as
    ADR 0136 documents the Scenario Cap. Rejected because `max_history` is the window ADR 0136
    separates from the Scenario Cap by that promise, and a configuration that reads as a rolling
    window and is not one would carve the promise out for the Pipeline alone.

## Consequences

- `PricesToReturns`, `PriceGapFill`, `MissingDataFilter` and `Pipeline` gain a `cache` keyword
  defaulting to `nothing`; no constructor call and no doctest moves, `show_fields` rendering it
  only where set. `fit(pipe, data)` is untouched. No released number moves: the route is reached
  only through a scheme's `ff = OnlineStep()`, which the doors refuse today.
- The three Pipeline doors — `cross_val_predict`, its `MultipleRandomised` form and
  `search_cross_validation` — drop `assert_batch_fold_fit`, which is deleted with its last
  caller, and `assert_online_entry(::Pipeline)` becomes the walk over the steps. The search door
  refuses a warm pipeline once, before the grid, through `assert_search_entry`.
- `Online` becomes a routable step: `pipe_writes` and `pipe_reads` forward to the wrapped
  estimator, so `Online(EmpiricalPrior(); max_history = w)` is a prior step, and a fold-less
  `fit(pipe, data)` refuses it by name because it has no warm-up to resolve it.
- A capped owner (`EmpiricalPrior(; max_scenarios = w)`) makes a selector rank over `w` rows at
  read-out, which is the divergence the Scenario Cap already documents (ADR 0136); the Pipeline
  adds no rule.
- A windowed owner (`Online(pe; max_history = w)`) behind a row-local step is refused on the host
  route ([#1076](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1076)), so the only
  capped online Pipeline on price input is the refit `Online(pipe; max_history = w)`, whose
  read-out is a batch fit over `w` rows at every fold. The refused configuration folded one block
  into the owner's state at `O(1)` and was exact against nothing; the surviving one costs `O(w)`
  and equals the rolling batch walk-forward.
- `GLOSSARY.md`: *Pipeline* states its online form, *Fold Context* names the Pipeline as a holder,
  and *Sample Buffer* names the input-carrier buffer `Online(pipe)` seeds.
- Built by [#1022](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1022) in
  `src/03_InputData/18_PreprocessingPartialFit.jl` and `src/25_Pipeline/06_OnlinePipeline.jl`,
  tested in `test/test_24f_pipeline_partial_fit.jl`; the Pipeline's search door lifted its
  refusal in the same build, [#1020](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1020)
  having landed the optimiser's.

## Amendment (2026-12-22, #2861)

[#2861](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2861) lets a `TimeDependent` optimiser
step own the rows. A swap folds the rows again through every step before it. An entry that is a
precomputed result is still refused there, because it holds no rows. The amendment of
that date to
[ADR 0140](0140-a-walk-forward-declares-its-fold-fit-and-the-online-arm-threads-the-estimator-from-a-cold-start.md)
holds the rule.

## Amendment (2027-01-01, #3194)

**The Pipeline holds a Fold Context for an owner that keeps no returns data too.** The decision says that it
holds one only when a prior step owns the rows, because each optimiser host holds its own. A `PreviousWeights`
and an `OnlinePortfolioSelection` head are the two optimisers that hold none. The amendment of the same date to
ADR 0155 gives the rule of the read-out.
