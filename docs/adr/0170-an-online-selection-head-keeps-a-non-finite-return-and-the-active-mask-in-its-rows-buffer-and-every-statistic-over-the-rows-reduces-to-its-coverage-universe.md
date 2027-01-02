---
status: proposed
---

# An online selection head keeps a non-finite return and the active mask in its rows buffer, and every statistic over the rows reduces to its Coverage Universe

## Context

The rest of the library treats a non-finite return by reducing the fit to the Coverage Universe —
the assets whose return is finite and whose active mask is `true` at every row of the window —
and expanding the result back with `NaN` outside it
([ADR 0117](0117-a-prior-reduces-to-the-coverage-universe-and-a-plain-moment-estimator-refuses-a-non-finite-sample.md),
[ADR 0120](0120-a-fold-scores-on-the-investable-mask-a-prior-free-head-and-pre-selection-reduce-to-the-coverage-universe-and-a-failed-candidate-loses-the-search.md)).
A mask-aware moment estimator reads the panel's masks itself. The online optimisation head
carries the active mask of a time-varying panel into the prior's buffer beside the rows
([ADR 0137](0137-an-optimiser-forwards-to-its-prior-alone-and-a-read-out-reconstitutes-the-carrier-and-runs-the-batch-path.md)).

The online selection head did neither. Under
[ADR 0157](0157-an-online-selection-state-is-a-rule-state-beside-the-rows-held-once-and-a-block-of-rows-is-that-many-single-row-updates.md)
and
[ADR 0162](0162-an-online-selection-head-buffers-returns-and-starts-from-a-given-allocation-or-a-uniform-one-over-the-pinned-universe.md)
the head filled every non-finite return with `0` once, before the rows buffer and before the
rule, and the buffer held the filled rows and no mask. That is correct for the step itself — the
leg sat in cash, `x = 1` — and wrong for every reader of a statistic over the buffer, which read
a zero return where there was no return.
[#1237](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1237) measured two
failures on the fixture of `test/test_67f_family_verification.jl` (asset `D` unlisted over rows
`1:10`), and its census named every reader.

- **A second-moment fit over the unlisted span throws.** `FollowTheLeader` over
  `MeanRisk` and `LastRows(15)`, `MirrorDescent` over `RiskLoss`, and a
  `ProgrammeAllocationSet` with a fitted risk ceiling or a tracking error under **any** rule, all
  on `rows(rdg, 1:15)`: `ArgumentError: matrix contains Infs or NaNs`. The window carries a
  constant zero column, the default covariance's positive-definite repair divides it by its zero
  standard deviation, and `NearestCorrelationMatrix`'s `eigen` throws on the `NaN`. Only the
  `MirrorDescent` docstring named the failure and its escape.
- **A windowed statistic over a relisted asset is diluted, silently.**
  `MovingAverageReversion(; window = 15)` at row 15 read five real returns of `D` and ten filled
  zeros, so its forecast was the real signal scaled by one third. Nothing failed and nothing
  warned. Every forecaster on `me`, every leader over a window and every risk loss over a window
  read the same dilution for as long as the window straddled the listing.

The census found one more fact. `port_opt_view(::CustomJuMPConstraint, …)` answers `nothing`,
so a batch head's reduction to its Investable Mask drops a custom constraint. The
`AllocationSetConstraint` a leader appends to its held optimiser had no view, and the reduction
that keeping the `NaN` triggers would have dropped the head's Allocation Set from the leader's
programme in silence.

ADR 0157, ADR 0158, ADR 0162 and their consequence lines are on `dev` and not on `main`, so they
are drafts and are rewritten in place.

## Decision

### The buffer keeps the `NaN`, and the row's active mask beside it

The rows buffer `X` on `OnlinePortfolioSelectionState` holds the Returns Result's rows
**verbatim**, `NaN` where there was no return, and under a time-varying panel the row's active
mask on the buffer's own `A`, through the `active_mask` keyword `SampleBufferState`'s fold
already takes. `rows_needed` caps both. The Held Gap diagnostic stays where it was and writes
nothing: `report_row_gaps` reads `isfinite(r[i])`, `amsk[i]` and `w[i]`, warns or refuses under
`strict`, and the row reaches the buffer as it came.

### The step reads a gap as cash, and every statistic reads it as a gap

The gap is read in two ways, and each reader gets the one the rest of the library gives it.

The **Online Update** reads `x = price_relative.(r)`: `1 + r`, and one at a gap. That is the
number the library's Scenario Fill writes for the same reason — the asset contributed nothing on
that observation, so its slice sat in cash — and the recursion holding a leg over an unlisted
span at that flat return is the re-entry ADR 0157 and ADR 0162 ruled: no forced zero from the
head, re-entry at the recursion's own weight. A **kernel over price relatives** reads the same
number: the pattern-matching Sample Selectors compare windows in which an unlisted leg sat in
cash, and `AntiCorrelation`'s two windows take the log of `price_relative`. A window that
straddles a listing is therefore compared as such rather than dropped, which is the design
point that #1237 asked the build to state.

Every **statistic over the rows** reads the rows as the batch verb reads a carrier. The head
reads the buffer out at every row as a `ReturnsResult` — the rows verbatim under the pinned
names, the buffer's masks as a time-varying `AssetPanel` with `emsk = amsk`, which is what
`step_active_mask` admits — and hands that carrier to `online_update!` as its `rows` argument
and to the `ProjectionStep`. So:

- a forecaster's refit is `mean(me, rd.X, rd.pnl)`, and its fold folds the carrier's last row —
  the current row verbatim — under the row's active mask;
- a `RiskLoss` fits `prior(pe, rd)`, reads its gradient on the result's Investable Mask at the
  iterate sliced to it, and writes zero at every other leg;
- a `FollowTheLeader` re-solves `optimise(opt, port_opt_view(rd, idx, :))`, so a prior-free
  head reduces to the Coverage Universe of the selected rows and a prior-fitting one to the
  Investable Mask of its prior, and both answer a zero outside it;
- a `ProgrammeAllocationSet` fits `prior(pe, rd)` and the projection programme runs on the
  result's Investable Mask exactly as a batch head runs: the set, the raw step, the
  Price-Adjusted Allocation and the carrier are viewed at the mask, the reduced programme is
  solved, and the answer is expanded with a zero at every asset the prior could not price.

A plain estimator answers `NaN`, and so holds, at an asset with a gap anywhere in its window; a
mask-aware one answers it from the rows it has. A plain folding moment estimator's running
statistic is `NaN` from the first gap on, the Coverage Universe of the prefix. Either is honest.
The filled mean was neither.

One folding family took the cash reading when this ADR was written: a
`PriceLevelExpectedReturns` over a folding statistic. Its recursion runs over price levels — an
exponential average, a peak, a kernel trend with a memory of levels and an elastic-net polish —
so a level that goes undefined never recovers and a regression over a memory with a `NaN` throws.
The head therefore handed it the row with each gap read as a zero return, and a relisted asset
re-entered that recursion warm. That family now reads the mask itself:
[ADR 0172](0172-a-folding-price-level-statistic-resets-an-asset-the-active-mask-turns-off-and-answers-nan-below-its-first-folded-level.md)
resets an asset the mask turns off, folds the active assets of the row alone, and answers `NaN`
until the asset has folded a level, so the fold arm hands every forecaster the row verbatim and
the hook that filled it is gone.

### A folding forecaster reads the current row, so the head holds one row for it

`rows_needed` of an expected-returns estimator with an exact fold, and of a folding price-level
statistic, is `1` and no longer `0`. The fold needs the row verbatim — its gaps and its active
mask — and the step's `x` is finite by construction, so the head holds the current row in the
buffer and the fold reads it from the carrier. Outside the head, with no carrier, the fold arm
folds `x .- 1` as it did. ADR 0158's *the head holds no rows for it* is rewritten.

### The programme set is the one place the recursion takes a zero it did not step to

A programme set that fits on the rows writes a zero at a leg its prior cannot price, as a batch
head does, and re-admits the leg the step its prior prices it. Whether the raw step then gives
that leg mass is the rule's geometry — a multiplicative step re-enters from zero only through the
constraints — which is the same fact ADR 0162 states for a zero in the Start Allocation. ADR
0157's *the state's `w` never carries a forced zero* is rewritten to *never carries one from the
head*. The Price-Adjusted Allocation is sliced and not renormalised, as the batch reduction
slices a turnover reference: a delisted leg leaves the reference, and the budget of one over the
investable legs is what the programme re-allocates, a forced liquidation a turnover cap that
cannot absorb it holds.

A leader's programme trades its own prior's Investable Mask, and the set's prior is fitted on
the same rows: under a plain `pe` on both the masks agree. A set whose `pe` is plain beside a
leader whose prior is mask-aware can leave a young asset unpriced that the leader trades, and
its ceiling would carry `NaN` there, so `assert_set_prior_priced` refuses it by name rather than
at the solver.

### The Allocation Set Constraint views with the optimiser

`AllocationSetConstraint` gains a `port_opt_view`: the set against the carrier's unreduced
returns matrix, the Price-Adjusted Allocation sliced, the carrier viewed. The held estimator's
reduction to its Investable Mask therefore carries the head's set into the reduced programme
instead of dropping it.

## Considered options

1. **Keep the fill, document the failure on every reader.** Rejected: the dilution is silent
   and no docstring makes a wrong number right; the throw has an escape only through a
   covariance that skips its repair, which treats a symptom.
2. **Hand the rules a bare matrix with the `NaN` kept, and the mask on the `ProjectionStep`.**
   Rejected: every estimator door needs the mask beside the rows, the selected rows of a leader
   need the mask sliced by the same index, and the carrier that pairs the two already exists.
   A `ReturnsResult` costs one keyword constructor per row and no copy.
3. **A kernel over price relatives drops a window with a gap, or compares over the assets
   finite in both windows.** Rejected: a per-candidate universe is a new design the papers do
   not state, and the cash reading is the one the step already takes at the same cell.
4. **A programme set parks a leg its prior cannot price at the recursion's weight and
   re-allocates the rest.** Recorded as the runner-up. Rejected: a held leg outside the risk
   cone invents a semantic no batch head has, and the bounds and the cardinality of the set
   would have to say whether a parked leg counts.
5. **A folding forecaster keeps `rows_needed = 0` and reads the raw row off the
   `ProjectionStep`.** Rejected: an argument the update already takes should carry it, and one
   row costs nothing.
6. **Announce a non-investable departure at every step, as the batch reduction does.**
   Rejected: the read-out's Investable Mask states it at every step, and a warning per row is
   noise.

## Consequences

- ADR 0157 is rewritten in place at its state table row for `X`, its fill section and the
  consequence lines that name the fill; ADR 0162 at its buffer section; ADR 0158 at its sentence
  on the rows a folding forecaster needs.
- `GLOSSARY.md`'s *Rule State* and *Online Update* entries say the buffer keeps the `NaN` and the
  mask, the step reads a gap as cash, and a statistic over the rows reduces to its Coverage
  Universe.
- `test/test_67f_family_verification.jl`'s time-varying block loses the `@test_throws` on the
  risk loss and gains a leader with a second-moment head and a programme set with a fitted
  ceiling; `test/test_67_online_portfolio_selection.jl` pins the buffer's `NaN` and mask, the
  cash reading of the step, and the undiluted moving average.
- The `MirrorDescent` docstring's constant-column paragraph and its escape go; the
  `FollowTheLeader` docstring states the point-in-time rule.
- `LowDimensionEnsemblePrior`'s `prior` ignored its panel and never reduced, against ADR 0117,
  which the roster's `LowDimensionEnsemblePortfolio` found the moment its leader met a `NaN`;
  it now reduces to the Coverage Universe and expands both moments, as every prior does.
- A mask-aware fold for the price-level statistics — a reset at an inactive row so a relisting
  starts cold, as `ExpWeightedExpectedReturns` does — was the missing piece for a caller who
  wants a folding price-level forecast to re-admit a late lister cold. It was a follow-up on the
  moment layer rather than on this head, and
  [ADR 0172](0172-a-folding-price-level-statistic-resets-an-asset-the-active-mask-turns-off-and-answers-nan-below-its-first-folded-level.md)
  settles it: [#1238](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1238).
- Issue #1237.

## Amendment (2026-11-13): the set enters the leader as a Constraint Block, and the entry intersects the masks

[ADR 0237](0237-a-constraint-block-holds-the-feasible-set-of-a-programme-and-the-entry-of-a-head-takes-a-list-of-blocks.md)
changed two parts of the Decision. The rest of the Decision holds.

**The view of the set.** *The Allocation Set Constraint views with the optimiser* is superseded.
The leader re-solve passes the set as a second block of the entry of the leader, and
`AllocationSetConstraint` is gone (#2047, ADR 0164, amendment of 2026-11-13). The entry views the
set at the Investable Mask of the step before it resolves the block of the set
(`programme_investable_reduction`). So the reduction of the held estimator carries the set by
construction, and no adapter needs a view.

**A set prior narrower than the prior of the leader.** The Decision refused such a set prior by
name, through `assert_set_prior_priced`. Now the entry intersects the Investable Masks of every
block (#2043). So an asset that the prior of the set cannot price takes a zero weight with a
warning that names it, and the `strict` flag of the head refuses it with an `IsNonFiniteError`.
The projection programme reads the same rule, because the leader and the projection go through
one shared entry, `resolve_block_entry` (#2046). `assert_set_prior_priced` now runs only in a direct
call of `set_allocation_set_constraints!`, which resolves the step itself and cannot drop an
asset.

## Amendment (2026-11-25): a reader that cannot price a leg removes it from the step

Issue #2339. The Decision gave a `RiskLoss` a zero gradient at a leg that its window does not
cover, and it gave a forecast-reading rule a forecast of one. Both were wrong for the same reason:
the projection moves the book on the difference between the legs. A zero gradient is the best
gradient when every priced leg has a positive one, and a forecast of one is the best forecast when
every other one is below one. So a step could move the whole book to a leg with no data. Under a
time-varying panel the Recursion Result then had no mass on an active asset, and it was an
`OptimisationFailure` with `NaN` weights. With no panel it was a success with the whole book on
that leg. On 300 rows of eight assets, one of them inactive at every row, the default
`MovingAverageReversion()` failed at four rows.

Two readers of a statistic already removed such a leg and wrote a zero: a `FollowTheLeader` and a
`ProgrammeAllocationSet`, as every batch head does. Every reader does so now.

- **A `NaN` is the mark.** `loss_gradient` and `forecast_relative` answer `NaN` at an asset that
  the reader cannot price, as a prior does in `mu`, and `investable_mask` of the vector reads it.
  A custom objective or predictor uses the same mark. A vector with no finite entry states no
  universe: a forecast is then flat, and a gradient is refused with the raw step.
- **The step runs on the mask.** It starts from the allocation on the priced legs, renormalised
  (`investable_book`). The gradient reads that book too, where the Decision read the slice with no
  renormalisation. The projection takes the mask in a last slot, reduces the geometry and the set,
  and writes a zero outside it. A `ProgrammeAllocationSet` intersects the mask with the one of its
  prior. So on a panel with an asset that never lists, the book is the book of the same rule over
  the other assets, to rounding.
- **The loss alone sets the mask of an optimistic step.** The hint is zero at an asset that it
  cannot price, and both half-steps run on the mask of the loss. The regret bound of the
  optimistic step reads only the residual of the hint, so a zero is a valid hint. An intersection
  with the mask of the hint gave a book that jumped with the number of assets that the hint
  priced, and it removed an asset from a log-wealth step under `ForecastGradient` alone (#2380).
- **A restart reads the mask of the loss, and no gradient** (`loss_mask`, #2381). A `RiskLoss`
  fits its prior on the window for the mask. It skips the fit when `mask_reads_returns` of the
  prior is `true` and the window holds no gap, because such a prior then prices every asset. On
  300 rows with no gap and one restart, the run allocates 96 B more than with no mask at the
  restart, where a fit there cost 22 960 B. The maintainer accepted the rest, the cost of the
  new capability (#2382).
- **The iterate of a `MirrorDescent` keeps its weight at such a leg** (`parked_iterate`), and the
  step moves the rest of its mass alone. The book holds a zero, and the leg comes back at the
  weight of the iterate. A multiplicative step from a zero would hold the zero for ever, which is
  the fact that ADR 0157 and ADR 0162 rest on. An `AdaptiveSubgradient` keeps no iterate. Its step
  is additive, so it can buy the leg from the zero.
- **Bounds that do not reach the budget on the mask hold the step.**

*The programme set is the one place the recursion takes a zero it did not step to* is superseded:
every reader of a statistic is such a place. *The step reads a gap as cash* holds. A kernel over
price relatives, log wealth among them, prices a gap at a flat return, so it forces no zero, and a
relisted asset comes back at the weight of the recursion. Such a kernel can still move the whole
book to an inactive leg when its step is large. #2346 holds that question.

Rejected alternatives:

1. **Hold the mass of the unpriced legs, and project the priced legs onto the simplex of the
   rest.** The book then holds a leg outside the loss. Option 4 above rejected the same form for a
   programme set.
2. **Reduce the head to the active mask once per row.** Every Rule State then needs an inverse of
   its view, and the state of a folding forecaster has none. It also removes the cash reading of
   every kernel, which ADR 0162 rules.

## Amendment (2026-11-25): an inactive asset leaves the step of a kernel too

Issue #2346. *The step reads a gap as cash* held for a kernel over the price relatives, at an inactive
asset as at a Held Gap. A step could then buy cash: on the fixture of the amendment above, at row 242
every priced asset fell, so a `GradientProjection(; eta = 1e5)` on log wealth put the whole book on the
asset that the panel marks inactive at every row, and the Recursion Result was an
`OptimisationFailure` with `NaN` weights. The same reading made the fund of most rules differ from the
fund over the listed names, and it read a stale finite return of an inactive asset as a real one.

- **The price relative holds `NaN` at an inactive asset** (`row_relatives`), the mark that the amendment
  above gave to a gradient and to a forecast. **The type of `x` carries the mark** (#2405). A row with an
  inactive asset gives a `MarkedRelatives`, which holds the mask beside the relatives, and `relative_mask`
  of `x` returns it. A row with no inactive asset gives a plain vector, and `relative_mask` returns
  `nothing` at compile time. So a run on rows with no inactive asset reads no entry for the mark, as an
  `AssetPanel` carries a static panel in its type. A row with no active asset states no universe and
  gives a plain vector. A gap at an active asset stays a Held Gap and reads as one.
- **Every rule steps on the mask.** It reads its allocation on the active assets, renormalised, and the
  projection takes the mask in its last slot. A rule that reads a forecast or a Risk Loss intersects the
  two masks. A `FollowTheLeader` marks a departed asset inactive at every row of its sample, because a
  sample of past rows can hold every return of it. The two mixtures read each expert on the
  mask.
- **A state keeps its entry at an inactive asset.** The gradient sums of the Newton step, the wealth of
  `TopK` and of the weak aggregating algorithm, and the belief of the confidence-weighted reversion do
  not move there. A rule that multiplies its own allocation keeps the weight of the asset on its iterate
  (`parked_iterate`), as the `MirrorDescent` did. So `BuyAndHold`, `AggregatingAlgorithm` and
  `SwitchingWeighting` hold an `AllocationIterateState`, where they held no state, and the state of
  `ExpectationMaximisation` holds the iterate beside the start.
- **The Price-Adjusted Allocation reads the mark as one.** It is the book of the fund, and a leg that
  departs is sold at that value.
- **A programme set that reads no rows takes a mask.** A kernel keeps no rows, so the set reads the names
  outside the mask off its own universe.
- **A step from an allocation with no mass on an active asset starts from the uniform allocation over
  the active assets**, the reading of `renormalised_view` and of the amendment above. So a step that is
  not held gives mass to an active asset. The `OptimisationFailure` stays for a last row with no active
  asset, and for a hold on a book of departed assets, and the fallback answers both.
- **A mass that is a rounding is no mass.** `renormalised_view`, `parked_iterate` and the Recursion
  Result read a part whose sum is within `budget_rounding` of zero, scaled by the mass of the vector
  (`below_rounding`), as a part with no mass. The capped Euclidean projection renormalises a step that
  is in the set up to `budget_rounding`, as `project_simplex` does, so a zero stays exact under every
  bound. The CI run of the pull request showed the need: the root of such a step lifted the zeros of a
  held book by about 1e-16 on one machine, and the Recursion Result renormalised that residue to a book
  above its caps, with `OptimisationSuccess`.
- **The Recursion Result fails when the bounds at the active assets admit no allocation on the budget**
  (`feasible_bounds`). The step at such a row holds the book of the departed assets, and no
  renormalisation of it lies in the set, whatever its mass on the active assets.
- **A window that covers no asset states no universe** (#2501). A reader over many rows can meet a
  window in which no active asset is listed and quoted at every row, such as a row where only a late
  listing is active. The plain moment fit of the reader then raises the refusal of an empty Coverage
  Universe, `coverage_sentinel`. The reader catches that refusal alone (`covered_window_fit`), and
  reads the window as a vector with no finite entry: a forecast is flat, a `scale` is the identity, the
  gradient of a `RiskLoss` is zero, and a `FollowTheLeader` plays the uniform start on the mask, as on a
  sample with too few rows. The leader takes the start and not a Held Step. The start is the answer
  that the rule and its sources give to a sample that tells the leader nothing, and a Held Step is the
  answer to a re-solve that fails. No re-solve runs on such a sample, and a hold would keep the book of
  the assets that departed. A window that covers an asset pays nothing: the reader reads the
  universe only after the refusal. The check reads the window in the frame of the reader, as its fit
  reads it (#2503): the rows that the Shared Series rule keeps at the source of the reader, framed at
  that source (`window_covers_an_asset`). A gap of the benchmark in that frame is a gap of the asset,
  as in a batch fit, so the reader falls back for it as for a listing gap. A gap of a matrix benchmark
  at a cell puts the asset of the cell out of the Coverage Universe of the Excess Frame, and a window
  whose every row has a gap of a vector benchmark keeps no row, so it covers no asset. The reader of a
  `RiskLoss` and of a programme set is its prior, and each member of the fallback chain of a JuMP leader
  reads its own prior on the rows that its group drops. A batch solve reads the same frame
  (`optimiser_coverage_flags`), and over such a window it gives an `OptimisationFailure`, so its
  fallback answers (ADR 0117, amendment of #2503). Batch and online then take one rule: a window that
  covers no asset in the frame of the reader states no universe, and the next answer in line serves it.
- **The refit of a forecaster cuts the rows as the batch prior does** (#2503). A gap of a vector
  benchmark in the Excess Frame of the head is a `NaN` of every asset at its row, so the refit arm of a
  forecaster and the `scale` of a `ForecastReversion` read every window that held the row as a window
  with no asset. The batch prior drops the row under the Shared Series rule, and keeps every asset. So
  `refit_rows` drops it too, with `shared_series_rows` at the source of the head, and cuts the fixed
  observation weights of the forecaster at the kept rows (`shared_series_estimator`). The forecast is the
  forecast of the rows with no gap, and a price-level forecaster reads the kept rows in their order. The
  fold arm folds nothing at such a row, as the carry fold of a prior skips it, so the two arms read the
  same rows. A window whose every row has a gap keeps no row, and the refit arm reads it as a window with
  too few rows.
- **A programme set whose prior covers no asset holds the step** (#2502). A set whose prior reads every
  row of the head can meet rows that cover no asset, as a reader of a window can. The set then cannot
  build its constraints, so the step is a Held Step, as on a head with fewer than two rows
  (`allocation_set_ready`, which fits the prior through `covered_window_fit`). The projection and the
  block of a `FollowTheLeader` leader record it with its reason. When the held book holds an asset that
  departed, the Recursion Result of the row is an `OptimisationFailure` that the fallback answers. A leader takes the start on a sample that tells it
  nothing, but the set states the feasible region of every step, and a region that cannot be built has
  no start to project onto. A prior that prices assets of the rows, but none of the mask of the rule,
  still raises the refusal of `allocation_set_priced_mask`: the rows tell the set something, and the
  rule and the set disagree. A caller states a window on the `pe` of the set to forget a gap.

So on a panel with an asset that never lists, the book of every rule is the book of the same rule over
the other assets, to rounding.

**A row with no inactive asset pays nothing for the mark** (#2405, by the ruling of #1982). The first
form of this amendment scanned `x` for the `NaN` in each reader of it, and gave
`BuyAndHold`, `AggregatingAlgorithm` and `SwitchingWeighting` a new immutable state at each row. That
form made the rows with no gap up to 10 % slower than v0.34. Four changes remove the cost:

- The type of `x` carries the mark (the first bullet above), so no reader scans it.
- `AllocationIterateState` is mutable, and the step writes it in place. An immutable state that holds
  a vector cost 128 bytes at each row, because the head copies it into each struct that carries it.
- `online_selection_step` is a function barrier for the type of `x`. A closure that captured the
  union of a plain vector and a `MarkedRelatives` cost 300 bytes at each row of a panel that varies
  in time. The barrier also removes the box of `st` and `w`, which the closure of v0.34 captured and
  the head then assigned again.
- `fold_online_rows` is a function barrier for the state and the set of the head. Julia infers
  neither from the arguments of `fold_online_selection`, so the loop of v0.34 dispatched each row at
  run time. Without the box above, that dispatch cost about 1 µs at each row of a rule with a
  learning-rate schedule.

The least of 400 runs of `optimise` over 300 rows of 40 assets with no gap, in two processes for each
tree, alternated, on one thread. *Static* is a panel with no `AssetPanel`, and *tv* is a time-varying
panel with every asset active. The bytes are those of one run, divided by the 300 rows, as a
difference from v0.34. *#2358* is the first form of this amendment.

| Rule | Panel | v0.34 µs | #2358 µs | Now µs | Now / v0.34 | #2358 B/row | Now B/row |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BuyAndHold` | static | 731 | 688 | 611 | -16 % | +128 | -368 |
| `BuyAndHold` | tv | 857 | 812 | 723 | -16 % | +528 | -463 |
| `ConstantRebalancedPortfolio` | static | 760 | 672 | 629 | -17 % | +0 | -368 |
| `ConstantRebalancedPortfolio` | tv | 861 | 788 | 742 | -14 % | +400 | -464 |
| `NewtonStep` | static | 7531 | 7318 | 7318 | -3 % | +0 | -592 |
| `NewtonStep` | tv | 7597 | 7144 | 7438 | -2 % | +400 | -688 |
| `PassiveAggressiveMeanReversion` | static | 1050 | 1104 | 920 | -12 % | +0 | -400 |
| `PassiveAggressiveMeanReversion` | tv | 1172 | 1247 | 1044 | -11 % | +400 | -496 |
| `ExponentiatedGradient` | static | 959 | 985 | 806 | -16 % | +0 | -576 |
| `ExponentiatedGradient` | tv | 1090 | 1151 | 918 | -16 % | +400 | -672 |
| `ExponentiatedGradient`, `SelfConfidentRate` | static | 970 | 1116 | 816 | -16 % | +0 | -624 |
| `ExponentiatedGradient`, `SelfConfidentRate` | tv | 1110 | 1281 | 937 | -16 % | +400 | -720 |
| `ExponentiatedGradient`, `alpha = 0.1` | static | 1068 | 1092 | 898 | -16 % | +0 | -576 |
| `ExponentiatedGradient`, `alpha = 0.1` | tv | 1209 | 1249 | 1007 | -17 % | +400 | -672 |
| `GradientProjection`, `LastGradient` | static | 1625 | 1658 | 1392 | -14 % | +0 | -719 |
| `GradientProjection`, `LastGradient` | tv | 1766 | 1912 | 1521 | -14 % | +400 | -815 |
| `MAEG` | static | 1282 | 1348 | 1114 | -13 % | +0 | -719 |
| `MAEG` | tv | 1409 | 1488 | 1234 | -12 % | +400 | -815 |
| `AdaptiveSubgradient` | static | 2458 | 2564 | 2282 | -7 % | +0 | -544 |
| `AdaptiveSubgradient` | tv | 2574 | 2709 | 2400 | -7 % | +400 | -640 |
| `ConfidenceWeightedMeanReversion` | static | 1167 | 1199 | 997 | -15 % | +0 | -544 |
| `ConfidenceWeightedMeanReversion` | tv | 1271 | 1352 | 1118 | -12 % | +400 | -640 |
| `AntiCorrelation` | static | 11999 | 12361 | 11717 | -2 % | +755 | -688 |
| `AntiCorrelation` | tv | 12389 | 13305 | 12462 | +1 % | +1155 | -257 |
| `ExpectationMaximisation` | static | 779 | 838 | 657 | -16 % | +32 | -528 |
| `ExpectationMaximisation` | tv | 914 | 986 | 788 | -14 % | +432 | -623 |
| `AggregatingAlgorithm` | static | 806 | 881 | 709 | -12 % | +128 | -400 |
| `AggregatingAlgorithm` | tv | 930 | 1053 | 820 | -12 % | +528 | -495 |
| `TopK` | static | 1207 | 1280 | 1052 | -13 % | +0 | -560 |
| `TopK` | tv | 1363 | 1408 | 1162 | -15 % | +400 | -656 |
| `WeakAggregatingAlgorithm` | static | 985 | 1036 | 851 | -14 % | +0 | -528 |
| `WeakAggregatingAlgorithm` | tv | 1115 | 1188 | 966 | -13 % | +400 | -624 |
| `SwitchingWeighting` | static | 741 | 846 | 646 | -13 % | +128 | -400 |
| `SwitchingWeighting` | tv | 860 | 1018 | 765 | -11 % | +528 | -495 |
| `ExpertMixture` | static | 3213 | 3482 | 3234 | +1 % | +353 | +49 |
| `ExpertMixture` | tv | 3385 | 3678 | 3380 | 0 % | +753 | -47 |
| `Ader` | static | 3294 | 3503 | 3323 | +1 % | +48 | 0 |
| `Ader` | tv | 3454 | 3658 | 3441 | 0 % | +448 | -96 |
| `FollowTheLeadingHistory` | static | 123246 | 123421 | 113953 | -8 % | +16 | 0 |
| `FollowTheLeadingHistory` | tv | 112359 | 115882 | 110023 | -2 % | +416 | -96 |
| `MovingAverageReversion` | static | 2417 | 2497 | 2004 | -17 % | +0 | -704 |
| `MovingAverageReversion` | tv | 2936 | 2991 | 2777 | -5 % | +400 | -273 |

Two runs of one tree differ by up to 8 %, so a difference of ±3 % is noise. The one rise in bytes is
`ExpertMixture` on a static panel, 49 bytes in a row of 12800: its `BuyAndHold` expert and its
`BuyAndHold` weighting now each hold the iterate that a relisting reads.

Rejected alternatives:

1. **Keep the cash reading, and project the raw step at the mask alone.** The whole book could not move
   to the asset, but the gross return, the mean and the variance of the step would still read it, and
   the book of a rule would depend on how many unlisted names are pinned.
2. **Keep the cash reading, and read out the uniform allocation when no active asset has mass.** The
   recursion then holds a book that the fund does not, and the next step starts from it.
3. **Keep the whole weight of the multiplicative rules in the allocation of the head, and slice it when
   the Result is read.** The fund does not hold that weight, so every turnover ceiling would measure the
   trade from a book that does not exist.
4. **Pass the mask in a slot of its own.** Every rule of a user then takes a new slot, and two sources
   of one fact can disagree.
5. **Keep `NaN` in a plain vector, and scan it in each reader.** This was the first form. Each reader
   paid a scan of `x` on a row with no gap, about 12 ns to 40 ns at 40 assets, and a rule of the
   library could not tell a row with no gap from the type of `x`.

## Amendment (2026-12-01): a relisting rule and a restart rule on the head

Issue #2346, the ruling of the maintainer after the re-audit of #2358 (comment of 2026-12-01). The
amendment above keeps its first answer: an inactive asset leaves the step, and only a Held Gap reads as
cash. It had two other answers that the re-audit found to be one valid rule each among several, and
three places where one word meant three things. The ruling makes each choice a field of the head, so
that the user selects the rule, and it makes each member mean one thing for every rule.

**`relist`, an `AbstractRelistingAlgorithm`: what an asset gets when it comes back into the step.**

- `ResumeRelisting()`, the default, is the update of a sleeping expert. While the asset is out of the
  step, its state moves as the fund moves. An iterate keeps the weight of the asset and the mass of the
  assets in the step (`parked_iterate`). The cumulative wealth of `WeakAggregatingAlgorithm` and of
  `TopK` adds the log of the return of the fund on the active assets, where it added zero, so it means
  what the parked weight of `AggregatingAlgorithm` means. The gradient sums of `NewtonStep` add the
  gradient of the learner `⟨b, g⟩`, which is one under log wealth, where they added zero. A zero read as
  a loss of the whole position at each row, and the asset came back 25 % low after 61 rows.
- `ResetRelisting()` puts the state of the asset back at its seed while the asset is out: an iterate
  gives it its share of the Start Allocation, a wealth is zero, the sums of the Newton step and the
  gradient mass of `AdaptiveSubgradient` are those of the seed, and a belief variance is `1 / N²`. It is
  the rule of `ResetCoverage` and ADR 0172, for a ticker that lists again as a different company.
- `ZeroRelisting()` is the literal buy-and-hold: the iterate drops the weight of the asset, so a zero is
  absorbing. Only `BuyAndHold` takes it, on a field `relist` of its own whose default `nothing` follows
  the head. The head refuses it, because a zero has no meaning for a gradient sum or a wealth.

**Every rule keeps an iterate under these rules.** The amendment above let a rule whose state is the
book step from the zero of the book. Now `PassiveAggressiveMeanReversion`, `ConfidenceWeightedMeanReversion`
(the mean of its belief), `AntiCorrelation`, `AdaptiveSubgradient`, `FollowTheLeader` (its damped mix)
and every rule that reads a forecast keep the book as an iterate, with the entry of each asset outside
the step. On rows with no inactive asset the iterate is the book itself, the same array, so the step
reads it at no cost.

**`restart`, `Option{<:AbstractBookRestart}`: where a step starts when the book holds no mass on an
active asset.** The step meets `0 / 0` there, so it is a convention. `UniformRestart()`, the default,
starts at the uniform allocation over the active assets, the reading of `renormalised_view`.
`StartAllocationRestart()` starts at the Start Allocation over them, renormalised. `restart = nothing`
takes no restart (ADR 0222): the head holds the book of departed assets and the state of the rule, so the
Recursion Result fails and the fallback answers, as v0.34 did for `BuyAndHold`. Under every member, the
iterate keeps the weights of the departed assets in proportion, and the assets of the step take the mass
of a whole book. Before this amendment, `parked_iterate` wrote a zero at every parked asset of a book
whose every asset departs, which a multiplicative rule held for ever (#2480).

**The head gives the two choices to the rules on the projection step.** The signature of `online_update!` does not carry
the fields of the head, so the `ProjectionStep` of the row carries `relist`, `restart` and `w0`, as it
carries `x_src`. A rule reads them only at a step with an asset outside it, and a restart reads them only
when the book has no mass there, so a row with no inactive asset reads none of them. A user can
add a member of each family: a relisting rule implements `parked_entries!` and `resets_parked`, and a
restart rule implements `book_restart!`.

What an asset gets at a relisting, on the fixture of the re-audit: 200 rows of six assets,
`0.01 .* randn(StableRNG(7), 200, 6) .+ 0.0005`, the first asset inactive at rows 60 to 120. The columns
give the weight of that asset after row 59, and after row 121, the first row back, at `ca0f9b36eb`
(*before*) and now.

| Rule | Kind of state | Row 59 | Row 121, before | Row 121, resume | Row 121, reset |
| --- | --- | ---: | ---: | ---: | ---: |
| `BuyAndHold` | iterate, multiplicative | 0.1617 | 0.1641 | 0.1641 | 0.1691 |
| `ConstantRebalancedPortfolio` | target | 0.1667 | 0.1667 | 0.1667 | 0.1667 |
| `NewtonStep` | Gram and gradient sum | 0.1666 | 0.1258 | 0.1667 | 0.1252 |
| `PassiveAggressiveMeanReversion` | book, now an iterate | 0.5194 | 0.0 | 0.0 | 0.0 |
| `ExpertMixture (EG, GP, BAH)` | the experts | 0.1645 | 0.1655 | 0.1655 | 0.1677 |
| `ConfidenceWeightedMeanReversion` | belief, now with an iterate | 0.6659 | 0.0 | 0.0 | 0.0 |
| `AntiCorrelation` | book, now an iterate | 0.319 | 0.0 | 0.3218 | 0.1685 |
| `ExpectationMaximisation` | iterate, multiplicative | 0.1664 | 0.1665 | 0.1665 | 0.1668 |
| `AggregatingAlgorithm(eta = 0.5)` | iterate, multiplicative | 0.1643 | 0.1654 | 0.1654 | 0.1679 |
| `TopK(k = 6)` | cumulative wealth | 0.1617 | 0.1676 | 0.1641 | 0.1695 |
| `WeakAggregatingAlgorithm` | cumulative wealth | 0.1661 | 0.1668 | 0.1665 | 0.1669 |
| `MovingAverageReversion` | book and forecaster, now an iterate | 1.0 | 0.0 | 0.0 | 0.0 |
| `ForecastTracking` | book and forecaster, now an iterate | 1.0 | 0.0 | 0.0 | 0.0 |
| `TransactionCostOptimisation` | book and forecaster, now an iterate | 0.2437 | 0.0 | 0.1997 | 0.1221 |
| `ExponentiatedGradient` | iterate, multiplicative | 0.1664 | 0.1665 | 0.1665 | 0.1668 |
| `GradientProjection` | iterate, additive | 0.1653 | 0.166 | 0.166 | 0.1674 |
| `GradientProjection, LastGradient` | iterate, additive | 0.1647 | 0.1667 | 0.1667 | 0.1681 |
| `MAEG` | iterate and expert rates | 0.1653 | 0.1653 | 0.1653 | 0.1667 |
| `AdaptiveSubgradient` | book and gradient mass, now an iterate | 0.153 | 0.0012 | 0.1542 | 0.1704 |
| `FollowTheLeader(gamma = 0.5)` | leader and damped book, now an iterate | 0.0037 | 0.0 | 0.0 | 0.0 |
| `FollowTheLeadingHistory` | the experts (Newton step) | 0.1666 | 0.1269 | 0.1667 | 0.1266 |
| `SwitchingWeighting` | iterate, multiplicative | 0.1647 | 0.1669 | 0.1669 | 0.1681 |

`NewtonStep` and `FollowTheLeadingHistory` (whose base rule is the Newton step) come back at the weight of
the rule with no gap, 0.1667, where the zero gradient gave 0.126. `AntiCorrelation`,
`AdaptiveSubgradient` and `TransactionCostOptimisation` come back at the weight that
their iterate kept, where they stepped from zero. The leader of `FollowTheLeader`, `LastRows(; W = 20)`,
cannot price the asset while its sample holds a row at which the asset was inactive, so the asset stays
out of the step to row 139, as it does for any reader that cannot price an asset, and the iterate keeps
its entry. At row 140 the leader gives it 0.0118, and the damped mix gives 0.0078 under resume and
0.0892 under reset. Before the review of 2026-12-02, the step read the mask of the row alone, so the mix
bought the asset at row 121 (0.0019 and 0.0833) although the leader could not price it, and the factor
`gamma` per row took the parked entry to zero before row 140. `PassiveAggressiveMeanReversion`,
`ConfidenceWeightedMeanReversion`, `MovingAverageReversion` and `ForecastTracking` hold their book on one
or two assets, so their iterate keeps the weight (0.52, 0.67, 0.5 and 0.5 at row 120), and the step of
the rule at row 121 moves it to a corner without the asset. `WeakAggregatingAlgorithm` and `TopK` move by
the fund return that the asset now earns.

**The default path costs nothing per row.** The least of 300 runs of `optimise` over 300 rows of 40
assets, three processes for each tree, alternated, on one thread. *static* and *tv* are the panels of the
amendment above. *gap* is a time-varying panel on which five assets are inactive at some rows: a gap, a
late listing, a departure, a second gap and a long gap, so most rows hold a mark. The bytes are those of
one run, divided by the 300 rows. On rows with no inactive asset, the 49 configurations of the roster on
a static and on a time-varying panel give the weights of `ca0f9b36eb` bit for bit.

| Rule | Panel | Before µs | Before B/row | After: ca0f9b36eb µs | After: now µs | Now / ca0f9b36eb | Now B/row | Δ B/row |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BuyAndHold` | static | 535 | 2880 | 620 | 622 | +0.3 % | 2882 | +2 |
| `BuyAndHold` | tv | 630 | 2979 | 739 | 738 | -0.1 % | 2981 | +2 |
| `BuyAndHold` | gap | 1269 | 9315 | 1454 | 1459 | +0.3 % | 7877 | -1438 |
| `ConstantRebalancedPortfolio` | static | 546 | 3280 | 631 | 626 | -0.8 % | 3281 | +1 |
| `ConstantRebalancedPortfolio` | tv | 635 | 3380 | 745 | 746 | +0.1 % | 3381 | +1 |
| `ConstantRebalancedPortfolio` | gap | 1076 | 7011 | 1236 | 1243 | +0.6 % | 7012 | +1 |
| `NewtonStep` | static | 6294 | 51336 | 7197 | 7297 | +1.4 % | 51337 | +1 |
| `NewtonStep` | tv | 6359 | 51435 | 7325 | 7308 | -0.2 % | 51437 | +1 |
| `NewtonStep` | gap | 7459 | 66012 | 8531 | 8731 | +2.3 % | 66141 | +129 |
| `PassiveAggressiveMeanReversion` | static | 794 | 4082 | 948 | 926 | -2.3 % | 4083 | +2 |
| `PassiveAggressiveMeanReversion` | tv | 894 | 4181 | 1065 | 1047 | -1.7 % | 4182 | +1 |
| `PassiveAggressiveMeanReversion` | gap | 1412 | 8085 | 1646 | 1837 | +11.6 % | 8550 | +465 |
| `ExponentiatedGradient` | static | 693 | 5287 | 812 | 804 | -1.0 % | 5288 | +1 |
| `ExponentiatedGradient` | tv | 797 | 5386 | 940 | 923 | -1.8 % | 5387 | +1 |
| `ExponentiatedGradient` | gap | 1625 | 13386 | 1907 | 1918 | +0.6 % | 11947 | -1439 |
| `EG SelfConfidentRate` | static | 719 | 5287 | 837 | 839 | +0.2 % | 5288 | +1 |
| `EG SelfConfidentRate` | tv | 824 | 5386 | 966 | 961 | -0.5 % | 5388 | +1 |
| `EG SelfConfidentRate` | gap | 1759 | 14490 | 2051 | 2055 | +0.2 % | 13051 | -1439 |
| `EG alpha=0.1` | static | 764 | 5719 | 902 | 896 | -0.7 % | 5720 | +1 |
| `EG alpha=0.1` | tv | 867 | 5818 | 1024 | 1015 | -0.9 % | 5819 | +1 |
| `EG alpha=0.1` | gap | 1990 | 15722 | 2361 | 2365 | +0.2 % | 14283 | -1439 |
| `GradientProjection LastGradient` | static | 1205 | 7771 | 1416 | 1405 | -0.8 % | 7772 | +1 |
| `GradientProjection LastGradient` | tv | 1313 | 7870 | 1526 | 1525 | -0.1 % | 7872 | +1 |
| `GradientProjection LastGradient` | gap | 2569 | 18910 | 2966 | 2971 | +0.2 % | 17471 | -1439 |
| `MAEG` | static | 27106 | 7345 | 28899 | 28972 | +0.3 % | 7347 | +2 |
| `MAEG` | tv | 26658 | 7444 | 29364 | 29139 | -0.8 % | 7446 | +2 |
| `MAEG` | gap | 101707 | 697044 | 108926 | 98030 | -10.0 % | 407606 | -289438 |
| `AdaptiveSubgradient` | static | 1915 | 7188 | 2237 | 2239 | +0.1 % | 7189 | +1 |
| `AdaptiveSubgradient` | tv | 2019 | 7287 | 2350 | 2360 | +0.4 % | 7288 | +1 |
| `AdaptiveSubgradient` | gap | 2913 | 12874 | 3388 | 3684 | +8.7 % | 13403 | +529 |
| `ConfidenceWeightedMeanReversion` | static | 857 | 4084 | 998 | 990 | -0.8 % | 4086 | +1 |
| `ConfidenceWeightedMeanReversion` | tv | 950 | 4184 | 1120 | 1115 | -0.4 % | 4185 | +1 |
| `ConfidenceWeightedMeanReversion` | gap | 1749 | 11463 | 2040 | 2140 | +4.9 % | 10489 | -975 |
| `AntiCorrelation` | static | 10497 | 92784 | 11807 | 11737 | -0.6 % | 92786 | +2 |
| `AntiCorrelation` | tv | 11612 | 93826 | 12806 | 12663 | -1.1 % | 93827 | +2 |
| `AntiCorrelation` | gap | 11835 | 90974 | 12980 | 13267 | +2.2 % | 92583 | +1609 |
| `ExpectationMaximisation` | static | 567 | 3683 | 668 | 659 | -1.3 % | 3684 | +1 |
| `ExpectationMaximisation` | tv | 673 | 3782 | 777 | 777 | +0.0 % | 3784 | +1 |
| `ExpectationMaximisation` | gap | 1325 | 9622 | 1532 | 1548 | +1.0 % | 8183 | -1439 |
| `AggregatingAlgorithm` | static | 602 | 3281 | 696 | 696 | +0.0 % | 3283 | +1 |
| `AggregatingAlgorithm` | tv | 697 | 3381 | 809 | 811 | +0.2 % | 3382 | +1 |
| `AggregatingAlgorithm` | gap | 1310 | 8916 | 1490 | 1507 | +1.1 % | 7478 | -1439 |
| `TopK` | static | 953 | 4073 | 1108 | 1079 | -2.6 % | 4074 | +1 |
| `TopK` | tv | 1058 | 4172 | 1228 | 1193 | -2.9 % | 4173 | +1 |
| `TopK` | gap | 1618 | 7761 | 1731 | 1900 | +9.8 % | 7427 | -334 |
| `WeakAggregatingAlgorithm` | static | 736 | 3283 | 856 | 832 | -2.8 % | 3284 | +1 |
| `WeakAggregatingAlgorithm` | tv | 834 | 3382 | 976 | 949 | -2.8 % | 3383 | +1 |
| `WeakAggregatingAlgorithm` | gap | 1326 | 7750 | 1528 | 1701 | +11.3 % | 7415 | -335 |
| `SwitchingWeighting` | static | 551 | 3282 | 651 | 644 | -1.1 % | 3283 | +1 |
| `SwitchingWeighting` | tv | 653 | 3381 | 764 | 761 | -0.4 % | 3382 | +1 |
| `SwitchingWeighting` | gap | 1334 | 10084 | 1522 | 1532 | +0.7 % | 8646 | -1439 |
| `ExpertMixture` | static | 2765 | 12869 | 3187 | 3131 | -1.8 % | 12871 | +3 |
| `ExpertMixture` | tv | 2845 | 12968 | 3334 | 3001 | -10.0 % | 12970 | +3 |
| `ExpertMixture` | gap | 6315 | 43911 | 7268 | 7227 | -0.6 % | 39594 | -4317 |
| `Ader` | static | 2858 | 15005 | 3289 | 3237 | -1.6 % | 15007 | +1 |
| `Ader` | tv | 2976 | 15104 | 3418 | 3347 | -2.1 % | 15106 | +1 |
| `Ader` | gap | 6589 | 47536 | 7446 | 7406 | -0.5 % | 43218 | -4319 |
| `FollowTheLeadingHistory` | static | 110275 | 758110 | 117798 | 114896 | -2.5 % | 758112 | +2 |
| `FollowTheLeadingHistory` | tv | 102439 | 758209 | 117644 | 113030 | -3.9 % | 758211 | +2 |
| `FollowTheLeadingHistory` | gap | 129344 | 1006083 | 135987 | 140122 | +3.0 % | 1008001 | +1918 |
| `MovingAverageReversion` | static | 1710 | 9687 | 1999 | 1977 | -1.1 % | 9688 | +2 |
| `MovingAverageReversion` | tv | 2299 | 10733 | 2630 | 2629 | -0.0 % | 10734 | +2 |
| `MovingAverageReversion` | gap | 3033 | 17490 | 3472 | 3677 | +5.9 % | 19104 | +1615 |

On rows with no inactive asset every rule is within -3.9 % and +1.4 % of `ca0f9b36eb`, the noise
between runs. The bytes rise by 320 to 784 bytes per run, not per row: each construction of a head
walks its fields for the frames of its readers, and the two new fields add 448 bytes to it. On the panel
with gaps, the rules that kept an iterate before are within ±1 % and allocate 1439 bytes less per row,
because the masked sums read the mask with no view. The rules that keep an iterate now pay for it, and
for the return of the fund that a parked asset earns: `PassiveAggressiveMeanReversion` +12 %,
`WeakAggregatingAlgorithm` +11 %, `TopK` +10 %, `AdaptiveSubgradient` +9 %, `MovingAverageReversion`
+6 %, `ConfidenceWeightedMeanReversion` +5 %. That is the cost of the ruling, on rows with an asset
outside the step alone. The *before* columns are the two processes of `ca0f9b36eb` before the change, on
a quieter machine.

Rejected alternatives:

1. **One field on each rule.** About forty fields with one meaning, and the experts of a mixture could
   disagree with the head.
2. **A rule whose state is the book steps from the zero of the book.** Valid for a Euclidean step, but
   "resume" then has two meanings, and the asset of `GradientProjection` comes back where the asset of
   `AdaptiveSubgradient` does not.
3. **The relisting rule in the type of the price relative.** It costs nothing on a row with no inactive
   asset too, but a reader of a statistic that cannot price an asset removes it on a row with no mark, and
   such an asset then had no rule.
4. **The literal zero of buy-and-hold as the default of `BuyAndHold`.** An asset that lists after the start
   would never be bought, which ADR 0162 rules out for the default.

## Amendment (2026-12-08): an Unpriced Asset Rule on the head

Issue #2599, the ruling of the maintainer of 2026-12-05. The amendment *a reader that cannot price a
leg removes it from the step* gave one answer to an asset that the panel marks active and that a
reader of the step cannot price: the step trades without it. That answer is one valid rule. A user
who reads a missing price as a missing fact can want the step to wait instead. So the choice is a
field of the head, as `relist` and `restart` are.

**`unpriced`, an `AbstractUnpricedAssetAlgorithm`.** `DropUnpricedAsset()`, the default, is the rule
of the amendment above: each reader keeps its report, and each reader keeps its `strict` rule.
`HoldWholeStep()` holds the whole step: the step is a Held Step of ADR 0159 and ADR 0160, the book
drifts with the prices, and the state of the rule moves as at any Held Step. In an `ExpertMixture`
the hold is that of the projection of one expert, as for a programme of that expert that does not
solve (ADR 0163): the expert keeps its book, the mixture blends it with the other books, and the
fund can still trade at the row. The field takes no schedule. A batch head passes `DropUnpricedAsset()`, so a batch fit and the fold of the same head
over the same rows agree (#2503). An asset that the panel marks inactive leaves the step under both
members, so the rule reads only the active assets of the row.

**The step carries the rule.** `ProjectionStep` holds `unpriced` beside `relist` and `restart`, and
`projection_step_unpriced` reads it. It also holds `amsk`, the active mask of the row, which
`unpriced_row_mask` keeps only under `HoldWholeStep`. Under the default it is `nothing`, so the step
holds no new data.

**The rule acts at two kinds of reader.**

- The readers that warn and drop: the graph readers and the distance readers of a programme set, the
  prior of the set and its exposure rows. Each passes the mask without the asset, and the text of its
  report, to one function, `unpriced_asset_mask`. Under the default it warns, refuses under `strict`,
  and returns the mask. Under `HoldWholeStep` it raises the internal signal `UnpricedAssetHold`,
  which `projection_entry` turns into the Held Step.
- The readers that drop with no report: the loss of a first-order rule, a forecaster, the prior of a
  loss or of a programme set. Their mask reaches `project`, or the entry of the programme, or the
  leader of a `FollowTheLeader`. There `unpriced_step_hold!` compares it with the active mask of the
  row, and under `HoldWholeStep` it holds the step when the mask leaves out an active asset. A leader
  with `gamma = 0` plays its answer with no projection, so it calls the function itself.

**A mask with no asset left is a Held Step under every member.** Before this amendment, the exposure
rows of a set that covered no asset of the mask raised an `IsEmptyError` out of the fold, at a row at
which every other asset departs and one asset lists. A prior of the set that priced no asset of the
mask of the rule raised the same error out of `project`. The graph readers raised a
`NoInvestableAssetError` there, which `projection_entry` already took as a Held Step. Now every
reader raises `NoInvestableAssetError`, so the step holds at every reader, and a batch head gives an
`OptimisationFailure` that its fallback answers.

**The default path costs nothing per row.** The least time of `optimise` over 300 rows of 40
assets, two processes for each tree, alternated, on one thread, at `5bc8ec3ab36` (*before*) and with
the change (*after*). *static* is a panel with no mark, and *tv* is a time-varying panel with a late
listing and a departure. The programme set runs over 60 rows of eight assets of *tv*. The bytes are
those of one run.

| Head | Runs | Before µs | After µs | After / before | Before B | After B | Δ B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ExponentiatedGradient`, static | 400 | 696 | 695 | -0.1 % | 1535352 | 1535480 | +128 |
| `ExponentiatedGradient`, tv | 400 | 1389 | 1179 | -15.1 % | 2545976 | 2546104 | +128 |
| `GradientProjection`, `RiskLoss`, tv | 60 | 102981 | 98097 | -4.7 % | 61838440 | 61838728 | +288 |
| `ExponentiatedGradient`, `ProgrammeAllocationSet`, tv | 20 | 396960 | 388780 | -2.1 % | 29880848 | 29881264 | +416 |

The times are within the noise between runs. The bytes rise by 128 to 416 bytes per run, not per
row: each construction of a head walks its fields for the frames of its readers, and the new field
adds to it, as the two fields of the amendment above did.

Rejected alternatives:

1. **Reuse `NoInvestableAssetError` as the signal of a hold.** One error would then mean two things,
   and a reader with no asset left could not be told from a reader that holds by rule.
2. **A third member that parks the unpriced asset at its weight.** The ruling leaves room for
   `ParkUnpricedAsset()`, and the family takes it with no change to the field.
3. **A schedule on the field.** The rule is a property of the user's reading of a missing price, not
   of time.

## Amendment (2027-01-01, #3095)

**A forecaster with too few rows for its assets gives the flat forecast.** A forecast rule refits its
forecaster over the rows that the head holds. Before, the head counted the rows alone
(`forecast_min_rows`), so a robust estimator, whose limit depends on the number of assets
(`fit_rows_message`), stopped the run at its first step. Now the refit gives the flat forecast while
`fit_rows_message` gives a cause, so the rule trades nothing on it, as with a forecast that no asset has. It is
the answer that the head gives on its first rows already.

A window of a fixed length that is full and still too short never grows. The head then logs one warning for
each window, which names the window and the number of assets. The run goes on. An error would end a run whose
assets can become fewer at a later step.
