---
status: accepted
---

# A prior reduces to the Coverage Universe, and a plain moment estimator refuses a non-finite sample

## Context

The contract of
[ADR 0115](0115-every-optimisation-estimator-reduces-once-at-its-entry-and-its-result-carries-the-investable-mask.md)
puts two duties on the moment layer. A Prior Result lives on the full asset universe, and an asset
the prior could not estimate carries `NaN` in `mu` and on the diagonal of `sigma`. The optimiser
derives the Investable Mask from that frame and reduces once at its entry. So a moment estimator
owes the prior a finite number for every asset the prior can estimate, and the `NaN` frame for
every asset it cannot.

Today that frame is an accident of each estimator's arithmetic. Measured on `dev` with a 60×4
sample whose fourth asset lists at observation 31:

- Eleven estimators, `Covariance` and `SimpleExpectedReturns` among them, return the `NaN` row and
  column in silence. Their finite block equals the estimator on the three complete columns.
- `GerberIQCovariance` returns the same frame, and its finite block differs from the estimator on
  the complete columns by `5.5e-6`. The gap leaks into the other assets.
- Twelve estimators and `EmpiricalPrior()` itself throw `ArgumentError: matrix contains Infs or
  NaNs` from the matrix repair: a Base error, not a library one.
- `MutualInfoCovariance` throws `InexactError: Int64(NaN)`.
- `RegimeAdjustedExpWeightedVariance` handles the gap through its `active_mask` keyword.

The oracle refuses a `NaN` in every plain estimator and handles a gap in its
exponentially weighted family alone, through an `active_mask` input, a per-asset observation count,
a freeze on a holiday, a reset on an inactive period, a warm-up `NaN` and a bias correction. Its
prior reduces nowhere. A caller of the oracle cannot fit a Gerber or a sample covariance on a
gapped panel at all.

The glossary already says that a Prior Estimator fits on the coverage universe and returns a result
on the full asset universe, and
[ADR 0114](0114-the-asset-panel-travels-as-the-third-positional-argument-of-the-returns-matrix-prior-method.md)
already carries the Asset Panel, with its active mask, into every prior fit.

## Decision

### The prior reduces to the Coverage Universe and expands

A prior that fits a moment on the asset axis reduces its returns matrix to the Coverage Universe
before the fit, fits every plain estimator on that clean block, and expands every block of its
result to the full universe with a `NaN` frame outside the Coverage Universe. Three priors carry the
line: `EmpiricalPrior`, `HighOrderPrior` and `FactorPrior`. A wrapping prior forwards the panel to
the prior it nests, as ADR 0114 states, and reduces nothing itself.

A Prior Result has no mask field, so every block it carries lives on the full universe. That
includes a regression result: its rows outside the Coverage Universe are `NaN`.

### The Coverage Universe is finite and active at every row

An asset is in the Coverage Universe of one fit when its return is finite and the panel's active
mask is `true` at every row of the window. That is the oracle's per-cell rule,
`valid = isfinite(X) & active_mask`, taken over the whole window. The estimation mask is not read:
the oracle reads it for a regime signal only, never for a moment. With no panel, or a panel
with no masks, the rule is finiteness alone.

A complete window yields `nothing`, and that sentinel skips the slice and the expansion, as the
Investable Mask's `nothing` skips the optimiser's two halves. A window with no asset in the
Coverage Universe throws `IsEmptyError`, as `investable_mask` does.

The rule has one cost, stated here so that no docstring hides it. One non-finite return, or one
inactive row, inside the window puts the asset outside the Coverage Universe for that fit. A caller
with a holiday imputes it in `prices_to_returns`, or uses a mask-aware estimator.

### A plain moment estimator refuses a non-finite sample, unless it carries a Coverage Policy

Every plain moment verb asserts that its sample is finite, through `assert_all_finite`, and throws
`IsNonFiniteError`. A caller that bypasses the prior gets a named refusal whose message says to fit
through a prior or to use a mask-aware estimator.

### A moment estimator may opt into available-case estimation

The all-or-nothing rule above is **monotone non-increasing** over an expanding window. `coverage_mask`
ANDs over every row, and an expanding walk-forward pins `train_start = 1`, so one non-finite or
inactive row anywhere in `[1..t]` puts an asset out and growing the window never puts it back. An
asset that lists after the window's first row is therefore outside the Coverage Universe of every
fold, forever, and a late listing discards the survivors' whole history with it. That is a defect to
route around rather than behaviour to reproduce, because the machinery to be robust to gaps — the
finite-aware renormalising combination, the forced-liquidation fees and the `NaN` moment frame — is
already in the library.

A moment estimator therefore gains one field, `cvg::Option{<:CoveragePolicy}`, defaulting to
`nothing`. The `nothing` arm is read by dispatch and is exactly the reduce-and-expand path above, so
an estimator that carries no policy costs nothing and behaves as it did. With a policy set the
estimator is a **mask-aware** estimator in the sense this ADR already defines: it takes the whole
window, reads `pnl.amsk` itself, and emits its own frame.

Available-case estimation means one rule at every cell. A cell is fitted on the observations at
which every asset of that cell is finite and active, and it carries its own denominator, of the
shape of its accumulator. The frame is then the per-asset half: an asset reaches the answer only
where `admits(alg, share, active, stale, min_coverage)` says so, with `share` that asset's own
observation count over the number of observations fitted. What happens to a delisted asset is a
dispatchable family, `AbstractCoverageAlgorithm`, mirroring `AbstractMomentAlgorithm`:
`DecayCoverage` keeps the history and drops the asset the moment it goes inactive, `ResetCoverage`
zeroes it so a relisting starts cold, and `ExpireCoverage(; after)` holds it in the frame for a
stated staleness. A caller whose rule is none of the three subtypes the root and implements
`fold_inactive!` and `admits`.

The centre of a cell is that cell's own mean, which is what makes the fold exact: a per-pair Welford
recursion carries a per-pair count and a per-pair centre, so an available-case covariance folded
observation by observation is the available-case covariance of the same rows fitted as a block, to
the last bit. The batch arm **is** the fold, so there is one recursion and no second implementation
to drift. A semi-moment has no such recursion, because the clip is taken about a centre the whole
window fixes, so its available-case arm is a two-pass over the block and its centre is each asset's
own available-case mean.

Two costs are stated here so that no docstring hides them. A pair whose two assets are each admitted
but which share no observation is `NaN` on its own, because a covariance of no observations is not a
number; and an available-case correlation may exceed one in absolute value, because its cells are
centred on different observation sets. The correlation is the repair's to handle on the surviving
block. The empty pair is **not**: it is refused by name, under the block rule below, because there is
no number to repair towards and inventing one is the fabrication the plain path exists to refuse.

### The Asset Panel is the third positional argument of the moment verbs

`cov`, `cor`, `mean`, `var`, `std`, `coskewness`, `cokurtosis` and `variance_series` gain a
third positional argument, `pnl::Option{<:AssetPanel}`, as the prior method has.
The root method of each verb is the reduce-and-expand:

```julia
function Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    cmsk, Xc = coverage_reduction(X, pnl; dims = dims)
    return expand_moment(Statistics.cov(ce, Xc; dims = dims, kwargs...), cmsk)
end
```

A mask-aware estimator overrides the panel method and reads `pnl.amsk` and `pnl.emsk`, so it takes
the whole window and emits its own frame, because it alone knows its warm-up and its resets.
`RegimeAdjustedExpWeightedVariance` forwards them to the two keywords it already has. A plain
estimator needs no edit and no declaration.

`variance_series` takes the same third positional argument. It refits its estimator once per
observation, so every window meets the refusal on its own, and the root reduces each window to
**its own** Coverage Universe rather than to the sample's. Its two-argument method is unchanged, so
a caller that holds no panel keeps the behaviour it had, and a mask-aware estimator overrides the
panel method as it overrides every other root.

### A composite forwards the panel, then repairs the finite block

A composite estimator, `PortfolioOptimisersCovariance` and the seven other files that call the
matrix repair, forwards the panel to its inner estimator and can get a frame back. Its panel method
derives the block from `isfinite.(diag(sigma))`, runs the unchanged `matrix_processing!` on that
block, and writes the block back into the frame. The bare `matrix_processing!` and `posdef!` keep
their whole-matrix refusal, so a `NaN` that reaches a plain path is still refused there.

There is no peel. An off-diagonal `NaN` inside the block is refused with `IsNonFiniteError`, and the
asset is never dropped until the block is complete. A peel would hide a defect, and it would also be
a second, silent universe rule sitting under the one `admits` already states.

An estimator carrying a Coverage Policy **can** make such a cell, and the refusal is written for it.
Two assets whose observed rows do not intersect — each quoting on rows the other misses, both active
at the last row — are each admitted on their own share and share no observation, so their pair is
`NaN` while both diagonals are finite. The refusal therefore cannot live only in the framed branch:
a matrix whose diagonal is finite everywhere still reaches it, and the caller is told which pair and
why. The oracle's own peel is defensive for a pairwise estimator, which the library does not
have.

### The third and fourth order take the policy, and the block rule is one law

A `Coskewness` and a `Cokurtosis` carry `cvg` on the same terms as the second order. Their
available-case arm is the per-cell numerator and denominator of the accumulator's own shape:
`Y` centred on each asset's available-case mean with the masked cells zeroed, `Mi` the mask as
integers, and the pairwise expansion of each; `num = Yᵀz` against `den = Miᵀzc` at the third order,
and `zᵀz` against `zcᵀzc` at the fourth. `coverage_divide` and `coverage_admission` finish both.
The `SemiMoment` arms take the policy too, as the same two-pass the semi-covariance runs: the clip
is taken about each asset's own available-case mean, before the expansion, and an external `mean` is
refused.

What the spectral and matrix-processing steps see is the **block**, and the rule is the one the
second order already keeps. A fit emits a frame; a repair derives its block from that frame's own
diagonal, refuses a non-finite cell inside the block by name, repairs the block, and leaves the
frame around it alone. The diagonal is read at the resolution of the quantity: `sk`'s is
`E[yᵢ³]` at column `(i-1)N + i`, finite where asset `i` has observations of its own, and `kt`'s is
`E[yᵢ²yⱼ²]`, finite where the pair shares one — so `matrix_processing_block!` is already right for a
cokurtosis, and `negative_spectral_coskewness` gains the same shape. That verb is the one place the
rule is written, and the three call sites that reduce a coskewness — the fit, the carrier's
`port_opt_view`, and the high-order factor prior — all reach it.

The refusal matters because the failure it replaces is neither silent nor legible. An
eigendecomposition of a tensor holding one `NaN` does not return `NaN`: Julia's LAPACK wrappers
check first, so `eigen` and `nearest_cor!` both throw `ArgumentError: matrix contains Infs or NaNs`,
which names neither coverage nor the triple that caused it.

**The Investable Mask reads every order the carrier holds.** `investable_mask` derives from `mu` and
the diagonal of `sigma`, and under a policy that no longer implies the higher-order tensors are
finite where it admits. A `HighOrderPrior` therefore ANDs the per-asset diagonals of `sk` and `kt`
into the mask, so an asset the higher orders could not estimate leaves the problem rather than
reaching a spectral step that throws. Where that narrowing drops an asset the low-order moments
held — a policy set on the mean and the covariance and not on `ske` and `kte` — the prior warns
once, naming the assets and the field to set. The configuration is legal and well defined; it is
only silence that is refused, as [ADR 0118](0118-a-fold-zeroes-a-held-gap-once-and-a-value-level-verb-reduces-to-the-investable-mask.md)
refuses it for a scenario fill.

**Neither order folds exactly.** An exact per-cell Welford at the third order needs the pairwise
second co-moments over each triple's own observation set, and at the fourth the second and third
over each quadruple's — three further arrays of `assets² × assets²`. So the online form of an
available-case coskewness or cokurtosis is a buffer refit through `Online`, which is bit-exact with
its own batch arm by construction, and that is the third kind of member the sample-buffer decision
named.

### The exponentially weighted family is ported on the same seam

The oracle's three exponentially weighted estimators, and the fit that
[#692](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/692) found missing on
`RegimeAdjustedExpWeightedCovariance`, are the mask-aware answer for a young asset. They enter
through the panel override, and the identities the census of
[#670](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/670) pinned are their oracle.
The bias correction is the first power of `1 - λⁿ` for a mean and a variance, and the square root
for a covariance.

## Considered options

| Question | Refused | Why |
| --- | --- | --- |
| Where the gap logic lives | The verb itself reduces and expands, for every caller. | 55 per-type methods renamed to an inner verb, and the three direct callers outside the priors already sit below the optimiser's reduction. |
| Where the gap logic lives | An available-case path in every estimator, always on. | Every existing fit would change behaviour, and most callers have no gap to pay for. The opt-in `cvg` field gives the path to the caller who asks for it and nothing to the caller who does not. |
| Available-case estimation | Refusing it outright. | The all-or-nothing rule is monotone non-increasing over an expanding window, so a plain estimator could never hold an asset that lists after the first row. Its three original objections are answered: one masked path per family rather than about 25, `posdef!` on the surviving block, and the batch-parity identity of the fold as the oracle. |
| The available-case centre | The whole window's per-asset mean for every cell. | The recursion is then not exact: a cell's count and its centre's count differ, so the Welford identity no longer telescopes and a fold would not equal its own batch fit. |
| The delisting rule | One hard-coded rule. | A delisting has no single right answer, and the maintainer asked for an algorithm per rule, overridable by subtype. |
| The coverage floor | A count of observations. | A count is not comparable across windows of different lengths, and the floor is asked as "how much of this window did the asset quote for". |
| Where the gap logic lives | A write gate over the silent frame. | It cannot help the thirteen estimators that throw before they write, and it cannot correct the Gerber IQ leak. |
| The Coverage Universe | Finite at every row, active at the last row. | A stale finite return during an inactive spell enters the moments as a real return. |
| The Coverage Universe | Finiteness alone. | A delisted asset whose price series continues stays investable. |
| The seam | Two mask keywords, a `Bool` trait per type and a branch in the prior. | A keyword cannot dispatch, so a plain estimator that receives it passes it to `StatsBase` and throws, and a new mask-aware type that forgets the trait fails in silence. |
| The seam | The two masks as positional arguments. | Two arguments where the glossary names one carrier, and every wrapper forwards two things. |
| The third and fourth order | No policy above the second order, the mask intersecting the two universes. | It is the smallest change and it does fix the divergence, but a caller who sets a policy and asks for a high-order prior then gets the Coverage Universe back where the panel is gappiest, and buys nothing. |
| The third and fourth order | `mp` leaves `Coskewness` and `Cokurtosis`, so both become raw fits and every repair lives in a composite. | It is the cleaner shape on architecture, and it re-spells released API well past this map's destination. Held for its own ticket rather than refused. |
| The third and fourth order | Filling an empty cell before the spectral step, with zero or the complete-case value. | It fabricates a number, which is what the plain path refuses to do, and the library has just removed its last silent fill. |
| The mixed configuration | Refusing a policy on the low order without one on `ske` and `kte`. | The configuration is well defined once the mask reads every order, and refusing it would make an opt-in field mandatory in a place the caller did not ask for it. |
| The block repair | `matrix_processing!` derives the block for every caller. | Every plain path then accepts a frame, which relaxes a finiteness check in advance. |
| The block repair | The oracle's greedy peel. | No estimator can make it fire, and a peel hides a defect. |

## Consequences

- One build ticket writes the reduction, the seam, the block repair and the refusals. A second,
  blocked by it, ports the exponentially weighted family and writes the fit of #692.
- The fog item of map [#667](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/667) on
  the repair of a pairwise estimate reopens under the `cvg` field: an estimator that carries a
  policy does compute over a gap, and its answer is repaired on the surviving block.
- The `cvg` field lands on `SimpleExpectedReturns`, `SimpleVariance` and `Covariance` first, and on
  `Coskewness` and `Cokurtosis` in the build that
  [#983](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/983) decided. Between the two,
  the orders estimated over different universes and nothing reconciled them: a high-order prior whose
  low-order prior carried a policy had a finite `mu` and `sigma`, a mask admitting every asset, and
  an `sk` and `kt` of `NaN`, and `port_opt_view` threw LAPACK's message.
  [#992](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/992) closed that gap.
- The block refusal is on the matrix, not on the frame around it, so it covers the **complete**
  matrix too. `matrix_processing_block!` used to short-circuit to the plain repair whenever every
  diagonal was finite, which is exactly the shape an available-case pair with an empty intersection
  has, so the case the named refusal was written for reached LAPACK instead. Only a matrix with no
  finite diagonal now takes the plain repair, because it carries no block to refuse anything inside.
  The helper cuts `X` to the block's columns only where the axis of the matrix **is** the asset
  axis: a cokurtosis matrix is indexed by asset pairs, so its block names no column of `X`, and the
  whole returns matrix is handed over as the plain path already does at that order.
- The mixed-configuration warning belongs to the **fit**, not to `investable_mask`. A mask is
  derived at every optimiser entry and a derivation owes no side effect, so `assert_matched_coverage`
  runs once, where the high-order prior is assembled, and the mask narrows in silence.
- Under the exponentially weighted family a young asset is investable while its early scenario
  rows are `NaN`. The oracle zero-fills those rows and warns. What the library does with them
  is the measures decision of the map.
- `prices_to_returns` dropped every row that still held a missing entry when this was decided, so
  a gapped panel reached the moments only through a hand-built `ReturnsResult`. Map
  [#955](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/955) replaced that path: the
  ingestion layer carries every gap into the returns and states the universe on the Asset Panel.
- `cov`, `cor` and `std` overflowed the stack on every variance estimator, `SimpleVariance`
  included: the abstract `cov` fallback called `cor`, and a variance estimator with no `cor` of its
  own fell to the generic `cor`, which called `cov` again. A defect of the fallback chain and not of
  this decision; `c42ec32d12` gave `AbstractVarianceEstimator` a `cov` and a `cor` that throw a
  `MethodError` naming the verb, and a `std` that resolves from `var` alone.

## Amendment (2026-09-29)

**The block holds the variances that are finite and not zero.** A variance that is exactly zero
belongs to a constant variable, such as cash at a zero return or a bootstrap deviation that every
resample reproduces to the bit. It is finite, so it stayed inside the block, and every step that
converts to a correlation, the positive definite repair, the denoising and the detoning, divided
its row by zero and met LAPACK's `matrix contains Infs or NaNs`.
[#1429](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1429) found it on the
circular bootstrap ellipsoid at `block_size >= T`.

The answer is forced, not chosen. The repair keeps the diagonal, and every 2×2 principal minor of a
positive semidefinite matrix is non-negative, `Σᵢᵢ Σⱼⱼ − Σᵢⱼ² ≥ 0`, so `Σᵢᵢ = 0` forces a zero row
and column. The maintainer chose that rule over a named refusal and over an invented variance.

- `zero_variance_rows!` sets the row and column of each zero variance to zero, inside the finite
  rows alone, and returns the block of the others. The test is `iszero`, with no tolerance.
- `matrix_processing_block!`, both methods, takes its block from that helper. Every step runs on
  the positive block, and the `NaN` frame around it stays as it is.
- The bare `posdef!` applies the same rule above its algorithm, so every direct caller and every
  `Posdef` algorithm gets it. This is the one change to the sentence above that the bare
  `posdef!` keeps its whole-matrix refusal: it still refuses a `NaN`, and no longer a zero variance.
- The result is positive semidefinite and not positive definite. No warning comes for the zero
  rows, because they are the correct answer. The docstrings state the rule, and the warning of
  `posdef!` fires only when the positive block stays indefinite.

The oracle of map [#1375](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1375)
refuses a variance that is not positive, so this is a **Better** row of that map. A negative
variance is out of scope and keeps its `DomainError`.

## Amendment (2026-10-07)

**The factor side of the Cross-Sectional Factor Prior gates each asset, as its idiosyncratic side
already did.** The prior states `mu_i = b_i + B_i' mu_f` and `sigma_ij = B_i' F B_j + D_ij`. Entry
`i` reads the factor moments only on the support of `B_i`, the factors where its loading is not
zero. So a factor that the factor prior states no moment for cannot change an entry of an asset
with a zero loading on it. Before this amendment, the prior refused the whole fit when one factor
moment was not finite, and the oracle of map
[#1375](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1375) does the same. The
maintainer chose the third rule on row R83 of
[#1416](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1416), and
[#1510](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1510) built it.

- A factor is **ready** when its mean and its variance are finite, which is the rule of the
  Investable Mask read over the factors. `ready_factor_mask` states it, and refuses a
  non-finite covariance between two ready factors by name. A factor prior that is a
  `LowOrderPrior` already keeps that rule, so only a processing step or a direct call reaches the
  refusal.
- An asset is **determined** when its loadings are finite and its support holds only ready
  factors. `determined_asset_mask` states it. The Investable Mask of the prior holds a
  determined asset only, so an asset that loads on a factor with no moment leaves through it, as an
  asset with no idiosyncratic variance does.
- Every product of the loadings with a factor moment reads the support alone, through
  `support_product`, because `0 * NaN` is `NaN`. An entry is `NaN` exactly where its product reads
  a `NaN` factor moment. The same product expands the factor covariance under a constrained family,
  so a `NaN` of one family does not reach a dropped factor of another.
- The factor covariance is processed with `matrix_processing_block!`: the block of the finite
  variances is processed, and the `NaN` frame stays as it is. A hole inside that block takes the
  refusal of that verb.
- The named `IsNonFiniteError` of `assert_cross_sectional_factor_moments` fires only when no asset
  is determined. It keeps the counts of the non-finite factor means and covariance entries, and the
  advice about the cumulative warm-ups.
- A Spanned Shrinkage rule reads the estimated factors with a finite mean and a finite variance
  alone, and the blend at `lambda = 0` reads no factor mean.

The observed factors keep their own refusal: an observed factor return that is not finite on a
fitted observation still refuses the fit before the factor prior runs. So a gap in one factor
reaches this rule only through the factor prior itself.
[#1530](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1530) holds the decision on
a late observed series.

**A repair that leaves the block indefinite refuses, and it does not warn.** The amendment of
2026-09-29 says that the warning of `posdef!` fires when the positive block stays indefinite.
[#1506](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1506) removed that warning.
Every `Posdef` repair now ends with `assert_posdef_repair`, which raises a `PosdefRepairError`
when the result is not finite or its smallest eigenvalue is below the tolerance of the eigen square
root. A result that passes returns with no message, singular or not, so the zero rows of a zero
variance still pass. [ADR 0186](0186-an-oracle-mode-is-built-when-a-caller-cannot-reach-its-output-and-ten-differences-are-deliberate.md)
states the rule.

## Amendment (2026-10-07, #1511)

**A Coverage Policy peels the assets of an undetermined pair at admission.** The sentence "There
is no peel" above describes the library up to this date. Row R86 of
[#1416](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1416) replaced it with a
family of rules, and [#1511](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1511)
built it.

A pair is **undetermined** when both of its assets are admitted and have a variance, and the pair
shares too few observations for a covariance (`nu_ij - corrected < 1`). The undetermined pairs
make a graph, and a set of assets removes every pair exactly when it is a vertex cover of that
graph. The smallest cover keeps the most assets.

- `CoveragePolicy` has a field `peel`, bound to the public abstract type `AbstractPeel`. Its verb
  `peel_assets(peel, U)` returns the vertices to remove from the adjacency matrix `U`.
- `MinimalPeel()` is the default. It is the exact minimum vertex cover. It returns the greedy
  cover when that cover is minimum, and the lexicographically smallest minimum cover otherwise.
- `GreedyPeel()` is the oracle's rule: the asset with the most undetermined pairs first, the
  smallest index on a tie. It can remove more than the minimum. On the star X-(A1, A2, A3) whose
  leaves each carry one edge Ai-Li it removes four assets, where three suffice.
- `NoPeel()` removes nothing. The `NaN` reaches `matrix_processing_block!`, which refuses it with
  the `IsNonFiniteError` and the message it had before.

**The peel runs at admission, not in the matrix repair.** `coverage_peel` runs after
`coverage_admission` in each available-case covariance: the state arm, which the batch
`FullMoment` arm reads, and the two-pass `SemiMoment` arm. A peeled asset is `NaN` across its row
and column, so the Investable Mask drops it, and every consumer of the result reads one universe.
A peel inside `matrix_processing_block!` would remove the asset from the covariance and keep it in
the Coverage Universe. The refusal of that function stays for every other source of the `NaN`.

**A peel removes data, so the caller is told.** `coverage_peel` reports through
`strict_diagnostic`: a warning names the peeled assets, the count of undetermined pairs and the
rule, and `strict = true` refuses with an `ArgumentError`. The covariance verbs take `strict`, and
`EmpiricalPrior` passes its own `strict` to its covariance, in the batch fit and in the readout of
a fold. The second argument of this decision, that a peel is a second silent universe rule, holds
no more: the peel is part of admission, and it is never silent.

A mean and a variance have no pairs, so the rule binds on a covariance and a correlation alone.
The third and fourth co-moments keep the refusal of the block rule for an undetermined triple or
quadruple. The table row "The block repair" of *Considered options* records the choice of that
date.

## Amendment (2026-10-12, #1648)

**A plain moment estimator reads an inactive cell as a non-finite return, in every form.** The
rule of the Coverage Universe is the per-cell rule `valid = isfinite(X) & active_mask`. The panel
form applied it, but the two other forms of a plain estimator did not.
[#1648](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1648) measured the gap: on a
40×4 sample whose third asset is inactive for 12 rows where its returns are finite, `mean(me, X,
pnl)` and `prior(EmpiricalPrior(), rd)` answered `NaN` for that asset. `mean(me, X; active_mask)`,
`partial_fit!(me, X; active_mask)`, the carry route and the `Online` refit route answered a finite
mean over every row. So the batch fit of a prior and its two online routes disagreed.

The issue offered two rules. The second, a panel form that reads the mask as the keyword form did,
would break the per-cell rule above and the oracle. The first keeps one rule, so it is the
decision. Each form now gives the answer that it already gave for a non-finite return:

- **The panel form, and the panel form with mask keywords.** `coverage_reduction` takes an
  `active_mask` keyword, and `coverage_mask_source` reads it in the place of the mask of the panel.
  The root of each moment verb, the Coverage Universe route of `coverage_panel_moment`, the panel
  methods of `ImpliedVolatility` and `PriceLevelExpectedReturns`, `FactorPrior`,
  `FactorBlackLittermanPrior` and `LowDimensionEnsemblePrior` pass it there, and do not pass it on
  to the plain fit, whose block is active at every row. So `prior(pe, X; active_mask = A)`, the
  call of the refit route, reaches the Coverage Universe of `prior(pe, rd)`. The keyword takes the
  place of the mask of the panel when a caller gives both, as it already did on the route of a
  mask-aware estimator.
- **The keyword form.** Each plain arm that takes `active_mask`, of `SimpleExpectedReturns`,
  `SimpleVariance`, `Covariance`, `Coskewness` and `Cokurtosis`, refuses an inactive cell through
  `assert_finite_sample(X, active_mask)`, with the `IsNonFiniteError` that it gives for a `NaN`.
  It ignored the mask before.
- **The fold.** A plain state carries one count for every asset, so it cannot skip one cell.
  `inactive_as_nonfinite` writes `NaN` in an inactive cell before the plain fold reads it, and the
  `NaN` stays in the running moments of that asset, as a non-finite return already did. Over an
  expanding window this is the reduce-and-expand: an asset with one inactive row in `[1..t]` is
  outside the Coverage Universe of every fit that holds the row.

The carry route of `EmpiricalPrior()` and `HighOrderPriorEstimator()` now equals the batch fit to
the rounding of the recursion, and the refit route equals it exactly. Under a Coverage Policy
nothing changes.

## Amendment (2026-10-13, #1672)

The Coverage Universe read `X` alone. The benchmark `B`, the implied volatilities `iv` and the
factor returns `F` had no rule, and one gap in each did more damage than a gap in `X` at the same
cells. A `NaN` in a vector `B[t]` under `brt = true` made row `t` of every excess return `NaN`, so
every asset left the Coverage Universe and the prior threw `IsEmptyError`. A `NaN` in `F[t, k]`
gave factor `k` `NaN` moments and went into the regression. A wrapper that held an
`ImpliedVolatility` read `N` columns of `iv` against fewer columns of `X`.

### A gap in a Shared Series drops the observation

A **Shared Series** is a series that every asset reads at the same observation: a vector benchmark
under `brt`, and each column of the factor returns of a fit that reads them. The rule above removes
an asset because a gap in `X[t, i]` damages the data of asset `i` alone. A gap in a Shared Series at
`t` leaves no asset a value at `t`, so the fit drops observation `t` and keeps every asset. The drop
removes no value that an asset still had. The maintainer chose it over the old answer, which failed
for every input, and over a factor mask carried on the Asset Panel or the `ReturnsResult`: a
regression needs complete rows, and a mask would cost a field on every carrier for no reader.

`shared_series_view(rd, brt, rf)` makes the drop through `port_opt_view(rd, rows, :)`, so every
field loses the same observations. It runs once, at the outermost entry that holds the data,
because about fifteen readers pair the observations of a prior with the last observations of the
returns data, and a drop inside a prior would misalign each of them. The entries are `prior(pe,
rd)`, the uncertainty sets over a `ReturnsResult`, `regression(re, rd)`,
`resolve_factor_regression`, `forecast_location`, the batch entry of every optimiser through
`shared_series_args` (the generic entry, and the `optimise` method of each head with no fallback
since #1688), the uncertainty step of a `Pipeline`, and `covariance_forecast_evaluation`
under `brt`, before it splits the folds. A fit reads `F` when `needs_factor_returns` answers `true`,
which `reads_factor_returns` states. A regression on matrices refuses a non-finite factor row with
`IsNonFiniteError`, because its caller chose the observations.

An online step keeps the observation and marks it (#1675). An optimiser appends each observation
to the buffer of its prior and to its Fold Context together, and `optimise(opt)` rebuilds the
returns data from both, row by row, so neither can skip a row. `fold_prior` finds the marks with
`shared_series_gaps` under the `brt` of the optimiser, because a prior under `brt` reads `X - B` and
cannot see a gap of `B`, and `partial_fit!(pe, rd)` finds them from the factor returns. The marks
travel through `fold_prior_step`, the verb of every route of the step, into the field `G` of the
`SampleBufferState`. Every fit through the buffer reads `shared_series_buffer`, which drops the
marked rows: the refit, the read of a carry, the high order co-moments, the Choice Rule and the
forecast location. A carry fold leaves the marked rows out of its running moments, and the carry of
a Cross-Sectional Factor Prior out of its histories, whose offsets count the kept rows with
`buffer_fit_count`. `batch_from_state` cuts the rebuilt returns data with the rule of the prior
estimator, before the prior becomes a result. So the call with no data equals the batch fit over
the observations folded, and the last-rows pairing holds.

The step keeps the row, and does not cut it before both buffers, for two reasons. A cap counts every
row, so `Online(pe; max_history = w)` stays the rolling batch fit over the last `w` observations of
the data, as the training window of a walk-forward counts them before the drop. And `Resume` aligns
the state with the data by a contiguous span of the held timestamps, which a cut would break.

A step with no gap costs what it cost before. `G` is `nothing` until the first gap, it is a declared
field and not a type parameter, so the type of the estimator does not depend on the data, and every
reader on the path of a step returns early when `G` is `nothing`. A step after a gap stays amortised
`O(1)`: the Choice Rule copies the kept rows only while a choice is pending. A fit through a buffer
with a gap copies the kept rows, which costs the same order as the refit that reads them.

The cost is stated here. A fit now deletes an observation, which this ADR and ADR 0130 did not do.
An estimator that reads observations by position, an exponentially weighted moment or a lagged
Descriptor, moves each older observation by one step. The positions of the row key of a factor
model block count the observations of the view, and its timestamps name them exactly.

### A per-asset series acts as `X`

A matrix `B` and `iv` hold one series for each asset, so a gap in them acts as a gap in `X` at the
same cell.

- Under `brt`, a gap in a matrix `B` is a `NaN` excess return, so it leaves the Coverage Universe
  through `X - B`. `benchmark_estimation_mask` also writes it into the estimation mask, for a
  cross-sectional reader. With `brt = false` no fit reads `B`, so the ingestion layer still derives
  the estimation mask from `X` alone.
- The reduce-and-expand root of every moment verb reduces the per-asset keywords `iv` and `ivpa`
  with `X`, through `coverage_keyword_reduction`. A gap in `iv` narrows the Coverage Universe when
  `reads_implied_volatility` finds an `ImpliedVolatility` in the tree of the estimator, on every
  route and not only on the panel method of `ImpliedVolatility`.
- A product with weights reads the cells that the portfolio reads. `benchmark_cells` zeroes a cell
  of a matrix `B` where `B` or `X` is not finite or the asset is inactive, as `filter_held_gaps`
  zeroes the cell of `X`. `collapse_rate` reads the finite active cells of `iv`, and the fold of a
  cross-validation collapses `iv` and `ivpa` through `collapse_fold_rate`, with the active mask and
  `RenormaliseActive`, as a meta-optimiser does.

### `MissingDataFilter` counts the same gaps

The column decision counts a gap in the implied volatility or in the own column of a per-asset
benchmark as a missing observation of that asset. The row decision counts a gap in a one-column
benchmark or in a factor as an observation that misses every asset. The default `row_thr = 1`
drops no observation, so the default output does not change.

## Amendment (2026-10-28, #1867)

**`peel = nothing` skips the peel, and `NoPeel` is removed.** `NoPeel()` named no rule. It skipped
the peel procedure, and ADR 0222 spells a skipped procedure as `nothing`. So the `peel` field of
`CoveragePolicy` is bound to `Option{<:AbstractPeel}`, and `peel_assets(::Nothing, U)` returns no
vertex. The `NaN` of an undetermined pair still reaches `matrix_processing_block!`, which refuses
it with the same `IsNonFiniteError`. The default `MinimalPeel()` and the numbers do not move.
Where the decision above names `NoPeel()`, read `peel = nothing`. The removal is a clean break with
no deprecation, as ADR 0044 and ADR 0213 set.

## Amendment (2026-11-20, #2224 and #2225)

**A row of a variance series whose window covers no asset is `NaN`.** The decision above says that
`variance_series` refits once per observation, "so every window meets the refusal on its own". The
reduce-and-expand series never raised there: it skipped a window with no covered asset, so its row
stayed `NaN`. The windowed series over an Asset Panel raised an `IsEmptyError` at the first such
window, so the residual of `EWResidualVolatility`, which is `NaN` in its warm-up, emptied the whole
series of a windowed plain estimator. Since `bf3cc1955d`, `panel_series_row` writes `NaN` in that
row too, and the series goes on. One fit of a moment verb over a sample with no covered asset still
raises the `IsEmptyError`, as above. Only a series, which fits many windows, writes the `NaN` row.

**A composite gives its inner estimator the window of each row.** `PortfolioOptimisersCovariance`
has panel methods of `var` and `std`, which take the diagonal of its panel `cov`, and a
`variance_series` of its own. So its inner estimator chooses the route of each row, as the section
"A composite forwards the panel" sets for `cov`: a mask-aware one reads the window, and a plain one
reduces it to its Coverage Universe. Before, the composite took the root series, which reduced each
window whatever the inner estimator was. When `series_folds` answers `true`, the series folds each
observation one time, and it gives the values of a refit at each row.

**`reads_active_mask` names a mask-aware estimator.** The section above says that a plain estimator
needs no declaration, and that stays true. A wrapper must know whether the estimator that it holds
reads the window itself, so each mask-aware family answers `true` to the public trait, and a user
type that overrides the panel methods adds a method of it.

## Amendment (2026-12-03, #2503)

**A solve over a window with no covered asset fails, and a direct fit still refuses.** The
decision above says that a window with no asset in the Coverage Universe throws `IsEmptyError`, as
`investable_mask` does. That stays true for a direct call of a prior or of a moment verb: no data
is left, and nothing can serve the call. An Optimisation Estimator is different. A fold of a
walk-forward can meet such a window, for example when every asset has a gap at some row of it, and
before this amendment the refusal stopped the whole run. An online reader falls back on the same
window (ADR 0170). So `optimise` catches the refusal of each attempt of its fallback chain, reads
the window in the frame of that attempt (`optimiser_coverage_flags`), and gives an
`OptimisationFailure` with `NaN` weights when no asset is covered (`covered_solve`). The fallback
chain then runs, and a fold with no fallback that succeeds holds its book (ADR 0145). A refusal of
a solve whose window covers an asset still passes through, so a defect is not hidden.

The frame is the frame of the prior of the attempt, on the rows that the attempt keeps under the
Shared Series rule. In the Excess Frame a gap of a matrix benchmark at a cell is a gap of the asset
of the cell, as the section on per-asset series above sets. A head that fits no prior reads the raw
returns, so a gap of the benchmark does not touch it. The message of `coverage_sentinel` names the
benchmark gap, so that a caller of a direct fit finds that cause.

Rejected: a prior that prices no asset and returns all `NaN`. It changes every reader of a Prior
Result, and a direct fit would answer with a result that holds no estimate. The refusal of the fit
stays, and only the solve of an optimiser turns it into a failure.

## Amendment (2026-12-04, #2587)

**A factor prior that determines no asset gives the `NaN` estimate.** The decision above says that
the named `IsNonFiniteError` of `assert_cross_sectional_factor_moments` fires when no asset is
determined. The function is gone. The prior returns the `NaN` estimate over its scenarios, with the
scenario weights of its factor prior, through
`cross_sectional_no_asset_prior`. A warning keeps the counts of the non-finite factor means and
covariance entries, and the advice about the cumulative warm-ups. A prior that leaves no asset
investable at the latest observation does the same, with its own warning. A factor prior in its
warm-up gives the first case: the window can cover every asset, and the prior still prices none,
as an `EmpiricalPrior` in its warm-up prices none. Every prior gives the `NaN` estimate in such a
window (ADR 0115, amendment of #2559), so a solve fails on it, and its fallback runs, where the old
error stopped `optimise`. The warning is not a `strict_diagnostic`, because a raise under `strict`
would stop the fit that a fallback answers. The `IsNonFiniteError` of
`ready_factor_mask`, for a hole between two ready factors, stays: it names a defect of
the factor prior, not a window that prices no asset.

A window that lies wholly inside the Descriptor warm-up gives the `NaN` estimate too, in the batch
fit and in the fold, with a warning that names each factor with no finite Factor Exposure (#2602).
It replaced the `ArgumentError` that #956 and #2135 named. A direct call of `cross_sectional_warmup`
keeps that error.

## Amendment (2026-12-23, #3040 and #3031)

**Each wrapper passes every question about a gap to its inner estimator.** The section "A composite
forwards the panel" names `PortfolioOptimisersCovariance`. The rule holds for each estimator that
gives the sample to an inner estimator and reads no cell of it: `CorrelationCovariance`,
`GeodesicShrinkageCovariance`, `GraphicalLassoCovariance` and `WindowedCovariance` too. A
`BlockDiagonalCovariance` (ADR 0256) answers for its inner estimator by the same rule. Such a wrapper forwards the panel
methods of `cov`, `cor`, `var` and `std`, and the traits `gap_fill_value`, `reads_active_mask` and
`covers_an_asset`. Before, `var` and `std` of a `WindowedCovariance` took the reduce-and-expand
root. The root reads the whole sample, so a gap before the window removed an asset that `cov` kept.
Each verb of a `CorrelationCovariance` took the root too, so an asset with one gap left the matrix
of a mask-aware inner estimator.

**A window is gap-aware when its inner estimator is.** `gap_fill_value` of a `WindowedCovariance` is
the value of its inner estimator. The window selects observations and reads no cell. So a consumer
of a gapped sample keeps the gaps and gives the active mask, and does not write a zero in each gap.

**`reduces_each_window` selects the series of a wrapper.** A wrapper over a windowed estimator that
is plain is not mask-aware, and its row `t` is still not the fit over the Coverage Universe of the
rows `1` to `t`. So its series refits each row, and only a wrapper over a plain leaf takes the
reduce-and-expand series.

**A wrapper gives its keywords the orientation that it gives the sample.** The masks, the implied
volatilities, a matrix of the codes `groups` and the `mean` have the axes of the sample. A wrapper
that turns the sample, as `PortfolioOptimisersCovariance`, `GeodesicShrinkageCovariance`,
`GraphicalLassoCovariance` and `BlockDiagonalCovariance` do, turns them with
`dims_oriented_keywords`. The matrix method of `cov` of these four names no `dims` in the inner call, so an estimator whose `cov` takes the matrix alone
is a valid inner estimator. `CorrelationCovariance`
gives the sample and `dims` to its inner estimator as they are, and turns nothing.

**A mask that excludes no cell is read as no mask.** The panel of a universe with no gap has a mask
that is `true` at every cell. The masked route gives the same bits for it as the route with no mask,
and costs a pass over the mask at each observation. So each masked fit checks the size of the mask,
and then drops it with `excluding_mask`. A panel with no gap then costs what the matrix costs.

## Amendment (2026-12-24, #3042)

**A reduced fit gets each keyword reduced, and one function does it.** The reduce-and-expand methods
cut the sample to the covered assets. `coverage_keyword_columns` cuts every keyword that has an
asset axis with it: `iv`, `ivpa`, `estimation_mask`, `mean` and `groups`. The roots of the moment
verbs, the panel methods of `ImpliedVolatility` and both forms of the variance series call it, so
the next such keyword has one place. `ImpliedVolatility` cut its own keywords before, and missed
`mean` and `groups`.

**Row `t` of a variance series is the fit of the rows `1` to `t`, in its keywords too.**
`windowed_keywords` cuts the rows of `iv` as it cuts the rows of a mask. The cut pairs rows by position,
so `assert_keyword_rows` refuses a keyword with another number of rows than the returns before any cut,
and `assert_panel_rows` refuses a panel. A Scenario Cap makes the same two checks. A window of `nothing`
cuts nothing, so it checks nothing.
A longer keyword otherwise gives the wrong rows with no message. The Coverage Universe of
the row reads the implied volatilities when the estimator does, and a keyword `active_mask` takes
the place of the mask of the panel. A row whose codes give a part of the estimator no fit is `NaN`.

**A reduced fit passes a panel only to an estimator that reads a Panel Field.** An
`ImpliedVolatility` around a `BlockDiagonalCovariance` that names a `group` gives it the fields of
the covered assets, with masks that exclude no cell. The field then gives the matrix that the same
codes give in `groups`. A `Covariance` or a `GeneralCovariance` around such an estimator passes no
panel, so its fit still raises an `ArgumentError`, which names the keyword `groups`.
Issue #3088 holds the decision that each plain estimator is to pass the cut panel.

**A cut to the scenarios of a prior cuts the keywords too, and a fit over the factors reads none of
them.** A `HighOrderPriorEstimator` over a prior with a Scenario Cap fits its co-moments on the last
rows. `scenario_rows` cuts the returns and the panel, and `scenario_keywords` cuts the masks and `iv`
to the same rows, so a keyword mask gives what a panel gives. The keywords of a prior describe the asset
axis. `HighOrderFactorPriorEstimator` gave them to the co-moments of the factors, and gives them none now,
as `FactorPrior` gives none to its factor prior.

## Amendment (2026-12-24, #3035)

**The available-case covariance normalises a pair by the variances of its shared observations.** The
decision above says that an available-case correlation can exceed one because its cells are centred
on different observation sets. That is not the cause in the full moment, which centres a pair on the
observations of the pair. The cause is the variances. The product of a pair reads the observations
that both assets share, and each variance reads all the observations of its asset. After a late
listing or a holiday, a change of volatility outside the shared observations thus moves the implied
correlation, although the true one did not change. Three assets that rise in line with each other,
with one gap each in two of them, gave the correlations 1.18, 0.77 and 1.31.

[ADR 0181](0181-an-exponentially-weighted-covariance-holds-a-correlation-on-a-holiday.md) met the
same case in the exponentially weighted covariance (#3005), and the maintainer ruled the same
default here on 2026-12-23. The Coverage Policy holds the rule in its field `pair_variance`:

```text
M[i, j] = Σ (x_i - m_i|j) (x_j - m_j|i)        over the shared observations
V[i, j] = Σ (x_i - m_i|j)²                      over the shared observations
ρ[i, j] = M[i, j] / sqrt(V[i, j] V[j, i])
Σ[i, j] = ρ[i, j] sqrt(Σ[i, i] Σ[j, j])         SharedRowVariance(), the default
Σ[i, j] = M[i, j] / (ν[i, j] - c)               OwnRowVariance(), the earlier rule
```

- **The owner is the policy, beside `peel`.** Both are rules for the pairs, and a mean, a variance
  and a higher co-moment read neither. A field of `Covariance` would have no effect under the
  default, `cvg = nothing`.
- **`|ρ| <= 1` on each arm**, because the product and the two squares take one centre: the mean of
  the pair in the full moment, the mean of the asset and then zero in the semi-moment, and the
  weighted mean of the pair under observation weights. An implied correlation above one is now a
  property of `OwnRowVariance()` alone.
- **The diagonal does not move.** It reads all the observations of each asset under both rules. So
  `var`, `std`, `variance_series` and the location of a forecast of a `Covariance` fit under
  `OwnRowVariance()`, which holds less. A composite keeps its rule, because a step on the matrix can
  read the pairs.
- **The fold holds `V` in the coverage counts**, in a `Ref`. While every asset has the same
  observations, `V[i, j]` is `M[i, i]`. The state makes the matrix at the first observation that
  breaks this, from the diagonal of `M`, and the start is exact. A sample with no gap keeps every
  bit and makes no matrix. The batch arm of the full moment stays the fold.
- **A dynamic weight can give a pair weights of its own** (#3075). It can read the values, and it
  resolves on the two assets of a pair, so the weights of an asset can differ from pair to pair, also
  with no gap. The fit compares the resolved weights of the pair with those of the diagonal entry of
  each asset, with no tolerance. Equal weights cover the same observations, and the pair then takes
  the diagonal. Otherwise it takes its own variance. One comparison serves a sample with gaps and one
  with none. A dynamic weight that reads the number of rows alone keeps every bit with no gap.
  `X = [0.5 3; -0.5 -3; 0.2 1; -0.2 -0.5]` under the weights `1 / (1 + Σ x²)` of each row gave the
  correlation 0.8394, and a direct fit of the two assets gives 0.9713.
- **The arms with no fold** take `V` from the block. The semi-moment takes one matrix product more.
  The fit of a pair under weights already holds both variances. Under no weights and under fixed
  weights, each arm skips them where the counts of all the pairs are equal, which is exactly where
  every asset has the same observations.
- **`merge_states`** adds to `V` the square of the term that `M` takes, and refuses two states of two
  rules. A read of `SharedRowVariance()` refuses a state of `OwnRowVariance()`, as in ADR 0181.
- **`min_coverage` and `peel` stay as they are.** A pair with two shared observations passes the
  peel, and its correlation is one in size. `min_coverage` keeps such an asset out.
- **The matrix can still be indefinite**, because three pairs can read three sets of observations.
  The composite repairs it, as before.

A standalone script, `measure.jl` of the design of #3035, gave the table and the errors below it. It
repeats the arithmetic of the two rules with the standard library, and does not load the package.
Each row takes 400 observations of normal returns with one correlation, and 150 draws, or 40 with 30
assets. A volatility changes in the last 150 observations, and a late asset has the last observations alone. Each cell gives
`OwnRowVariance()` and then `SharedRowVariance()`. The first column is the root-mean-square error of
the correlations. The second is the share of the draws with an indefinite matrix, and the third is
the relative size of an eigenvalue clip of the correlation.

| Case | Correlation | Indefinite | Clip |
| --- | --- | --- | --- |
| 2 assets at 0.95, one listed 60 observations ago, constant volatility | 0.090 / 0.013 | 25 % / 0 | 0.010 / 0 |
| the same, volatility times 3 | 0.484 / 0.013 | 100 % / 0 | 0.226 / 0 |
| the same, volatility over 3 | 0.563 / 0.013 | 0 / 0 | 0 / 0 |
| 10 assets at 0.5, three listed 60 observations ago, volatility times 3 | 0.206 / 0.082 | 98 % / 0 | 0.129 / 0 |
| 30 assets at 0.9, holidays 10 % | 0.022 / 0.010 | 58 % / 0 | 0.000 / 0 |
| 30 assets at 0.9, eight listed 40 observations ago | 0.066 / 0.023 | 100 % / 100 % | 0.028 / 0.003 |
| 30 assets at 0.5, eight listed 5 observations ago | 0.321 / 0.296 | 100 % / 100 % | 0.244 / 0.205 |
| 30 assets at 0.5, eight listed 2 observations ago | 0.633 / 0.666 | 100 % / 100 % | 0.381 / 0.395 |

`OwnRowVariance()` stays because it is a trade-off, as in ADR 0181. After a fall of the volatility,
the covariance of a pair with a late asset reads the new observations alone, and the variances still
hold the old ones. With 10 assets, three of them late, and a volatility over 3, the error of the
matrix is 3.705 under `OwnRowVariance()` and 3.803 under the default. With gaps, the default takes
1.5 to 2.1 times the time of the fold in a copy of its loop, and one matrix of `assets²` more.

| Question | Refused | Why |
| --- | --- | --- |
| The repair | Rescale in `cor` alone. | `cov` keeps the wrong pair, `cor` is then not the correlation of `cov`, and a prior reads `cov`. |
| The repair | Clamp the implied correlation to `[-1, 1]`. | It hides the cause, and it keeps the error after a fall of the volatility, where no correlation exceeds one. |
| The state | Refit each pair when the estimate is read. | It needs the observations, so the fold would lose its state. |
| The state | Always hold the matrix. | It costs `assets²` numbers on data with no gap. |
| A dynamic weight | Hold `V` under every one. | It moves the last bits of a sample with no gap, where the weights read the number of rows alone. |
| A dynamic weight | Put the two forms behind a type. | They give one number up to round-off where the weights are equal, and one is wrong where they differ. |
| A pair with two shared observations | Peel it. | It removes an asset that has a covariance, and ADR 0181 reports such a pair. |

## Amendment (2026-12-30, #3090)

**A mask keyword of `nothing` beside a panel states no mask, on both routes.** The amendment of
2026-10-12 lets the keyword `amsk` take the place of the mask of the panel. It did not say what
`amsk = nothing` means. `coverage_mask_source` read it as "not stated" and kept the mask of the
panel. The panel method of a mask-aware estimator put the keywords after the masks of the panel, so
`nothing` removed the mask, and the same call gave two answers by estimator. `stated_mask` now makes
the choice for both routes, for `amsk` and for `emsk`: a matrix takes the place of the mask of the
panel, and `nothing` keeps it. A caller that wants a fit with no mask passes no panel. The
alternative, a keyword of `nothing` that removes the mask on both routes, was refused: a prior passes
the keywords of its caller to each member, so a keyword that holds the default value of the verb
would change the answer.
