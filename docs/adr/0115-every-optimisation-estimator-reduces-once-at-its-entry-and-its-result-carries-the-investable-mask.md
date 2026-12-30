---
status: accepted
---

# Every optimisation estimator reduces once at its entry, and its result carries the Investable Mask

## Context

A Prior Estimator fits on the coverage universe and returns a result on the full asset universe,
in which an asset it could not estimate carries `NaN` in `mu` and on the diagonal of `sigma`. The
JuMP families already reduce to the assets that are investable: `investable_mask` derives the
Investable Mask from the prior result, `investable_reduction` takes a `port_opt_view` of the prior,
the optimiser and the returns data at it, and the keyword constructor of `JuMPOptimisationResult`
expands the solved weights back onto the full universe. The mask rides on the bundle as `imsk`.

Nine sites outside the JuMP families fit a prior and then solve: the three hierarchical
optimisers, the nested clustered optimiser, `InverseVolatility`, `Stacking` and
`SubsetResampling`. None of them derives a mask. Each allocates its weight vector at the full width
and fills it, so a `NaN` on the diagonal reaches the unitary risks of a bisection, the Schur
complement, the inverse volatility, and the distance a clustering is built from. The result is a
silently wrong number, not a refusal.

The oracle reduces in its convex family only. Its hierarchical, nested, naive
and ensemble families derive no mask, its hierarchical base omits the mask from its input cleaner,
and its nested optimiser gives a lone non-investable asset the whole weight of its cluster. It
gives no answer for these nine sites.

Map [#667](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/667) carries the contract
of [#647](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/647) to every layer, and
ticket [#669](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/669) settled where the
reduction and the expansion live for the families the JuMP prelude does not reach.

## Decision

### Every family reduces once at its entry

Every optimisation estimator that fits a prior reduces once, immediately after its prior fit and
before its clustering, its sampling and its inner solves. The whole algorithm below that line runs
on the investable universe. The site writes one line:

```julia
pr = prior(opt.pe, rd; dims = dims)
imsk, pr, opt, rd = investable_reduction(pr, opt, rd)
```

So the distance a hierarchical optimiser clusters on never sees a `NaN`, the cluster count is
chosen on the investable universe, a subset is drawn from the investable universe alone, and no
cluster of the nested optimiser holds a non-investable asset. A meta-optimiser composes two masks:
the one its own prior yields at its entry, and the one each inner head yields inside its own
solve. Both expand, and the cluster slice of the nested optimiser indexes the reduced axis.

### One shared verb, bound to the root

`investable_reduction` keeps its three methods and widens its bound from `JuMPOptimiser` to
`AbstractOptimisationEstimator`, which every head and the JuMP configuration sit under. It moves
beside the `port_opt_view` catch-all in the base file of the optimisation directory, so the files
that load before the JuMP prelude reach it without a back reference. The `nothing` path stays
dispatch, so a universe with nothing to exclude allocates nothing and the complexity gate does
not move.

### The result carries the mask, and its keyword constructor expands

The six result types of these families gain an `imsk` field, bound to `Option{BitVector}` and
`nothing` when every asset was investable: `HierarchicalResult`, which `HierarchicalRiskParity`
and `HierarchicalEqualRiskContribution` share, `SchurComplementHierarchicalRiskParityResult`,
`NaiveOptimisationResult`, `NestedClusteredResult`, `StackingResult` and `SubsetResamplingResult`.

The keyword constructor of each is the one door its `_optimise` exits through, and it expands `w`
through `expand_investable_weights`, which gains methods over a plain vector and a vector of them
beside its JuMP methods. The positional constructor never expands, because every retcode rebuild
goes through it and a second pass would expand twice. This is the JuMP door, transferred.

The result carries the objects of the reduced universe beside the mask: `pr`, `clr`, `wb`, `fees`
and the subset index are the ones the algorithm ran on, as the JuMP bundle carries the reduced
prior and constraints. The reduced prior can no longer yield the mask, which is why the result
must carry it. A reader reads `res.w` on the full universe and `res.imsk` on every result of the
library with one idiom, and the mask is what tells a zero from a refusal.

### A pre-fitted clustering result of the wrong width is refused

A caller can state a fitted clustering result instead of an estimator. `clusterise` returns it
unchanged and the hierarchical view does not slice it, so under the mask its leaf order would
index a reduced returns matrix. One shared check after `clusterise` compares the result's width to
the reduced universe and throws `DimensionMismatch`, the type the `Clusters` constructor and
`expand_investable_weights` already throw. The same check closes the hazard that a subset or a
nested view of a hierarchical head carried before the mask existed. A fixed clustering under a
changing universe is stated as an estimator.

### No asset investable throws `IsEmptyError`

`investable_mask` throws it where the mask is derived, so every family has the refusal for free.

### The two prior-free naive heads reduce to the Coverage Universe

`EqualWeighted` and `RandomWeighted` fit no prior, so no Prior Result yields a mask for them. Each
derives its mask from the Coverage Universe of its window instead, through the one verb the priors
use, weights the reduced universe, and carries the mask as `imsk`, so its keyword constructor
expands the weights as every other result's does. A stale finite price during an inactive spell
weights nothing. Ticket [#674](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/674)
decided it, in
[ADR 0120](0120-a-fold-scores-on-the-investable-mask-a-prior-free-head-and-pre-selection-reduce-to-the-coverage-universe-and-a-failed-candidate-loses-the-search.md),
once ADR 0117 had settled the rule with no threshold. Every result of the library carries `imsk`.

### A per-asset field of an estimator is declared, never inferred

The reduction slices the **sample**. An estimator whose own fields are one entry per asset of the
full universe therefore meets a narrower sample than its configuration describes, and the seam
cannot tell which field that is: the identity methods
`port_opt_view(::StatsBase.CovarianceEstimator, …)` and
`port_opt_view(::AbstractExpectedReturnsEstimator, …)` are right for almost every estimator and
silently wrong for one that carries an asset axis.

So the estimator declares the axis and the seam executes the declaration. There are two ways to
write it, and the field's bound picks which:

- An `@vprop` tag, for a field that is **always** on the asset axis. `@propagatable` emits
    `port_opt_view(x.field, i, args...)` for it, and `nothing_scalar_array_view` slices a vector,
    carries a scalar through and recurses into a child. `EquilibriumExpectedReturns`'s `w` and
    `ImpliedVolatility` take this route.
- A `port_opt_view` method on the **parameterisation** whose field is, for a field whose bound is
    a union of shapes of which only some are on the asset axis. `CustomValueExpectedReturns`'s
    `val` is the worked example: it is a scalar, a per-asset vector, or a callable, and only the
    vector is one entry per asset. A tag would slice all three, and a callable has no slice.

A field on the **observation** axis is not this question. `ObsWeights` carries `@wprop` and
`obs_weights_view` is its verb, so `MedianExpectedReturns` and `DistanceCovariance` keep the
identity.

Neither is a partial-fit state. `cache`, bound to `Option{<:AbstractPartialFitState}`, holds arrays
that are one entry per asset, and slicing them would change no answer: no consumer reads the cache,
which is the exemption [ADR 0106](0106-a-partial-fit-state-is-the-one-result-an-estimator-holds.md)
grants. `mean`, `var` and `cov` rebuild from the sample they are handed. The five exponentially
weighted and regime-adjusted estimators keep the identity for that reason.

`test_08l_moment_verb_census.jl` holds the tripwire. It walks the concrete leaves of the three
moment families, names those that take an identity method, and reds the build when one is not
accounted for — so a leaf added with a per-asset field must either declare its axis or state why
it has none. Closed polarity, as ADR 0037's rules have it.

## Considered options

| Question | Refused | Why |
| --- | --- | --- |
| Where the reduction happens | The hierarchical and naive families reduce, and the meta families rely on the inner heads, which is the oracle's shape. | The outer prior still feeds `NaN` into the fees and the outer bounds, the nested distance is poisoned, and a subset can draw only dead assets. |
| Where the reduction happens | Cluster the full universe, then drop the non-investable leaves. | The distance needs finite columns, so it hangs on the moment decision, and a pruned dendrogram has no defined branch order. |
| The verb | Three lines and a condition per site. | Nine copies of one idiom, nine conditions the complexity gate counts, and nine places that drift. |
| The exit | The `_optimise` body expands one line before the constructor. | Nine sites can each forget the line. |
| The exit | `finalise_weight_bounds` takes the mask and expands. | It fuses the bound check and the universe expansion in one verb, and the two meta finalisers must thread the mask through. |
| A per-asset field of an estimator | Infer the asset axis at the seam, by reflecting over field types. | A `VecNum` field may be per-asset, per-observation or neither, so the type cannot say; and the repository prefers a per-type method to reflection. |
| A per-asset field of an estimator | Leave the `DimensionMismatch` that `CustomValueExpectedReturns` threw: loud, not wrong. | The rule's second half is that a layer which CAN state a correct answer must do so, and this one can — the slice is `view(val, i)`. |
| A partial-fit `cache` | Slice it too, for symmetry with `SimpleExpectedReturns`. | No consumer reads it, so the slice changes no answer and adds a method per state type. |
| A pre-fitted clustering result | Slice it with a `port_opt_view`. | The matrices slice, but dropping a leaf from the dendrogram changes the merges, the branch order and `k`, so the result is no longer the caller's clustering. |
| The prior-free naive heads | No mask, and the caller reduces through pre-selection; or an optional prior slot for the mask alone. | Two results with no mask, so a reader has two idioms, and a bare equal-weighted benchmark over a point-in-time panel weights a dead asset; or a prior fit that no weight reads. |

## Consequences

- The build tickets [#675](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/675) and
  [#676](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/676) follow this rule. The
  oracle of every test is the same optimisation with the non-investable asset removed by hand.
- The `field_dict` text for `imsk` stops naming the bundle, because six result types now carry
  the field.
- The base file of the optimisation directory grows by the verb, so its size baseline rises.
- The subset index on a `SubsetResamplingResult` is in reduced positions when a mask was applied,
  as its `pr` and `wb` are.
- `CustomValueExpectedReturns{<:VecNum}` gains a `port_opt_view` method, so a caller may state one
  expected return per asset of the full universe and let the reduction align it. The scalar and the
  callable shapes are unchanged.
- `test_08l_moment_verb_census.jl` gains the asset-axis tripwire and its allowlist of the eight
  leaves that take an identity method, each with the reason it carries no asset axis.

## Amendment (2026-12-04, #2559)

**No asset investable throws `NoInvestableAssetError`.** The decision above says that
`investable_mask` throws `IsEmptyError`. It now throws `NoInvestableAssetError`, a
`PortfolioOptimisersError` of its own, with the same message. The refusal of a window with no asset
in its Coverage Universe keeps `IsEmptyError`.

A window can cover every asset, and the prior can still price none. A window of one row gives a
covariance with no finite entry (#2551), and a window in the warm-up of a moment estimator gives
`NaN` at every asset. The refusal then carried no mark of its cause, so a solve could not tell it
from the `IsEmptyError` of a bad argument. With its own type, `covered_solve` returns an
`OptimisationFailure` on it, as on the refusal of a window that covers no asset (ADR 0117 and
ADR 0120, amendments of #2503), and the fallback chain runs. An online reader answers it through
`covered_window_fit`. A direct call of `investable_mask` still raises.

A prior never raises the error (#2587, option B, ruled on 2026-12-04). A prior over a window that
it covers and whose assets it cannot price gives the `NaN` estimate, as an `EmpiricalPrior` in its
warm-up does since #2551, and a composite prior over such an inner prior gives it too. Only a
consumer that needs an asset raises: `investable_mask`, and the reader masks of a fit. The refusal
of a window that covers no asset is a different case, and it stays (ADR 0117, amendment of #2503).

- A `FactorPrior` and a `FactorBlackLittermanPrior` read `prices_no_asset` of their factor prior
  before the regression. When it is true, they return `factor_no_asset_prior`: the `NaN` estimate
  over the returns, with the scenario weights of the factor prior and no factor block. A factor
  prior in its warm-up gives this case, and so does a window of one row (#2597), where a
  regression with an intercept has no fit. No view applies to such a factor prior.
- A composite that reduces to the Investable Mask of its inner prior reads `prices_no_asset` before
  the reduction. When it is true, no view applies, and the composite returns the inner estimate
  through `forward_prior`. The Black-Litterman prior, the Bayesian Black-Litterman prior, the
  entropy pooling priors and the `HighOrderFactorPriorEstimator` do this. The last two read the
  estimate before they check for a regression, because a `NaN` estimate carries none.
- An `AugmentedBlackLittermanPrior` does it for its asset prior. When its factor prior alone prices
  no factor, the cross-covariance of the joint prior has no finite entry, so the result is `NaN` at
  every entry of `mu` and `sigma`.
- A Cross-Sectional Factor Prior whose factor prior determines no asset, or that leaves no asset
  investable at the latest observation, returns `no_asset_prior` over its scenarios, with no
  factor block. A warning names the cause, because the error of `investable_mask` does not (ADR
  0117, amendment of #2587). A window that leaves fewer than two factor returns after the
  Descriptor warm-up and the exposure lag gives the same estimate over the rows of the window,
  in the batch fit and in the call with no data of the carry fold (#2601). A window that lies
  wholly inside the Descriptor warm-up gives it too, with a warning that names each factor with
  no finite Factor Exposure (#2602). A direct call of `cross_sectional_warmup` keeps the
  `ArgumentError` that #956 and #2135 named. A Spanned Shrinkage of the Bodnar-Okhrin-Parolya
  form whose effective sample size is not above the rank of the factor covariance gives it, with
  the cause of the rule, read by `calibration_rows_message` before the calibration (#2604).
- An `EmpiricalPrior` whose mean or covariance estimator needs more observations than the window
  holds returns `no_asset_prior` with a warning that names the cause (#2604). The robust scatters
  `MCDCovariance`, `TylerCovariance`, `SCovariance` and `MMCovariance`, a `RobustExpectedReturns`
  over one of them, the Bodnar-Okhrin-Parolya form of `ShrunkExpectedReturns`,
  `RankOneCovariance`, `DistanceCovariance` and an `ImpliedVolatility` with
  `ImpliedVolatilityRegression` have such a limit. `fit_rows_message` states it: an estimator with
  a limit answers for itself, and every other moment estimator answers for its fields, so a
  wrapper needs no method. The start `RobustStartS` of an `SCovariance` is an algorithm, not an
  estimator, and it fits its estimator on the window, so it takes a method that walks its fields
  (#2627). The limit counts the assets of the Coverage Universe, as the fit does.
  The batch fit and the read of the fold read the same rows, so they agree. A direct call of each
  estimator keeps its named error, built from the same message.
- A `HighOrderPriorEstimator` and a `HighOrderFactorPriorEstimator` read `fit_rows_message` over
  their cokurtosis and coskewness estimators, whose mean estimator `me` fits the window, before
  the co-moments (#2613). Each reads the rows that its fit reads: the rows that the scenario
  probabilities weigh, the factor returns for a factor prior, and the investable returns for the
  mean of the residuals under `rsd`. A cause gives the `NaN` estimate of the low order block with
  no co-moment, with a warning. A co-moment over such a mean has no fold, because
  `partial_fit!` refuses a co-moment over a mean other than the sample mean.
  A co-moment whose mean estimator gives no finite value, as a shrunk mean over a covariance
  that is not finite does, has no finite entry, and no row limit states it. Each prior reads
  `comoment_no_asset_message` after the fit of its co-moments and gives the same estimate
  (#2646). The kernels of the cokurtosis and of the negative spectral coskewness return such a
  tensor as it is, as the composite covariance returns a covariance of one row (#2551).
- A `CrossSectionalFactorPrior` with `th > 0` reads `fit_rows_message` of its `ce` over the rows
  that `ce` reads, the standardised idiosyncratic returns of `cross_sectional_correlation_rows`,
  before the scatter (#2608). A cause gives the `NaN` estimate through
  `cross_sectional_no_asset_prior`, in the batch fit and in the call with no data of the carry
  fold. A robust scatter can still raise over these residuals when they are not in general
  position, which a row limit cannot state; the docstring of `ce` says so.
- A `LowDimensionEnsemblePrior` over fewer than three rows returns `no_asset_prior`, because two
  regression pairs are the fewest whose regressor covariance exists.
- The read of a folded prior keeps its arm for the error. A prior that a user writes can still
  raise it, and the read then states `no_asset_prior`, so the online solve fails as the batch
  solve does.

Before this, the repair of a lift raised a LAPACK `ArgumentError` that named no cause, and the
regression over one row raised its own `ArgumentError`. So `optimise` raised, and no fallback ran.
A direct call of `regression` over one row still raises, as a direct fit of a moment verb refuses a
window that it cannot use.

Rejected for the factor priors: a lift that skips its repair over factor moments with no finite
variance, and a Black-Litterman update that skips its master equations over them. Each kernel
then carries a guard for a case that the prior already knows, and the regression over one row
still raised. Rejected for #2597: `covered_solve` reads the `ArgumentError` of the regression as a
failure. A generic error type also marks a defect, so the solve would hide it.

Rejected: option A, in which a composite that reduces raised `NoInvestableAssetError` and the
other priors gave the `NaN` estimate. A solve fell back under both, but a raise from a prior stops
every consumer that fits a prior outside a solve. The research of #2587 measured 865 cells, and
101 differ. Under A, a `Pipeline` whose prior step reduces raised, because the step fits the prior
outside the solve, and an `OpinionPoolingPrior` with one opinion in its warm-up raised, although
its other opinion priced every asset. Under B each such cell falls back or answers. A
`NestedClustered` with one cluster of `NaN` assets answers the same under both.

Rejected for #2604: the prior catches the `DomainError` of a moment estimator. A generic error type
also marks a defect, as for #2597. Rejected: a new error type for a short window, which the prior
catches. A direct call then loses its named `DomainError`. Rejected: one method of
`fit_rows_message` for each wrapper. About fifteen wrappers hold a moment estimator, and a new one
misses its method with no error. The walk of the fields reaches each of them. A windowed wrapper
takes one method, because it cuts the rows: it reads the limit of its inner estimator over the
rows of its window, with the panel and the active mask cut to them, as its fit does (#2613). The
first form read the whole window, and a window that the wrapper cut below the limit raised.

Rejected for now: one structural check in place of the guard in each composite (option C, #2596).
A new composite can forget the guard, and a later change makes the check part of the shape of a
composite.
