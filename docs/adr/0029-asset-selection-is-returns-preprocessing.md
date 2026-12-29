---
status: accepted
---

# Asset selection is a returns-preprocessing subfamily whose universe is fitted state

## Context

Callers want to narrow the asset universe from the data before a prior or an optimiser sees
it: drop constant columns, keep the best or worst *k* assets by some risk measure, prune
highly correlated assets. These are decoupled concerns that should compose with everything
else the way estimators already do.

Three facts shaped the design more than any preference.

**The seam already existed and was empty.** `AbstractReturnsPreprocessingEstimator` and
`AbstractReturnsPreprocessingResult` were declared in `03_Preprocessing.jl` with *no
concrete subtypes*. The pipeline already routed them (`run_step`, `pipe_reads`,
`pipe_writes`) and `predict` already replayed them (`apply_fitted_step`). A returns-level
selector therefore needs **zero new pipeline code** to be steppable, cross-validatable, and
tunable.

**The risk-measure family already answers "score one asset".** `supports_precomputed_returns`
(ADR 0018) declares whether a measure's functor accepts a bare return series; scoring asset
`i` is exactly `r(X[:, i])`. `bigger_is_better` already gives `:best`/`:worst` a
precise, orientation-aware meaning, and is already used that way when ranking
cross-validation predictions.

**The pre-filtering free functions were staging, not API.** `find_complete_indices` and
`find_uncorrelated_indices` were exported but called from nowhere in `src/`;
`select_k_extremes` was an unimplemented stub. They were written to be integrated.

## Decisions

1. **Asset selection is a returns-preprocessing subfamily, not a new stage.**
   `AbstractAssetSelector <: AbstractReturnsPreprocessingEstimator`. One shared
   `AssetSelectorResult` carries the fitted universe `nx`; one shared `fit_preprocessing`
   and one shared `apply_preprocessing` serve the family. A concrete selector implements a
   single method, `select_assets(sel, rd) -> BitVector`.

2. **Selectors restrict columns only.** Observation filtering stays at the price level
   (`MissingDataFilter.row_thr`). A fitted selector cannot coherently decide *which rows* of
   an unseen window to drop, and doing so would break the weights/returns alignment
   `assert_universe_aligned` enforces. This is why `find_complete_indices`'s `dims = 2`
   (complete-row) mode has no estimator form.

3. **`apply_preprocessing` is strict and order-preserving.** The surviving columns are
   emitted in *fitted* order, because `assert_universe_aligned` compares `rd.nx == train.nx`
   elementwise. A fitted asset absent from the window throws rather than silently shrinking
   the universe.

4. **Scoring reuses the risk-measure family; no new score taxonomy.**
   `ScoreSelector(; score::AbstractBaseRiskMeasure, rule::AbstractSelectionRule)`. The
   constructor rejects a `score` whose `supports_precomputed_returns` is false. The cost is
   real and accepted: `Variance` is a `WeightsInput` measure, so zero-variance filtering
   must be spelled `SCM()`. The rejection message says so, and `ZeroVarianceFilter` is an
   alias that spells it for the caller.

5. **Rules split literal from ordinal.** `ThresholdRule(; lo, hi)` is an absolute band and
   ignores `bigger_is_better` — a trait-aware "keep the better ones" would invert a
   zero-variance filter, whose whole point is to drop the *low*-variance assets.
   `RankRule(; best, worst, action)` and `QuantileRule(; best, worst, action)` consult
   `bigger_is_better` and take **counts (or fractions) from each end**, not positions. Counts
   from each end make "drop the worst 5" expressible without knowing `n`, and make both tails
   selectable at once; positions would not. `RankRule` and `QuantileRule` are separate types
   because `best = 1` (one asset) and `best = 1.0` (the whole universe) must not differ only
   by a literal's type.

6. **Counts saturate; empty selections throw.** `best = 50` on a 30-asset window keeps all
   30 rather than erroring, so a hyperparameter search over `best` is not killed by its
   largest point. Every other degenerate case fails closed: an unscoreable measure, a rule
   that selects nothing, a non-finite score, an empty keep-set, a fitted name missing at
   apply time.

7. **Ties are excluded, not split — "if we cannot tell them apart, trust neither".**
   `find_uncorrelated_indices` already removed *both* assets of an exactly-tied correlated
   pair; that stance is adopted library-wide rather than reverted. A tied block straddling a
   rank cut is dropped entirely, so `RankRule(; best = 20)` may return fewer than 20 assets,
   and a window of identical scores selects nothing (and therefore throws). The alternative —
   breaking ties by column index — would make the result depend on column order, which is not
   a property of the data.

8. **The free functions become the estimators' unexported internals.** `select_k_extremes`
   is deleted (it becomes `ScoreSelector` + `RankRule`). `find_complete_indices` and
   `find_uncorrelated_indices` lose their exports and keep their implementations, wrapped by
   `CompleteAssetSelector` and `RedundancySelector` respectively. This is a breaking change
   to the exported surface; neither name was reachable from any other part of the library.

9. **Redundancy is one selector with a pluggable grouping algorithm.**
   `RedundancySelector(; alg, score)`. The seam is `redundancy_keep(alg, rd, scores, bib) ->
   BitVector`, a *keep-mask* rather than a partition, because greedy pairwise pruning drops one
   asset at a time and may keep two members of the same correlated blob — which
   partition-then-argbest cannot express. `groups_argbest` is a helper the two partitioning
   algorithms share, not the seam.

   `PairwiseCorrelation` delegates to the existing `find_uncorrelated_indices`, which grows an
   optional `scores` keyword (higher means "drop me"); absent it, today's mean-|ρ| survivor rule
   is unchanged, so the existing behaviour and its test are preserved verbatim.
   `CorrelationComponents` reads the same correlations *transitively* and gives a different,
   stronger answer: a chain `A ~ B ~ C` with `A ⊥ C` is one blob keeping one survivor, where
   greedy keeps both `A` and `C`. Greedy is the default because it honours the literal promise
   the threshold makes. `ClusterGroups` has no fallback survivor rule, so `requires_score`
   is true for it and the constructor rejects a `nothing` score.

10. **Concrete selectors live in `src/23_AssetSelection.jl`; the seam stays in
    `src/03_Preprocessing.jl`.** The seam depends on nothing but `ReturnsResult`. The
    concretes need covariance estimators (include #75), clustering (#116), and risk measures
    (#149), and the library's `@concrete struct` idiom evaluates its inner constructor's type
    annotations at definition time — so they physically cannot sit beside `MissingDataFilter`
    and `Imputer` at include #3. Nothing forces them to precede `22_Pipeline/`, since
    `run_step` dispatches on the abstract type. This is the exception to ADR 0028's post-M6
    amendment, which placed preprocessing in `03_Preprocessing.jl`.

## Alternatives considered

**A `port_opt_view`-free `subselect_assets` helper.** Unnecessary: `returns_result_view` —
now `port_opt_view(rd, i)` after ADR 0010's amendment — already sub-selects `nx`, `X`, `nb`,
`B`, `iv`, and `ivpa` correctly.

**Standalone estimators per filter.** `ZeroVarianceFilter` is a special case of
`ScoreSelector`, and the correlation and cluster filters share "partition, then keep the
survivor". Separate types would re-encode the score-and-rank logic three times.

**A new `AbstractAssetScore` taxonomy.** `RiskMeasureScore(rm)` would be a pure wrapper
carrying no information, and the risk-measure family already spans variance, semi-variance,
VaR, CVaR, drawdowns, and mean return.

**Groups as the shared seam for redundancy.** Pairwise-greedy pruning cannot be expressed as
partition-then-argbest: it drops one asset at a time and may keep two members of the same
connected component. The seam is the *keep-set*; "partition into groups, keep the argbest of
each" is a helper two of the three redundancy algorithms happen to use.

## Consequences

- `Pipeline` needed a companion fix (ADR 0028 amendment): a step that rewrites `:returns`
  after a prior/phylogeny/uncertainty/constraint step leaves that slot asset-misdimensioned.
  Selectors made that latent hazard reachable, so construction now rejects it.
- `RankRule(; best = k)` returning fewer than `k` assets is documented behaviour, not a bug.
- New concepts `Asset Selector`, `Selection Rule`, and the trust-neither tie policy are in
  `GLOSSARY.md`.
- `PairwiseCorrelation` and `CorrelationComponents` give *different answers on the same input*
  by design. The docstrings state the chaining difference at the call site rather than burying
  it, because a caller who sets `t = 0.95` expecting a pairwise guarantee would read
  component semantics as a bug.
- `find_complete_indices` and `find_uncorrelated_indices` are no longer exported.
- Worked example at `examples/1_foundations/03_Asset_Selection.jl`, which demonstrates the
  greedy/transitive divergence on the real SP500 slice rather than on a contrived matrix.
- `absolute_drawdown_vec` and `relative_drawdown_vec` seeded their running peak by mutating
  the caller's vector (`pushfirst!` / compute / `popfirst!`). Scoring an asset column
  surfaced it: a view cannot be resized. They now carry the peak in a scalar, so they read
  `x` and never write it, and any `AbstractVector` works. Fixed as a prerequisite rather
  than worked around in `asset_scores`.

## Amendment (2026-09-25)

`find_complete_indices` is deleted. Decision 8 kept it as the internal of
`CompleteAssetSelector`, but the Coverage Universe (ADR 0120) replaced that use: the shared
`fit_preprocessing` reduces the training window before it calls `select_assets`, and
`CompleteAssetSelector` returns all trues on the reduced window. After that change no method
under `src/` or `ext/` called the function, and its rule no longer matched the selector's. It
read `missing` and `NaN` alone, so it counted a column with an `Inf` entry as complete, while
the Coverage Universe drops that column and a column that the Asset Panel marks inactive.

Decision 2 still holds. Its reason is restated: `assert_universe_aligned` compares the asset
names and reads no row, so a row drop does not break it. A selector drops columns only
because observation filtering is a price-level policy, which `MissingDataFilter` owns.

`find_uncorrelated_indices` is unchanged. `RedundancySelector` still calls it, through its
`PairwiseCorrelation` algorithm.

## Amendment (2026-11-02)

Decision 4 is amended by [ADR 0225](0225-an-asset-scorer-scores-the-assets-from-the-whole-returns-data-and-each-fold-scores-its-own-coverage-universe.md).
A risk measure stays a valid `score` with no wrapper, and it is the in-sample case. Both selectors
also take an `AbstractAssetScorer`, a new family for the scores that a risk measure on one column
cannot state: a risk measure aggregated over the test windows of a scheme, and the weight that an
optimiser gives each asset over the splits of a scheme. The second score reads the whole
cross-section of each fold, so it cannot be a risk measure.

## Amendment (2026-11-02): a non-finite score is outside every rule (#1933)

Decision 6 is amended for a non-finite score that reaches a rule. A non-finite score is outside
both tails and outside every band, under each `action`. A selection rule returns `false` at it,
and so does each redundancy algorithm. An asset with no score then leaves the selection, and the
run does not stop. This also fails closed: an unscored asset never survives. A selector with no
finite score keeps no asset, and `fit_preprocessing` throws `IsEmptyError` as before.

Before this amendment the rules read a `NaN` through `isless` and `>`. `tail_mask` put the `NaN`
at the cut end, and the mask came back empty. `tail_action_mask` with `action = :drop` kept a
`NaN` that was in neither tail. `QuantileRule` counted a `NaN` in the size of the universe.
`groups_argbest` kept no asset of a group whose first member had a `NaN`. `find_uncorrelated_indices`
removed both assets of a pair with one `NaN`. Each of these now ranks, counts and compares only
the finite scores. `find_uncorrelated_indices` removes an asset with a non-finite score in
`scores` before its greedy pass, so the partner of that asset survives their pair. The default
drop score, the summary of a column of the correlation matrix, does not take this step. A `ce`
that returns the correlation with a constant column as `NaN` makes every summary `NaN`, and that
`NaN` does not mark an asset with no score. Before R30 of #1817 the step read the summary too,
so one constant column removed every asset.

`asset_scores` on a risk measure keeps its `DomainError` on a non-finite score. A non-finite value
from a live column is a defect of the measure, for example `ThirdCentralMoment(; ve =
SimpleVariance())` on a constant series, and an exception names it. A `NaN` that reaches a rule
comes from a scorer that cannot score an asset, for example a fold scheme that never offered it.
The two routes disagree on purpose. The interfaces of `AbstractSelectionRule` and
`AbstractRedundancyAlgorithm` state the rule for a rule or an algorithm that a user adds: its
keep-mask is `false` at every non-finite score.

## Amendment (2026-11-10): one ordinal rule, and the wrapper states the reading (#2013)

Decision 5 is amended. `QuantileRule` is gone, and `RankRule` takes a fraction as well as a
count. Each of `best` and `worst` holds a `CountOf`, a `FractionOf` or `nothing`.

The decision kept two types because `best = 1` (one asset) and `best = 1.0` (the whole universe)
must not differ only by the type of a literal. That reason still holds, and #2013 meets it in a
different way. The shared pair `CountOf` and `FractionOf` of `src/01_Base/18_CountFraction.jl`
states the reading in the type of the wrapper, and not in the type of the number. A search grid
promotes `[1, 0.5]` to `[1.0, 0.5]`, and the wrapper keeps its type in every container. So one
rule can hold both readings without the trap, and it can take a count from one end and a
fraction from the other, which the two rules could not state.

A plain number stays a shorthand, through `count_or_fraction`. An `Integer` is a count and any
other real number is a fraction. A plain `1.0` is refused, because a grid promotes the count `1`
to it, and `FractionOf(1)` states the whole universe. A count is at least one, so a tail of zero
is refused, and `nothing` states a tail that takes no asset. The rounding of a fraction does not
change: `round(Int, f * n, RoundNearestTiesUp)` over the `n` finite scores, in the new reader
`rule_tail_count`. Counts still saturate, as Decision 6 states.

## Amendment (2026-12-23): the fraction holds its rounding mode, and the owner holds none (#3018)

`FractionOf` has a second field, `rounding`, a `RoundingMode` or `nothing`. `nothing` is the
default, and it means the direction of the reader. `RankRule`, `MultipleRandomised` and
`SubsetResampling` lose the `rounding` field that #2876 gave them. No other value of these three
read it: a count is a whole number, and an estimator or a function that computes a size returns a
whole number and rounds by its own mode.

The other form puts a `rounding` field on each struct that holds a fraction. It needs a field, a
keyword and a forward at eleven more owners, and one mode then rounds every fraction of the owner.
The field on the fraction needs one reader, `fraction_count`, beside the Core Bound, and each fraction has its own mode. So
`best` can round up and `worst` down, one cap of a vector can differ from the next, and a search
grid can hold one fraction under two modes. The mode also sits beside the number that it rounds, and
a reader that needs no whole number does not read it.

The rule for the whole library: a fraction of a set holds its mode, and a struct that rounds a
number that it computes owns a `rounding` field. `ActiveAssetsUncertaintyAlgorithm` keeps its field,
because an odd `CountOf` states a half number of long and short pairs and a count holds no mode. A
mode that the fraction states wins over that field. `HopCount` keeps its field, because it rounds a
quantile of the separations and not a fraction of a set.

A fraction with no mode gives the count that it gave before at every reader on a set with a member.
A floor of a Cross-Sectional Factor Prior now asks for one member of an empty set, where it asked for
none, so a pair with no shared row is not fitted. The Core Bound `mincore`
is the one site where `nothing` is not a mode: it is a strict bound, and a stated mode gives the
rounded fraction in its place.

## Amendment (2026-12-29): a threshold rule includes its bounds (#3221)

Decision 5 states `ThresholdRule(; lo, hi)` as a band with open ends. The fields are now `lb` and `ub`,
the names of a pair of bounds everywhere else in the library, and the rule keeps a score that is equal to
a bound. The largest value that a mandate admits is then the bound itself, as in a weight bound, and
`lb == ub` is a legal band of one value.

`ZeroVarianceFilter(; tol)` stays strict, because its use is to drop an asset whose variance is zero, and
`tol = 0` states that. It passes the smallest float above `tol` as its
`lb`, for a `tol` of any real type.
