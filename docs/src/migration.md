```@meta
Description = "Every break or disruptive change between releases of PortfolioOptimisers.jl and what to write instead, one section per version."
```

# [Migration guide](@id migration)

This page lists every change that can break code written against an earlier release, or that changes a behaviour in a way that can disrupt you, and what to do instead. A bug fix that only corrects a result has no section here, and the release notes of its version say so. Each version that has a change of this kind has its own section. Read the section for the version you upgrade from, and every section after it.

## From v0.30 to v0.31

v0.31 is a large release. The changes fall into seven groups, and most code needs at most the first three.

 1. [Names that were removed](@ref migration-0-31-removed), and what replaces each.
 2. [Loading prices](@ref migration-0-31-prices). `prices_to_returns` now converts prices and nothing else. Joining, filling and filtering are separate steps.
 3. [Asset features](@ref migration-0-31-features). An asset panel, one object that holds every feature of every asset, replaces the feature matrix `Z`.
 4. [Fees](@ref migration-0-31-fees). The fixed fees are charged once per holding period, and `calc_fees` returns a pair.
 5. [Renamed keywords and changed defaults](@ref migration-0-31-renames).
 6. [Calls that now raise](@ref migration-0-31-raises) an error where they used to return a value.
 7. [Results that move](@ref migration-0-31-numbers). These are the configurations whose numbers differ from v0.30, and the reason for each.

Two more sections cover [code that extends the library](@ref migration-0-31-extending) with its own estimators, and [links into the documentation](@ref migration-0-31-docs).

v0.31 supports Julia 1.11, 1.12 and 1.13.

### [Names that were removed](@id migration-0-31-removed)

| Removed | Write instead |
| --- | --- |
| `Imputer`, `ImputerResult`, and the `Impute` extension | `PriceGapFill(; fill = CarriedPrice())` on prices, or `MissingDataFilter` to drop rather than fill. See [Loading prices](@ref migration-0-31-prices). |
| `FeaturePrior` | Nothing wraps the prior any more. Put the features on the returns as an asset panel, and select them on the distance. See [Asset features](@ref migration-0-31-features). |
| `RegressionFeatures` | `FeatureDistance(; ape = RegressionPanel())` |
| `PhylogenyFeatures` | `FeatureDistance(; ape = PhylogenyPanel(; pl, alg))` |
| `AssetSetsFeatures`, `asset_sets_features`, `asset_sets_feature_names`, `resolve_feature_value` | `panel_input(sets, key)` builds the input of one panel field from a `UniverseSets` key, and `asset_panel(inputs)` builds the panel. |
| `Scale` | A graded classification is a `TensorPanelInput` with its own `labels`. |
| `MuEllipsoidalUncertaintySet`, `SigmaEllipsoidalUncertaintySet` | `MuUncertaintySetClass`, `SigmaUncertaintySetClass`. These are the same tags, renamed because they now also class the norm-ball sets. |
| The `nz` and `Z` keywords of `prices_to_returns`, `ReturnsResult` and `PricesResult`, and the `Z` field of `LowOrderPrior` | The `pnl` keyword, an `AssetPanel`. |
| The `z_src` keyword of `JuMPOptimiser`, `HierarchicalOptimiser`, `NestedClustered` and every optimiser that took it | Gone. Features reach a distance through the panel on the returns, or through `FeatureDistance(; ape)`. |
| The `zkey` keyword and field of `UniverseSets` | Gone. A classification enters through `panel_input`. |
| `feature_matrix(ze, pr, X, F, sets)` | `feature_matrix(pnl)` and `feature_matrix(pnl, sel)` stack an asset panel, and `feature_labels` names the columns. |
| `calc_fees(w, p, …)`, `calc_asset_fees(w, p, …)` and the other fee methods that take prices | The finite allocation charges its fees inside its own model, on the shares it buys. Read them from `DiscreteAllocationResult.fees` or `GreedyAllocationResult.fees`. |

### [Loading prices](@id migration-0-31-prices)

`prices_to_returns` used to do five jobs with one keyword list: join the factor and benchmark tables onto the assets, collapse to a lower frequency, impute or delete gaps, apply a function, and compute returns. It now computes returns, and each of the other jobs is a named step you compose. The keywords that remain are `ret_method` and `padding`, plus a new `gap_return_alg`.

In v0.30:

```julia
rd = prices_to_returns(X, F; B = B, iv = iv, ivpa = ivpa,
                       join_method = :outer, collapse_args = (week, last),
                       missing_col_percent = 0.9, missing_row_percent = 0.9,
                       impute_method = Impute.Interpolate(), map_func = f)
```

In v0.31:

```julia
pr = price_ingestion(PriceIngestion(; join_method = :outer, collapse_args = (week, last)), X;
                     F = F, B = B, iv = iv, ivpa = ivpa)
#! Keep one of the next two lines: the first drops the assets and rows with too many gaps, the second fills the gaps.
mdf = fit_preprocessing(MissingDataFilter(; col_thr = 0.9, row_thr = 0.9), pr)
mdf = fit_preprocessing(PriceGapFill(; fill = CarriedPrice()), pr)
rd = prices_to_returns(apply_preprocessing(mdf, pr))
```

The one-line form `prices_to_returns(X; kwargs...)` still works. It ingests the prices with the default `PriceIngestion()` and passes `kwargs` to the conversion. The factor, benchmark and implied-volatility tables now go through `price_ingestion`.

These are the changes to the conversion, and what each one does to a result.

- **Gaps are no longer deleted.** An asset that lists late, delists, or is suspended stays in the table, with `NaN` where it had no price. The `ReturnsResult` holds an `AssetPanel` whose two masks say which assets are in the universe at each date, and which of them can be estimated. Every optimiser reads those masks, fits on the assets it can trade, and gives the other assets a weight of exactly zero. So a walk-forward over such a table runs each fold on the assets listed in that fold. v0.30 either dropped the asset from the whole run, or held it after it delisted. On a table with no gaps, nothing changes.
- **The join is `:left` by default**, where it was `:outer`. A factor or benchmark table with more dates than the assets no longer adds dates to the observations. The ingestion pads it onto the asset dates and reports the padding. Pass `PriceIngestion(; join_method = :outer)` for the old dates.
- **`missing_row_percent = nothing`** has no counterpart. It kept the columns whose count of missing rows equalled the most common count. `MissingDataFilter(; col_thr = 0.0)` states the condition that it approximated.
- **`map_func`** has no counterpart. Apply the function to the `TimeArray` before the ingestion.
- **`nan_to_missing`** is gone, because the ingestion writes every missing price as `NaN`.
- **A price of `Inf`** raises an error at the ingestion. In v0.30 it reached the conversion and gave a `-100 %` return.
- **A column name that two tables share**, or that a table shares with the timestamp column, raises an error. v0.30 matched such columns by position.

If you build a `PricesResult` or a `ReturnsResult` by hand, the `pnl` keyword replaces the `nz` and `Z` keywords. `PricesResult` also gains `span`, a Boolean matrix that says which assets are listed at each observation, and the conversion reads it.

### [Asset features](@id migration-0-31-features)

In v0.30 a feature reached a clustering optimiser as a matrix `Z` and its labels `nz`, stored on the returns. The `z_src` keyword of the optimiser chose between the data and a `FeaturePrior` that made the features. One object replaces all of that. The asset panel is stored on the returns as `rd.pnl`, and it holds each feature as a named field. A field is numeric, categorical, or a tensor with its own labels.

In v0.30:

```julia
rd  = prices_to_returns(X; nz = ["nx_sector"], Z = Z)
pe  = FeaturePrior(; pe = EmpiricalPrior(), ze = AssetSetsFeatures(; vals = ["nx_sector"]),
                   sets = sets)
opt = HierarchicalOptimiser(; pe = pe, cle = ClustersEstimator(; de = FeatureDistance()),
                            z_src = :prior)
```

In v0.31:

```julia
rd  = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts,
                    pnl = asset_panel([panel_input(sets, "nx_sector")]))
opt = HierarchicalOptimiser(; pe = EmpiricalPrior(),
                            cle = ClustersEstimator(; de = FeatureDistance(; sel = ["sector"])))
```

The name of a field built from `UniverseSets` is the key without its prefix, so `"nx_sector"` becomes `"sector"`. A numeric feature that you hold as a vector or a matrix is a `NumericPanelInput(; name, vals)`. A graded classification with its own column labels is a `TensorPanelInput(; name, vals, axis, labels)`.

- `FeatureDistance()` with no `sel` stacks every field of the panel. `sel` takes field names, `name => [levels]`, `name => level` or `name => :observed`. It no longer takes an integer column index, so `sel = [3]` becomes the name of the column.
- The `ape` keyword replaces the two feature producers. `FeatureDistance(; ape = RegressionPanel())` clusters on the factor loadings of the prior's regression. `FeatureDistance(; ape = PhylogenyPanel(; pl, alg))` clusters on a phylogeny that `PhylogenyPanel` builds when the distance is computed.
- A blank in a feature is `missing`, `nothing` or `NaN`. The field's fill policy fills it, so no blank reaches the code that reads the panel. The policies are `NoPanelFill`, `ConstantPanelFill`, `ForwardPanelFill` and `BackwardPanelFill`. The fill policy of a categorical field must name a level. `CategoricalPanelInput(; alg = ForwardPanelFill())` without a value raises an error. The table of [calls that now raise](@ref migration-0-31-raises) gives the v0.30 behaviour.
- `feature_matrix(pnl)` stacks a panel, and `feature_labels(pnl)` names its columns. The labels are also a selector, so `feature_matrix(pnl, feature_labels(pnl))` builds the same matrix again.

### [Fees](@id migration-0-31-fees)

v0.31 changes when each fee is charged. The proportional fees `l` and `s` and the turnover fee `tn` are charged on every observation. The fixed fees `fl` and `fs` are charged once for the holding period. v0.30 charged the fixed fees on every observation and the turnover fee once, so a fold of `T` rows paid a fixed fee `T` times. **Any backtest with a fixed fee reports a different net return.**

- `calc_fees(w, fees)` is now `calc_fees(w, T, fees)`, and it returns the pair `(periodic, one_off)`. The one number that a caller used to read is `calc_total_fees(w, T, fees)`, the cost of the whole holding period. `calc_total_asset_fees` gives the same cost per asset. On one observation, `calc_total_fees(w, 1, fees)` gives the old sum when `fees.fa` is `nothing`.
- `Fees(; fa = AmortisedFees())` spreads the one-off charge over the period instead. `FirstObservationFees()` and `nothing` charge it on the first observation. A cross-validation scheme's own `fa` overrides the fee's `fa` on each fold's return series.
- `Fees` and `FeesEstimator` gain `lq` and `flq`, a proportional and a fixed charge on the position of an asset that leaves the universe during a fold. Each one is a `Turnover` stated over the full universe. A walk-forward over a delisting reports a return that is lower by the liquidation charge of each exit.
- The finite allocations, `DiscreteAllocation` and `GreedyAllocation`, price their fees on the shares they buy, inside their own models. The `calc_fees(w, p, …)` methods that took prices are deleted, and the `fees` field of the result holds the charge.

### [Renamed keywords and changed defaults](@id migration-0-31-renames)

| Where | v0.30 | v0.31 |
| --- | --- | --- |
| `UniverseSets` | `fkey`, `ufkey` | `tfkey`, `utfkey` (time-series factors). `cfkey`, `ucfkey` (cross-sectional factors) and `nikey` (assets that left the universe) are new. The default key strings are unchanged, so a `dict` built for v0.30 still resolves. |
| `ConditionalValueatRiskRange` and every other `…Range` measure | `beta = 0.05` regardless of `alpha` | `beta = alpha`. A call that states `alpha` and not `beta` now gets a symmetric range. State both to keep the old measure. |
| `RelativisticValueatRiskRange` | `kappa_b = 0.3` | `kappa_b = kappa_a`, likewise. |
| `RegimeAdjustedExpWeightedVariance` | `regime_lohi_mult = (0.7, 1.6)`, but the clamp never ran | `regime_lohi_mult = nothing`. An estimator built with the defaults returns the same variance. A caller who set the bounds now gets the clamp they asked for, and a different variance. |
| `RegimeAdjustedExpWeightedVariance` | A covariance estimator | A variance estimator, with `std`. You can still pass it to every `ve` keyword. A call of `cov` or `cor` on it throws a `MethodError`, and `RegimeAdjustedExpWeightedCovariance` is the covariance form. |
| `PriceIngestion` (was `prices_to_returns`) | `join_method = :outer` | `join_method = :left` |
| `ResourceLimits` | No such keyword | `max_ep_grid = 10_000` caps the `K` of a grid entropy-pooling view. A larger `K` raises an error at construction. |
| Printing | A field holding `nothing` printed as `w ┴ nothing` | The field is hidden. `PortfolioOptimisers.set_show_nothing_fields!(true)` restores it. |
| `PredictionReturnsResult` | `iv`, `ivpa` documented as "investment vehicle" | Documented as implied volatility. The fields did not change. |

### [Calls that now raise](@id migration-0-31-raises)

In v0.30 each of these calls returned a value that did not follow the configuration. In v0.31 each call raises an error that names the cause and, where one exists, the fix, or it does what the table says.

| Call | v0.30 | v0.31 |
| --- | --- | --- |
| A moment estimator (`cov`, `mean`, …) on a sample that contains `NaN` | Some estimators passed the `NaN` into the result, some raised an error from inside LAPACK, and `GerberIQCovariance` spread it into the other assets | An `IsNonFiniteError` that gives the count and the first position of the non-finite entries. Use an estimator of the exponentially weighted family (`ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance`), which handles a masked sample. You can also put a `CoveragePolicy` on the estimator, or let the prior fit on the assets that have a price at every row of the window, which is the default. |
| A bound vector shorter than the universe on `WeightBounds` | Assets past the end were unbounded | `DimensionMismatch` |
| `WeightBounds(; lb = Inf)` or `(; ub = -Inf)` | The infinite bound became the free bound of its side, so the tightest bound became the loosest | The bound keeps the value you give it. |
| `risk_budget_constraints` with a vector for the `:rkb` target | Accepted | `MethodError`. The target takes a scalar. |
| `JuMPOptimiser` with an empty `l2`, `lp` or `lpc` vector | Silent no-op | `ArgumentError` |
| `ShrunkExpectedReturns` on a degenerate sample | `NaN`, or a wrong-signed coefficient | `DomainError` |
| `SmythBrobyCovariance` with a negative severity exponent | Accepted | `DomainError` |
| A dimension-reduction regression whose `maxoutdim` equals the factor count | A bare LAPACK error from inside the fit | `DomainError` naming `maxoutdim` and the factor count |
| A Black-Litterman view set in which no name resolves, under `strict = false` | `FieldError` | An `IsNothingError` that names the universe and the `strict` keyword |
| An entropy-pooling covariance or correlation view that names an unknown asset, under `strict = false` | Raised an error whose message named an empty equation | The view drops the row and reports it, as the linear views already did |
| `CategoricalPanelInput(; alg = ForwardPanelFill())` | Made up a level `"0.0"` | `ArgumentError`. Name the level. |
| A walk-forward with `test_size = 0` | Ran forever | `ArgumentError` |
| A hyperparameter search key on a Pipeline that does not start with `steps` | Silently matched nothing | `ArgumentError` |
| A calibration rule that reads the sample length under a dynamic observation weight | `MethodError` | `ObservationWeightsError` |
| A price of `Inf`, or a column name that two price tables share | A `-100 %` return for the price, and a match by position for the name | `DomainError` for the price, and `ArgumentError` for the name |
| A `predict` on a fold that still holds an asset with a missing return | The `NaN` propagated | The weight of that asset goes to cash for that row, and the fold warns once. `strict = true` on the scheme makes it an `ArgumentError`. |

### [Results that move](@id migration-0-31-numbers)

A result from v0.30 is **approximate** where a correction moved a number, and **wrong** where the old answer did not follow the configuration. Recompute any of the following.

These results were wrong in v0.30:

- `AugmentedBlackLittermanPrior` in any configuration, because the prior added the regression intercept twice. `FactorBlackLittermanPrior` and `AugmentedBlackLittermanPrior` with a non-zero `rf` are approximate.
- An entropy-pooling value-at-risk view whose coefficient is not one selected the wrong tail. A view with a target of `0` was dropped with no warning. `OptimEntropyPooling` ignored a `sc1` other than the default.
- `WeightBounds` with an infinite scalar bound, or a vector bound shorter than the universe (now an error, see the table above).
- A weighted pipeline holding `ImpliedVolatilityRegression` computed the realised volatility unweighted.
- A hyperparameter search over `"opti[1].opt.l2"`. The penalty never entered the model, and the search reported success.
- The effective-asset norm ceiling at any `p != 2`. The ceiling was weaker than asked.
- `distance_wei`, the private shortest-path function of DBHT, returned a wrong edge count for each path in `B`, its second output. DBHT uses only the path lengths, and this defect moved no cluster. Three more DBHT defects moved clusters on a tie and on a repeated call.
- A `KFold` run through the Pipeline passed the weights of the previous fold to the next fold, where a run of the optimiser alone did not. `FeesEstimator.tn` passed the turnover through unchanged, so every fold charged the turnover fee against old reference weights.
- `MultipleRandomised` with a seed draws different subsets, because it now draws from the assets listed in each window.

These results were approximate in v0.30:

- A moment estimator with observation weights (`SimpleVariance`, `Covariance`, `Coskewness`, `Cokurtosis`) now weights its centre as well as its spread.
- A co-movement matrix of the Gerber or Smyth-Broby kind has a diagonal of ones, and a return of exactly zero at a zero band edge is neutral rather than a crossing.
- `GerberIQCovariance` under `Gerber2` now reads the bound for each pair.
- The library widens a histogram edge by one ulp rather than by `eps`. So mutual information, and every caller of `calc_hist_data` on standardised data, prices or levels, moves in the last digits.
- `cor` on an implied-volatility estimator, `collapse_features` with `MedianCollapse` over a narrow element type, and the output element type of `pre_order` with a custom traversal strategy.
- A weighted `RelativisticValueatRisk`, its range, and the two relativistic drawdown measures.
- A `Fees` resolved from a `FeesEstimator` carrying a non-default `kwargs`.
- An upper-bound `GridRelativisticValueatRiskView`.
- An `EntropyPoolingPrior` over a `FactorPrior` with a `StepwiseRegression`. The nested prior now fits first, so it selects the same factors as the `FactorPrior` alone.
- Every backtest with a fixed fee, a turnover fee, or a delisting. See [Fees](@ref migration-0-31-fees).
- A walk-forward search (`GridSearchCrossValidation`, `RandomisedSearchCrossValidation`) over an optimiser with a `TimeDependent` schedule, or with a `Turnover`, tracking or fee term that reads the previous weights. The search now scores each candidate with one run of its folds in order, and no longer fits each fold on its own.
- A walk-forward in which a fold failed and a later fold read the previous weights. The later fold now reads the last solved fold's weights instead of raising an error.

These results keep their numbers, but their meaning changed:

- The `Max` and log-sum-exp scalarisers put an upper bound on `model[:risk]`, so `model[:risk]` is not the aggregate. Read the exact value with `expected_risk`.
- The order-`p` effective number of assets behind an `lpc` ceiling is `(sum_i |w_i|^p)^(1/(1 - p))`, where v0.30 used `1 / sum_i |w_i|^p`. To ask for at least `m` such assets, set `val = m^(1/p - 1)`, not `m^(-1/p)`.
- `res.fb` on an optimisation result holds the fallbacks that failed before the answer, as `(estimator, result)` pairs. In v0.30 it was always `nothing`.
- Every optimisation result has `imsk`, the assets it was allowed to trade. On a table with no gaps it is all `true`.

### [If you extend the library](@id migration-0-31-extending)

- **A prior estimator's method on a returns matrix takes the asset panel as its third positional argument.** The signature is `prior(pe, X, F = nothing, pnl = nothing; kwargs...)`. When you pass a `ReturnsResult`, the library calls this method with all three arguments. A method that takes only two arguments raises a `MethodError`. Give it a third argument, even one it ignores.
- **An uncertainty-set estimator for which `reads_prior_result` returns `true`** receives an `rd` keyword, which it can ignore.
- **`LowOrderPrior.rr`** now takes an `AbstractLoadingsRegressionResult`. A regression result that is an `AbstractRegressionResult` but not a loadings result raises a `MethodError` when you store it there.
- **`Regression`** gains a fourth field, `esigma`, the idiosyncratic variances, when the regression is fitted with `rsd = true`. Code that constructs or compares it by position must handle the extra field.
- **`SubsetResamplingResult`, `NestedClusteredResult` and `StackingResult`** have `imsk` before `fb`. Keyword construction is unaffected.
- **Weight bounds** are validated against the stated asset count with `DimensionMismatch`, so a constraint generator outside the library that relied on truncation now raises an error.

### [Links into the documentation](@id migration-0-31-docs)

The API pages follow the new source layout, and each source file has a public page under `public_api/` and a private page under `private_api/`. The build writes no page under `api/`, and a bookmark into `api/24_Plotting`, `api/25_Aliases`, `api/19_RiskMeasures` or `api/20_Optimisation` on the `stable` site finds no page. The public pages are now `public_api/22_Plotting`, `public_api/23_Aliases`, and the directories `public_api/16_RiskMeasures` and `public_api/17_Optimisation`. Find a page from the [API introduction](@ref) rather than by its number.

## From v0.31 to v0.32

v0.32 adds the online portfolio selection family. It also removes `OnlineStep`, the `ff` keyword, the `ddof` keyword of `LInfNorm`, the `dims` keyword of every call on a `ReturnsResult` or a prior result, and some unexported functions. It gives the naive optimisers a `fees` field and adds fields to some results. The rank statistics give a tie its mean rank. Some calls that ran in v0.31 now raise an error, some calls that raised now answer, and the results in [Results that move](@ref migration-0-32-numbers) change.

### [Names that were removed](@id migration-0-32-removed)

| Removed | Write instead |
| --- | --- |
| `OnlineStep`, and the `ff` keyword of `IndexWalkForward` and `DateWalkForward` | The online step is a scheme wrapped in `Online`, and each scheme has its own constructor. `OnlineIndexWalkForward(train_size, test_size; …)` and `OnlineDateWalkForward(train_size, test_size; …)` take every keyword of the plain scheme except `expand_train`, which an online run sets. `IndexWalkForward(60, 1; ff = OnlineStep())` becomes `OnlineIndexWalkForward(60, 1)`. An `Online(cv)` that you write by hand on a scheme raises an error that names the three constructors. |
| The derived `expand_train`, which was `nothing` on the two walk-forwards | `expand_train` is a plain `Bool` keyword again, `false` by default, as in v0.30. |
| `fold_fit`, `cv_online_info`, `cv_resume_info` (unexported) | Nothing replaces them. The fold loop reads the type of the scheme to decide whether it steps online. |
| The `ddof` keyword and field of `LInfNorm` | `LInfNorm()`. The largest single-period difference carries no degrees of freedom, so the norm is not scaled. `LInfNorm(; ddof = 1)` raises a `MethodError`. |
| The `dims` keyword of `optimise` on every optimiser, of `prior`, `ucs`, `mu_ucs` and `sigma_ucs` on a `ReturnsResult`, and of `clusterise`, `phylogeny_matrix`, `phylogeny_constraints`, `centrality_vector`, `average_centrality`, `asset_phylogeny`, `centrality_constraints`, `plot_dendrogram` and `plot_clusters` on a prior result | Nothing. A `ReturnsResult` and a prior result hold the observations along the rows, so `dims = 1` is the one correct value. These calls ignore a `dims` that you pass. A method that takes a matrix keeps `dims`. |
| `find_complete_indices` (unexported) | `CompleteAssetSelector` keeps the assets with no gap, and `MissingDataFilter` drops rows and columns. The function counted a column with an `Inf` as complete. |
| `assert_returns_result_dims` (unexported) | Nothing replaces it, because no call takes `dims` on a `ReturnsResult`. |
| `has_X`, `get_X`, `has_Xap1`, `get_Xap1`, `has_ddap1`, `get_ddap1`, `has_dd`, `get_dd` and `set_asset_neg_returns_plus_one!` (unexported) | Keep the value that the builder of the entry returns. For the negated returns, pass `-X` to `set_asset_returns_plus_one!` under a prefix of your own. No code in the library called these functions. |

### [Renamed keywords and changed defaults](@id migration-0-32-renames)

- **The naive optimisers charge fees.** `EqualWeighted`, `InverseVolatility`, `RandomWeighted` and `PreviousWeights` take `fees`, and `NaiveOptimisationResult` stores it. The keyword constructor does not change. The positional constructor of `NaiveOptimisationResult` takes `fees` as its third argument, `NaiveOptimisationResult(pr, wb, fees, retcode, w, imsk, fb)`.
- **`PerformanceSummaryResult`** has four more fields, `excess_ret`, `tracking_error`, `information_ratio` and `turnover`, so its positional constructor takes sixteen arguments. `performance_summary` takes a `benchmark` and fills the first three. Without a benchmark they are `NaN`, and `turnover` is `nothing` unless the result holds the path of the weights.
- **`plot_performance_summary`** is one method over an array, an `OptimisationResult` or a prediction result, with `benchmark` as a keyword. v0.31 had six methods with different numbers of arguments. Every call written against v0.31 still works.
- **The `opt` argument of the risk-measure builders** is a `RiskConstraintOwner`, which is a JuMP optimiser or a `ProgrammeAllocationSet`. Every method keeps its argument list, and a method that you added under the old type bound still dispatches.
- **`LpNorm` defaults to `ddof = 1`**, where v0.31 used `0`. So `LpNorm(; p = 2)` equals `L2Norm()`. At `T = 252` the factor of `LpNorm()` is `251^(1/3)`, not `252^(1/3)`. State `ddof = 0` to keep the v0.31 error. `L1Norm` gains a `ddof` keyword whose default `0` keeps the v0.31 factor `T`.
- **`GridEntropicValueatRiskView` and `GridRelativisticValueatRiskView`** take `M = 1`, where v0.31 used `10`. `M` now multiplies the smallest constant that releases each row, so it must be at least `1`.
- **An upper bound over several assets on an EVaR or RLVaR view**, and an equality below the prior value, take the sequential formulation when `alg = nothing`. v0.31 sent them to the grid, which holds one asset, so the view raised an `ArgumentError`. A group lower bound stays conic.
- **`plot_histogram(…; reference = true)`** draws the pdf of the Normal fitted to the returns, and `reference = false` draws no curve. v0.31 drew a kernel density under the label "Normal" for `true`, and the Normal for `false`.
- **`plot_factor_risk_contribution`** names its last bar "Off-factor", where v0.31 named it "Constant". The factor names apply only when they count the columns of the loadings. Otherwise the bars are numbered.
- **`plot_performance_summary`** draws four more bars: the excess return, the tracking error, the information ratio and the turnover.
- **The rank statistics give a tie its mean rank.** `forecast_evaluation`, `exposure_ic`, `exposure_ic_summary`, `idio_vol_ic` and `idio_vol_residual_dependence` take `ties = :average` by default, and `forecast_ic`, `forecast_factor_correlation` and the `:rank` book of `forecast_portfolio` read the `ties` of the evaluation. v0.31 ranked a tie by the order of the assets, so a constant forecast scored a Spearman coefficient of `1` or `-1`. State `ties = :ordinal` to keep the v0.31 numbers.
- **`covariance_forecast_compare`** caps its default `lags` at the number of steps less one. So a run with fewer steps than the horizon no longer refuses its own default.
- **A finite allocation below a unit budget** splits the cash by the new collateral algorithm, `ProceedsCollateral` by default. See [Results that move](@ref migration-0-32-numbers).
- **The keyword `N` of the plots that keep the largest assets** counts the effective number of assets from the shares of the magnitudes. So the count no longer changes when you scale the weights.

### [Calls that now raise](@id migration-0-32-raises)

In v0.31 each of these calls returned a value that did not follow the configuration, or raised an error that did not name the cause. In v0.32 each call raises an error that names the cause.

| Call | v0.31 | v0.32 |
| --- | --- | --- |
| `cross_val_predict` on `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution` or `SchurComplementHierarchicalRiskParity` whose `opt.pe` is a prior result | Every fold used the prior of the full sample, so each fold read its own test rows. Under `KFold` all five folds gave the same weights. | `ArgumentError`. Give an estimator, such as `EmpiricalPrior()`, so each fold fits its own prior. |
| `search_cross_validation` on an optimiser whose prior is a prior result, or a grid that writes one | The search scored every candidate on the prior of the full sample | `ArgumentError`, before any candidate is scored |
| A `TimeDependent` schedule whose entries or `default` hold a prior result, in the fold loop | Accepted, and every fold read the full-sample prior | `ArgumentError`. A callable schedule still runs. |
| A walk-forward on a `Frontier` sweep with a term that reads the previous weights, such as `Turnover(; w)` | Ran, and charged every fold against the stated `w`, because no one portfolio of the sweep is the previous one | `ArgumentError`. A `fixed = true` turnover still runs. |
| `GridEntropicValueatRiskView(; M)` or `GridRelativisticValueatRiskView(; M)` with `M < 1` | Accepted | `DomainError` |
| `ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance` or `RegimeAdjustedExpWeightedCovariance` with a `decay` outside `(0, 1)` | `decay > 1` was accepted, and the estimate could be negative. On one example, `decay = 1.5` gave the variances `-1.5e12` and `-1.24e12`. `decay = 1` raised `InexactError: Int64(Inf)`, and a negative `decay` raised a `DomainError` of `log2` that did not name `decay`. | `DomainError` that names `decay` |
| `Fees` with a `tn`, `lq` or `flq` whose `val` is not finite | Accepted. `Inf` gave a model with an infinite coefficient and `NaN` weights. | `DomainError` that names the field |
| `GridSearchCrossValidation` or `RandomisedSearchCrossValidation` with an empty vector of values, such as `"opt.l1" => Float64[]` | The search fitted nothing, and it raised an error that said that every candidate failed | `IsEmptyError` that names the key, before the search builds the grid |
| `AssetPanel` whose fields derive one column name of the feature matrix twice, such as `"beta=size"` beside a tensor field `beta` with the label `size` | `panel_feature_matrix` gave the name twice | `ArgumentError` that names the column and both fields |
| `ReturnsResult(; X, nb)` with no `B` | Accepted | `IsNothingError` that names `nb` and `B` |
| `UncertaintySetVariance` with a `sigma` that is not square | Accepted, and a box set ran | `DimensionMismatch`, as `Variance` gives |
| `DistributionallyRobustConditionalValueatRisk(; w)` with a negative or non-finite weight | Accepted | `DomainError` |
| `prior(CrossSectionalFactorPrior(…), rd)` whose regression fits an intercept | Accepted. `mu`, `sigma` and the scenarios dropped the share of the intercept. | `ArgumentError` that names the remedy |
| `cross_sectional_factor_sets` with a factor label that starts with a key prefix of the universe, or that equals its `nikey` | A label such as `"ni"` became an axis. Other labels gave an unrelated `DimensionMismatch` or `KeyError`. | `ArgumentError` that names the label |
| `IntegerPhylogeny` in the `frc_ple` of `FactorRiskContribution` when the asset bounds are `nothing` or not finite | The phylogeny had no effect | `ArgumentError`. With finite bounds the phylogeny now binds the factor weights, and it needs a MIP solver. |
| `ResidualInflation` with no `dof` on a hand-built `Regression` that records no `edof` | The radius took a count of degrees of freedom from the type of the block | `IsNothingError` |
| `MissingDataFilter` applied to a window that lacks a fitted asset | The filter dropped the asset with no error | `ArgumentError` |
| `merge_states` of two returns buffers with different caps | Merged to the smaller cap | `ArgumentError` |
| `PriceIngestion(; join_method)` with `:right` or a misspelt symbol | Accepted. `:right` let a covariate set the clock. | `ArgumentError` |
| `panel_dataframe` on a panel whose field name or asset name equals a column that the table writes, such as `"asset"` or `"observation"` | The table replaced the column with no error | `ArgumentError` that names the column |
| A `Pipeline` with a capped `Online` prior two levels down, such as `opt.pe.pe`, after a `PriceGapFill` step | Ran, although the same prior one level down raised an error | `ArgumentError` |
| `partial_fit!` on a `Pipeline` whose `Online` step no warm-up resolved | The step dropped the wrapper and its cap. `Online(EmpiricalPrior(); max_history = 30)` folded 80 rows. | `ArgumentError` |
| `plot_rolling_drawdowns` with a window longer than the series | Drew an empty plot | `DomainError` |
| `RollingLogReturn`, `Reversal`, `RollingMax` or `MaxReturn` on returns that hold an infinite value | Accepted. `RollingLogReturn` gave `NaN` in every later window, also in a window that does not hold the infinite return, and `RollingMax` gave `Inf`. | `DomainError` that names the observation and the asset |
| `EWResidualVolatility(; beta_half_life = Inf)` | `DomainError` that named `half_life` | `DomainError` that names `beta_half_life` |
| `factor_family_basis` when the dropped member of a family has a zero benchmark-weighted exposure | `DivideError` on `Rational` data, and on floating-point data an `IsNonFiniteError` that did not name the member | `IsNonFiniteError` that names the member, the family and the observation |
| `PredictionReturnsResult(; iv)` with no `X` | `MethodError` | `IsNothingError` that names `X` and `iv` |

### [Calls that now answer](@id migration-0-32-answers)

| Call | v0.31 | v0.32 |
| --- | --- | --- |
| A library estimator that holds a bare `StatsBase` covariance estimator, such as `Covariance(; ce = SimpleCovariance())`, inside a prior or an optimiser | `MethodError`, because the bare estimator refused the library's keywords and the asset panel | Runs. A working path keeps its numbers. |
| `ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance` or one of the two regime-adjusted forms on a transposed sample with an asset panel, `dims = 2` | `DimensionMismatch` | The same answer as `dims = 1` |
| An upper bound over several assets on an EVaR or RLVaR view, with `alg = nothing` | `ArgumentError` | The sequential formulation meets the view. |
| An upper-bound grid EVaR view at half the prior value | On a 100-row example, a `DomainError` on the posterior weights | The posterior meets the bound to `1e-10`. |
| `optimise(opt, rd; dims = 2)` on `EqualWeighted`, `RandomWeighted` or a hierarchical optimiser, and `plot_dendrogram` or `plot_clusters` on a prior result with `dims = 2` | `ConflictingArgumentError`, `DimensionMismatch` or `BoundsError` | The call ignores `dims`, and it gives the answer of `dims = 1`. |
| Integer returns in `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity`, `InverseVolatility`, `EqualWeighted`, `RandomWeighted`, `PreviousWeights`, the three exponentially weighted moment estimators, `RegimeAdjustedExpWeightedVariance`, `RegimeAdjustedExpWeightedCovariance`, `phylogeny_features`, `factor_model_summary`, the exposure, regression and idiosyncratic diagnostics, `CrossSectionalFactorPrior`, `factor_family_basis` and `OrthogonalUncertaintySet`. In `descriptor`: the rolling Descriptors, such as `RollingLogReturn` and `RollingMax`, `EWMean` and the named Descriptors that it builds, such as `EWMomentum`, `EWMarketBeta` with `agg_obs > 1`, and `EWMacroSensitivity`, also with an integer `ref` | `InexactError`, or `MethodError` for `eps(::Type{Int64})` | The answer of the `Float64` copy of the data. `Float32` data stays `Float32`. |
| An optimiser whose fallback `fb` is a precomputed result, such as `fb = optimise(EqualWeighted(), rd)`, when the first solve fails | `MethodError` | The fallback returns that result. A failed precomputed result ends the chain. |
| `MonotonicSchurComplement` on a bracket narrower than about `0.18 * tol` | The search did not iterate. It warned that it did not converge, or it raised under `strict = true`. | The search stops when the bracket is at most `tol` wide. |
| `feature_matrix(…, rows)` with a `Bool` mask | `DimensionMismatch` | The stack holds the rows where the mask is `true`. |
| The compact covariance uncertainty set on a singular covariance | `PosDefException` | Runs, as `Variance` does |
| `mean(StandardDeviationExpectedReturns(SimpleCovariance()), X)`, the same for `VarianceExpectedReturns`, and either one inside `EmpiricalPrior(; me = …)` | `MethodError` | Runs |
| `covariance_forecast_evaluation` of a `PortfolioOptimisersCovariance` or `CorrelationCovariance` that holds a `StatsBase` estimator | `MethodError` | Runs |
| `covariance_forecast_summary` on a one-step evaluation, or on a step with a `NaN` standardised return | `ArgumentError` about quantiles in the presence of `NaN` | The bias columns are `NaN`. |
| `FactorRiskContribution` with an estimator in `frc_ple`, when `optimise` receives a keyword that the optimiser does not read | `MethodError` | Runs |
| `FactorRiskContribution` with a vector `frc_ple` | The model solved, then a `TypeError` stopped the result | Runs, and `frc_plr` holds the vector |
| An `sgcarde` whose column count equals the row count of `sgmtx` when the row count does not, or on an optimiser where an asset is not investable | `DimensionMismatch` | Runs. An asset that departed removes a column of `sgmtx`, not a sub-group. |
| A vector `sglt` or `sgst` with no `card` or `gcard` | `MethodError` | Runs |
| `NearestQuantilePrediction`, `sort_by_measure`, `quantile_by_measure`, `expected_risk(r, ppred)` or `rolling_window_measure(r, ppred, window)` on a `PopulationPredictionResult` of single-fold `PredictionResult`s | `FieldError` or `MethodError` | Runs. Each member takes its own method. |
| `train_test_split` or `TrainTestSplit` with a `Rational` fraction, such as `train_size = 1 // 5` | `MethodError` | Runs |
| `MissingDataFilter` with a vector `ivpa` and no `iv`, when the filter drops a column | `DimensionMismatch` | Runs |
| `merge_states` of the empty sample buffer that an `Online` wrapper seeds with a folded buffer, and `port_opt_view` of an empty buffer | `DimensionMismatch` or `BoundsError` | A copy of the folded buffer, and a view |
| `price_ingestion` on a table of `Union{Missing, Rational{Int}}` that holds no `missing` | `DomainError` | Runs |
| A `price_ingestion` collapse whose timestamp function makes new timestamps, on a time-varying panel | `ArgumentError` | Runs |
| `linear_constraints` with a group that sheds every member while the other side is not empty | `BoundsError` | Runs |
| `predict` of a `Frontier` optimisation on a `ReturnsResult` with `iv` and no `ivpa`, and `PredictionReturnsResult` with one `iv` vector for each member and no `ivpa` | `MethodError` | Runs. The `iv` of each member is `iv * (abs.(w) / sum(abs, w))`. |
| `CrossSectionalFactorPrior(; neutralise)` with a `Symbol` target, such as `"size" => :value` | The constructor accepted it, and the fit raised a `MethodError` | The answer of the `String` target |
| `plot_factor_mu`, `plot_factor_sigma`, `plot_factor_forecast_correlation` and `plot_factor_forecast_volatilities` on a `HighOrderPrior` over a `FactorPrior` | `FieldError` | Runs |
| `plot_composition` of a prediction with a masked fold, `plot_dendrogram` and `plot_clusters` on a prior with gaps, `plot_measures` on a `PredictionResult`, and `plot_asset_cumulative_returns(…; N = 0.5)` | An error. A masked fold gave a `BoundsError`, a prior with gaps an `IsNonFiniteError`, and a fractional `N` a `TypeError`. | Runs |

### [Results that move](@id migration-0-32-numbers)

These results were wrong in v0.31:

- An `LInfNorm` tracking error divided the largest difference by `T - ddof`. With 252 rows, `err = 2e-2` let one day differ by `5.04`, so the bound did not bind. The error is now the largest difference, and `err` is the bound on one period.
- `MonotonicSchurComplement` returned the weights of a `gamma` other than the one it reported. The difference reached `8e-6` in a weight. The bisection also returned the weights of a midpoint that it rejected.
- `SchurComplementHierarchicalRiskParity` dropped its fee. The result had no `fees` field, so `calc_net_returns` gave the gross return, and a fold charged no forced exit. The result now carries the fee.
- After `factory`, the skewness term of a `VarianceSkewKurtosis` had scale `1` and no floor, so `expected_risk` of the stored measure did not match the model. The weights did not move.
- `IntegerConditionalValueatRiskView` did not reach the posterior of least divergence. On a 60-row example, the divergence falls from `0.0189` to `0.0175` for an upper bound, and from `0.0858` to `0.0415` for an equality. The view now warns when its window of `sbar` losses binds.
- An `IterativeWeightFinaliser` that stalled or diverged reported success with weights that broke the bounds. It now returns the Euclidean projection of its input. A bound set that cannot hold the budget now fails, so the fallback chain runs.
- A walk-forward that charged a turnover fee on a naive optimiser priced the fee against the reference weights `w` of its `Turnover` on every fold, never against the weights that the fold held. Buy-and-hold paid the most, and a constant rebalanced portfolio paid nothing. The fee is now charged against the previous weights that the fold loop passes on. The first fold's fee is the trade from those reference weights.
- `optimise(opt, rd; dims = 2)` on `MeanRisk`, `InverseVolatility` or another optimiser that fits a prior fitted the prior on the transpose, and gave one weight per observation. `prior(pe, rd; dims = 2)` and the clustering calls on a prior result also read the transpose. Now `dims` has no effect.
- Under `MaximumRatio`, the squared L2 penalty of `RSOCRiskExpr`, `SquaredSOCRiskExpr` and `QuadRiskExpr` scaled as `k^2 ‖w‖^2`, so its strength moved with `ohf`. The weights moved by `0.25` between `ohf` and `10 ohf`. The penalty is now `k ‖w‖^2`, of degree one, as every other penalty is.
- With a fee, a moment risk measure whose target is per asset centred the net returns on the gross mean, so each deviation carried the mean fee. A target is per asset when you state a `mu` vector, or when `factory` fills the prior mean. The target now subtracts the mean fee of each period, in the model and in the functor. This covers the low- and high-order moments, `Kurtosis`, `MedianAbsoluteDeviation`, the third central moment and the skewness.
- `LowOrderMoment(; w, alg = SecondMoment())`, `HighOrderMoment` with a standardised algorithm and `Skewness(; w)` did not pass `w` to their variance estimator. So the functor ignored the weights in the variance. On one example it gave `2.7574`, and the optimiser gave `2.9726`.
- `expected_risk` of a `RiskTrackingRiskMeasure` with `IndependentVariableTracking` and a fee charged the fee of `w - wb`, which is zero at `wb`, while the model charged the fee of `w`. With `Fees(; l = 0.002)` and a CVaR at `w = wb`, the functor gave about `0` and the model `0.002`. The functor now reads the series of the model. The weights do not move.
- A `SemiDefinitePhylogeny` dropped its penalty `p tr(W)` when any variance was in the model. It now drops the penalty only when the objective minimises that variance: `MinimumRisk`, `MaximumUtility` with `l > 0`, and the return form of `MaximumRatio`. A variance ceiling, `MaximumReturn`, `MaximumUtility` with `l = 0` and the risk form of `MaximumRatio` keep the penalty, so their weights move. The same rule now holds for a `SemiDefinitePhylogeny` in the `frc_ple` of `FactorRiskContribution`, which v0.31 always penalised.
- A `RiskTrackingRiskMeasure` with `DependentVariableTracking` of a semidefinite `Variance`, and a dependent `RiskTrackingError`, built the tracking variance on a second lifted matrix, which the rows of a `SemiDefinitePhylogeny` did not bind. The tracking variance now reads the lifted matrix of the optimiser.
- An `IntegerPhylogeny` in the `frc_ple` of `FactorRiskContribution` had no effect. It now binds the factor weights.
- Under `FactorRiskContribution(; flag = true)`, the variance read the factor part `b1 * w1` alone and omitted the off-factor weights. On one example the model value was 43 % below the variance of the returned weights. The variance now covers the whole decision vector.
- Under `RelaxedRiskBudgeting` with `FactorRiskBudgeting(; flag = true)`, the relaxed risk priced `b1 * w1` alone. On one example `psi` was `0.219`, and the standard deviation of the weights was `1.88`. The marginal risks now read the asset weights.
- `RelaxedRiskBudgeting` with a `RiskBudget` whose values do not sum to one did not meet the budget. `RiskBudget(; val = 20:-1:1)` gave contribution ratios from `0.19` to `1.64` against a target of `20`. The cones now read `val / sum(val)`.
- Under `MaximumRatio`, an upper bound on the compact covariance uncertainty set bounded the worst-case variance by `ub / k`, so a bound that `MaximumReturn` meets made the model infeasible. The set now bounds the square root by `sqrt(ub)`.
- When `smtx` and `sgmtx` were the same matrix, the model ignored `sglt` and `sgst`. It now keeps them unless they are the same objects as `slt` and `sst`.
- `risk_contribution` of a vector of risk measures under `MaxScalariser` or `MinScalariser` took the wrong measure when the measures had different degrees. The chain-rule weights now come from the scaled risks, and the log-sum-exp contributions move too. `SumScalariser` does not move.
- The Laplace z-score of a parametric `ValueatRiskRange` was wrong. At `beta = 0.05` it was `-0.454` where the quantile of the unit-variance Laplace is `-1.628`, so the range was about `2.08` standard deviations in place of `3.26`. The lower tail at `alpha > 1/2` was also wrong.
- The empirical `ValueatRisk`, `ValueatRiskRange`, `DrawdownatRisk` and `RelativeDrawdownatRisk` took the order statistic `ceil(alpha T)`. When `alpha T` rounds above an integer, as `0.07 × 100` does, the functor returned the 8th smallest return and the MIP model the 7th. The functor now takes the order statistic of the model.
- `HierarchicalEqualRiskContribution` chose the nodes above the cut by their height. When two heights tied at the cut, every weight was `NaN`, and the result was a failure. It now takes the nodes that `cutree` leaves. Under `LogSumExpScalariser` the shares inside a cluster did not sum to one, and at `gamma = 1e-3` the weights moved by up to `5.6e-3`.
- DBHT clustering turned `Inf * 0` into `NaN` where two vertices have no path, and then chose the `NaN`. The bubble assignment and the tree move on such a network.
- `ExpWeightedCovariance`, and `RegimeAdjustedExpWeightedCovariance` with one decay, let the variance of an asset decay on a holiday of another asset while their covariance stayed. So the estimate was not positive semidefinite. Two equal series, one of them with five holidays, gave an implied correlation of `2.37` under `ExpWeightedCovariance` and `2.44` under the regime-adjusted form. Each asset now ages its observations on its own clock, and a holiday holds the correlation of each pair that contains its asset. A sample with no holiday keeps its numbers.
- `RegimeAdjustedExpWeightedCovariance` with a separate `cor_decay` divided each pair by its own count of common observations. With holidays, the smallest eigenvalue reached `-0.1075` times the largest entry. A holiday now holds the correlation of each pair that contains its asset. A sample with no holiday keeps its numbers.
- `IdiosyncraticVarianceScaling` read only the diagonal of a full idiosyncratic covariance, which a `CrossSectionalFactorPrior` with `th != 0` writes. On a six-asset example with a correlated `esigma`, the scaling missed the full covariance by `0.0032`. It now reads the whole matrix.
- A `PreviousWeights` fallback kept its whole `w` under an asset subset. So a cluster of `NestedClustered`, or the asset subset of `MultipleRandomised` or `SubsetResampling`, whose solve failed gave weights of the wrong length. A view now slices `w`, `fees` and `fb`, and it does not rescale the slice.
- `DiscreteAllocation` had three defects. It multiplied the weights of a side by the cash of the side, which already held the budget of the side. So when a side budget `b` is not `1`, the targets summed to `b^2` times the cash. The two relative formulations bounded `x C / (w p) - 1`, where `x` is the count of shares, `p` the price, `w` the weight and `C` the cash. The correct relative error is `x p / (w C) - 1`. The relative objective added a unitless error to the cash. On `w = [0.4, 0.4]`, `p = [10, 100]` and `cash = 1250`, it bought `[40, 4]` where the exact book is `[50, 5]`.
- Below a unit budget, the long side of a finite allocation took the cash that the short side did not use. So a book could spend more than its cash. On `[1.2, -0.5]` a book spent `170` of a cash of `100`, and a market-neutral book became all long. When the short side paid a fee, the long side also received an excess of twice that fee. The default `ProceedsCollateral` now bounds the net money, and `CashCollateral` bounds the gross money.
- `GreedyAllocation` bought an asset with a zero target weight when its first pass bought nothing, and a side whose targets are all zero gave `NaN` shares and cash.
- A fixed fee on a MIP optimiser charged the binary variable, which does not scale with `k`, so under `MaximumRatio` the weights depended on `ohf`. The fee now charges the binary times `k`. A fee with fixed terms alone did not reach the net returns, so a risk measure on the net returns did not see it.
- `prices_to_returns` let the gap-return algorithm of the caller overwrite the `-1`, `-Inf` and `Inf` returns next to an observed zero price. Those cells read two observed prices, and the algorithm no longer writes them. `CatchUpGapReturn` writes the same values as before.
- `prices_to_returns(…; padding = true)` on a view of a `ListingSpan` made the first return row active for an asset listed before the window, with a `NaN` return. The row is now inactive.
- `PriceGapFill` with `CarriedPrice` carried a price across an absence in the span of the caller, and across an absence at the end of the training window. So the return after the gap was an active move across the absence. An absence now clears the carry.
- A `price_ingestion` collapse such as `(Dates.week, first, last)` took the prices of each period from its last row, but the values of the panel fields from its first row. Each period now takes the values of its last row.
- `MissingDataFilter` dropped a row whose share of missing assets equals `row_thr`, and a `Float32` `col_thr` dropped a column at its threshold. The apply step kept the column order of the window, not the fitted order.
- `train_test_split` and `TrainTestSplit` with a fraction lost a row to round-off. For example, `train_size = 0.29` on 100 rows gave 28 rows. The count is now the largest `n` with `n / N <= s`.
- `merge_states` of two capped returns buffers trimmed `X` to `max_history`, but not `ts` or `B`.
- `panel_dataframe` shared memory with the panel in the static long layout, so a write to the table changed the panel. It now copies.
- Under `ResetCoverage`, the semi-covariance, the coskewness and the cokurtosis gave the answer of `DecayCoverage`. They now drop the history before the last delisting.
- The online answer of a `HighOrderPriorEstimator` refitted a co-moment that does not fold over the capped or zero-filled `pr.X`. Under a cap of 25 scenarios on 80 rows, the coskewness missed the batch fit by 24 %. It now refits over the rows that the embedded prior folded.
- `linear_constraints` read only the first two factors of a product: `"2*3*x <= 1"` lost `x`, and `"2*x*3 <= 1"` gave `2x`. `UniformValues` under `datatype = Rational{Int}` gave `6004799503160661//18014398509481984` for `1//3`.
- `covariance_forecast_evaluation` of a prior centred the test rows on the `mu` that the prior publishes. For an `EmpiricalPrior` whose `me` shrinks the mean, this read a bias that the forecast did not have. The centre is now the centre of the `sigma` of the prior. The default pair does not move.
- `covariance_forecast_evaluation` of a `PortfolioOptimisersCovariance` that holds a mask-aware estimator dropped an asset that listed after the start of the sample. Under an online cross-validation scheme with `store_forecasts = true`, every stored location was the vector of the last fold, so `covariance_forecast_portfolio` of such a run was off by up to `0.76`.
- `performance_summary` of a constant return series gave a `sharpe` of about `2e16`, and a constant excess series gave an `information_ratio` of `2e16`. Each is now `NaN`, as the docstring states.
- `forecast_portfolio` under `:zscore` turned a flat cross-section into a short book of 200 % gross. The row now stays zero. The series summary gave a constant series an information ratio of about `2e16`, which is now `NaN`.
- `forecast_coverage` and its summary counted an asset with an infinite weight, which the Pearson column drops. They now admit `0 < u < Inf`.
- `factor_model_summary` of a constant factor series gave a Sharpe ratio up to `1.3e17` and an autocorrelation of `±1`. The exposure diagnostics counted a zero weight toward a pair, and one `NaN` weight made an observation `NaN`. A constant cross-section gave an exposure correlation of `0.0` and a `cs_regression_r2` up to `8.1e31`. Each of these is now `NaN`.
- `idio_skewness` and `idio_kurtosis` of a constant cross-section gave a finite value up to `2.45`, where the docstring states `NaN`. `idio_tail_rate` counted an infinite entry in the numerator and not in the denominator, so `[Inf 0.5 4 NaN -5]` gave `1.0` where the rate is `2/3`.
- A `PanelFieldRatio` whose `num` or `den` sums several panel fields took the number type of the first term. So a `Float32` first term rounded a `Float64` term. With `num = ["f32" => 1, "f64" => 1]`, a `Float64` term of `1e-6` became `9.54e-7`, and the reverse order gave `1e-6`. The sum now takes the type that every term promotes to.

These results were approximate in v0.31:

- A tracking error on `LpNorm()`, whose default `ddof` moved from `0` to `1`.
- The t-statistic of every information-coefficient summary treated the forward windows as independent rows. The windows overlap in three cases: `forecast_holding_period` from its second row on, `forecast_evaluation_summary` at any `step < horizon`, and `exposure_ic_summary` on a block at any `horizon > 1`. In these cases the statistic now uses a Newey-West variance at the known overlap order, so it is smaller. `ic_ir` does not move.
- `MIPValueatRisk`, `DrawdownatRisk` and `ValueatRiskRange` with `b = nothing` used a big-M constant of `1000`. A solver integrality tolerance of `1e-6` then loosened a row by about `1e-3`, so the model risk and the measure disagreed. The builder now derives the smallest exact constant from the weight bounds and the spread of the losses. It keeps `1000` for a free weight scale, a tracking shift, fees or a `NaN` in `X`. On one example, a `NestedClustered` VaR portfolio falls from `0.013824` to `0.013200`.
- The `ResidualInflation` radius took one count of degrees of freedom from the type of the block, so its level fell to `0.904` at `T = 30`, `K = 3` and to `0.769` at `K = 8`, against `0.95`. The fit now records the count of each asset, and the level is `0.942` and `0.946`.
- The three exponentially weighted estimators divided the cold-start correction by `max(1 - decay^n, eps)`. The floor is gone. It changed an answer only where `1 - decay < eps`.
- A bin edge of `forecast_calibration` that falls on an order statistic could land one ulp above it, and move a pair to the bin below.
- Under Optim 2.3 and later, the entropy-pooling solve takes `Fminbox(; mu0 = 1e-5)`, as it does under Optim 2.0.1 to 2.2. v0.31 took the default `mu0` of Optim there, which can give a `NaN`.

This result keeps its numbers, but its meaning changed:

- `PopulationPredictionResult` gives each member whose `id` is `nothing` its position, so a scorer that selects a path names it.

These results keep their numbers, but their number type changed:

- `EqualWeighted` on `Float32` returns gives `Float32` weights. v0.31 gave `Float64`.
- `factor_attribution` and the realised attribution family take the number type of the data. v0.31 gave `Float64` volatilities and errors for `Float32` data.
- `forecast_evaluation_summary(fe; quantiles = 0.2)` stores `quantiles` as a vector of one. v0.31 stored a 0-dimensional array.

### [If you extend the library](@id migration-0-32-extending)

- **A risk-measure builder** `set_risk_constraints!(model, i, r, opt, pr, …)` receives `opt::RiskConstraintOwner`. A method bound to `RiskJuMPOptimisationEstimator` alone is not called for a `ProgrammeAllocationSet`.
- **`SchurComplementHierarchicalRiskParityResult`** has a `fees` field after `clr`, so its positional constructor takes one more argument. The keyword constructor needs `fees` too. Pass `fees = nothing` for a result with no fee.
- **`L1Norm`** has a field, `ddof`, and **`LInfNorm`** has none. Code that constructs either by position must follow.
- **`ForecastEvaluationResult`** has a `ties` field after `min_count`, so its positional constructor takes one more argument.
- **`Regression`** and **`CrossSectionalFactorModel`** have the fields `edof` and `ediv`, so their positional constructors take two more arguments.
- **`FactorRiskBudgeting`** has a `hedge` field, `false` by default, so its positional constructor takes one more argument.
- **`FiniteAllocationInput`** has a field `ca`, the collateral algorithm, so its positional constructor takes one more argument.

## From v0.32 to v0.33

v0.33 removes `brt`. Each reader of the returns now states the returns that it fits on in its own `x_src` field: `nothing`, `DataSource()`, `ExcessSource()` or `PriorSource()`. `ExcessSource()` reads `X - B`, the returns in excess of the benchmark, as `brt = true` did. A head holds no source and passes none to its readers, so you state the source on each reader. The `Symbol` field `x_src` of `JuMPOptimiser`, `HierarchicalOptimiser` and `NestedClustered` is gone too, and a clustering, phylogeny or centrality estimator at the default reads the returns data, where v0.32 read the prior. A call that passes `brt` raises a `MethodError`.

v0.33 also brings the cross-sectional factor prior to parity with the oracle, and that changes its defaults: a default fit of `CrossSectionalFactorPrior` moves, and [Renamed keywords and changed defaults](@ref migration-0-33-renames) gives the keywords that keep the v0.32 `mu`. The empirical Value at Risk, the regime-adjusted and exponentially weighted moments, the chi-squared radius of an uncertainty set and the default leaf order move too. Some calls that ran in v0.32 now raise an error, some calls that raised now answer, and the results in [Results that move](@ref migration-0-33-numbers) change.

### [Names that were removed](@id migration-0-33-removed)

| Removed | Write instead |
| --- | --- |
| `brt` of `JuMPOptimiser`, `HierarchicalOptimiser`, `InverseVolatility`, `NestedClustered`, `Stacking` and `SubsetResampling` | State `x_src = ExcessSource()` on each reader in the head: the prior, `JuMPOptimiser(; pe = EmpiricalPrior(; x_src = ExcessSource()))`, and each clustering, phylogeny, centrality or regression estimator and each prior of an uncertainty set that must read `X - B`. A regression estimator at `nothing` reads the loadings of a prior that gives them, as it did under `brt = true`. A head that holds a reader at `nothing` beside a reader at `ExcessSource()` warns once when you build it. State `DataSource()` on the raw reader to silence the warning. An inner optimiser, a fallback and the outer optimiser of a meta-optimiser state their own sources, as they applied their own `brt`. On returns data with no benchmark, `brt = true` read the raw returns, and a reader at `ExcessSource()` raises an `ArgumentError`. |
| `returns_result_picker(rd, brt::Bool)` | `rd` for `false`. For `true`, `benchmark_relative_returns(rd, ExcessSource())` gives the matrix `X - B`, and `ReturnsResult(; nx = rd.nx, X = benchmark_relative_returns(rd, ExcessSource()), nf = rd.nf, F = rd.F, ne = rd.ne, E = rd.E, ts = rd.ts, iv = rd.iv, ivpa = rd.ivpa, pnl = rd.pnl)` gives the returns data with no benchmark that v0.32 gave. A reader at `ExcessSource()` reads `X - B` itself, so a call that passed the picked data to a reader passes `rd` now. On returns data with no benchmark, v0.32 returned `rd`, and `benchmark_relative_returns(rd, ExcessSource())` raises an `ArgumentError`. |
| The `x_src` field, `:prior` or `:data`, of `JuMPOptimiser`, `HierarchicalOptimiser` and `NestedClustered`, and the `x_src` keyword of `clusterise` and the other graph verbs | State the source on the graph reader. `x_src = :prior` becomes `PriorSource()`: `HierarchicalOptimiser(; cle = ClustersEstimator(; x_src = PriorSource()))` and `JuMPOptimiser(; ple = SemiDefinitePhylogenyEstimator(; x_src = PriorSource()))`. `x_src = :data` becomes `nothing` or `DataSource()`. A graph verb reads the source of its estimator: `clusterise(ClustersEstimator(; x_src = PriorSource()), pr; rd = rd)`. |
| The keyword and field `centred` of `ExpWeightedVariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` | `centring = PreCentred()` for `centred = true`, and `centring = ZeroStartCentring()` for the v0.32 numbers of `centred = false`. The new default `EstimatedCentring()` replaces that location with an unbiased one. See [Results that move](@ref migration-0-33-numbers). Code that reads `ce.centred` reads `ce.centring isa PreCentred`. A call that passes `centred` raises a `MethodError`. |

### [Renamed keywords and changed defaults](@id migration-0-33-renames)

- **One annualisation keyword, `ppy`, with the default `1`.** `performance_summary` and `plot_performance_summary` take `ppy`, where v0.32 took `periods_per_year = 252`, and the field of `PerformanceSummaryResult` is `ppy`. The default `1` states each figure per period, which is right at any data frequency, as `factor_model_summary`, `factor_attribution` and `forecast_evaluation` already did. Write `ppy = 252` to keep the v0.32 numbers on daily returns. A call that passes `periods_per_year` raises a `MethodError`.
- **`ImpliedVolatility` takes `ppy`, with no default**, where v0.32 took `af = 252`. The implied volatility is annual, and `ppy` converts it to the period of the returns, so the caller states it. `ImpliedVolatility(; ppy = 252)` gives the v0.32 default, and `ImpliedVolatility()` raises an `UndefKeywordError`.
- **`RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` take `debias = ExactDebias()`.** The regime statistic divides by the bias of the estimate that it reads, and it skips an estimate too young for its statistic to have a finite variance. State `debias = RawStatistic()` to keep the v0.32 statistic. `LawDebias()` divides by the law of the estimate alone, and takes the deviation as independent of the estimate. See [Results that move](@ref migration-0-33-numbers).
- **The two regime-adjusted estimators take `regime_lohi_mult = (0.7, 1.6)` and `min_val = 1e-12`**, where v0.32 took `nothing` and `sqrt(eps())`. The floor `sqrt(eps())` removed from the statistic each asset whose variance was below `1.5e-8`, so a change of units moved the multiplier: on returns one thousand times smaller each variance moved by up to 32 %. State `regime_lohi_mult = nothing, min_val = sqrt(eps())` to keep the v0.32 numbers.
- **`hac_floor = NoHacFloor()`.** `RegimeAdjustedExpWeightedVariance`, and the variance of the separate correlation path of `RegimeAdjustedExpWeightedCovariance`, floored each HAC square at zero. On returns with no autocorrelation, that made the variance 6.7 %, 16 % and 41 % too large at one, two and five lags. Each square now keeps its sign, and the scalar estimator floors the variance that it returns at zero. State `hac_floor = PerTermHacFloor()` to keep the v0.32 numbers.
- **`hac_vol_before = VolatilityBeforeUpdate()`** on `RegimeAdjustedExpWeightedCovariance`. On the separate correlation path under HAC, each row of the correlation now divides by the volatility before its update. The rule after the update amplified a negative HAC diagonal, so it had 9 % to 19 % more mean squared error at two lags. State `hac_vol_before = VolatilityAfterUpdate()` to keep the v0.32 numbers. Without HAC, or with one decay, the keyword changes nothing.
- **`cor_vol = BiasCorrectedVolatility()`** on `RegimeAdjustedExpWeightedCovariance`. On the separate correlation path each product now divides by the variance state over its weight `1 - λ^K`. The raw state, seeded at zero, gave the first products of the warm-up more weight than the bias tables of the regime statistic assume, so the factor of `PortfolioTarget` read up to 8 % high at 20 observations. The steady state does not move. State `cor_vol = RawVolatility()` to keep the v0.32 numbers. With one decay, the keyword changes nothing. Under HAC on the separate path, the regime statistic also skips a row whose covariance block is not yet built, and on either path `PortfolioTarget` skips a row whose direction has a variance at or below `min_val`, where v0.32 scored such a row at about `1e12`.
- **`PortfolioTarget(; indefinite = RefuseIndefiniteWarmUp())`.** A HAC block in the warm-up, and a block of assets with different histories, need not be positive definite, and a direction with a small positive variance on it scored a large statistic: on 8 assets, half-lives of 10 and 20 and two lags, one seed of 30 set the regime state to 51 after 8 rows. The default rule refuses a block with a negative eigenvalue while the gate of `MahalanobisTarget` for the same assets is closed, so the first scored row can come later, and it scores every block once the gate opens, so the steady state does not move. State `indefinite = ScoreIndefiniteBlock()` to keep the v0.32 numbers, or `ClipIndefiniteBlock()` to clip the eigenvalues of the correlation of the block at zero.
- **The square root of a covariance is a field, `mtx_sqrt = EigenFallbackSquareRoot()`.** `FactorPrior`, `CrossSectionalFactorPrior`, `FactorBlackLittermanPrior`, `Variance`, `StandardDeviation`, `DistributionValueatRisk`, `UncertaintySetVariance`, `ArithmeticReturn`, `RelaxedRiskBudgeting`, `Kurtosis`, `NegativeSkewness`, `NormBallUncertaintySetAlgorithm` and `OrthogonalUncertaintySet` take it. On a positive definite matrix the default gives the Cholesky factor, so no risk and no weight moves.
  One stored value moves: under `IdiosyncraticVarianceScaling()` the map `L` of the mean set of `OrthogonalUncertaintySet` was `G * sqrt(Λ)`, with `G` the orthonormal basis of the set and `Λ` its scaling, and it is now `G` times the Cholesky factor of `Λ`. The two maps give the same `L L'`, so the set does not move. On a singular positive semidefinite matrix the default gives the eigen square root, where the three factor priors, `Kurtosis` and the norm ball raised a `PosDefException` in v0.32. State `mtx_sqrt = nothing` to keep the plain Cholesky factor, or `RidgeCholeskySquareRoot()` for the Cholesky factor of the matrix with a small ridge.
- **`ChiSqKUncertaintyAlgorithm` reads the dimension of the set.** The radius of a full covariance set reads the free entries of a symmetric matrix. See [Results that move](@ref migration-0-33-numbers). To keep the v0.32 numbers, give the radius as a number, `method = sqrt(quantile(Chisq(N^2), 1 - q))`.
- **`NormalUncertaintySet` takes `dc = DiagonalOfShape()`**, which takes the diagonal of the full shape, as v0.32 did. `dc = ShapeOfDiagonal()` sets each covariance to zero before it builds the shape, so each entry of the diagonal set is `(1 + δ_ij) Σ_ii Σ_jj / T` in place of `(Σ_ii Σ_jj + Σ_ij²) / T`.
- **`branchorder = :optimal`, the default, is the exact optimal leaf order.** v0.32 passed `:optimal` to `Clustering.hclust`, which runs the heuristic of `:barjoseph` under that name. The tree and every cut do not change, but the order of the leaves can. See [Results that move](@ref migration-0-33-numbers). State `branchorder = :barjoseph` to keep the v0.32 order.
- **`CrossSectionalFactorPrior` has new defaults.** Each one moves a default fit. See [Results that move](@ref migration-0-33-numbers) for the size.
  - `pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(), ce = RegimeAdjustedExpWeightedCovariance(; centring = PreCentred()))`, where v0.32 took `EmpiricalPrior()`. The factor prior decays with the half-life of `ve`, so the systematic part and the specific part of `sigma` read one horizon.
  - `ve = RegimeAdjustedExpWeightedVariance(; centring = PreCentred())`, where v0.32 took `RegimeAdjustedExpWeightedVariance()`. The model sets the mean of the idiosyncratic return to zero, so the variance is a second moment about zero. The v0.32 default measured it about a mean that it updated at each observation.
  - `lambda = PrecisionBlend()`, where v0.32 took `lambda = 1.0`. The rule gives the factor mean the weight `max(0, 1 - K / (T_e B))`, with `B` the squared distance of the spanned part of the return forecast from the factor mean in the metric of the factor covariance, `K` the rank of that covariance and `T_e` the effective sample size. With no `rfe` the spanned part is zero, so the rule shrinks the factor mean towards zero.
  - `ofit = ScoreNeutralisation()`. A fitted return forecast, `ExpWeightedReturnForecast` or `TargetReturnForecast`, neutralises its scores against every estimated factor, so its orthogonal part keeps the scale of its fit. v0.32 used the forecast as the member stated it.
  - `pdm = Posdef(; alg = ClippedNearestCorrelation())` repairs the idiosyncratic block under a threshold `th` above zero. v0.32 repaired the block with `mp.pdm`, the nearest correlation matrix at the default `mp`. `mp.pdm` now repairs the asset covariance alone.
  - `srep = NoSystematicRepair()`. v0.32 repaired the systematic block with `mp.pdm` before the lift. Under the default `srep`, a matrix processing estimator of your own in `mp` raises an `ArgumentError` when you build the prior.
  - `unseen = ZeroUnseenMember()`. See [Results that move](@ref migration-0-33-numbers).

  To keep the v0.32 `mu`, state `lambda = 1.0, pe = EmpiricalPrior(), ve = RegimeAdjustedExpWeightedVariance(; centring = ZeroStartCentring(), debias = RawStatistic(), regime_lohi_mult = nothing, min_val = sqrt(eps()), hac_floor = PerTermHacFloor()), ofit = UnadjustedForecast(), unseen = SolvedUnseenMember(), srep = SystematicRepair(), pdm = Posdef(), l1mask = UnmaskedLeverageOne()`. On one panel of 60 assets and 300 observations, these keywords gave the v0.32 `mu` exactly, and a `sigma` within 0.3 % of its largest entry. The rest of the difference comes from the corrections that the next section lists, which no keyword undoes.
- **`ExpWeightedReturnForecast` and `TargetReturnForecast` take `min_obs = 1`**, where v0.32 took `ceil(Int, half_life)`, which is `20` at the default `half_life = 20`. The weight `1 - λ^n` multiplies both accumulators and the ridge, so the coefficients after `n` observations are the weighted least squares fit of those observations, and the fit needs no warm-up. v0.32 wrote `NaN` in the forecast history, and in the calibration slope of `TargetReturnForecast`, until 20 observations advanced the recursion: on one panel of 300 observations, 59 rows of the history were `NaN`, and now 40 are. State `min_obs = 20`, or `ceil(Int, half_life)` for your own `half_life`, to keep the v0.32 numbers.
- **`TargetReturnForecast` takes `cv = PrequentialCalibration()`**, where v0.32 took `cv = nothing`. v0.32 calibrated on the in-sample predictions, and the fit made each of them from the same forward return that the calibration regresses on it, so the slope was too large. At each matured observation the calibration now reads the prediction of the model fitted on the samples whose target had matured there, which is the forecast that the member published. On one panel the slope at the defaults moved from `32.8` to `-1.9`. State `cv = nothing` to calibrate in sample again, or `cv = KFold()` for an out-of-fold calibration. Other corrections of the member also move the slope, so `cv = nothing` with `min_obs = 20` gave `32.6` on that panel, not the v0.32 `32.8`.
- **The Neutralisation of `DescriptorScores` fits an intercept.** The default is `cre = CrossSectionalLinearRegression(; intercept = true)`, where v0.32 took `CrossSectionalLinearRegression()`, whose `intercept` is `false`. The residual is now orthogonal to the constant and to each target. Where the targets span the constant, as a market factor does, the two rules give the same residual. A recipe with no `neutralise` does not move. State `cre = CrossSectionalLinearRegression(; intercept = false)` to keep the v0.32 rule.
- **`exposure_coverage` of a `CrossSectionalFactorModel` takes `weighting = RegressionWeightMetric()`**, where v0.32 took `BenchmarkWeightMetric()`. The universe of an observation is now the assets of positive regression weight, which is the estimation universe of the fit, so the answer is the coverage column of `factor_model_summary`. State `weighting = BenchmarkWeightMetric()` to keep the v0.32 numbers.
- **`CrossSectionalTargetRegression` takes `alg = PseudoInverseFallback()`.** v0.32 gave the full design to the target, so a factor set that is dependent to round-off raised a `PosDefException` from GLM, and a set that was nearly dependent lost a column from a condition number of about `1e8`. The target now fits the columns that the rank test keeps. State `alg = UncheckedSolve()` to keep the v0.32 fit.
- **`cs_regression_aic`, `cs_regression_bic` and `cs_regression_adjusted_r2` take `k = nothing`, the rank of the design of each observation**, where v0.32 read the number of factors, `size(B, 3)`. On a singular design, a coefficient that the data do not identify has a `NaN` t-statistic and an infinite variance inflation factor, where v0.32 reported numbers from round-off, and the residual variance divides by `n - rank`. State `k = size(B, 3)` to keep the v0.32 scores.
- **The idiosyncratic diagnostics take `ahead = true`.** `idio_calibration`, `idio_tail_rate`, `idio_kurtosis`, `idio_skewness`, their summary and their plots divide each residual by the volatility of the observation before it. v0.32 divided by the volatility of its own observation, which bounded the scaled residual and read the tails too thin. State `ahead = false` to keep the v0.32 numbers.
- **The information-coefficient summaries take a mean test, `mt = WildBootstrapMeanTest()`.** `forecast_ic_summary`, `exposure_ic_summary`, `exposure_ic_factor_summary`, `forecast_holding_period`, `forecast_decay` and `forecast_evaluation_summary` read their `t_stat` from it. The test reads a fixed-bandwidth Bartlett variance and a wild bootstrap, so `t_stat` moves, and each summary also gives `p_value`, `mean_ci_lower` and `mean_ci_upper`. On one series of 80 coefficients `t_stat` moved from `3.0` to `4.0`. At `lags = 0`, `mt = OverlapMeanTest()` gives the v0.32 `t_stat`. At `lags` above zero no keyword gives it, because v0.32 read a long-run variance that the mean test does not use.
- **`performance_summary` and `plot_performance_summary` of a prediction read the benchmark of its rows.** When the returns data holds `B`, `excess_ret`, `tracking_error` and `information_ratio` are numbers, where v0.32 gave `NaN`. State `benchmark = nothing` to keep the v0.32 values.
- **`factor_attribution` takes `unknown = EntrywiseUnknown()`.** v0.32 set to zero the whole row of a held asset in the warm-up of its variance. Now its exposures and its systematic numbers stay, and each number that reads the unknown variance is `NaN`. See [Results that move](@ref migration-0-33-numbers).
- **`feature_matrix` takes `placeholder = NaN`**, so a cell that holds a placeholder reads `NaN`, where v0.32 read the value that the panel stored in the cell. State `placeholder = nothing` to keep the v0.32 value. An integer panel that holds a placeholder now stacks in a floating-point type.
- **`NestedClustered` and `Stacking` take `pcol = RenormaliseActive()`.** The panel collapse weighs only the members that are active at each observation. See [Results that move](@ref migration-0-33-numbers).
- **An unset `pws` follows `wd`.** A walk-forward or `MultipleRandomised` scheme that states a weight drift `wd` and no `pws` now takes the drifted weights, `DriftedWeights(wd)`, as the previous weights of each fold. v0.32 took the target weights. State `pws = TargetWeights()` to keep the v0.32 numbers.

### [Calls that now raise](@id migration-0-33-raises)

| Call | v0.32 | v0.33 |
| --- | --- | --- |
| A keyword other than `strict`, `dims` and `cache_reg` on `prior` over a `ReturnsResult`, for example `prior(pe, rd; brt = true)` | Ran, and ignored the keyword. | Raises a `MethodError`. |
| A keyword other than `dims` on `ucs`, `mu_ucs` or `sigma_ucs` over a `ReturnsResult` | Ran, and ignored the keyword. | Raises a `MethodError`. |
| An optimiser with `strict = true` whose graph reader at the default meets an asset that has a gap in its rows and that a prior with a `CoveragePolicy` keeps | Ran, and the graph reader read the `X` of the prior, which fills the gap. | Raises an `IsNonFiniteError` that names the asset and the two remedies: the same `CoveragePolicy` on the `ce` of the graph reader, or `x_src = PriorSource()`. |
| A repair of `Posdef` whose last result is not positive semidefinite | Warned that the matrix could not be made positive definite, and returned it. | Raises a `PosdefRepairError` that names the algorithm, the smallest eigenvalue and the tolerance. A result that is positive semidefinite to round-off returns with no warning. |
| A `Bool` radius, such as `kappa = true` on `OrthogonalUncertaintySet`, `CompactCovarianceUncertaintySet` or `NormBallUncertaintySet`, or `k = true` on `EllipsoidalUncertaintySet` | Accepted, as the radius `1`. | Raises an `ArgumentError`. |
| `ARCHUncertaintySet(; n_sim = 1)` with an ellipsoid or a norm ball | Accepted. The fit raised an error that named neither the cause nor the remedy. | Raises a `DomainError` when you build the estimator. A box set still accepts one resample. |
| The mean set of `OrthogonalUncertaintySet` under `IdiosyncraticVarianceScaling()`, when the idiosyncratic covariance makes the scaling indefinite | Returned a set with a complex map `L`. | Raises a `LinearAlgebra.PosDefException`. Only a loadings block that you build by hand can give such a scaling. |
| A risk measure whose observation weights `w`, its own or those of the prior, have a length other than the number of observations | Ran. The weighted quantile kernels read the weights through the sort permutation of the returns, so a long vector passed in silence. | Raises a `DimensionMismatch` that names the weights, at the first evaluation or model build that reads them. |
| A risk measure with observation weights that sum to zero, or `LowOrderMoment` with a negative weight | Accepted. | Raises a `DomainError` when you build the measure. A dynamic weight raises when it resolves. |
| `LowOrderPrior` whose `sigma` holds a value that is not finite between two investable assets | Accepted. | Raises an `IsNonFiniteError`. An asset whose `mu` or variance is not finite is not investable, and its row and column are not checked. |
| `CombinatorialCrossValidation` with `n_test_folds == n_folds`, or a negative `purged_size` or `embargo_size` on it or on `KFold` | Accepted. `n_test_folds == n_folds` gave one split with an empty training set. | Raises a `DomainError`. |
| `DateWalkForward` with an integer `train_size = 0` | Accepted. Every fold trained on no row. | Raises a `DomainError` when you build the scheme. |
| `split` or `n_splits` of a `DateWalkForward` with a fold whose training window holds no row after `expand_train` and `purged_size`, for example `DateWalkForward(2, 1; period = Day(1))` over business days, where the two dates before a Monday are a weekend | Returned the fold with an empty training range: 12 of the 86 folds over the weekdays of 2024 Q1. | Raises an `IsEmptyError` that names the date where the test of the fold starts. Increase `train_size`, or reduce `purged_size`. |
| A `CrossSectionalFactorPrior` that holds a `CompositeExposure` or `DerivedExposure` whose `bw` is not the `bw` of the prior | Accepted. The member read whatever field of the panel had the name of its own `bw`, or failed on a missing field. | Raises an `ArgumentError` when you build the prior. A fit on a panel that already holds a field of the name `bw` of the prior also raises, where v0.32 replaced the field. |
| A `CompositeExposure` or `DerivedExposure` that reads a blank benchmark weight on an active cell, under `strict = true` | Read the blank as zero, with no message. | Raises an `ArgumentError`. Under `strict = false` it reads the blank as zero and warns once with the count, the first observation and the assets. A blank on an inactive cell stays a silent zero. |
| `EntropyPoolingPrior` or `MeucciEntropyPoolingPrior` over a `LowDimensionEnsemblePrior`, or over a `FactorPrior` whose factor prior is one | Ran. The posterior weights met the views, but `mu` and `sigma` were those of the ensemble with no view, because the ensemble reads no weights. | Raises an `ArgumentError` when you build the estimator. |
| `EntropyPoolingPrior` or `MeucciEntropyPoolingPrior` over a factor prior or a Black-Litterman prior that holds an `OpinionPoolingPrior` with `pe1` | Ran, and the views of the entropy pooling prior missed `mu`. | Raises an `ArgumentError` when you build the estimator. Give the pool to the entropy pooling prior directly as its `pe`. |
| The first `partial_fit!` of an `EmpiricalPrior` or a `HighOrderPriorEstimator` whose member already holds a state, for example `EmpiricalPrior(; me = partial_fit!(SimpleExpectedReturns(), X1))` | Ran with no message. The warm member read its earlier rows as well as the new rows, and every other part of the prior read the new rows alone. | Raises an `ArgumentError` that names the path of the state, such as `me.cache`. Pass the member with its `cache` at `nothing`. |
| `cov` or `cor` of `ImpliedVolatility` with no `iv`, or a prior that holds one over a `ReturnsResult` with no `iv` | Raised an `UndefKeywordError`, or a `TypeError` on the keyword `iv`. | Raises an `IsNothingError` that names `iv` and the two remedies: pass `iv` to `cov` or `cor`, or fit the prior on a `ReturnsResult` that carries `iv`. |
| `cov` or `cor` of `ImpliedVolatility` with a gap in `iv` | Read past the gap and priced the asset. | Raises an `IsNonFiniteError`. |
| A named Descriptor on an asset panel whose price, market capitalisation, share count or total assets is at or below zero at an active, observed cell: `BookToPrice`, `CashFlowToPrice`, `SalesToPrice`, `EarningsToPrice`, `ForwardEarningsToPrice`, `DividendToPrice`, `ForwardDividendToPrice`, `ShareholderYield`, `MarketLeverage`, `DebtToAssets`, `GrossProfitability`, `ReturnOnAssets`, `AssetTurnover`, `CashFlowToAssets`, `AccrualsCashFlow`, `AnalystDispersionToPrice`, `ShortInterest`, `LogMarketCap`, `EarningsChangeToPrice`, `CapexToAssetsChangeInIntensity`, `EWShareTurnover` or `EWAmihudIlliquidity` | Wrote `NaN` in the cell, and the asset left the cross-section of that observation with no message. | Raises a `DomainError` that names the panel field, the observation and the asset. `PanelFieldRatio`, `PanelFieldLog`, `ChangeToScale` and `ChangeInIntensity` with no guard keep the `NaN`. The two EW presets take `gt0 = nothing` to keep it. |
| `BookLeverage` or `MarketLeverage` with a negative debt, `GrossMargin` with negative sales, or `EWShareTurnover`, `EWAmihudIlliquidity` or `DaysToCover` with a negative volume, share count, price or short interest | Gave a number or `NaN` with no message. `EWShareTurnover` read a negative volume into its state, and `DaysToCover` gave a negative value. | Raises a `DomainError`. Zero sales still give `NaN` under `GrossMargin`. `nonneg = nothing` on the EW presets and on `DaysToCover` keeps the v0.32 numbers. |
| `EWMacroSensitivity` whose reference return holds an infinite value | Ran. | Raises an `IsNonFiniteError` that names the observation. A `NaN` is still a gap that the recursion skips. |
| A batch cross-validation of more than one fold over an estimator that holds a `ReturnsTracking` | Ran. A fold whose training rows had the length of the series solved against other rows with no message. | Raises an `ArgumentError` that names the field. Use `DataBenchmarkTracking`, `WeightsTracking` or a `TimeDependent` schedule of one series per fold. |
| `partial_fit!` of an optimiser that holds a `ReturnsTracking`, or a `ReturnsTracking` whose length is not the number of rows | Raised a `DimensionMismatch` from the solver on an expanding window. Under `max_history` it ran against rows that did not align. | Raises an `ArgumentError`. An `OnlinePortfolioSelection` with a series in a risk ceiling or in a `RiskLoss` raises when you build it, where v0.32 raised at the first row. |
| A graph verb, such as `clusterise`, `phylogeny_matrix` or `centrality_vector`, over a prior result with a keyword other than `ivpa`, `branchorder`, `strict` and `dims`, for example `brt = true` | Ran, and ignored the keyword. | Raises a `MethodError`. |
| A graph verb over a prior result whose returns data `rd` has a gap in `X` | Read the `X` of the prior, which fills the gap. | Raises an `IsNonFiniteError` that names the asset. State `x_src = PriorSource()` on the estimator to read the prior. |
| A `Pipeline` with an uncertainty-set step whose target is not `:mu`, `:sigma` or `:both`, a bare uncertainty-set step, a `writes` that is not the slot of its estimator, or a nested `Pipeline` that writes a data slot again | Built, and gave the wrong slots or failed later. | Raises an `ArgumentError` when you build the pipeline. |
| `NestedClustered` whose inner optimiser holds a `TimeDependent` schedule of precomputed results, such as `LinearConstraint` values | Built. The fit raised a `DimensionMismatch` when a constraint of the whole universe reached a cluster. | Raises an `ArgumentError` when you build the estimator, as a precomputed result outside a schedule did in v0.32. |
| `fit_preprocessing` of a `MissingDataFilter` whose row filter keeps no observation of the training window | The fit ran, and `apply_preprocessing` raised the `IsEmptyError`. | The fit raises the `IsEmptyError`. Under `alg = SinglePassFilter()` the fit runs, as in v0.32. |

### [Calls that now answer](@id migration-0-33-answers)

| Call | v0.32 | v0.33 |
| --- | --- | --- |
| `partial_fit!` of a prior or of an optimiser, and `optimise` or `partial_fit!` of an `OnlinePortfolioSelection` head, on a `ReturnsResult` that carries `iv` | `ArgumentError`: the online step takes no implied-volatility surface. | The step carries `iv` and `ivpa` with the returns, and `optimise` or `prior` with no data equals the batch fit over the folded rows. |
| `Posdef`, `Denoise` or `Detone` on a covariance with a constant asset, a zero variance | `ArgumentError: matrix contains Infs or NaNs` | The zero row and column stay, and the step runs on the block of the positive variances. `Denoise` reads the ratio of observations to assets of the block. |
| A factor prior, `Kurtosis` or a norm-ball set on a singular positive semidefinite covariance | `PosDefException` | The eigen square root, under the default `mtx_sqrt` |
| A prior whose covariance has a `CoveragePolicy`, on two assets that each have a variance and share too few observations for a covariance | Raised an `IsNonFiniteError` from the matrix repair, because the pair is `NaN` inside the finite block. | Warns, and answers on the other assets. The default `peel = MinimalPeel()` removes the fewest assets that leave no such pair, and each removed asset is no longer investable. `strict = true` refuses with an `ArgumentError` that names the assets. State `peel = NoPeel()` to keep the v0.32 refusal. |
| `ConditionalValueatRisk`, `EntropicValueatRisk`, `ConditionalDrawdownatRisk`, `EntropicDrawdownatRisk`, `RelativeConditionalDrawdownatRisk` or `RelativeEntropicDrawdownatRisk` with `alpha = 0` | `DomainError` | The largest loss among the observations of positive weight. Unweighted, it is the value of `WorstRealisation` or `MaximumDrawdown`. Every other tail measure still takes `0 < alpha < 1`. |
| `Fees` with a short fee `s` between `-l` and zero | `DomainError` | The short side earns the credit `-s`. `s = -l` is the linear fee `l w`. A value below `-l` is not convex, so it still raises a `DomainError`. |
| `MaximumRatio` with an ℓ1 constraint set or a fee, on a problem where the return form was infeasible | The solve failed as infeasible. | The ratio takes the risk form, so the problem solves. |
| `MaximumRatio` with `BudgetCosts` or `BudgetMarketImpact` at `ohf = 1e-2` or above | The solve failed. | The cost rows scale with the ratio variable, so every `ohf` solves to one ratio. |
| `NestedClustered`, `Stacking` or `SubsetResampling` on integer returns | `InexactError` | The weights of the returns as floating point numbers. A `Rational` return keeps its type. |
| `MultipleRandomised` with a window of all the observations, `window_size == T` | `ArgumentError: range must be non-empty` | One window of every row. |
| `EntropyPoolingPrior` or `MeucciEntropyPoolingPrior` with a view over a prior with `max_scenarios`, such as `EmpiricalPrior(; max_scenarios = 40)` or a factor prior over one | `DimensionMismatch` | The moments of the scenarios under the posterior weights. The posterior gives no weight to an observation that the cap removed. |
| `partial_fit!` of a `CrossSectionalFactorPrior`, or of an optimiser that holds one, on returns data whose asset panel holds panel fields | `ArgumentError`: the online step carries a time-varying asset panel through its masks alone. | The prior folds the rows. Under the default `carry = FoldOrRefit()`, a part that does not fold is fitted again over its rows, and `prior` or `optimise` with no data equals the batch fit over the folded rows. |
| `CrossSectionalFactorPrior` with `c` above one, for example `c = 2.0` | `DomainError` | The prior scales the orthogonal part of the return forecast by `c`. A stated `c` is finite and at least zero. |
| `exposure_coverage` or `factor_model_summary` on a `CrossSectionalFactorModel` with no regression weights `rw` | `IsNothingError` that names `rw` | The coverage over every asset. |
| `TargetReturnForecast` with a cross-validation in `cv`, on fewer than two valid samples per fold | `ArgumentError`: an out of fold calibration needs at least two samples per fold. | Under the default `warmup = NaNWarmup()` the calibration coefficient is `NaN`. `warmup = InSampleWarmup()` calibrates on the in-sample predictions. |
| A `CrossSectionalFactorPrior` on a sub-universe in which one level of a factor has no member, for example inside `NestedClustered` or `SubsetResampling` | `ArgumentError: matrix contains Infs or NaNs` | The empty factor has a zero return and no variance. |
| A `FactorPrior` whose `pe` has a scenario cap | Raised an error at the fit. | Fits on the rows that the cap keeps. |
| `factor_attribution(pred, pr)` of a `MultiPeriodPredictionResult` with a prior fitted over the whole sample | Refused. | Matches each fold to its block by a row key. The realised attribution of a block under a scenario cap answers too, where v0.32 raised a `BoundsError`. |
| `SubsetResampling` or `MultipleRandomised` on about 70 assets or more at their defaults | `OverflowError`, for example from `binomial(100, 80)` | The weights of the resampled subsets. A `Rational` `subset_size` or `window_size` answers too, where v0.32 raised a `MethodError`. |
| An `OnlinePortfolioSelection` whose fallback needs rows, such as `EqualWeighted`, `InverseVolatility`, an optimiser with an estimator prior, or `PreviousWeights(; fb = ...)`, when the fallback answers | `ArgumentError` or `IsNothingError`: the fallback got no rows, and a walk-forward stopped. | The head steps its fallback on its rows, so the fallback answers as it does in a batch fit. |
| `cross_val_predict(pipe, data, split(cv, data))` of a `Pipeline` with a combinatorial or a randomised split | A combinatorial split raised a `MethodError`. A randomised split gave one series over every asset. | The same answer as the scheme passed directly. `Resume(res)` over `MultipleRandomised` raises an `ArgumentError` that names the cause, where v0.32 raised a `MethodError`. |
| `fit_and_predict(res, prices)` of a `PipelineResult` on price data | `MethodError` | Takes the price data, as `predict(res, prices)` does. |
| A search over a field of `FactorPrior`, a Black-Litterman prior, an entropy pooling prior or a high order prior | Raised an error from `setproperties`. | Searches the field. |
| A `covariance_forecast_evaluation` step with no active asset | Refused the whole evaluation. | Keeps the step, with no score. |
| `investable_risk_gradient` on a panel that does not cover an asset | `DimensionMismatch` | The gradient over the investable assets. |
| A histogram of returns with a zero interquartile range under `FreedmanDiaconis()`, or under `Knuth()` | `FreedmanDiaconis()` raised `InexactError: Int64(Inf)`. `Knuth()` searched with no upper bound, and on such data could exhaust the memory. | `FreedmanDiaconis()` takes the range over five as the width, and `Knuth()` searches from one bin to `T` bins. A constant column has one bin. |
| `AdaptiveSubgradient` at `delta = 0` when an asset has no gradient mass yet, because each of its price relatives so far is zero or because a `RiskLoss` reads a window that does not price it | `DomainError` | Steps. The raw step leaves the weight of that asset as it is, and the projection takes the limit of a positive diagonal: the assets with mass keep their projected weights, and the others take the rest of the budget nearest the raw step. |
| `AdaptiveSubgradient`, or a `GramProjection`, on a `ProgrammeAllocationSet` when the set of investable assets changes between steps | `DimensionMismatch` | Solves over the investable assets. |
| `std(ve::SimpleVariance, state)` of a folded `SimpleVariance` | `MethodError` | The square root of `var(ve, state)`. |
| `risk_contribution` or the finite-difference `risk_gradient` with integer weights, and `risk_gradient` of a vector of measures with integer weights | `InexactError` | The contributions or the gradient, in the type of the step `delta`. |

### [Results that move](@id migration-0-33-numbers)

- **A clustering, phylogeny or centrality estimator at the default reads the returns data `rd.X`.** v0.32 read the `X` of the prior, `x_src = :prior`. The two differ when the prior changes its returns: a factor prior gives a reconstruction of rank equal to the number of factors, a prior with a scenario cap keeps fewer rows, and a prior that fills a gap writes a value where the returns data holds none. State `x_src = PriorSource()` on the graph reader to keep the v0.32 numbers. Under a prior whose moment estimators carry a `CoveragePolicy`, an asset that has a gap in the rows that the graph reader reads now gets a zero weight, and the optimiser warns once and names the asset, because the default `ce` of a graph reader has no `CoveragePolicy`. State the same `CoveragePolicy` on the `ce` of the graph reader, or `x_src = PriorSource()`, to keep the asset.
- Every regime statistic of `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` divided a realised square by an estimated variance, and the inverse of an estimate is too large on average. So under a correctly calibrated model the regime multiplier read the risk too large. Under the default method the variance was 1.3 % too large at the default half-life of 40, and 5 % too large at a half-life of 10. A `MahalanobisTarget` block with fewer observations than assets gave a statistic of about `1e12`. The statistic now divides by the exact bias that its method reads. Every default fit of a `CrossSectionalFactorPrior` moves, because its `ve` is a regime-adjusted variance and its `pe` holds a regime-adjusted covariance.
- The default location of `ExpWeightedVariance`, `ExpWeightedCovariance` and the two regime-adjusted estimators started at zero and was not divided by the sum of its weights, so it estimated `(1 - λ^k)` times the mean, and its deviations kept part of the mean. The variance was 2.4 % to 36 % too large in the warm-up, and 3.5 % too large at a half-life of 10 after it. The default `EstimatedCentring()` takes the normalised exponentially weighted mean, and divides each squared deviation, or product of a pair, by its exact factor `1 + 1 / n_eff`, or `1 + c_ij`. The estimate is unbiased from the second valid return, and the first return of an asset gives no term, so an asset needs two valid returns. Under HAC the factor also reads the mean of each lagged product.
  `ZeroStartCentring()` gives the v0.32 location and its numbers. `PreCentred()` does not move. The defaults of `ce`, `ve` and `pe` of `CrossSectionalFactorPrior` use it now, but in v0.32 only `ce` did. The bullet on `CrossSectionalFactorPrior` below gives the v0.32 defaults.
- `ExpWeightedCovariance` and `RegimeAdjustedExpWeightedCovariance` divide each pair by its own weight. On a holiday, v0.32 shrank each correlation that met the holiday towards zero, and on the separate correlation path a late listing shrank each correlation of the late asset towards zero. A sample with no holiday and no late listing keeps its numbers.
- The two regime-adjusted estimators clamp the multiplier of an estimate only. v0.32 also clamped the multiplier of one before `regime_min_obs`, and the multiplier of `regime_method = nothing`, so a clamp with a lower bound above one inflated a variance that had no regime estimate.
- `RegimeAdjustedExpWeightedCovariance` with a separate `cor_decay` reports the variance `0` for a constant asset, where v0.32 reported `min_val`.
- **Every default fit of a `CrossSectionalFactorPrior` moves.** On one panel of 60 assets and 300 observations, `mu` moved by 82 % of its largest entry and `sigma` by 16 %. The new defaults that [Renamed keywords and changed defaults](@ref migration-0-33-renames) lists cause most of it. These corrections also move a fit, and no keyword undoes them:
  - The idiosyncratic variance and the regime statistic read the active mask and the estimation mask. An asset that delisted and listed again kept its variance over the inactive stretch in v0.32, and the regime statistic read active assets outside the estimation universe.
  - The prior divides the weights of the scenarios of its factor prior by their sum.
  - Each asset reads the factor moments only on the support of its loadings, so a factor with no moment changes no asset with a zero loading on it, and the investable set holds each asset whose loadings read only factors with moments. The fit refuses only when no asset has such loadings.
  - An asset in the warm-up of its variance has a finite mean and finite systematic covariances. v0.32 wrote `NaN` over its whole mean, row and column. The asset is still not investable, because its variance is not finite.
  - The idiosyncratic correlation under a threshold `th` above zero reads the residuals with no fill. v0.32 read the residuals that the scenarios read, which fill a holiday or a late listing with the mean of the other assets, and so correlated the asset with each of them.
  - A return forecast with `min_obs = 1` gives a forecast earlier in the history, and `TargetReturnForecast` calibrates prequentially. See the two bullets on them above.
- **An unseen member of a constrained factor family has a return of zero.** The exposures lag the returns, so the zero-sum condition of an observation reads the benchmark weights of the observation before it. When the last asset of a member leaves the sample, the condition still weights the member, and the design is rank deficient. In v0.32 the solve algorithm of `cre` then gave the member a return that depended on the dropped member of the family. Under `unseen = ZeroUnseenMember()` the member has a return of zero at that observation, and the condition holds over the other members. The factor returns, `mu` and `sigma` move only on a panel with such an observation. State `unseen = SolvedUnseenMember()` to keep the v0.32 numbers.
- **A `CrossSectionalFactorPrior` reads the residual of an asset that is alone in its level as a gap.** When an asset is the only member of its level of a one-hot factor at an observation, the regression fits its return exactly, so its residual is zero whatever the return. v0.32 divided that zero by the variance of the asset, so an asset with a positive variance got a scaled residual of zero, and an asset with a zero variance got the mean scaled residual of its observation. v0.33 gives every such asset that mean in the scenarios `X`, and the idiosyncratic correlation leaves it out, so `sigma` moves under a threshold `th` above zero. A design in which every such asset has a zero variance keeps its numbers, and so does a design with no such asset. State `l1mask = UnmaskedLeverageOne()` to keep the v0.32 numbers.
- **The chi-squared radius of a full covariance set reads `N(N + 1) / 2` degrees of freedom**, the free entries of a symmetric matrix. This moves the Normal ellipsoid, the Normal norm ball and the bootstrap ellipsoid under `diagonal = false`. v0.32 read `N²`, so the set was too large for its level: at `N = 5` and `q = 0.05` the radius was `6.136` and now is `5.000`, and the old set covered 0.999 of the errors at a stated 0.95. A bootstrap ellipsoid with `M` resamples reads at most `M - 1` degrees of freedom, on both axes. To keep the v0.32 numbers, give the radius as a number, `method = sqrt(quantile(Chisq(N^2), 1 - q))`. The default `diagonal = true` and the bootstrap norm ball do not move.
- **The view of a `CompactCovarianceUncertaintySet` is the projection of the set.** A hierarchical or clustered optimiser takes this view of a set that you fit before. v0.32 fitted the basis again on the view, so a cluster portfolio paid less than the full set charges it, by 6.9 % and 14.9 % of the penalty on two examples. Now it pays what the full set charges it. An `OrthogonalUncertaintySet` estimator inside the optimiser still fits on the data of the cluster.
- **A covariance or a correlation with a `CoveragePolicy` peels the assets of an undetermined pair.** v0.32 wrote `NaN` at the cell of a pair whose assets share too few observations, and kept both assets. v0.33 removes the assets that the `peel` rule chooses, writes `NaN` across the row and the column of each, and warns with their indices. The mean and the variance do not move. A call with no such pair keeps its numbers. On a fold, the peel runs each time the folded estimator answers, on the counts folded so far, so a walk-forward warns at each step that has such a pair, and the removed set can change from one step to the next. State `peel = NoPeel()` to keep the v0.32 numbers.
- **The default leaf order is the exact optimal order.** `clusterise`, the phylogeny estimators, DBHT and every hierarchical and meta-optimiser at the default `branchorder = :optimal` can give another order of the leaves. The order is the input of the recursive bisection, so the weights of `HierarchicalRiskParity` and of the Schur complement optimiser can move. The clusters and every cut do not move. State `branchorder = :barjoseph` to keep the v0.32 numbers.
- **An empirical Value at Risk reads the upper `alpha`-quantile of the returns.** `ValueatRisk` and `ValueatRiskRange` under the default `MIPValueatRisk()`, `DrawdownatRisk` and `RelativeDrawdownatRisk` take the order statistic at position `floor(alpha T) + 1`, the definition of Equation 7.50 of [cajas2025](@cite). v0.32 took the position `floor((alpha - s) T) + 1` with the slack `s = 1e-5`. The two positions differ when `alpha T` is an integer, for example at the default `alpha = 0.05` on 100, 200 or 1000 observations, where the value moves by one order statistic: on 100 normal returns from `1.727` to `1.596`. They also differ when the fractional part of `alpha T` is below `1e-5 T`, so on 100 000 observations or more the value moves at every `alpha`. The risk of the MIP model moves in the same way, so the weights of an optimiser that reads one of these measures can move.
  With observation weights, the position is the first one whose cumulative weight exceeds `alpha` times the total weight, where v0.32 took the first one that reached it. The default `s` is now `1e-9`, and the cardinality row of the MIP adds it to `alpha`, where v0.32 subtracted it. The conditional measures do not move. No keyword gives the v0.32 position.
- **`MaximumRatio` with a variance on the lifted weight matrix maximises the Sharpe ratio.** This is a `Variance` that the model states on the lifted matrix `W`, or a box, ellipsoid or norm-ball `UncertaintySetVariance`. v0.32 divided the excess return by the variance, not by its square root, so the weights moved. Risk contribution rows `rc` under `MaximumRatio` now relax as they do under `MinimumRisk`. State `ratio_alg = LinearRatio()` to keep the v0.32 ratio. It gives the v0.32 weights to about `2e-4`.
- **A weighted `LinearModel` or `GeneralisedLinearModel` scales its weights to their Kish count.** GLM reads weights as frequencies, so v0.32 read probability weights that sum to one as one observation: every p-value was 1, and the AIC and the BIC read `n = 1`. A `StepwiseRegression` inside an entropy pooling or opinion pooling prior then kept one factor for each asset. The coefficients do not move, but the selected factor sets, the p-values, the AIC and the BIC do. `FrequencyWeights` keep the v0.32 numbers.
- **`CombinatorialCrossValidation` puts every trailing row in the last fold.** When `mod(T, n_folds) >= div(T, n_folds)`, v0.32 put a trailing row in no fold, so the row was in every training set and in no test set: row 13 of 13 at `n_folds = 5`. The splits move in that case only.
- **The factor attribution of a held asset in the warm-up of its variance.** Under the default `unknown = EntrywiseUnknown()` its exposures and its systematic numbers stay, and each number that reads the unknown variance is `NaN`, where v0.32 set the whole row to zero. The split and the standard error of a pair of leverage one are `NaN`, and a pair with no idiosyncratic return adds nothing to any component. A static loadings matrix reads every observation at any lag, and `trim = true` cuts it. A held asset with no return on an active cell is a holiday. A held asset that is not active warns, or raises under `strict = true`. The predicted totals set to zero the row of an asset that is not investable. No keyword gives the v0.32 numbers.
- **The readers of an asset panel read only the active, observed cells.** `FeatureDistance` reads each asset and each pair at its own active rows, and an asset that it cannot read leaves the investable set at a fit. The panel collapse of `NestedClustered` and `Stacking` weighs only the members that are active at each observation, under `pcol = RenormaliseActive()`. A panel with no inactive and no unobserved cell keeps its numbers.
- **A `RiskLoss` reads the last `window` rows** when its head holds more rows. A tracking or turnover ceiling in a `ProgrammeAllocationSet` with `fixed = false` follows the allocation of each step, where v0.32 held the weights that you passed.
- **A forecast evaluation keeps the weights of its book after a date with no asset that it can score**, so the turnover of the book moves.
- **`ForwardPanelFill` and `BackwardPanelFill` stop at the edge of a stretch in which the asset is not active.** v0.32 walked each column over the whole axis, so an asset that delisted and listed again took, at a blank first cell of its second listing, the last value of its first listing, and `lim` counted the inactive cells as part of the run. A column with one stretch of activity keeps its numbers.
- **`opt_weight_bounds` with a `JuMPWeightFinaliser` leaves your weight vector unchanged.** Under the two relative formulations v0.32 wrote `eps` into each zero entry of the vector that you passed: `[0.7, 0.3, 0.0]` became `[0.7, 0.3, 2.2e-16]`.
- **The cross-sectional diagnostics return a `FactorDiagnosticResult`.** `exposure_coverage` and the other diagnostic verbs over a `CrossSectionalFactorModel` returned a `Vector` in v0.32. The vector is now the field `X` of the result, which also holds the names and the families of the factors.
- **`prices_to_returns` computes each return from the change in price,** `(p_t - p_{t-1}) / p_{t-1}`, and the log return as `log1p` of it. v0.32 took the simple return through a logarithm and lost about three bits, and its log return cancelled. Each return can move in its last bits, and so can each value computed from it.
- **`MaximumRatio` with an ℓ1 constraint set or a fee takes the risk form.** Both forms state one optimum, so a problem that solved in v0.32 keeps its ratio, and its weights can move within the tolerance of the solver.
- **`MaximumRatio` with `BudgetCosts` or `BudgetMarketImpact`** solves for weights that no longer move with `ohf`. v0.32 gave `sum(w) + cost` of 0.877 at `ohf = 2.5e-4` and 0.970 at `ohf = 1e-3`, where the budget states 1.
- **`BudgetMarketImpact` under a constraint scale `sc` other than one.** The power cone of the charge did not scale its middle entry, so the charge grew by `sc^((1 - beta) / beta)`, and the weights stayed near the start portfolio `w`. At the default `sc` nothing moves.
- **The mean of `BodnarOkhrinParolya`** divides its `beta` by the quadratic form of the target, as equation 7 of [bodnar2019](@cite) states, where v0.32 divided by that of the sample mean. Every target of the library is a multiple of the vector of ones, so the three targets now give the same estimate.
- **The monotonic search of the Schur complement optimiser** refines below `tol` and reaches the boundary where the augmented block stops being positive definite, so its `gamma` can move to a value of lower variance. A repaired block is written back after the repair, so a later split augments the repaired block.
- **`UlcerIndex` and `RelativeUlcerIndex` read the weights of the prior,** as every other drawdown measure does. Under a weighted prior the index moves. Under no weights it does not.
- **The blended inverse-variance weights of a `CrossSectionalFactorPrior` with zero variances** take the limit as those variances go to zero. With half or more of the variances of an observation zero, v0.32 dropped the inverse-variance part of the row, so the row summed to `1 - lambda`, and with every variance zero it took the cap weights alone. A quantile level of the clamp that lands on an order statistic beside a zero variance gave no bound, and now gives that order statistic.
- **`MultipleRandomised`** draws each start of a window, the last one included. A seeded draw can move.
- **An entropy pooling prior over a factor prior keeps the model of the fit that its views read.** `EntropyPoolingPrior` and `MeucciEntropyPoolingPrior` over a `FactorPrior` or a `FactorBlackLittermanPrior` fitted the regression again under the posterior weights, so the scenarios moved, and a mean view missed `mu`: a view of `0.004` read `0.0040224` on one example. The posterior now weighs the same scenarios and keeps the loadings, the intercepts and the residual variances, so each mean view holds on `mu`. A nested entropy pooling prior or opinion pool keeps its model and does not solve its views again.
- **A high order prior fits its coskewness and cokurtosis under the weights of the prior that it wraps.** Over an entropy pooling prior or an opinion pool, `HighOrderPriorEstimator` and `HighOrderFactorPriorEstimator` fitted them with no weights, so a skewness or kurtosis view reached no co-moment. `HighOrderFactorPriorEstimator` also takes off the residual variances that the prior added, where it measured them again. Under equal weights nothing moves.
- **A `prior(...)` reference in a skewness or kurtosis view reads the weights of the prior.** In `EntropyPoolingPrior` and `MeucciEntropyPoolingPrior`, v0.32 read the skewness or the kurtosis of the reference from the scenarios with no weights. It now reads them under the prior probabilities `w` with `H0_EntropyPooling`, and under the weights of the prior of the stage with `H1_EntropyPooling` and `H2_EntropyPooling`, as a value at risk reference does. A view such as `sk_views = LinearConstraintEstimator(; val = "A1 == prior(A1) * 1.2")` then states a different target, so the posterior moves.
- **The covariance of an entropy pooling or opinion pooling posterior takes the correction of reliability weights,** `1 / (1 - sum(p .^ 2))`, where v0.32 took `T / (T - 1)`. Under a view, `sigma` grows by the factor `(n_eff / (n_eff - 1)) / (T / (T - 1))`, with `n_eff = 1 / sum(p .^ 2)`: by `2.2e-3` with one mean view on 60 observations. The posterior weights are `AnalyticWeights`. Give the prior `w = pweights(...)` to keep the v0.32 correction. With no view nothing moves.
- **`MissingDataFilter` reads the column shares again over the observations that its row filter keeps, until no asset drops.** v0.32 read them one time, over the whole training window. So when `row_thr` dropped an observation, a kept asset could miss more than `col_thr` of the observations that stayed. The universe moves only when both thresholds are below one and the row filter drops an observation. `alg = SinglePassFilter()` gives the v0.32 universe.
- **A `DateWalkForward` drops a fold whose test window holds no row.** Two dates of the range map to one row when the data has no row between them, for example the two days of a weekend under `period = Day(1)` over business days. v0.32 returned and counted such a fold: `DateWalkForward(5, 1; period = Day(1))` over the weekdays of 2024 Q1 gave 83 folds, and 24 of them tested no row. v0.33 gives the 59 folds that test a row, and `n_splits` counts them.
- **A date of a `DateWalkForward` range after the last timestamp ends the range under `previous = true` too.** A positive `period_offset`, or an `adjuster`, can make such a date. v0.32 mapped it to the last row, so the last fold counted as full and its test window left out the last row: `DateWalkForward(2, 1; period = Day(3), period_offset = Day(2), previous = true)` over 20 daily rows tested `[7:9, 10:12, 13:15, 16:18, 19:19]`. v0.33 tests `[7:9, 10:12, 13:15, 16:18]`, as v0.32 did under `previous = false`. State `reduce_test = true` to test the last rows, `19:20`.
- **`DimensionReductionRegression` fixes the sign of each component.** Each column of the loadings `L` whose sum is negative changes sign, so the fit no longer depends on the sign that the projection returns. v0.32 kept that sign. The factor risk contributions and the span of the loadings do not move. The `"loadings"` field of a `RegressionPanel`, and the factor weights that `FactorRiskBudgeting` and `FactorRiskContribution` read under this regression, can move.
- **`AdaptiveSubgradient` takes the step of a zero gradient in its own norm.** A `RiskLoss` gives a zero gradient while the head holds fewer than two rows. v0.32 took the Euclidean projection of the weights at such a step. v0.33 projects in `diag(delta + s)`. While no asset has mass that norm is a multiple of the identity matrix, so the step is the Euclidean projection, except on a `ProgrammeAllocationSet` with a penalty in its objective: there the weight of the penalty against the distance changes, and at `delta = 0` the step minimises the penalty and takes the weights nearest the raw step among its minimisers.
- **A projection in the entropic, Tsallis or log-barrier geometry on a `ProgrammeAllocationSet` sets each weight at or below `sqrt(eps)` to its floor**, zero unless the set states a positive floor. v0.32 raised only a negative weight to zero, so the sign of the rounding of the solver decided whether a weight that the set forces to zero could recover. Such a weight is now zero whatever the sign of the rounding, and it stays at zero.
- **`risk_contribution` and the finite-difference `risk_gradient` keep their step under a narrow weight type.** v0.32 rounded the step to the type of the weights: with `Float32` weights each contribution was about 1.3 % off, and with `Float16` weights each contribution was zero. v0.33 returns the vector in the type of the weights promoted with the step `delta`, a `Float64` by default.
- **`EntropyPoolingPrior` and `MeucciEntropyPoolingPrior` leave the weights `w` that you pass as they are.** v0.32 normalised a mutable `w` in place when you built the prior, so `v = [1.0, 3.0]; EntropyPoolingPrior(; w = pweights(v))` changed `v` to `[0.25, 0.75]`. v0.33 builds new weights of the same kind. The prior does not move.
- **A `w` that you pass to an entropy pooling prior over a nested pooling prior is the prior of the innermost scenarios.** In `EntropyPoolingPrior` and `MeucciEntropyPoolingPrior` the nested prior solves its views from your `w`, and the outer prior solves its own views from the nested posterior, as it does when you pass no `w`. v0.32 solved the outer views from your `w`, so the views of the nested prior did not reach the posterior. A nested prior that does not reweight its scenarios, such as `EmpiricalPrior`, keeps your `w`, and its result does not move.

### [If you extend the library](@id migration-0-33-extending)

- **A centring, a debias rule, a HAC floor, a rule for the timing of the volatility, a rule for the volatility of the separate correlation path, a rule for an indefinite block or a rule of the level recursion of the Mahalanobis target of your own** subtypes `AbstractCentring`, `AbstractRegimeDebias`, `AbstractHacFloor`, `AbstractHacVolatilityTiming`, `AbstractCorrelationVolatility`, `AbstractIndefiniteBlockRule` or `AbstractLevelRecursion`, which are public. A centring implements the verbs that the `# Interfaces` section of `AbstractCentring` names. One of them, `centring_law`, names the law of the deviations that the bias tables of a regime-adjusted estimator read: `PreCentred()` or `EstimatedCentring()`. A centring with a law of its own returns itself, and adds a method of `regime_bias_table` and of `mahalanobis_level_bias`, which are public, for that law.
  A debias rule implements `debiases` and `reads_dependence`, a HAC floor implements `hac_floor!`, a timing rule implements `volatility_before_update`, a rule for the volatility of the separate path implements `correlation_variance`, a rule for an indefinite block implements `indefinite_block`, and a rule of the level recursion implements `mahalanobis_recursion_ratio`.

- **A prior of your own** states its source with a method of `returns_source`, which is now public. A prior with no method reads the raw returns.
- **`LowOrderPrior`** has the fields `x_src`, `ss_gaps` and `pc` after `fpr`, so its positional constructor takes three more arguments. `prior` over a `ReturnsResult`, and the result that an online fold gives, record in `x_src` the source of the prior. A returns-matrix method records `nothing`. A Prior Result of your own records no source, and an optimiser reads its returns as raw.
- **`CoveragePolicy`** has a field `peel` after `alg`, so its positional constructor takes three arguments. The keyword constructor does not change. A peel rule of your own subtypes `AbstractPeel`, which is public, and implements `peel_assets`.
- **`CrossSectionalFactorPrior`** has twelve more fields, so its positional constructor takes 31 arguments, where v0.32 took 19. The new fields are `unseen` after `families`, `pdm` after `ce`, `srep` after `mp`, and `ofit`, `l1mask`, `lx`, `mtx_sqrt`, `ex`, `choice`, `carry`, `cache` and `x_src` after `c`. A method that dispatches on the position of a type parameter after `families` moves. The keyword constructor keeps every v0.32 keyword.
- **The thirteen estimators that take `mtx_sqrt`**, and `NormalUncertaintySet`, which takes `dc`, each have one more field, so their positional constructors take one more argument. `Variance` and `UncertaintySetVariance` also have `ratio_alg` and `corner` after `mtx_sqrt`, so they take three more. The keyword constructors do not change.
- **`CompactCovarianceUncertaintySet`** has a field `R` after `Q`, the factor of the rows that a view drops. A fitted set has no row in it. Write `CompactCovarianceUncertaintySet(; kappa, C, Q, val)` where v0.32 wrote the four positional arguments `(kappa, C, Q, val)`. A consumer of your own reads the penalty `min_z ‖C w − Q z‖² + ‖R z‖²`.
- **A radius algorithm of your own** subtypes `AbstractUncertaintyKAlgorithm` and receives the dimension of the set as a fifth argument `df`. An ellipsoid calls `k_ucs` and a norm ball calls `k_norm_ball`, which is now public, so an algorithm that a norm ball reads implements both.
- **`UlcerIndex` and `RelativeUlcerIndex`** have a field `w` after `settings`, so their positional constructors take two arguments. The keyword constructors do not change.
- **A rule for the diagonal of the Normal covariance set** subtypes `AbstractDiagonalConstruction` and implements `diagonal_sigma_shape`, which are public. **A square-root algorithm** subtypes `AbstractMatrixSquareRootAlgorithm`, which is public, and implements `matrix_square_root`.
- **A regression target of your own** subtypes `AbstractRegressionTarget`, which is now public, and implements the verbs that its `# Interfaces` section names. `CrossSectionalTargetRegression` calls `factory(tgt, w)` at each observation, and a target with no such method raises an `ArgumentError` that names the method. v0.32 called the generic `factory`, which returned the target unchanged, so the fit ignored the cross-sectional weights with no message. `StepwiseRegression` and `DimensionReductionRegression` take a target of your own, where v0.32 read `tgt.kwargs` and raised a `FieldError` when you built the estimator. `DimensionReductionRegression` reads the weights of the target with `regression_target_weights`, which is public.
- **A matrix processing estimator of your own** that a factor prior repairs under implements `matrix_processing_posdef`, which is public. It gives the positive definite matrix estimator of the repair, or `nothing` to skip it. v0.32 read the field `pdm` of the estimator by name. `CrossSectionalFactorPrior`, and `FactorPrior` and `FactorBlackLittermanPrior` with `rsd = true`, now raise an `ArgumentError` when you build them over a type with no method.
- **A cokurtosis estimator of your own** in `HighOrderFactorPriorEstimator` implements `cokurtosis_processor`, which is public, to give its matrix processing estimator, and `cokurtosis_expected_returns` for `rsd = true`. v0.32 read the field `mp` of the estimator by name, so a type with an `mp` field was processed, and a type with no `mp` field raised a `FieldError` when it was fitted. `HighOrderFactorPriorEstimator` now raises an `ArgumentError` when you build it over a type with no `cokurtosis_processor` method, under every `rsd`. A method that returns `nothing` skips the processing and, under `rsd = true`, the repair.
- **`ReturnsResult`** has the fields `ne` and `E`, the exogenous series, after `B`, so its positional constructor takes 12 arguments, where v0.32 took 10. `PredictionReturnsResult` has `ne` and `E` too, and `PricesResult` has `E`. The keyword constructors do not change.
- **More fields, so more positional arguments.** These types of v0.32 have new fields, and their keyword constructors keep every v0.32 keyword:
  - The fourteen covariance estimators `CorrelationCovariance`, `DistanceCovariance`, `GeodesicShrinkageCovariance`, `ImpliedVolatility`, `LowerTailDependenceCovariance`, `MutualInfoCovariance`, `RankOneCovariance`, `GerberCovariance`, `GerberIQCovariance`, `SmythBrobyCovariance`, `KendallCovariance`, `SpearmanCovariance`, `WindowedCovariance` and `WindowedVariance`, and the windowed expected returns, coskewness and cokurtosis, have `cache`.
  - `RegimeAdjustedExpWeightedVariance` has `hac_floor` and `debias`. `RegimeAdjustedExpWeightedCovariance` has `hac_floor`, `hac_vol_before`, `cor_vol` and `debias`. In both, and in `ExpWeightedVariance` and `ExpWeightedCovariance`, `centring` replaces `centred`. `PortfolioTarget` has `indefinite`.
  - `CrossSectionalLinearRegression` has `ex`, and `CrossSectionalTargetRegression` has `alg` and `ex`. `StepwiseRegression` has `choice`, `included` and `x_src`, and `DimensionReductionRegression` has `choice`, `proj` and `x_src`.
  - `DescriptorScores` has `nw` after `neutralise`, and `ex`. `TargetReturnForecast` has `warmup` after `cv`, and `intercept`.
  - The Descriptors that fold have `cache`. `PanelFieldRatio`, `PanelFieldLog`, `ChangeToScale` and `ChangeInIntensity` have `gt0`. `EWVolumeRatio` has `nonneg` and `gt0`, and `DaysToCover` has `nonneg`. Each new guard defaults to no guard. `EWMacroSensitivity` has `series` after `mcap`.
  - The results `CrossSectionalFactorModel` (`unseen`, `fx`, `fr`, `lambda`, `c`, `idx`, `ts`, `amr` and `hist`), `CrossSectionalRegression` (`h1`, `dc` and `lv`), `Regression` (`idx` and `ts`), `PredictionResult` (`idx`), `TargetReturnForecastResult` (`ocalib`), `FactorSummaryResult` (`nf` and `fam`) and `CovarianceForecastSummaryResult` (`step_weighting`).
  - `MissingDataFilter` has `alg` after `row_thr`, so its positional constructor takes four arguments.
- **A new order of the fields, so a new order of the positional arguments.** Four types of v0.32 list their fields in a new order that wastes no padding, and their keyword constructors do not change. `HindsightSplit` takes `start` before `prefix`. It has seven fields, as in v0.32, so a v0.32 positional call such as `HindsightSplit(true, 21, nothing, nothing, nothing, false, false)` still builds a split, with `start = true` and `prefix = 21`, and raises a `TypeError` only when the split runs. Write the call with keywords. `JuMPOptimiser` has `xbgt` after `linf`, `FactorBlackLittermanPrior` has `rsd` after `ve`, and `TargetReturnForecast` has `whole_history` and `calibrate` after `unit`.

## From v0.33 to v0.34

### [Names that were removed](@id migration-0-34-removed)

- **`AllocationSetConstraint`.** The re-solve of a `FollowTheLeader` rule with a JuMP leader passes the allocation set of the head, the set in which every allocation of the head lies, as a second block of the entry of the leader, and the type is gone. A custom constraint of yours that wrapped a set for a JuMP head of your own passes the set to the entry instead: `optimise(opt, rd; blocks = ((factory(set, w), X),))`, with the rows `X` that the set reads. `append_custom_constraint`, the prefix `:aset_` and the rule "state a kind on the set or on the held optimiser, not on both" go with it. A kind on both now gives two constraints.
- **`reduce_loadings` of a stack.** Write `reduce_exposures(fcb, Ms)` for a stack of loading matrices, `assets × factors × observations`. `reduce_loadings(fcb, M, t)` takes one loading matrix alone, and a stack raises a `MethodError`. The numbers do not move.
- **`expand_factor_mu`.** Write `expand_factor_returns(fcb, mu, t)` for a factor mean vector `mu` at observation `t`. Without `t`, the vector takes the ratios of the last observation, as before. Write `expand_factor_returns(fcb, M)` for a matrix `M` that holds one mean per observation, one per row. `expand_factor_returns` takes both forms, and the numbers do not move. A call of `expand_factor_mu` raises an `UndefVarError`.
- **`factory_child`.** Write `factory(x, args...; kwargs...)`. `factory` is a traversal, so it returns every value that has no method of its own with no change, as `factory_child` did: a data field, a number, `nothing`, a set of observation weights and a covariance estimator of `StatsBase`. It rebuilds an array of estimators, algorithms, results or covariance estimators element by element, in an array of the same shape, and it returns an array of data with no change. A call of `factory_child` raises an `UndefVarError`.
- **`orthogonal_forecast_result` and `orthogonal_forecast_step`.** An orthogonal forecast fit of your own states the regression that the member reads, with `orthogonal_forecast_regression(ofit::MyRule, cre)`, which returns `cre` or `nothing`. The prior calls `return_forecast(rfe, rd, csfm, orthogonal_forecast_regression(ofit, cre))` in the batch fit, and `return_forecast_step` with the same last argument in the carry fold. A rule that changes the fit of the member in another way returns its own return forecast estimator from `orthogonal_forecast_member`. Write `return_forecast(rfe, rd, csfm, cre)` where v0.33 wrote `orthogonal_forecast_result(OrthogonalPartCalibration(), rfe, rd, csfm, cre)`. The numbers do not move. A call of either removed name raises an `UndefVarError`.
- **The internal steps of the exponentially weighted beta Descriptors.** `EWBlockState`, `ew_beta_series`, `ew_beta_series!`, `ew_beta_reset!`, `ew_beta_output`, `ew_agg_series`, `ew_agg_vector`, `ew_beta_expand`, `ew_block_rows`, `ew_block_state`, `ew_block_copy`, `ew_beta_residual_variance`, `ew_active_returns`, `ew_macro_sensitivity_state`, `ew_macro_sensitivity_series!` and `ew_macro_carried` are gone. Write `ew_beta_state` and `ew_regression_series!` for the regression of the returns on the market, write `PortfolioOptimisers.CarriedReference(st)` for the counts that an `EWMacroSensitivityState` carries, and read `EWBetaState`, `EWMacroSensitivityState` and `EWDownsideBetaState` for the carried states. See [If you extend the library](@ref migration-0-34-extending).
- **`OrderedWeightsArrayConditionalValueatRiskRange` and `OrderedWeightsArrayTailGiniRange`.** Write `OWA_CVaR_RG(; alpha, beta)` where v0.33 wrote `OrderedWeightsArray(; w = OrderedWeightsArrayConditionalValueatRiskRange(; alpha, beta))`, and `OWA_TG_RG(; alpha_i, alpha, a_sim, beta_i, beta, b_sim)` for the tail Gini range. The two functions take the keywords and the defaults of v0.33, and they return an `OrderedWeightsArrayRange`, where v0.33 returned an `OrderedWeightsArray`. To build the range yourself, give the gain tail reversed: `OrderedWeightsArrayRange(; w1 = OrderedWeightsArrayConditionalValueatRisk(; alpha), w2 = reverse ∘ OrderedWeightsArrayConditionalValueatRisk(; alpha = beta))`, and the same with two `OrderedWeightsArrayTailGini` tails. `owa_cvarrg` and `owa_tgrg` still give the weights of each range. A call of either removed name raises an `UndefVarError`.
- **`StandardisedHighOrderMoment`.** Write `HighOrderMoment(; alg, ve)` where v0.33 wrote `HighOrderMoment(; alg = StandardisedHighOrderMoment(; ve, alg))`. The default `ve` of the wrapper was `SimpleVariance(; me = nothing)`, so `HighOrderMoment(; alg = FourthMoment(), ve = SimpleVariance(; me = nothing))` gives the v0.33 value of `HighOrderMoment(; alg = StandardisedHighOrderMoment(; alg = FourthMoment()))`. The default `ve = nothing` of `HighOrderMoment` gives the raw moment, as v0.33 did with no wrapper. The numbers do not move. A call of the removed name raises an `UndefVarError`.
- **Eleven singletons that stated a skipped step.** Write `nothing` where v0.33 wrote the singleton: `NoHacFloor()` in `hac_floor`, `RawStatistic()` in `debias` and `RawVolatility()` in `cor_vol` of the regime-adjusted moments, `NoPeel()` in `peel` of `CoveragePolicy`, `NoSlack()` in `slack` of `PassiveAggressiveMeanReversion`, `PlainGradient()` in `grad` of `MirrorDescent`, `ExponentiatedGradient` and `GradientProjection`, `NoPanelFill()` in `alg` of a panel input, `IdentityScaling()` in `scaling` and `IdentityMetric()` in `metric` of `OrthogonalUncertaintySet`, `IdentityMetric()` in `weighting` of the forecast evaluation, `NoSystematicRepair()` in `srep` of `CrossSectionalFactorPrior`, and `NoDecay()` in `decay` of `Proximity`. Where the singleton was the default, the default is now `nothing`. The numbers do not move. A call of a removed name raises an `UndefVarError`.
- **`AbstractLastObservationAlgorithm`, and `LastObservation` as a holder.** `LastObservation` is an abstract type with the two members `LastRow` and `LastActiveRow`. It is `public`, and it is not exported. Write `LastRow()` where v0.33 wrote `LastObservation()`, and `LastActiveRow()` where v0.33 wrote `LastObservation(; alg = LastActiveRow())`. `AbstractLastObservationAlgorithm`, the bound of the old field `alg`, is gone. A call of `PortfolioOptimisers.LastObservation()` raises a `MethodError`, and the bare name `LastObservation` raises an `UndefVarError`.
- **The sequential and the grid tail views of entropy pooling.** Write `SequentialTailView(; iters, tol)` where v0.33 wrote `SequentialConditionalValueatRiskView`, `SequentialEntropicValueatRiskView` or `SequentialRelativisticValueatRiskView` with the same keywords. Write `GridTailView(; pct, K, M, iters, tol, tilt_iters)` where v0.33 wrote `GridEntropicValueatRiskView` or `GridRelativisticValueatRiskView` with the same keywords. The tail measure of the view selects the formulation, so one type serves each measure. The numbers do not move. A call of a removed name raises an `UndefVarError`.
- **The four error weight finalisers.** Write `ErrorWeightFinaliser()` where v0.33 wrote `RelativeErrorWeightFinaliser()`, `ErrorWeightFinaliser(; alg = L2Norm())` for `SquaredRelativeErrorWeightFinaliser()`, `ErrorWeightFinaliser(; dev = AbsoluteWeightDeviation())` for `AbsoluteErrorWeightFinaliser()`, and `ErrorWeightFinaliser(; alg = L2Norm(), dev = AbsoluteWeightDeviation())` for `SquaredAbsoluteErrorWeightFinaliser()`. The model of a `DiscreteAllocation` registers the error row as `cerr`, where v0.33 registered `cabs_err`, `csqabs_err`, `crel_err` or `csqrel_err`. The weights and the shares do not move. `alg` also takes `LInfNorm()` and `LpNorm(; p)` with `p > 1`, and `LpNorm(; p = 1)` raises a `DomainError`. A call of a removed name raises an `UndefVarError`.
- **`OptimisticStep`.** Write `MirrorDescent(; predictor = LastGradient())` where v0.33 wrote `OptimisticStep()`, and `GradientProjection(; eta, predictor)` where v0.33 wrote `OptimisticStep(; alg = GradientProjection(; eta), predictor)`. The predictor is a field of the rule, and its default `nothing` gives no optimistic step. A transform of the gradient, such as `GradientMomentum()`, beside a predictor raises an `ArgumentError`, as the wrapper refused it. The paths do not move. A call of the removed name raises an `UndefVarError`.
- **`OptimisationCrossValidation`.** `NestedClustered` and `Stacking` hold `cv` and `scorer` as two fields. Write `NestedClustered(; cv, scorer, …)` where v0.33 wrote `NestedClustered(; cv = OptimisationCrossValidation(; cv, scorer), …)`, and the same for `Stacking`. The default of the wrapper was `cv = KFold()`, so write `cv = KFold()` where v0.33 wrote `cv = OptimisationCrossValidation()`. The weights do not move. [Calls that now raise](@ref migration-0-34-raises) lists the pairs that the constructors refuse. A call of the removed name raises an `UndefVarError`.
- **`ElasticNetPath`.** The elastic net is a regression target. Write `ElasticNet(; theta, strength = MiddleOfPath(; ratio), iters, tol)` where v0.33 wrote `ElasticNetPath(; theta, ratio, iters, tol)`, and `KernelTrendPattern(; tgt)` where v0.33 wrote `KernelTrendPattern(; path)`. The defaults are those of v0.33, so `ElasticNet()` fits as `ElasticNetPath()` did. `KernelTrendPatternTracking` also takes `ratio`. On 200 problems the coefficients do not move. `KernelTrendPattern()` does not move at `theta < 1` on the cases measured, and at `theta = 1` it moves by `1e-14` relative at most. As a target, `ElasticNet` also enters `StepwiseRegression` under `crit = :aic`, `:aicc` or `:bic`, and `DimensionReductionRegression`. A call of the removed name raises an `UndefVarError`, and the keyword `path` raises a `MethodError`.
- **The keyword and field `ucs_flag` of `NearOptimalCentering`, and the `flag` slot of `no_bounds_risk_measure` and `no_bounds_no_risk_expr_risk_measure`.** The copies without bounds that the anchors and the unconstrained centring model read keep the uncertainty sets of the risk measures and of the return terms. `expected_risk` of an `UncertaintySetVariance` and `expected_return` of an `ArithmeticReturn` with a fitted set give the worst case over the set, so each anchor is a value of the expression that the model bounds.
  With `ucs_flag = false`, v0.33 solved the anchors of minimum risk and of maximum return on the nominal moments. It computed the bounds of the region with the sets, and the centring model of `UnconstrainedNearOptimalCentering` read the nominal moments. So the bounds of the region did not match the expressions of its model. The removal does not move the numbers of the default `ucs_flag = true`. A return term with a fitted set moves the anchors, as [Results that move](@ref migration-0-34-numbers) states for `expected_return`. To centre on the nominal moments, write `Variance()` in place of the `UncertaintySetVariance`, and give the `ArithmeticReturn` no `ucs`. The keyword `ucs_flag` raises a `MethodError`, and so does a second argument to `no_bounds_risk_measure` or `no_bounds_no_risk_expr_risk_measure`.

### [Renamed keywords and changed defaults](@id migration-0-34-renames)

- **`PanelFieldTarget` takes `fields`, where v0.33 took `name`.** The field takes one field of the asset panel, a sum or a product of fields, or a descriptor estimator such as `EWVolumeRatio()`, as the `fields` of `PanelFieldScorer` does, and a sum, a product or an estimator is not a name. Write `PanelFieldTarget(; fields = "market_cap")` where v0.33 wrote `PanelFieldTarget(; name = "market_cap")`, and read `target.fields` where v0.33 read `target.name`. The v0.33 keyword raises an `UndefKeywordError`. The positional form `PanelFieldTarget("market_cap")` does not change.
- **`ProcessedJuMPOptimiserAttributes` is `ResolvedJuMPOptimiser`, and it holds its constraints in a `ResolvedConstraintBlock`.** The bundle holds `pr`, `fees`, `ret`, `sca`, `imsk` and `cbr`, the resolved constraint block of the fit. v0.33 held one field for each resolved constraint. The reads `jor.wb`, `jor.lt`, `jor.st`, `jor.lcsr`, `jor.ctr`, `jor.gcardr`, `jor.sgcardr`, `jor.smtx`, `jor.sgmtx`, `jor.slt`, `jor.sst`, `jor.sglt`, `jor.sgst`, `jor.tn` and `jor.plr` forward to the block, so `res.wb` of a JuMP Result does not change. The keyword constructor takes `pr`, `fees`, `ret`, `sca`, `imsk` and `cbr`. The verb `processed_jump_optimiser_attributes` is `resolve_jump_optimiser`, `ProcessedAttributes` is `AbstractResolved`, `ProcessedRiskBudgetingAttributes` is `AbstractResolvedRiskBudgeting`, `ProcessedAssetRiskBudgetingAttributes` is `ResolvedAssetRiskBudgeting`, and `ProcessedFactorRiskBudgetingAttributes` is `ResolvedFactorRiskBudgeting`. The v0.33 names raise an `UndefVarError`.
- **`fit_and_predict` over one split takes `train_idx`, `test_idx` and `cols` by position.** Write `fit_and_predict(opt, rd, train_idx, test_idx, cols)` where v0.33 wrote `fit_and_predict(opt, rd; train_idx, test_idx, cols)`. `cols` defaults to `:`. To read a stepped estimator or pipeline out, pass `nothing` as `train_idx`: `fit_and_predict(opt, rd, nothing, test_idx)`. The form on a result ignores `train_idx`. Each form passes its keywords to `predict`, so a keyword that `predict` does not take raises a `MethodError`. On a result, v0.33 dropped such a keyword with no error. The forms over a scheme, `fit_and_predict(opt, rd, cv; cols, ex, id)`, do not change.
- **Every scalariser field and keyword defaults to `nothing`, where v0.33 defaulted to `SumScalariser()`.** This holds for the `sca` of `JuMPOptimiser`, `HierarchicalRiskParity`, `RiskLoss`, `MeanReturnRiskRatio`, `ExpectedReturnRiskRatio` and the Results that copy it, for `scai` and `scao` of `HierarchicalEqualRiskContribution`, for `sca1` and `sca2` of `NonOptimisationRiskRatio`, and for the `sca` keyword of `expected_risk`, `expected_ratio`, `risk_contribution` and their siblings. With a vector of risk measures, `nothing` gives the sum, so no number moves. A read of the field, such as `opt.sca isa SumScalariser`, now reads `nothing`. Every slot still takes `SumScalariser()`.
- **The field `pa` of a JuMP Result is `jor`, and the field `prb` of a risk budgeting Result is `rbr`.** Read `res.jor.pr` where v0.33 read `res.pa.pr`, `res.jr.jor` where v0.33 read `res.jr.pa`, and `res.rbr.rr` where v0.33 read `res.prb.rr`. The keyword of `JuMPOptimisationResult` is `jor`, and the keyword of `RiskBudgetingResult` and `RelaxedRiskBudgetingResult` is `rbr`. A read through the forward rule, such as `res.pr`, `res.wb` or `res.rkb`, does not change. `res.pa` and `res.prb` raise a `FieldError`.
- **Three range keys of the JuMP model follow `<base>_range_risk_`.** Read `model[:drcvar_range_risk_1]` where v0.33 read `model[:drcvar_risk_range_1]`, `model[:evar_range_risk_1]` where v0.33 read `model[:evar_risk_range_1]`, and `model[:genvar_range_risk_1]` where v0.33 read `model[:genvar_range_1]`. The keys of the upper bound of each of the three ranges change with them. `range_risk_key(r)` gives the key of every range that decomposes. The numbers do not move.
- **The four fee rows of the model of a `DiscreteAllocation` are vector rows.** In `res.l_model` and `res.s_model`, `model[:cftn_ub]`, `model[:cftn_lb]`, `model[:cb_ub]` and `model[:cb_lb]` are each one `ConstraintRef` of a vector-valued row, where v0.33 held a vector with one row for each asset. `JuMP.value` and `JuMP.dual` of the entry give the vector of v0.33 values, and `model[:cftn_ub][i]` raises a `MethodError`. The shares do not move.
- **`supports_precomputed_returns` takes the kind of the measure last.** Write `supports_precomputed_returns(r, rk)` where v0.33 wrote `supports_precomputed_returns(rk, r)`, with `rk` a `NetReturnsInput`, a `WeightsInput` or a `WeightsReturnsFeesInput`. `rk` defaults to `risk_input_kind(r)`, so `supports_precomputed_returns(r)` does not change, and a measure of yours still declares its own one-argument method. The v0.33 order raises a `MethodError`. The answers do not change.
- **`cross_sectional_warmup` takes the name of each factor.** Write `cross_sectional_warmup(X, Ms, emsk, nf)` where v0.33 wrote `cross_sectional_warmup(X, Ms, emsk)`, with `nf` the name of each column of `Ms`, as `ax.nf` of `cross_sectional_factor_axis` gives it. The exposure history of the observed factors, `Zo`, is a fifth argument, and `nf` then names the columns of `Zo` after those of `Ms`. The v0.33 call raises a `MethodError`, and an `nf` of another length raises a `DimensionMismatch`. The count of cold observations does not change. When every observation is cold, the refusal names each factor whose exposure history holds no finite value, such as `"momentum"` or `"industry=Energy"`.
- **`EWBeta`, `EWMarketBeta`, `EWMacroSensitivity`, `EWDownsideBeta`, `EWResidualVolatility` and `EWResidualDownsideVolatility` take no `min_val`.** The floor that v0.33 added to each denominator is gone, because a beta is now `NaN` where its denominator does not vary, as [Results that move](@ref migration-0-34-numbers) states. Delete the keyword. `EWResidualVolatility` and `EWResidualDownsideVolatility` take `beta_min_obs = 10` in its place, the number of valid observations that the beta of an asset needs before a residual is formed from it. The positional constructor of `EWResidualVolatility` takes `beta_min_obs` after `beta_decay`.
- **`JamesStein` and `BayesStein` clamp their shrinkage intensity by the new field `intensity`, whose default `UnitIntervalIntensity()` clamps it into ``[0, 1]``.** v0.33 used the raw intensity of the formula. On a sample whose raw intensity is outside ``[0, 1]``, the default moves the expected returns. One strong common factor gave `JamesStein` a raw intensity of `-25865`, and means close to the grand mean gave `26.6`. The intensity of `BayesStein` is in ``(0, 1]`` under a positive semidefinite covariance, so its default moves only under an indefinite covariance. Write `intensity = nothing` to keep the raw intensity of v0.33. `NonNegativeIntensity()` clamps at zero alone. `SteinShrinkage` does not read the field.
- **The default `subset_size` of `SubsetResampling` is `PowerSubsetSize()`, which keeps `round(N^0.8)` assets in each subset.** v0.33 kept the fraction `0.8 N`. On 100 assets a subset now holds 40 assets, where v0.33 held 80, so the weights move. Write `subset_size = 0.8` to keep the subsets of v0.33. `PowerSubsetSize(; p)` takes another power in ``(0, 1]``.
- **`covariance_forecast_compare` and `log_wealth_regret` test the mean of the loss difference with the test estimator in the keyword `mt`, where v0.33 took `lags`.** v0.33 divided the mean difference by a Newey-West variance at a fixed number of lags, and read a normal law. That test rejects too often. On a null MA(1) difference with a break in the volatility, at a nominal 5 %, the test at one lag rejected 9.4 % of the draws at 60 steps and 9.6 % at 240 steps. The default `mt = WildBootstrapMeanTest()` rejects 5.2 % and 4.9 %, and `OverlapMeanTest()` is the rule of zero lags. `CovarianceForecastComparisonResult` and `LogWealthRegretResult` hold `t_stat`, `p_value`, `mean_ci_lower` and `mean_ci_upper`, where v0.33 held `variance`, `z`, `p` and `lags`. The keyword `lags` raises a `MethodError`, and `res.z` raises a `FieldError`. A step that one side did not score is missing at its position, and two evaluations that share no scored step raise an `IsEmptyError`.
- **`Skewness` and `Kurtosis` read their comoment matrix, and lose the fields that only their functors read.** `Skewness` keeps `settings` and `sk`, and loses `w`, `mu`, `ve` and `pe`. `Kurtosis` keeps `settings`, `kt`, `N`, `alg` and `mtx_sqrt`, and loses `w`, `mu`, `alg1` and `pe`. `alg2` of `Kurtosis` is `alg`, so write `Kurtosis(; alg = QuadRiskExpr())` where v0.33 wrote `Kurtosis(; alg2 = QuadRiskExpr())`. Give a prior estimator to the slot, as in `Kurtosis(; kt = HighOrderPriorEstimator())`, where v0.33 wrote `pe`. The centre, the observation weights and the semi moment belong to the estimator of the matrix, such as `Cokurtosis(; w, alg = SemiMoment())`. A removed keyword raises a `MethodError`. Each value that the v0.33 functor read from the returns has a measure of its own:
  - `Skewness(; w, mu)` is `ThirdCentralMoment(; w, mu, ve = SimpleVariance())`.
  - `Kurtosis(; w, mu, alg2 = QuadRiskExpr())` is `HighOrderMoment(; w, mu, alg = FourthMoment())`.
  - `Kurtosis(; w, mu)` is `LowOrderMoment(; w, mu, alg = EvenMoment())`.
  - `alg1 = SemiMoment()` is `FourthMoment(; alg = SemiMoment())` or `EvenMoment(; alg = SemiMoment())`.

  On 250 observations of 5 assets, eight of the nine forms give the v0.33 value bit for bit. `Kurtosis(; w)` against `LowOrderMoment(; w, alg = EvenMoment())` is `4.2e-16` apart. [Results that move](@ref migration-0-34-numbers) states the value of the two functors.
- **`EWMean`, `EWMomentum` and `ExpWeightedExpectedReturns` take `debias = ZeroStartDebias()`.** The default divides the state of the recursion, which starts at zero, by the sum of its weights `1 - decay^n`. `ExpWeightedExpectedReturns` divided in v0.33 too, so its default result does not move. `EWMean` and `EWMomentum` did not divide in v0.33, and [Results that move](@ref migration-0-34-numbers) states how their values move. `debias = nothing` keeps the undivided state, which shrinks the mean of an asset with a short history toward zero. The new field comes before `cache`, so a positional call of the inner constructor takes one more argument, and the type of each estimator takes one more parameter, before the type of `cache`. A positional call of v0.33 raises a `MethodError`.
- **`GradientMomentum`, `RootMeanSquareGradient` and `AdaptiveMomentGradient` take `debias = nothing`, and `EGE`, `EGR` and `EGA` take the keyword `debias`.** The default reads each moving average undivided, as v0.33 did, so no default result moves bit for bit. `debias = ZeroStartDebias()` divides each average by `1 - gamma^k`, where `k` counts the steps since the seed of the averages, as Adam does. `EGA(; gamma1 = 0.9, gamma2 = 0.999, debias = ZeroStartDebias())` is the exponentiated gradient under Adam. The new field comes last, so a positional call of the inner constructor takes one more argument, and the type of each transform takes one more parameter, last. A transform prints one more field.
- **`DriftedWeights` has no field `wd`.** Write `DriftedWeights()` where v0.33 wrote `DriftedWeights(; wd = SelfFinancingDrift())`, the default. `SelfFinancingDrift` was the one drift of the library, so `DriftedWeights()` gives every drift of v0.33. The keyword `wd` raises a `MethodError`. A previous-weights source of your own states its drift with a method `held_weights_drift(::Nothing, ::MySource)`, which is public.
- **`ImpliedVolatility` has no field `mp`.** A covariance estimator takes no matrix processing. Write `PortfolioOptimisersCovariance(; ce = ImpliedVolatility(; ppy, …), mp)` where v0.33 wrote `ImpliedVolatility(; ppy, …, mp)`. The keyword `mp` raises a `MethodError`. The default no longer repairs the matrix, as [Results that move](@ref migration-0-34-numbers) states.
- **`OrderedWeightsArrayRange` has no field `rev`, and it stores a given `w2` as given.** v0.33 reversed a given `w2` unless `rev = true`, and its default `w2` was `owa_tg`. Write `w2 = reverse(v)`, or `w2 = reverse ∘ f` for a builder, where v0.33 wrote `w2 = v` or `w2 = f`. Write `w2 = v` where v0.33 wrote `w2 = v, rev = true`. With no `w2`, v0.34 stores the reversal of `w1`, where v0.33 stored the reversal of `owa_tg`. Write `w2 = reverse ∘ owa_tg` to keep the v0.33 range of `OrderedWeightsArrayRange(; w1)`. A v0.33 call with a `w2` and no `rev`, or with a `w1` alone, builds and gives another result with no error. `OrderedWeightsArrayRange()` does not move, and the keyword `rev` raises a `MethodError`.
- **`OWAJuMP` defaults `sc` and `so` to `nothing`, where v0.33 defaulted each to `1.0`.** `nothing` resolves to the scale of the objective. `sc` resolves to `1.0`. `so` resolves to `1e-3` under `MaximumEntropy`, the default `alg`, and to `1.0` under the other objectives. A number that you state wins. So under another objective the resolved scales are those of v0.33. A read of the field, such as `ow.so == 1.0`, now reads `nothing`. Under `MaximumEntropy` the objective is new, as [Results that move](@ref migration-0-34-numbers) states. On 15 programmes, with `T` from 50 to 1000 and `k` from 4 to 6, the default `OWAJuMP(; slv)` falls back to `ncrra_weights` on none, and a stated `so = 1.0` falls back on 11.

### [Calls that now raise](@id migration-0-34-raises)

| Call | v0.33 | v0.34 |
| --- | --- | --- |
| `Covariance`, `Coskewness`, `Cokurtosis`, `SecondMoment`, `EvenMoment`, `FourthMoment`, `EWVolatility` or `EWResidualVolatility` with an `alg` that is a Gerber, Smyth-Broby or Gerber IQ algorithm or a shrinkage target, such as `Covariance(; alg = IdentityTarget())` | Built the estimator. `cov` then overflowed the stack, and `coskewness` and `cokurtosis` raised a `MethodError`. | Raises a `TypeError` when you build the estimator. The `alg` of these types is `FullMoment()` or `SemiMoment()`. Give a Gerber algorithm to `GerberCovariance`, `SmythBrobyCovariance` or `GerberIQCovariance`, and a shrinkage target to `GeodesicShrinkageCovariance`. |
| `EWResidualVolatility` or `EWResidualDownsideVolatility` with a `ce` whose every window holds an observation before the beta of each asset exists, such as `ce = Covariance()`, `SimpleVariance()`, `PortfolioOptimisersCovariance()`, `WindowedVariance()`, which has no window, or `WindowedVariance(; window = collect(1:60))` | Built the estimator, and `descriptor` answered. v0.33 formed a residual from the first observation, so `Covariance()` and `SimpleVariance()` gave a finite value at 117 of the 120 cells of a panel of 40 observations of 3 assets with no gap. `PortfolioOptimisersCovariance()` raised `ArgumentError: matrix contains Infs or NaNs`. | Raises an `ArgumentError` when you build the estimator. The residual of an asset is `NaN` until its beta exists, see `beta_min_obs` under [Renamed keywords and changed defaults](@ref migration-0-34-renames). The series of a plain estimator keeps no asset with a `NaN` in its window, so such a `ce` would give `NaN` at every cell. Pass the default `ce`, an `ExpWeightedVariance`, an `ExpWeightedCovariance`, a `SimpleVariance` or a `Covariance` with `cvg = CoveragePolicy()`, a `PortfolioOptimisersCovariance` over one of them with no step in its `mp`, such as `mp = MatrixProcessing(; pdm = nothing)`, or a windowed estimator with an integer window, such as `WindowedVariance(; window = 60)`. A composite with the default `mp` passes the constructor, and `descriptor` then raises `ArgumentError: matrix contains Infs or NaNs` on the `NaN` row of the warm-up, as the docstring of `PortfolioOptimisersCovariance` states. An index window is admitted when its first index is at least `max(beta_min_obs, 2)`. |
| `JuMPOptimiser` or `ProgrammeAllocationSet` with an empty vector in `lcse`, `smtx`, `sgmtx` or `ple`, and `FactorRiskContribution` with an empty `frc_ple`, such as `lcse = LinearConstraintEstimator[]` | Built the estimator. `optimise` of a `MeanRisk` on such a `JuMPOptimiser` then raised a `MethodError`, or a `TypeError` for `ple`. | Raises an `IsEmptyError` that names the field when you build the estimator, as an empty `tn` or `cte` does. Pass `nothing` for no constraint. |
| A `NearestQuantilePrediction` called with a sign, `scorer(ppred, -1)`, and `quantile_by_measure(...; sign = -1)` | Multiplied the risk of each path by the sign. | Raises a `MethodError`. The orientation of each measure now comes from `bigger_is_better`, so remove the sign. A call with `sign = -1` for a measure of which a bigger value is better selects the same path without it. |
| `NearestQuantilePrediction` or `quantile_by_measure` with the reduction of a vector of measures in `r_kwargs`, such as `r_kwargs = (sca = MaxScalariser(),)`; `sort_by_measure(ppred, r)`, `sort_by_measure(ppred, r; sca = …)` and `quantile_by_measure(ppred, r, q; …)`; and the positional constructor `NearestQuantilePrediction(r, q, r_kwargs, q_kwargs)` | Passed `r_kwargs.sca` and the keyword `sca` to `expected_risk`, which reduced the vector with it. A call with no `sca` reduced it with `SumScalariser()`. | `r_kwargs.sca` raises a `ConflictingArgumentError`, and the other calls raise a `MethodError`. The reduction is the field `sca` of `NearestQuantilePrediction`, `NearestQuantilePrediction(; r, sca = MaxScalariser())`, and the first argument of the two verbs, `sort_by_measure(MaxScalariser(), ppred, r)` and `quantile_by_measure(MaxScalariser(), ppred, r, q)`. For one measure the reduction is inert, so pass `SumScalariser()` or `nothing`. |
| `GridSearchCrossValidation` or `RandomisedSearchCrossValidation` with a reduction in `kwargs`, such as `kwargs = (sca = MaxScalariser(),)`; and the positional constructors of the two searches | Passed `kwargs.sca` to `expected_risk`, where it was inert on the one measure that `r` took. The positional constructors took `r` and then `scorer`. | `kwargs.sca` raises a `ConflictingArgumentError` that names `r_sca`. The reduction of a vector of measures is the new field `r_sca`, `GridSearchCrossValidation(p; r = [ConditionalValueatRisk(), MeanReturn()], r_sca = MaxScalariser())`. The positional constructors take `r_sca` after `r`, so a positional call of v0.33 raises a `MethodError`. The keyword constructors keep their meaning. |
| `SearchCrossValidationResult(; opt, ranked, …)` with an `opt` that is not `ranked[1]` | Built the Result. | Raises a `DimensionMismatch`. `opt` is the winner, `ranked[1]`, as `idx` is `rank_idx[1]`. Pass `ranked` with `opt` first, or omit `ranked`, which defaults to `[opt]`. |
| `FiniteAllocationInput` with an infinite price, such as `prices = [10.0, Inf, 20.0]` | Built the input. `GreedyAllocation` then gave a `NaN` cash with an `OptimisationSuccess`, and `DiscreteAllocation` raised an `ErrorException` from JuMP. | Raises a `DomainError` when you build the input. Write an absent price as `NaN`. |
| `EntropyPoolingPrior` or `MeucciEntropyPoolingPrior`, and an `OpinionPoolingPrior` of them, with a `sets` whose asset list has more or fewer names than `X` has columns | Raised a `DimensionMismatch` from a matrix product, which named no field. | Raises a `DimensionMismatch` that names `pe.sets.dict[pe.sets.xkey]` and both lengths, as `BlackLittermanPrior` does. The names still map to the columns of `X` by their position in the list. |
| `EntropyPoolingPrior` or `MeucciEntropyPoolingPrior` with a view row that no reweighting of the scenarios meets, such as a mean target above the largest return of its asset, or a row that only a posterior with a zero on the support meets, such as a mean target equal to that largest return | Failed in the numerics with an error that named no view, and the type of the error changed with the size of the miss. The default `OptimEntropyPooling` raised an `ArgumentError`, such as `matrix contains Infs or NaNs` or `weights cannot contain Inf or NaN values`, or a `DomainError` from `sqrt`. `JuMPEntropyPooling` raised `Entropy pooling optimisation failed`. Two such views returned a posterior with no error: a mean target on the edge of its band put all the mass on one scenario, with `kld = 6.92`, and a correlation view outside its band under `H1_EntropyPooling` gave `kld = 6.22`. | Raises a `DomainError` that names the view and the values that a reweighting of the scenarios reaches, on both routes. A row that is constant on the support passes when its target is that constant, as in v0.33. Two rows that each pass alone and that no posterior meets together raise as in v0.33, unless you give solvers to the new field `diagnose`: the fit then raises a `DomainError` that names the view fields, see [If you extend the library](@ref migration-0-34-extending). |
| `prior` or `optimise` on a `ReturnsResult` with names, where a `UniverseSets` of the estimator lists the assets in another order than `rd.nx`, or lists a name that `rd.nx` does not have, such as `sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))` with `rd.nx == ["A", "C", "B"]` | Fitted. A name resolved to its position in the list, so each view, bound and group bound the column at that position, which `rd` names differently. Only the `sets` of a `JuMPOptimiser` was checked. | Raises an `ArgumentError` that names the first position where the lists differ, or a `DimensionMismatch` when the lengths differ. The check reads every `UniverseSets` of the prior and of the optimiser, and the factor key against `rd.nf`. A universe in the factor prior of a `FactorPrior`, a `FactorBlackLittermanPrior` or an `AugmentedBlackLittermanPrior` names the factors of `rd`. Build the list from `rd.nx`, as in `Dict("nx" => rd.nx)`. |
| A moment, a regression, a Descriptor, a forecast, a distance or a diagnostic called with a bare integer matrix, such as `cov(ExpWeightedCovariance(), X)`, `mean(ExpWeightedExpectedReturns(), X)` or `var(RegimeAdjustedExpWeightedVariance(), X)` with `X::Matrix{Int}` | Converted the data to `Float64` and gave the fit of the float copy. | Raises, usually an `InexactError` or a `MethodError`. These kernels take the type of their data, and an integer holds no fraction and no `NaN`. Build a `ReturnsResult` or a `PricesResult`, which converts integer data once, or pass `float.(X)`. `Rational` data are unchanged, and an integer stays where it is the natural type: a share count, a lot size, a cardinality, a count, an index, a `Bool` mask, the codes of a `CategoricalPanelField`. |
| `clusterise` of a hierarchical or a k-means clustering, and a fit of `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` or `NestedClustered`, on a distance with a `NaN` between two assets, such as two assets that share too few observations under a reader with `CoveragePolicy(; peel = nothing)` | The hierarchical clustering raised `ArgumentError: Distance matrix should be symmetric.` from `Clustering.hclust`, and the k-means clustering raised `ArgumentError: weights cannot contain Inf or NaN values` from `Clustering.kmeans`. | Raises a `DomainError` that names the first `NaN` cell and its cause, two assets that share too few observations. |
| A weight finaliser, or `opt_weight_bounds`, on integer weights with an absent bound, such as `opt_weight_bounds(IterativeWeightFinaliser(), WeightBounds(; lb = nothing, ub = 1), [2, 1, 0])` | Read the absent bound as an infinity and gave the projection of the float copy. | Raises an `ArgumentError` that names the element type. An absent bound is an infinity of the element type of the weights, and an integer type has none. Pass float weights. |
| `FollowTheLeader` whose held estimator has a fallback of another kind, such as `FollowTheLeader(; opt = MeanRisk(; opt = JuMPOptimiser(; slv), fb = EqualWeighted()))`, or a precomputed result in its fallback chain | Built the rule. A fallback leader solved without the allocation set of the head, so a cap of 0.2 on the set gave a weight of 0.9999999937 on one asset. | Raises an `ArgumentError` that names the member. Each member of the chain must have the kind of the held estimator: a JuMP estimator under a JuMP estimator, and a `BestConstantRebalancedPortfolio` under a `BestConstantRebalancedPortfolio`. |
| `FactorRiskContribution` with a `SemiDefinitePhylogeny` or a `SemiDefinitePhylogenyEstimator` in the `ple` of its `JuMPOptimiser`, alone, in a vector or in a schedule, such as `FactorRiskContribution(; opt = JuMPOptimiser(; slv, ple = SemiDefinitePhylogeny(; A, p = 0.05)))` | Built the estimator, and solved with no row of the phylogeny and no message. The weights were those of `ple = nothing`, so the linked pairs kept their weight. | Raises an `ArgumentError` when you build the estimator. The head solves for the factor weights and writes no lift of the asset weights, so the phylogeny could add no row. Put a phylogeny of the factors in `frc_ple`. An `IntegerPhylogeny` in `opt.ple` still applies. |
| `OnlinePortfolioSelection` with a `FollowTheLeader` whose held estimator, or a member of its fallback chain, is a `FactorRiskContribution`, and a `ProgrammeAllocationSet` whose `ple` holds a `SemiDefinitePhylogeny` or a `SemiDefinitePhylogenyEstimator` | Built the head. The rows of the phylogeny sat on a lift of the asset weights that no term held down and that took no penalty, so they bound nothing. | Raises an `ArgumentError` when you build the head, as `FactorRiskContribution` refuses a semidefinite phylogeny in `opt.ple`. Put the phylogeny on a `MeanRisk` leader, or use an `IntegerPhylogeny` on the set. |
| `FollowTheLeader` whose held JuMP optimiser has a net budget that excludes one, such as `bgt = 0.5` or `bgt = BudgetRange(; lb = 1.1, ub = 1.2)`, or a `BudgetCosts` or a `BudgetMarketImpact` in `bgt`, also as an entry or the `default` of a `TimeDependent` schedule | Built the rule. With `bgt = 0.5` the leader solved at no step, and the head traded nothing, so on 40 rows of three assets it played its drifted start allocation, `[0.3919, 0.3328, 0.2754]`. With `bgt = BudgetCosts(; bgt = 1.0, w = fill(1 / 3, 3), vp = 0.01, vn = 0.01)` the leader stayed at the reference `[1/3, 1/3, 1/3]`. | Raises when you build the rule: a `DomainError` for a number or a range, and an `ArgumentError` for a cost estimator. The head owns the budget of one, so write `bgt = nothing` or `bgt = 1` on the held optimiser. A function schedule raises at the first fold whose value excludes one. |
| `JuMPOptimiser` whose gross budget `gbgt` has an upper end below the least magnitude of the net budget, such as `JuMPOptimiser(; slv, bgt = 1.0, gbgt = 0.5, wb = WeightBounds(; lb = -1, ub = 1))`, and a `ProgrammeAllocationSet` whose `gbgt` has an upper end below one | Built the optimiser, and its solve gave an `OptimisationFailure`, because the gross exposure is at least `abs(sum(w))`. | Raises an `ArgumentError` that names both budgets when you build it. |
| `OnlinePortfolioSelection` with a `ProgrammeAllocationSet` and a `FollowTheLeader` whose held estimator, or a member of its fallback chain, is a `NearOptimalCentering` under its default `alg = UnconstrainedNearOptimalCentering()` | Built the head. The centring model of the leader dropped rows of the set, and the rule plays the leader with no projection at `gamma = 0`, so the head played an allocation outside its set. On 80 rows of eight assets and a set with the row `a + b <= 0.05`, the head played `a + b = 0.2054`. | Raises an `ArgumentError` when you build the head, also for an expert of an `ExpertMixture` and for an entry of a schedule on `set`. Write `alg = ConstrainedNearOptimalCentering()`, which keeps every row of the set, or use a `BoundedAllocationSet` for bounds alone. |
| `ConstantRebalancedPortfolio` with a target `w` whose element type is not a number, such as `w = Any[0.5, 0.5]` | Built the rule when the elements were numbers. A vector of another element type raised an error from `sum`. | Raises a `TypeError` when you build the rule. The bound of `w` is a vector of numbers. Pass `[0.5, 0.5]`. |
| `covariance_forecast_summary` or the keyword constructor of `CovarianceForecastSummaryResult` with a level that is not a real number, such as `levels = ("a",)` | `covariance_forecast_summary` raised a `MethodError` from `zero`. The constructor built the Result. | Raises a `TypeError` at the keyword `levels`. Pass a tuple or a vector of real numbers, such as `(0.95, 0.99)`. |
| A `PerformanceSummaryResult` built by hand with an `alpha` outside ``(0, 1)``, a `ppy` that is not positive, an `rf` that is not finite, a negative count, deviation, turnover or exposure, a `risk` that does not have the names of `measures`, or a field of an entry that does not have the shape of `n_periods` | Built the Result. The constructor checked no value. | Raises a `DomainError` for a value outside its domain, an `ArgumentError` for the names of `risk`, and a `DimensionMismatch` for a shape. The shape of a field is one value for one entry, or one vector entry for each series. A summary that `performance_summary` builds does not change. |
| A linear constraint row whose coefficients are all zero under `strict = true`, such as `linear_constraints(LinearConstraintEstimator(; val = "A - A <= 0.1"), sets; strict = true)`, also in a Black-Litterman view, a centrality constraint and a precomputed `LinearConstraint` in an `ExposureConstraintEstimator` | Raised an `ArgumentError`. A precomputed `LinearConstraint` in an `ExposureConstraintEstimator` kept a row that the loadings made all zero, and `strict = true` did not raise. | Raises an `IsZeroError`, a `PortfolioOptimisersError`. Catch `IsZeroError` where you caught `ArgumentError`. `strict = false` warns and drops the row, as in v0.33, and the precomputed route drops it too. An unknown name still raises an `ArgumentError`. |
| `owa_tg`, `owa_tgrg`, `OrderedWeightsArrayTailGini`, `OWA_TG` or `OWA_TG_RG` with `a_sim < 2` or `b_sim < 2`, such as `owa_tg(10; a_sim = 1)` | `owa_tg` raised an `ArgumentError` from `range`. `OrderedWeightsArrayTailGini(; a_sim = 1)` built the measure, and a call of it failed. | Raises a `DomainError`. The grid of a tail Gini needs two points, so `a_sim = 2` and `b_sim = 2` are the smallest values. |
| `cov` or `cor` of `ImpliedVolatility` with a negative entry or a gap in `iv` | A gap raised an `IsNonFiniteError`. A negative entry passed, and on the premium path a negative last entry gave a negative volatility, whose sign the conversion to a covariance hid. | Raises a `DomainError` for each, under both algorithms. A zero entry passes. |
| `ImpliedVolatilityRegression` on data that give three or four windows, with a zero `iv` on the last row of a window, or with a window of constant returns | Three windows gave a fit with no unique coefficients, and four windows a fit with no residual. A zero `iv` on the last row of an earlier window, and a window of constant returns, raised `ArgumentError: matrix contains Infs or NaNs` from the solve. A zero `iv` on the last row of the sample predicted a volatility of zero. | Raises a `DomainError`. The fit needs more than four windows, and it takes the logarithm of each implied and realised volatility that it reads, so each must be positive. The message names the count of windows, or the value, the asset and the window. A zero `iv` on a row that ends no window is not read. |
| `RegimeAdjustedExpWeightedVariance` or `RegimeAdjustedExpWeightedCovariance` with a `regime_decay` outside ``(0, 1)``, `LogRegimeAdjusted` with an `x` or a `y` that is not positive, `FirstMomentRegimeAdjusted` with an `x` that is not positive, and a `regime_method` of your own under `debias = ExactDebias()` or `debias = LawDebias()` | Built the estimator. At `regime_decay = 1` the regime state froze, a zero parameter gave a `NaN` or an infinite multiplier, and a method of your own failed in the fit. | Raises when you build the estimator: a `DomainError` for a value, and an `ArgumentError` for a method of your own. The two bias corrections read the moments of the methods of the library alone, so a method of your own takes `debias = nothing`, the raw statistic. |
| A matrix in `TurnoverEstimator.val`, `RiskBudgetEstimator.val`, `ThresholdEstimator.val`, `WeightBoundsEstimator.lb` or `ub`, or `FeesEstimator.l`, `s`, `fl` or `fs`, such as `WeightBoundsEstimator(; lb = [0.1 0.2; 0.3 0.4])` | Built the estimator. Its resolution then raised a `TypeError`, because the result holds a number or a vector. | Raises a `TypeError` at the keyword. Each slot takes a number, a vector of numbers, a pair, a value of many estimators, or a `VectorAbstractEstimatorValueAlgorithm`. |
| `PowerNormValueatRisk`, `PowerNormDrawdownatRisk` or `RelativePowerNormDrawdownatRisk` with `p = 1` | Built the measure. The power cone of order one is degenerate, so `PRM` returned `NaN`. | Raises a `DomainError`. At `p = 1` the measure equals the conditional measure of the same series, such as `ConditionalValueatRisk`, so use that measure. |
| The functor of `GenericValueatRiskRange` on a vector of returns, `r(X * w)`, with a `ValueatRisk(; alg = DistributionValueatRisk())` tail | Raised a `DimensionMismatch`, or returned a wrong value when `X` had as many observations as assets. | Raises an `ArgumentError`, because such a tail reads the weights. Call `r(w, X, fees)` or `expected_risk(r, w, X)`, as [Calls that now answer](@ref migration-0-34-answers) states. |
| `PricesResult` with a repeated timestamp | Built the result. `port_opt_view` then found each row by its timestamp, so a view returned the wrong rows. | Raises an `ArgumentError` that names the count and the first repeat, as `ReturnsResult` does. |
| `L1UncertaintySet` or `SignedL1UncertaintySet` with an infinite entry in `sd` | Built the set. A `NaN` entry raised a `DomainError`. | Raises an `IsNonFiniteError` for a `NaN` or an infinite entry. A zero entry builds, as [Calls that now answer](@ref migration-0-34-answers) states. |
| A `FeatureDistance` under `StackObservations` with a `WeightedHamming`, `PeriodicEuclidean`, `Mahalanobis` or `SqMahalanobis` metric, on a pair of assets that shares fewer rows than the window | Raised a `DimensionMismatch` from Distances.jl. | Raises an `ArgumentError` that names the method of `stack_rescale` to add for the metric, or tells you to use `AggregateDistances`. |
| `BlackLittermanViews` with a repeated entry in `excl`, an entry outside `1:(length(Q) + length(excl))`, or a vector `views_conf` of the length of the kept views under an `excl` | Built the views. A `views_conf` of the kept length passed, and its first entry applied to every kept view, so the other confidences were lost with no error. | Raises an `ArgumentError` for a repeat, a `DomainError` for an entry out of range, and a `DimensionMismatch` for `views_conf`. `views_conf` has one entry for each view that you wrote, `length(Q) + length(excl)`. |
| `Kurtosis(; alg1 = SemiMoment())`, and every call that passes `alg1` to `Kurtosis` | Built the measure. `alg1` set the moment of the functor alone. The JuMP model read the cokurtosis of `kt` or of the prior, so under `alg1 = SemiMoment()` the model and the functor disagreed. | Raises a `MethodError`. The functor and the model both read `kt`. Write `Kurtosis(; kt = Cokurtosis(; alg = SemiMoment()))` for the semi fourth moment. |
| `owa_l_moment(T, k)` with `k > T`, such as `owa_l_moment(5, 6)` | Returned weights of `NaN`, because no subset of `k` observations exists. | Raises a `DomainError`. The L-moment of order `k` weighs `k` order statistics at a time, so `1 <= k <= T` must hold. |
| `owa_gmd(T)` with `T < 2`, and `OrderedWeightsArray()` on one observation | `owa_gmd(1)` returned the range `NaN:Inf:NaN`. `OrderedWeightsArray()([0.01])` returned `NaN`, and a JuMP model on one observation stopped at a `NaN` coefficient. | Raises a `DomainError`. The Gini mean difference averages over the pairs of distinct observations, and one observation has no pair. |
| `OrderedWeightsArray` or `OrderedWeightsArrayRange` with a weight vector whose length is not the count of observations, such as `OrderedWeightsArray(; w = owa_cvar(100))` on 39 observations, in a JuMP model or in a call of the measure | The default `ApproxOrderedWeightsArray()` read only the sum, the extremes and the norms of the vector, so it solved another problem with no error. `ExactOrderedWeightsArray()` and `SortingNetworkOrderedWeightsArray()` raised a `DimensionMismatch` that named no field, and a call of the measure raised one from `dot`. | Raises a `DimensionMismatch` that names the field, `w`, `w1` or `w2`, and the count of observations, under each formulation and in a call of the measure. A function in the field, such as the default, takes the count of observations, as in v0.33. |
| `TurnoverRiskMeasure` with a `NaN` or an infinite entry in `w` | Built the measure. | Raises a `DomainError` when you build the measure. |
| `ThirdCentralMoment` with a `NaN` or an infinite `mu`, a number or an entry of a vector | Built the measure. | Raises an `IsNonFiniteError` when you build the measure, as `MedianAbsoluteDeviation` and `Kurtosis` do. |
| `bounds_risk_measure(rs, ubs)` with a vector of measures and a vector of bounds of another length, such as `bounds_risk_measure([ConditionalValueatRisk()], [0.1, 0.2, 0.3])` | Broadcast the measures over the bounds. One measure and three bounds gave three copies of the measure, and other lengths raised the `DimensionMismatch` of the broadcast. | Raises a `DimensionMismatch` that names both lengths. Each measure takes one bound. |
| `FactorRiskContribution` with a `Frontier` or a vector in `settings.ub` of a risk measure | Logged a warning that the bound "would be silently ignored", and solved one portfolio with no bound. | Raises an `ArgumentError`, because `FactorRiskContribution` solves its model once and sweeps no frontier. A number in `ub` still warns. Use `MeanRisk` or `NearOptimalCentering` for a sweep. |
| `FactorRiskContribution`, `RiskBudgeting` or `RelaxedRiskBudgeting` with a `Frontier` or a vector return floor, such as `ret = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = Frontier(; N = 3)))`, and `RiskBudgeting` with a `Frontier` or a vector in `settings.ub` of a risk measure | Solved one portfolio with no message. No solve read the bound, so the portfolio could fall below the floor. | Raises an `ArgumentError` that names the bounds when the model is built. Give each bound one number, or use `MeanRisk` or `NearOptimalCentering`, which sweep a frontier. |
| `Frontier(; N = 1)` | Built the frontier. A sweep then raised an `ArgumentError` from `range`, because a range of one point cannot hold two different end points. | Raises a `DomainError` when you build the frontier. A sweep runs from the minimum-risk end to the maximum-return end, so it needs two points. To solve at one bound, give the bound as a number. |
| `Skewness` or `Kurtosis` on a bare returns matrix, such as `expected_risk(Kurtosis(), w, X)`, or over a `LowOrderPrior`, such as `prior(EmpiricalPrior(), X)` or the prior that a hierarchical optimiser fits with its default `EmpiricalPrior` | Read the returns, and gave a value. | Raises an `IsNothingError`, because each measure reads its comoment matrix, `sk` or `kt`. The message names `prior(HighOrderPriorEstimator(), X)`, which fits both matrices. |
| `ScoreSelector(; score = Skewness(), rule)` or `ScoreSelector(; score = Kurtosis(), rule)` | Built the selector, and scored each asset on its returns. | Raises an `ArgumentError` that names a measure of a return series: `ThirdCentralMoment()`, `ThirdCentralMoment(; ve = SimpleVariance())`, `HighOrderMoment(; alg = FourthMoment())` or `LowOrderMoment(; alg = EvenMoment())`. |
| `asset_scores(r, X)` or `asset_scores(r, rd)` with a risk measure that cannot score the return series of one asset, such as `EqualRisk()`, `Variance()`, `StandardDeviation()`, `Skewness()` or `Kurtosis()` | `EqualRisk()` gave `1 / T` to each asset, because its functor read the column as portfolio weights. The other measures failed in their functor, for example with a `MethodError`. | Raises the `ArgumentError` that `ScoreSelector` raises for the same measure, which names a measure of a return series. |
| `AssetPanel` with an empty vector in `pf` | Built a panel that held its masks alone. | Raises an `IsEmptyError`. Write `pf = nothing` for a panel that holds its masks alone. |
| `NestedClustered` or `Stacking` with a split result in `cv`, such as a `KFoldResult`, and with a `scorer` beside a `cv` that is not a `CombinatorialCrossValidation` | `OptimisationCrossValidation(; cv, scorer)` took both. | Raises a `TypeError` at the keyword `cv` for a split result, and an `ArgumentError` for the `scorer`, which selects one path of a combinatorial scheme. Pass the scheme in `cv`, and `scorer = nothing` beside a scheme that is not combinatorial. |
| `RadialTailDecay` on a prior whose `chol` is a singular square factor with no zero on its diagonal, such as `[1 1 0; 1 1 0; 0 0 1]` | Passed the check of the diagonal, and whitened the sample with a singular factor. | Raises a `DomainError`. The rule reads the diagonal of a triangular factor: `chol` when it is an `UpperTriangular`, and the R factor of its QR factorisation otherwise. |
| `NumericPanelInput` or `TensorPanelInput` with a fill policy whose `val` is a string, such as `alg = ConstantPanelFill(; val = "a")` | Built the input. `asset_panel` then failed when the fill wrote the string, with a conversion error that named no field. | Raises an `ArgumentError` that names the field when you build the input. A `CategoricalPanelInput` still takes a string `val`, the level to fill with. |
| A variance estimator, such as `SimpleVariance()`, `ExpWeightedVariance()`, `RegimeAdjustedExpWeightedVariance()` or `WindowedVariance()`, in a slot that calls `cov` or `cor`, such as `EmpiricalPrior(; ce = SimpleVariance())`, `PortfolioOptimisersCovariance(; ce = SimpleVariance())`, the `ce` of `ShrunkExpectedReturns`, `ClustersEstimator` or `NetworkEstimator`, or the `sigma` of `Variance` | Built the estimator. The first fit raised a `MethodError`, because a variance estimator has no `cov`. `NetworkEstimator(; ce = SimpleVariance(), de = Distance(; alg = VariationInfoDistance()))` with a tree type built and fitted, because that distance did not call `cor`. | Raises an `ArgumentError` in the constructor that names the slot and asks for a covariance estimator, such as `Covariance()`. A slot that calls only `var` or `std` keeps a variance estimator: the `ce` of `StandardDeviationExpectedReturns` and `VarianceExpectedReturns`, the `ve` of `GerberCovariance` and of `CrossSectionalFactorPrior`, and the `ve` of `WindowedVariance`. |
| `brinson_attribution(X, w, wb, asset_classes, col, date0, date1)` with a bound whose type does not compare with the timestamps of `X`, such as a `DateTime` bound of zoned prices, or with a bound that is not a timestamp, such as the string `"2020-01-02"` | Converted each bound with `DateTime`. A zoned `X` then raised `no promotion exists for DateTime and ZonedDateTime` for every bound, zoned ones too, and a string bound was parsed. | Compares each bound in the type of the timestamps. A bound of another type raises an `ArgumentError` that names the bound and both types, and a string raises a `MethodError`. Give a zoned bound for zoned prices, and write `Date("2020-01-02")` for a string. A `Date` bound of `DateTime` prices still works. |
| `brinson_attribution` with a window that holds no observation of `X` | Raised a `MethodError` from `X[nothing]`. | Raises an `ArgumentError` that names both bounds and the first and last timestamps of `X`. |
| `port_opt_view(rd, i, j)` of a `ReturnsResult`, and `port_opt_view(pr, i, j)` of a `PricesResult`, with timestamps `i` whose type does not compare with the timestamps of the data, such as `DateTime` timestamps of zoned data, also when `i` is a vector of an abstract element type, such as `Dates.AbstractTime[zoned_t, DateTime(2020, 3, 5)]` | Raised `no promotion exists for DateTime and ZonedDateTime`, or a `MethodError` of `getindex` on a `TimeArray`. | Raises an `ArgumentError` that names `i` and both types. A vector of an abstract element type is checked entry by entry, so a vector whose entries are all zoned still selects. |
| `ExponentialDecay(; rate = Inf)`, also as the `decay` of a `Proximity` | Built the decay. `separation_decay` gave `NaN` at the separation `0`, because `Inf * 0` is `NaN`, so `phylogeny_features` put a `NaN` on the entry of each asset itself. | Raises a `DomainError` when you build the decay. Give a large finite rate, which scores each neighbour near `0`. |
| `ScoreSelector` or `RedundancySelector` with a measure of the entropic, relativistic or power-norm family that has no solver, such as `score = EntropicValueatRisk()`, or with a `GenericValueatRiskRange` or a `RiskRatio` that holds such a measure, and `expected_risk(r, w, X)`, `asset_scores(r, X)` or the functor `r(x)` of such a measure | The constructor built the selector, and the fit raised a `MethodError` of `ERM`, `RRM` or `PRM`, several frames down. The evaluations raised the same `MethodError`. | The constructor raises an `IsNothingError` that names `slv` and shows a `Solver`, also when a child of the measure has no solver. The new `FoldRiskScorer` and `ScoreWeightBounds` refuse it in their constructors too. The evaluations raise an `IsNothingError` that names `slv`, also when `PRM` needs no model. State the solver on the measure, such as `EntropicValueatRisk(; slv = Solver(; solver = Clarabel.Optimizer))`. An optimiser still gives the measure its own solver. |
| A lens write, such as `Accessors.@set pipe.steps = (InverseVolatility(), EmpiricalPrior())`, a positional call, or a candidate of a search, that gives a `Pipeline` steps in an order that its keyword constructor refuses. The same for a value that the keyword constructor refuses in a `SampleBufferState`, a `ReturnsBufferState`, a `PipelineBufferState`, a `PricesToReturnsState`, a `PriceGapFillState`, a `PriceGapFillResult`, a `MissingDataFilterState`, an `OnlinePortfolioSelectionState`, a `StepwiseRegression` or a `DimensionReductionRegression`, in `EntropyBudget(nothing)`, and in the count, the mean or the shape of a `CovarianceState`, a `SimpleVarianceState` or a `SimpleExpectedReturnsState` | Built the value. Only the keyword constructor checked it. A search over a step of a pipeline fitted a candidate that put the optimiser before the prior. | Raises the error of the keyword constructor, because the inner constructor now holds each check. The keyword constructor of the three moment states alone checks that the values are finite, because that scan costs as much as the fold of one observation. A lens write of a symbol `crit` on a `StepwiseRegression` converts it to a `Val`, as the keyword constructor does. |

### [Calls that now answer](@id migration-0-34-answers)

| Call | v0.33 | v0.34 |
| --- | --- | --- |
| A plot function other than `plot_network`, such as `plot_composition`, after `using PortfolioOptimisers, StatsPlots` with no `using GraphRecipes` | Raised a `MethodError`, because the plot extension loaded only with both packages. | Draws. The plot extension loads with `StatsPlots` alone. `plot_network` is in a second extension, `PortfolioOptimisersGraphRecipesExt`, which loads after `using GraphRecipes, StatsPlots`. Code that loads both packages does not change. |
| `CrossSectionalFactorPrior` with `ve = SimpleVariance()`, `ve = Covariance()` or another estimator with no variance series of its own, with `ve = ExpWeightedCovariance()` or `ve = WindowedCovariance(; ce = Covariance())`, and the same prior inside an entropy pooling prior with `w` | Raised a `DimensionMismatch`, because the variance series did not cut the masks and the weights of the fit to the rows of each refit. `ExpWeightedCovariance()` and `WindowedCovariance(; ce = Covariance())` raised a `MethodError` of the count of the variance, which they did not state. | Fits. Row `t` of the series reads the masks, the implied volatility and the observation weights of the rows `1` to `t`. A covariance estimator whose diagonal weights the squares as a variance estimator with a count does, such as `Covariance()`, `ExpWeightedCovariance()` or `WindowedCovariance(; ce = Covariance())`, states the count of that variance estimator, so `ResidualInflation` on that prior gives the radius of `ve = SimpleVariance()` for `ve = Covariance()`. A shrinkage estimator, a `SemiMoment` covariance and an `alg` step of your own in a `MatrixProcessing` state no count, and `ResidualInflation` then raises an `IsNothingError` that names the fix. A `PortfolioOptimisersCovariance` with a step in its `mp`, as `PortfolioOptimisersCovariance()` is, raises `ArgumentError: matrix contains Infs or NaNs` in place of the `DimensionMismatch`, as its docstring states. `WindowedCovariance()` wraps such a composite, and it raised that `ArgumentError` in v0.33 too. |
| `WindowedVariance` or `WindowedCovariance` with no weights of its own over an inner estimator with observation weights, such as `WindowedVariance(; ve = SimpleVariance(; w), window = 20)` | Raised a `DimensionMismatch`. | Cuts the weights of the inner estimator to the window. |
| `variance_series` over a panel of a `WindowedVariance` or a `WindowedCovariance` over a plain estimator, such as `WindowedVariance(; window = 4)`, when a window covers no asset | Raised an `IsEmptyError` at the first such window, so the whole series raised. | Gives `NaN` in the row of such a window, as in the row of a window that keeps no observation, and fits each other row. A single call of `var` over a window that covers no asset still raises the `IsEmptyError`. So `EWResidualVolatility(; ce = WindowedVariance(; window = 60))`, whose first windows hold the warm-up of the residual, does not raise, and it is `NaN` in each row whose window holds the warm-up. It answered in v0.33 too, at 117 of the 120 cells of a panel of 40 observations of 3 assets with no gap, because v0.33 formed a residual from the first observation. |
| `var`, `std` and `variance_series` over a panel, or with `pnl = nothing`, of a `PortfolioOptimisersCovariance` over a mask-aware estimator, such as `PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance(), mp = MatrixProcessing(; pdm = nothing))` | Reduced each window to the assets that are finite and active at each of its rows, whatever the inner estimator. So an asset with one `NaN` or one inactive row in the window was `NaN`, and `var` raised an `IsEmptyError` when no asset was covered. On a panel of 30 assets and 300 observations whose first 9 rows are `NaN`, the series of the composite had 0 finite cells. | The inner estimator reads the window, as the panel method of `cov` of the composite already let it do. `var` is the diagonal of the processed covariance over the panel, so `mp` runs on each fit. On that panel the series has the 8 700 finite cells of `Covariance(; cvg = CoveragePolicy())`, and the 7 560 of `ExpWeightedCovariance()`. Over a plain estimator the composite gives the v0.33 values. Over `Covariance(; cvg = CoveragePolicy())` with no `w`, `ExpWeightedCovariance()` or `RegimeAdjustedExpWeightedCovariance()`, with no `alg` step in `mp`, the series folds each observation one time, with the matrix call and with the panel, and gives the values of a refit at each row. Over a `Covariance` with `w`, the series refits each row. |
| `expected_return(ArithmeticReturn(; mu = 0.01), w, pr)`, a number in `mu`, and each ratio and measure that reads the term, such as `ExpectedReturn` | Raised a `DimensionMismatch`. | Gives `0.01 * sum(w)`, the value of the model expression of the term. |
| `JuMPOptimiser`, `ProgrammeAllocationSet` or `FactorRiskContribution` with a vector field that mixes the members of its element type, such as `tn = [Turnover(…), TurnoverEstimator(…)]`; and `GridSearchCrossValidation` or `RandomisedSearchCrossValidation` with a vector of grids whose types differ | `TypeError` or `MethodError`, unless the caller narrowed the literal with `concrete_typed_array` | The keyword constructor narrows the literal. A wrong element raises an `ArgumentError` that names the field. |
| A JuMP optimiser with `sca = LogSumExpScalariser()` and a risk measure whose entry of the risk vector is quadratic, such as `MeanRisk(; r = [Variance(), ConditionalValueatRisk()], opt = JuMPOptimiser(; sca = LogSumExpScalariser(), …))` | The solve failed, and the Result held an `OptimisationFailure`. | Solves. An epigraph variable takes the place of each quadratic entry in the exponential cone, so the scalarised risk does not change. |
| A constraint estimator whose `val` maps names to fractions and whose `dval` is an integer, such as `ThresholdEstimator(; val = "A" => 0.05, dval = 0)` | Raised an `InexactError` when it resolved against a `UniverseSets`. | Resolves. An integer `dval` takes the type that the values of the map promote it to. Any other `dval` keeps its type, as in v0.33. |
| `sort_by_measure` with a vector of risk measures that disagree on orientation, such as `[MeanReturn(), MaximumDrawdown()]` | Raised an `ArgumentError` from `bigger_is_better`. | Sorts. Each measure is oriented so that a higher score is better before the vector is reduced. |
| `NearestQuantilePrediction`, `sort_by_measure` or `quantile_by_measure` with a `VectorToScalarMeasure` or a function as the reduction of a vector, such as `sca = MedianValue()` | Raised a `TypeError`, because `expected_risk` takes a `Scalariser` only. | Reduces the oriented scores of the measures with it. |
| `factor_attribution(w, pr, ret)` with constant weights `w` and a net return series `ret`, and its rolling twin `factor_attribution(w, pr, ret, window)` | Raised a `MethodError`, because the method on a return series took a weight history alone. | Decomposes the series. The methods on asset returns form their net series and call this method, so `factor_attribution(w, pr, X)` gives what `factor_attribution(w, pr, ret)` gives on the series that `X` forms. |
| `GridSearchCrossValidation` or `RandomisedSearchCrossValidation` with a vector of risk measures in `r`, such as `r = [ConditionalValueatRisk(), MeanReturn()]` | Raised a `TypeError`, because `r` took one measure. | Scores the vector. Each test score and each train score orients each measure so that a higher score is better, and the field `r_sca` reduces the vector in each fold or path. Its default `nothing` gives the sum, as `SumScalariser()` does. A vector whose measures disagree on orientation is admitted. A search of one measure does not change. |
| `expected_risk` and `expected_risk_from_returns` with the scalariser as the first argument, such as `expected_risk(MaxScalariser(), [ConditionalValueatRisk(), MaximumDrawdown()], w, X)` | Raised a `MethodError`, because the scalariser was the keyword `sca` alone. | Gives what the keyword form `expected_risk(r, w, X; sca = MaxScalariser())` gives, on weights, a weight path, a prior, a result and a prediction. The keyword form does not change. A single measure ignores the scalariser in both forms. |
| `GreedyAllocation` or `DiscreteAllocation` on prices with a `NaN`, such as `prices = [10.0, NaN, 20.0]` for an asset with no bar on the allocation date | `GreedyAllocation` gave `NaN` shares of that asset and a `NaN` cash, with an `OptimisationSuccess`. `DiscreteAllocation` raised an `ErrorException` from JuMP. | Allocates. No allocator can buy an asset with no price, so it holds zero shares, and the new `upw` field of `FiniteAllocationInput` states what its target weight becomes. The default `upw = nothing` keeps the money of that weight in `cash`. `ProportionalRedistribution()`, `EvenRedistribution()`, `AssetRedistribution(; idx)` and `SideRedistribution(; l, s)` move it to priced assets of the same side. |
| `FiniteAllocationInput(; ca = f)` with a plain function `f` | Raised a `TypeError`, because `ca` took an `AbstractCollateralAlgorithm` only. | Takes a function with the three methods of `AbstractCollateralAlgorithm`. |
| `SimpleExpectedReturns`, `SimpleVariance`, `Covariance`, `Coskewness` or `Cokurtosis` with observation weights `w` and a `CoveragePolicy`, such as `var(SimpleVariance(; w, cvg = CoveragePolicy()), X)` | Raised an `ArgumentError` that told you to run the batch verb, which you ran. | Fits. Each asset, each pair and each cell of a co-moment reads its own valid observations with their weights, and equal weights give the fit with no weights. A pair whose shared observations have no positive weight is undetermined, so the peel removes an asset of it, or `strict = true` refuses it. |
| `CrossSectionalFactorPrior` with `CurrencyExposure(; base)` on a universe whose every asset is in the base currency, such as `"currency" => CurrencyExposure(; base = "USD")` on assets that are all in `"USD"` | With no `E`, raised an `IsNothingError` that named an empty list of series. With an `E` that holds no currency of the universe, raised `IsEmptyError: fx cannot be empty`. | Fits. The member gives no currency factor and reads no series, so `mu` and `sigma` equal the fit without the member. |
| A fit of the view of an `OpinionPoolingPrior` of entropy pooling opinions, such as `prior(port_opt_view(op, [1, 3]), X[:, [1, 3]])` | Raised a `DimensionMismatch` from a matrix product, because each opinion kept its `sets` on every asset. | Fits. The view cuts the `sets` of each opinion. |
| A fit of `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` or `NestedClustered`, or a `JuMPOptimiser` with `ple` or `cte`, whose distance reader has a `CoveragePolicy` that refuses an asset that the prior keeps, such as `ClustersEstimator(; ce = PortfolioOptimisersCovariance(; ce = Covariance(; cvg = CoveragePolicy(; min_coverage = 0.6))))` with an asset that holds half of the observations | The hierarchical heads raised `ArgumentError: Distance matrix should be symmetric.` from `Clustering.hclust`, and the phylogeny and centrality readers raised a `DomainError` with `NaN`. | Fits. The fit drops the asset with a warning and gives it a zero weight, and the other weights equal the fit on the other assets. `strict = true` raises an `IsNonFiniteError`. A direct call of `clusterise`, `phylogeny_matrix` or `centrality_vector` raises a `DistanceReaderRefusalError` that names the columns. |
| A fit of `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` or `NestedClustered`, or a `JuMPOptimiser` with `ple` or `cte`, on an asset with zero variance, such as cash at a constant return | Under the default reader, `HierarchicalRiskParity` and `HierarchicalEqualRiskContribution` raised `ArgumentError: matrix contains Infs or NaNs`. Under the reader `ClustersEstimator(; ce = Covariance())`, `HierarchicalRiskParity` raised `ArgumentError: Distance matrix should be symmetric.`, and a k-means clustering raised `ArgumentError: weights cannot contain Inf or NaN values`. | Fits. The fit drops the asset from the investable mask with a warning and gives it a zero weight, and `strict = true` refuses it with an `IsNonFiniteError`. The correlation of the asset is `NaN` at every entry, see the entry of `cor` in [Results that move](@ref migration-0-34-numbers). |
| An online fit whose `ProgrammeAllocationSet` holds a `ple` or `cte` reader that cannot estimate the correlation of an asset that the prior of the set keeps, such as a reader whose `CoveragePolicy` asks for more observations than the prior | The reader raised an error from its graph, and the fit stopped. | Fits. At each such step the asset takes a zero weight with a warning, and the `strict` flag of the head refuses it with an `IsNonFiniteError`. The re-solve of a `FollowTheLeader` rule does the same, because the set enters the entry of the leader as a block. |
| An online fit whose `ProgrammeAllocationSet` holds a `ple` or `cte` graph reader with a plain moment estimator, such as `SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator())`, beside a prior of the set that fills the gap of a young asset, such as `EmpiricalPrior(; fill_limit = 1)` | Raised an `IsNonFiniteError` from the graph reader at the first step whose rows held the gap, and the fit stopped. | Fits. The projection resolves the set through the entry of a JuMP head, so the asset takes a zero weight at each such step with the warning of the graph reader, as in a batch fit. The `strict` flag of the head refuses it with an `IsNonFiniteError`. An asset that a `FeatureDistance` of a reader of the set cannot read drops in the same way. |
| A `FollowTheLeader` rule whose `ProgrammeAllocationSet` has a prior that prices fewer assets than the prior of the leader, such as a plain `pe` in the set beside a mask-aware prior in the leader, at a step with a young asset | Raised an `ArgumentError` that named the assets that the prior of the set could not price. | Solves. The entry of the leader intersects the investable masks of its own block and of the block of the set, so each such asset takes a zero weight with a warning that names it. The `strict` flag of the head refuses it with an `IsNonFiniteError`. |
| An online fit whose `ProgrammeAllocationSet` holds a `LinearConstraintEstimator` in `lcse` or `gcarde`, at a step at which the prior of the set leaves an asset out of its investable mask | The set resolved the constraint once for each fold over every asset, and the reduction of the step kept its width. The model then raised a `DimensionMismatch` from a matrix product. | Solves. The set resolves `lcse` and `gcarde` at each step, after the reduction, as a JuMP head does. A row that names the departed asset drops, and `strict` does not refuse the name. A precomputed `LinearConstraint` of the width of the universe raises a `DimensionMismatch` that names the slot, as it does in a JuMP head. |
| `cor(MutualInfoCovariance(), X)` with the default `bins = HacineGharbiRavier()` on a matrix with a constant column | Raised an `InexactError`. | Gives the constant column `NaN` at every entry. |
| `asset_scores(r, X)` of a risk measure on a matrix with a column that holds a gap, such as `asset_scores(SCM(), X)` with `NaN` in 20 rows of one column | Raised the `IsNonFiniteError` of the moment estimator of the measure, so one gap refused the scores of every asset. | Scores each column with no gap, and gives `NaN` at a column with a gap, which every selection rule drops. On returns data, a column that the data do not cover over the window scores `NaN` too. A column with no gap and a non-finite score still raises a `DomainError`. `ScoreSelector` dropped such a column in v0.33 too, so a selection does not change. |
| A `FollowTheLeader` rule whose leader and whose `ProgrammeAllocationSet` both state `l1`, `linf`, `l2c` or `linfc`, such as `JuMPOptimiser(; l1 = 0.01, …)` in the leader and `ProgrammeAllocationSet(; l1 = 0.01, …)` | Raised an `ErrorException` from JuMP when the leader's model took the set: `An object of name :t_l1 is already registered in this model.` | Solves. The set's terms enter the leader's model under the prefix of the set, and its penalties add to the objective penalty of the leader. A cardinality, a threshold or an integer phylogeny in both now reads one binary for each asset, where v0.33 declared a second vector of binaries for the set. |
| `plot_histogram` of a return series that holds a `NaN` or an infinite return, such as the series of a walk-forward path with a fold that failed to solve | Raised an `ArgumentError`: `start and stop must be finite, got NaN and NaN`. | Draws the finite returns. The bins, the moments, every vertical line and the fitted Normal law read them alone. A series with no finite return draws the axes alone, with no bin and no line. |
| `plot_weight_stability` and `plot_cv_dashboard` of a walk-forward path with a fold that failed to solve, and `plot_weight_stability` of a population with such a path | Raised an `ArgumentError`: `quantiles are undefined in presence of NaNs or missing values`. | Draws. A failed fold holds no weight, so it is absent from every box, and a path with no fold left draws the axes alone. |
| `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` with a `WeightBoundsEstimator` that resolves a side to a number or to `nothing`, such as `WeightBoundsEstimator(; lb = 0.0, ub = 0.6)` or `WeightBoundsEstimator(; ub = Dict("B" => 0.2))`, whose `lb` keeps its default | Raised a `MethodError`: `no method matching view(::Float64, ::Vector{Int64})`, or `view(::Nothing, …)` for `lb = nothing`. | Solves. Each side is expanded to one bound per asset, so the weights equal those of the same bounds stated as two vectors. |
| `OnlinePortfolioSelection` with a `FollowTheLeader` whose held estimator has a `RiskTrackingError` of a `Variance` under `DependentVariableTracking` in `tr`, and a `ProgrammeAllocationSet` whose `ple` holds a semidefinite phylogeny | Every re-solve failed, because the tracking variance took the second-order cone, which that tracking mode cannot solve. Each step warned that the programme of the leader did not solve, and traded nothing, so the rule held the drift of its start. | Solves. The block of the set marks the weights before the tracking errors of the head, so the tracking variance takes the semidefinite formulation, and the leader equals the leader with the same phylogeny in the `ple` of the held estimator. On 6 assets and 120 rows with two linked pairs and `p = 0.05`, the largest `w_i w_j` of a linked pair is `0.028` in v0.33 and `4.7e-7` in v0.34. |
| `Solver(; settings)` with an `MOI.AbstractOptimizerAttribute` key, such as `settings = MOI.Silent() => true`, `MOI.TimeLimitSec() => 7.5` or `MOI.RawOptimizerAttribute("max_iter") => 3` | Raised an `ArgumentError`, because a key was a string or an `MOI.AbstractModelAttribute`. | Sets the attribute on the model of the solve. A `Symbol` key, such as `:verbose => false`, still raises an `ArgumentError`. |
| `ImpliedVolatilityRegression(; ws = 2)` | Raised a `DomainError`, because `ws` had to be greater than `2`. | Builds. A window of two rows has a corrected standard deviation with one degree of freedom. `ws = 1` raises a `DomainError`, because a window of one row has no dispersion. |
| `expected_risk` and the call `r(w, X, fees)` of a `GenericValueatRiskRange` with a `ValueatRisk(; alg = DistributionValueatRisk())` tail | `expected_risk` raised a `DimensionMismatch`, or returned a wrong value when `X` had as many observations as assets. | Evaluates the loss tail on `w` and the gain tail on `-w`, and a tail of returns on the net returns. Under `MinimumRisk`, the objective of the JuMP model equals `expected_risk` of its weights. |
| `matrix_square_root(RidgeCholeskySquareRoot(), M)` on a `Rational` matrix | Raised a `MethodError`: `no method matching eps(::Type{Rational{Int64}})`. | Factorises. The ridge and its floor take the element type of the plain factor. |
| `AggregateDistances` or `StackObservations` of a `FeatureDistance` on an integer window | Raised an `InexactError`, because a mean or a rescale went into an `Int` matrix. | Gives a float matrix. A `Rational` window stays exact, and a `Float32` window with no weights stays `Float32`. |
| `L1UncertaintySet` or `SignedL1UncertaintySet` with a zero entry in `sd` or a `NaN` entry in `mu` | Raised a `DomainError` for the zero, and an `IsNonFiniteError` for the `NaN`. | Builds. A zero scale fixes the entry at its estimate, and the worst case reads only the other assets. An infinite entry of `mu` still raises. |
| `CharacteristicUncertaintySet` with an l1 algorithm on a prior fitted on a point-in-time asset panel, whose `mu` holds a `NaN` outside its investable mask | Raised `DomainError with 0.2` from the tie check of the radius, because the `NaN` entries of `pr.mu` reached the ladder. | Fits on the investable mask of the prior, and expands the set to the full universe, as the other uncertainty sets do. `sd` is zero outside the mask, and `mu` is `NaN` there. The view of the set at the mask is the fit on the mask. |
| `BlackLittermanViews` with an `excl` longer than `Q`, such as three views of which two resolve no name under `strict = false` | Raised `DimensionMismatch: length(excl) = 2 must be <= length(Q) = 1`. | Drops the two views with a warning for each, and keeps the third. |
| A `LoGo` matrix processing under `dims = 2` with a variation of information distance | Raised a `DimensionMismatch`, because the check read the observations as the assets. | Fits. The distance gives the same matrix for both orientations. |
| `phylogeny_matrix(::ClustersEstimator, X; dims = 2)`, and `asset_phylogeny` through it | Raised a `BoundsError`, because the membership matrix took the count of observations. | Gives the phylogeny matrix of the assets. |
| A network estimator on an integer distance matrix with a zero entry | Raised a `MethodError`: `no method matching nextfloat(::Int64)`. | Fits. The repaired copy of the matrix takes a float element type. |
| A covariance or a correlation view of entropy pooling whose pair cancels, such as `cov_views = LinearConstraintEstimator(; val = "(A, B) - (A, B) == 0.1")` in `EntropyPoolingPrior` or `MeucciEntropyPoolingPrior` | `EntropyPoolingPrior` raised `Entropy pooling optimisation failed`, also for `== 0.0` and under `rho_views`. | Drops the view with a warning, as a cancelled mean view does. `prior(pe, X; strict = true)` raises an `IsZeroError`. |
| A sequential CVaR view of `EntropyPoolingPrior`, `ConditionalValueatRiskView(; alg = SequentialTailView(), views)`, where v0.33 wrote `alg = SequentialConditionalValueatRiskView()`, on a target that a posterior meets, where the worst scenario holds at least `alpha` of the prior, such as 10 equal weights of `0.1` at `alpha = 0.05`, also where the losses of the assets on the left side sum to a constant on the support | Raised `Entropy pooling optimisation failed`. The start of the sequential solve read the row of the prior, which no posterior meets, so the first solve was infeasible. | Solves, and the posterior CVaR meets the target. On 10 rows of the test data, a view halfway between the best and the worst loss of an asset gives a posterior CVaR within `5e-8` relative of the target. |
| A CVaR view at the worst loss of its asset on the support, under `>=` or `==`, and a CVaR, EVaR or RLVaR view whose left side is constant on the support, at that constant, in `EntropyPoolingPrior` | Raised a `DomainError`: `View … is too extreme`. | Solves, because a posterior that puts at least `alpha` on the worst scenarios meets the first view. Where the prior puts at least `alpha` on the worst scenarios, the posterior is the prior to the tolerance of the solver. A view with a constant left side that the prior meets drops, so the posterior is the prior. A target above the worst loss still raises the `DomainError`. `MeucciEntropyPoolingPrior` takes an `==` view at the worst loss too, where v0.33 raised the `DomainError`. It writes the view as one row, which puts at least `alpha` of the posterior on the worst scenarios, and it searches only the other CVaR views. With no other view, the posterior is the prior when the prior meets the row. Otherwise it is the prior scaled to `alpha` on the worst scenarios and to `1 - alpha` on the rest. |
| `JuMPEntropyPooling(; alg = LogEntropyPooling())` over a prior with a zero weight in `w` | Raised an `ErrorException` from JuMP: ``Affine expression contains an invalid term `Inf * x[33]` ``. | Solves. A scenario of zero prior weight takes zero posterior weight, and the `kld` equals the `kld` of `OptimEntropyPooling` within `2e-7` relative. |
| `MeucciEntropyPoolingPrior` with more than one view in `ConditionalValueatRiskView`, whose search meets a trial point at which the inner solve fails | Stopped the fit with `Entropy pooling optimisation failed`. | Rejects the trial point, and the search moves on. A failed inner solve at the start of the search, or at its last point, still raises. |
| `MeucciEntropyPoolingPrior` with a CVaR view whose posterior value at risk is below zero, such as a view at half the prior CVaR at `alpha = 0.5`, or a view just below the worst loss of an asset with few losses above zero | One view raised `CVaR entropy pooling optimisation failed`. More than one view returned a posterior that missed its target with no error, by 0.55 % in one measurement. | Solves. The search of the value at risk starts at the lowest loss of the asset, not at zero. With one view, a search whose root is above zero runs as before. When every loss of the asset on the support is above zero, the search of one view starts at the lowest loss, and the start of the search of more than one view is the midpoint of the lowest loss and the target. With more than one view, the box of the search is `[lo, B]` in place of `[0, B]`, where `lo` is the lowest loss and `B` the target, so every such posterior moves: by up to `4.2e-4` of the largest weight in two measured cases. The warning of `MeucciEntropyPoolingPrior` gives the miss under the default `dm_opt` and under a tighter one. |
| `owa_l_moment(T, k)` where a binomial coefficient of `T` overflows an `Int`, such as `owa_l_moment(1000, 8)` | Raised `OverflowError: binomial(1000, 8) overflows`. | Gives the weights. The binomial coefficients take the float type of the weights. |
| `no_bounds_risk_measure`, `no_bounds_no_risk_expr_risk_measure`, `no_risk_expr_risk_measure`, `bounds_risk_measure` and `unit_scale_risk_measure` on a measure that the JuMP model does not optimise, such as `MeanReturn()` or `ThirdCentralMoment()`, and `unit_scale_risk_measure(Skewness())` | Raised a `MethodError`. The five functions had methods for a `RiskMeasure` and a `HierarchicalRiskMeasure` alone, and `Skewness` had three of the five. | Returns the measure with no change. `Skewness` has all five methods. |
| `MaximumRatio(; kmin = 0)` | Raised `DomainError: kmin must be > 0`. | Builds, with no floor on the scale variable `k`. A negative `kmin` raises a `DomainError`. |
| `RiskBudgeting` with `AssetRiskBudgeting(; alg = MixedIntegerRiskBudgeting())` and a net budget below one, such as `bgt = 0.5` | Did not meet the budget. The model held the row `sum(w) - k >= 0`, which a net budget below one meets only at `k <= 0`. | Solves on the budget. The row is gone. |
| `port_opt_view` of a `RiskBudgeting` with `MixedIntegerRiskBudgeting()` or with `LogRiskBudgeting()` and no orthant vector | Raised `TypeError: in keyword argument alg, expected RiskBudgetingFormulation, got a value of type Nothing`. | Views the estimator, and keeps its formulation. |
| `NearOptimalCentering` with an infinite weight bound, such as `WeightBounds(; lb = 0.0, ub = Inf)`, or with a negative lower bound whose centre holds a short weight | The barrier wrote `-log(w_i)` and `-log(ub_i - w_i)` for each asset. An infinite bound put `Inf` in a cone row, and the solve failed. A negative lower bound added the hidden row `w_i > 0`, so a centre with a short weight was not feasible. | Solves. The barrier has one term for each finite bound, `-log(w_i - lb_i)` and `-log(ub_i - w_i)`, and no term for an infinite bound or a fixed weight. |
| `VarianceSkewKurtosis` with a vector bound on one term and a `Frontier` on another, such as a vector `ub` on `vr` and a `Frontier` `ub` on `kt` | Raised a `FieldError`, because the rebuild of the sweep read the vector as the `Frontier`. | Sweeps the `Frontier` of its term, and holds the vector bound of the other term. |
| The end points of a `Frontier` sweep under `MaximumRatio` with `rf > 0` | The end-point solve on the ratio model failed, and the sweep raised an `ArgumentError` that named the failed maximum-return solve. | Solves. The end points come from a model with `k = 1`, see [Results that move](@ref migration-0-34-numbers). A sweep under `MaximumRatio` still needs the solver wrapped in `ParametricOptInterface.Optimizer`, as in v0.33. |
| `RegimeAdjustedExpWeightedCovariance` on `Float32` data with `debias = ExactDebias()` or `debias = LawDebias()`, and with `regime_target = MahalanobisTarget(; recursion = GaussianLevelRecursion())` under any `debias` | Under `DiagonalTarget` with `FirstMomentRegimeAdjusted` or `LogRegimeAdjusted`, raised `ArgumentError: matrix contains Infs or NaNs`. Under `MahalanobisTarget`, gave a covariance of `NaN` at every entry with no error. | Fits, and keeps `Float32`. On twelve configurations, the largest relative gap to the `Float64` fit is `1.9e-5`. Each `Float64` fit does not move. |
| `RegimeAdjustedExpWeightedCovariance` with a `MahalanobisTarget` on `BigFloat` data at 256 bits, or at any precision whose `eps` is below `exp(-61)` | Raised a `BoundsError` from the lattice of the level bias. | Fits, within `1.1e-11` of the `Float64` fit. A `BigFloat` fit needs `GenericLinearAlgebra`, which gives the `eigen` of a symmetric `BigFloat` matrix. |
| `cov(pc)` and `cor(pc)` with no data on a `PortfolioOptimisersCovariance` that `partial_fit!` folded over an `ExpWeightedCovariance`, a `RegimeAdjustedExpWeightedCovariance`, a seed-windowed `WindowedCovariance` or a `GeodesicShrinkageCovariance`, and `cor` of a seed-windowed `WindowedCovariance` and `std` of a seed-windowed `WindowedVariance` with no data | Raised an error, such as a `FieldError` for the field `n` of the state. | Gives the matrix of the batch route on the folded rows. Under `MatrixProcessing(; dn = Denoise())`, on 150 observations of 6 assets, the largest gap to the batch route is `6.7e-14`. |
| `ThirdCentralMoment(; ve = SimpleVariance())` | Raised a `MethodError`, because `ve` was not a keyword. | Divides the third moment by the cube of the standard deviation. This is the standardised skewness that the v0.33 functor of `Skewness` gave. The default `ve = nothing` gives the raw third moment, as in v0.33. |
| `NestedClustered` or `Stacking` with an online walk-forward in `cv`, such as `cv = OnlineIndexWalkForward(20, 10)` | Raised a `TypeError`, because `OptimisationCrossValidation` took no online walk-forward. | Builds the estimator. |
| `RadialTailDecay` on a prior whose `chol` is a nonsingular square factor with a zero on its diagonal, such as the Cholesky factor with its rows permuted | Raised a `DomainError` that said that the covariance matrix is singular. | Whitens the sample with the R factor of the QR factorisation of `chol`, which states the same covariance matrix. |
| `predict` of a `PipelineResult` on returns data with no asset panel, where the training window had one, or the reverse | Raised an `ArgumentError` that said that the two windows did not come from one ingestion. | Predicts. A table with no gap and no field of the asset panel gives returns data with no panel, see [Results that move](@ref migration-0-34-numbers), so the check reads the asset names alone. |
| `CrossSectionalFactorPrior` whose exposures read the returns alone, on returns data with no asset panel | Raised an error that said that the step carries no panel. | Fits, in the batch fit and in the carry fold. A read of a named field of the panel on such data raises a `KeyError` that names both causes: the data carry no panel, or a panel of the two universe masks alone. |
| `CategoricalPanelInput` with a fill policy of your own that has no field `val` | Raised a `FieldError`, because the check read `alg.val` of every policy. | Builds. The check reads `val` of the library policies that carry one, and of no other policy. |
| A panel input on `Int` data with `ConstantPanelFill(; val = 0.5)`, where the first column has no blank and a later column has one | Raised `InexactError: Int64(0.5)`. | Fills the blank, and the field is `Float64`. |
| `panel_feature_matrix` of a categorical field of the asset panel with more levels than assets | Raised a `BoundsError`. | Gives the feature matrix. |
| A JuMP model of `GenericValueatRiskRange` whose two tails are `ValueatRisk(; alg = DistributionValueatRisk(; dist))` over the same covariance, on a law whose mean is far from zero, such as `dist = Normal(2, 1)` | Was `DUAL_INFEASIBLE`. Each tail held its own cone, and the coefficient of the gain tail was negative, so a minimisation drove its cone to infinity. `ValueatRiskRange` with the same law solved. | Solves. The two tails share one cone, with the sum of their coefficients, as `ValueatRiskRange` does, and the `ub` of each tail still bounds its own value. On 300 observations of 6 assets at `alpha = beta = 0.05` under `MinimumRisk`, the minimum is `0.0123379`, the minimum of `ValueatRiskRange`. The tails can read different `mu`: a gain tail with `mu = zeros(6)` beside the loss tail solves to `0.0116972`. A tail whose coefficient is negative beside a tail of another kind, such as `GenericValueatRiskRange(; loss = ConditionalValueatRisk(), gain)`, is not convex, and its model is still unbounded. |
| `risk_contribution` and `risk_gradient` of `ExpectedReturn` or `ExpectedReturnRiskRatio`, and every call on a measure that holds one: a vector such as `[ExpectedReturn(), ConditionalValueatRisk()]`, a side of `NonOptimisationRiskRatio`, the `rk` of `MeanReturnRiskRatio`, and the `r` of `RiskTrackingRiskMeasure` | Raised the `ArgumentError` of `risk_input_kind`, because the two measures read `pr.mu` and the route of the prior passed `pr.X` to them. `expected_risk` of either measure alone answered. | Evaluates, without and with fees. Each contribution equals `w .* g / d`, with `g` a central difference of the value and `d` the degree of the measure, within `2.2e-10` relative on the cases of the review. |
| `RiskTrackingRiskMeasure` whose tracked measure is a `MeanReturnRiskRatio`, a `NonOptimisationRiskRatio` or an `ExpectedReturnRiskRatio`, such as `RiskTrackingRiskMeasure(; r = MeanReturnRiskRatio(; rk = ConditionalValueatRisk()), tr = WeightsTracking(; w = wb))` | The constructor raised a `MethodError` from `no_bounds_no_risk_expr_risk_measure`. | Builds. `expected_risk`, `risk_contribution` and `risk_gradient` evaluate it, also with fees. The value reads the series of the active weights, net of the fee of `w`. |
| `port_opt_view(rd, t, j)` of a `ReturnsResult` with one timestamp `t`, such as `rd.ts[2]` | Raised `ArgumentError: invalid index`, because the view read the timestamp as a position. | Gives the one observation at `t`, with a matrix of one row, as `port_opt_view(rd, [t], j)` does. A timestamp that `rd.ts` does not hold raises an `ArgumentError` that names it. One timestamp in an asset or a factor index raises an `ArgumentError`, as a vector of timestamps does there. |
| `port_opt_view(pr, i, j)` of a `PricesResult` with `Date` timestamps `i` of `DateTime` prices | Raised a `MethodError` of `getindex` on a `TimeArray`. | Selects the observations at midnight of each date, as the view of a `ReturnsResult` does. |
| `port_opt_view` of a `ReturnsResult` or of a `PricesResult` with one integer or one name in an index, such as `port_opt_view(rd, 2, :)`, `port_opt_view(rd, :, "a")`, `port_opt_view(rd, 2)`, `port_opt_view(rd, :, :, 1)` or `port_opt_view(pr, :, 2)`, and `port_opt_view(pr, t)` with one timestamp `t` | A `ReturnsResult` raised a `TypeError` that named a field, such as `nx`, or `ArgumentError: invalid index` for a name. A `PricesResult` raised the `ArgumentError` that lists its call shapes. | Gives a view of one observation, one asset or one factor, with the matrix shape of the data: one integer `n` selects as `n:n` does, and one name as `[name]` does. One timestamp of a `PricesResult` selects the one observation at it, as on a `ReturnsResult`, and a timestamp that the prices do not hold raises an `ArgumentError` that names it. A name in the observation index raises an `ArgumentError`, as a vector of names does there. One `Bool` in an index raises an `ArgumentError`, as Julia refuses it, and a vector of `Bool` is still a mask of the axis. |
| `Accessors.set` on a `MultiPeriodPredictionResult` or a `PipelineResult`, such as `Accessors.@set res.pred = res.pred[1:3]` or `Accessors.@set res.names = ("a", "b")` | Raised a `MethodError`. The keyword constructor of `MultiPeriodPredictionResult` does not take `mrd`, which its inner constructor computes, and `PipelineResult` had no keyword constructor. | Gives the new Result. `mrd` is computed again from the new `pred`, and a patch of `mrd` raises an `ArgumentError` that names the fields to set. `PipelineResult(; names, results, ctx)` is the new keyword constructor. |
| A `Pipeline` whose step is a precomputed optimisation result, such as `Pipeline(; steps = (EmpiricalPrior(), res))` with `res = optimise(EqualWeighted(), rd)` | Raised an `ArgumentError` that said that the pipeline cannot infer the slot of the result. A `TimeDependent` schedule of such results ran, because the check did not see the result of each fold. | Builds. The result writes `:opt` and reads `:returns`, as an optimisation estimator does, and the fit predicts with its weights, as a fold of the schedule does. The inner constructor now checks the pipeline of each fold, so the result needs the slot. |
| `Detone` on a matrix whose leading eigenvalues tie, such as an identity matrix, which `Denoise` makes when it finds no signal, or a `MatrixProcessing` with both `dn = Denoise()` and `dt = Detone()` on such a sample | `ArgumentError: matrix contains Infs or NaNs`, or a `NaN` matrix under `pdm = nothing`. `Detone(; n = size(X, 2))` on a covariance raised a `DomainError` of `sqrt` on most samples, raised the `ArgumentError` on some, and gave a matrix of rounding noise on the others. | Removes the largest number of leading modes, at most `n`, whose smallest eigenvalue stands above the next one, and gives the matrix back when none does. An asset that the removed modes hold in full keeps a unit row, so `n = size(X, 2)` gives an identity matrix, and the diagonal of a covariance returns. |

### [Calls that return another type](@id migration-0-34-returns)

Each call in this list returns a value of another type, and the values in it do not move. Each row states the reads that do not change and the reads that raise.

- **`range_tails` returns a `RangeTails`, not a named tuple.** v0.33 returned `(; loss, gain)`. `tails.loss`, `tails.gain` and `(; loss, gain) = tails` read the same two measures as in v0.33. A range of your own returns `PortfolioOptimisers.RangeTails(loss, gain)`, a public type, from its method of `range_tails`. The constructor refuses a tail whose `settings.rke` is `true` with an `ArgumentError`, because the range registers its risk expression once. `pairs(tails)`, `keys(tails)`, `tails[1]`, `loss, gain = tails`, `merge(tails, x)` and `length(tails)` raise a `MethodError`, and `tails == (; loss, gain)` is `false`.
- **`panel_align_active` returns the plain tuple `(pnl, n)`, as `findmax` does.** v0.33 returned the named tuple `(; pnl, n)`. Write `aligned, n = panel_align_active(pnl, fields)` where v0.33 read `res.pnl` and `res.n`. `res.pnl` and `res.n` raise a `FieldError`. The aligned panel and the count do not change.
- **`cross_sectional_factor_axis` returns a `CrossSectionalFactorAxisResult`.** v0.33 returned the named tuple `(; nf, fam)`. `ax.nf`, `ax.fam` and `(; nf, fam) = ax` read the same lists as in v0.33. Two Results are not `==`, because the type compares its vectors by identity, so compare `ax.nf` and `ax.fam`. A call of `keys(ax)` raises a `MethodError`. The constructor refuses a `fam` whose length is not the length of `nf` with a `DimensionMismatch`.
- **Eight verbs of the forecast evaluation and the diagnostics return a type, not a named tuple.** `descriptor_scores` returns a `DescriptorScoresResult`, `forecast_ic_summary` a `ForecastICSummaryResult` of two `ICSummaryResult`s, `forecast_portfolio` a `ForecastPortfolioResult`, `forecast_quantile_spread` a `ForecastQuantileSpreadResult`, `forecast_holding_period` and `forecast_decay` a `ForecastWindowResult`, `forecast_calibration` a `ForecastCalibrationResult` whose `curve` is a `ForecastCalibrationCurveResult`, and `idio_calibration_summary` an `IdioCalibrationSummaryResult`. Each field keeps its name, so a read as `res.ann_ir` or `(; slope, curve) = res` does not change. `keys`, `pairs`, `merge` and a splat of a result raise a `MethodError`, and `values(res)` returns the result itself: read `fieldnames(typeof(res))` or `getfield(res, k)` instead. The library defines `==` on no struct, so compare two answers by their fields.
- **The results of the forecast evaluation and of the factor model diagnostics check their values.** `exposure_ic_summary` over a bare matrix returns the `ExposureICSummaryResult` of its other two methods, with `nothing` in `nf` and `fam`. `DataFrame(res)` writes a `ForecastWindowResult` or a `ForecastCalibrationCurveResult` as a table. Each constructor of the eight verbs above checks its values: a p-value, a hit rate or a coverage share outside `[0, 1]` and a deviation below zero raise a `DomainError`, and `NaN` passes. `ForecastSummaryResult`, `ExposureICSummaryResult` and `FactorSummaryResult` check their values in the same way now, and each takes a keyword constructor.
- **`covariance_forecast_step` and `covariance_forecast_portfolio` return a type, not a named tuple.** `covariance_forecast_step` returns a `CovarianceForecastStepResult`, where v0.33 returned `(; n_valid, mahalanobis_ratio, diagonal_ratio, qlike, frobenius, standardised_return, portfolio_qlike)`. `covariance_forecast_portfolio` returns a `CovarianceForecastPortfolioResult`, where v0.33 returned `(; standardised_return, portfolio_qlike)`. A caller that reads a field by name, as `step.qlike` or `(; qlike) = step`, does not change. A splat `(; step...)`, `keys`, `pairs` and `merge` raise a `MethodError`. `==` and `isequal` of two Results compare their arrays by identity, so compare the fields. Each constructor checks its values: a negative `n_valid`, an `n_valid` above the count of assets, and portfolio fields of two lengths or two sizes raise. `CovarianceForecastSummaryResult` checks its values now too, and it takes a keyword constructor; v0.33 checked nothing.
- **`forecast_evaluation_summary(fe)` and `covariance_forecast_summary(cfer)` give scalar fields.** v0.33 gave a vector of length one in each field of a summary of one evaluation. Read `fs.spearman_mean_ic` where v0.33 read `fs.spearman_mean_ic[1]`. A spread of the forecast summary and `exceedance` of the covariance summary become a vector over the tail fractions or the levels. Pass a vector, `[fe]`, to keep the shape of v0.33.
- **A `Pipeline` keeps the container form of its steps.** v0.33 converted the steps of `Pipeline(; steps = [EmpiricalPrior(), InverseVolatility()])` to a `Tuple`, and its names too. v0.34 keeps a vector of steps as a vector, and its `names`, and the `names` and `results` of its `PipelineResult`, are vectors too. A `Tuple` of steps gives tuples, as in v0.33. The weights and every other value do not change. A read by index, by name, `length`, iteration and `map` do not change. A method of your own that dispatches on `pipe.steps::Tuple` or `res.results::Tuple` raises a `MethodError` for the vector form, so pass the steps as a `Tuple` to keep the form of v0.33.

  The positional `Pipeline(names, steps, cache)` takes a vector of names and a vector of steps too, where v0.33 raised a `MethodError`. `PipelineStep(; reads = [:returns], ...)` keeps the vector that you give, where v0.33 raised a `TypeError`. The keyword constructor of `PipelineResult` is new, and it takes a vector of names and a vector of results, as the positional `PipelineResult(names, results, ctx)` did in v0.33. A tuple of steps compiles the methods of a pipeline for each set of step types, and a vector compiles them once for each element type, so a vector can cost less time to the first result. An online step of a vector of two steps took 19.3 µs, against 15.0 µs for the tuple form, at 20 assets.
- **`gradient_state_seed` of `GradientMomentum`, `RootMeanSquareGradient` and `AdaptiveMomentGradient` returns a `PortfolioOptimisers.GradientAverageState`, and `transform_gradient!` returns the state with the transformed gradient.** v0.33 returned the zero average, the zero squared average or the pair of both from `gradient_state_seed`, and `ĝ` alone from `transform_gradient!(grad, gs, g)`. Write `gs, ĝ = transform_gradient!(grad, gs, g)` where v0.33 wrote `ĝ = transform_gradient!(grad, gs, g)`, and read `gs.v` and `gs.m` where v0.33 read the vector or `gs[1]` and `gs[2]`. A call with the state of v0.33, such as `transform_gradient!(GradientMomentum(), zeros(N), g)`, raises a `MethodError`, and so does `gs[1]`. The transformed gradient does not change.
- **`traverse_concrete_subtypes` returns a `Vector{Type}`.** v0.33 returned a `Vector{Any}`. The entries do not change. Pass a `Vector{Any}` as `ctarr` to collect into a vector of your own type.
- **Returns, prices and panel fields of integer data hold a float copy.** `ReturnsResult`, `PricesResult`, `NumericPanelField` and `TensorPanelField` convert an integer element type once, when you build them, so `eltype(rd.X)` of `ReturnsResult(; nx, X = [1 2; 3 4])` is `Float64`, where v0.33 kept `Int`. The values do not change, and a fit on such an input gives the fit of the float data, as in v0.33. A `Float32`, a `Rational` or any other element type is kept, as in v0.33.
- **`describe` of an asset panel with no field gives `Float64` share columns.** v0.33 gave the columns `missing` and `active_missing`, and the `missing` column of a `by` report, the element type `Any`.

### [Lot units of a finite allocation](@id migration-0-34-lot-units)

Both finite allocators buy each asset in whole lots of its own lot unit, for fractional shares and for board lots. The `unit` field takes a `LotUnit`, one number for every asset or one value for each asset, or a `LotUnitEstimator`, which names the lot units by asset or group and resolves against the new `sets` field of the allocator.

| v0.33 | v0.34 |
| --- | --- |
| `GreedyAllocation(; unit = 10)` | `GreedyAllocation(; unit = LotUnit(10))`. A bare number raises a `TypeError`. |
| `GreedyAllocation(; unit = 0.01, kwargs = (; digits = 2))` | `GreedyAllocation(; unit = LotUnit(0.01))`. The `args` and `kwargs` fields are gone. The first pass floors the lot count, so a fractional lot unit buys whole lots with no rounding keyword. |
| `PortfolioOptimisers.roundmult` | Gone, with the rounding that it did. |
| `DiscreteAllocation(; slv)`, which bought whole shares only | Takes `unit`, `sets` and `strict`. The default `LotUnit(1)` buys whole shares, as in v0.33, and the default fallback reads the same `unit`. The model counts lots in its integer variable and holds the shares in an expression, so a side with more than one optimal book can return another of them, with the same objective. |

### [A count or a fraction states its reading](@id migration-0-34-count-fraction)

A field that takes the size of a part of a set holds a `CountOf` or a `FractionOf`. `CountOf(n)` is `n` members, an `Integer` of at least one. `FractionOf(f)` is a share of the set, with `f` in `(0, 1]`. v0.33 read the type of a plain number: an `Integer` was a count, and any other real number was a fraction. Julia promotes the elements of a vector literal, so a search grid could turn a count into a float. A plain number is still a shorthand, and the field then holds the wrapper.

| v0.33 | v0.34 |
| --- | --- |
| `x.active == 0.2`, `x.sbar == 25`, `cv.subset_size == 3`, and the same read of `neighbours`, `window_size`, `train_size` and `test_size` | The field holds `FractionOf(0.2)`, `CountOf(25)` or `CountOf(3)`. Read `x.active.val` for the number. |
| A plain `1.0` in one of these fields | Raises a `DomainError`, because a grid promotes the count `1` to it. Write `CountOf(1)` for one member, or `FractionOf(1)` for the whole set. |
| `QuantileRule(; best = 0.2)` | `RankRule(; best = FractionOf(0.2))`, or the shorthand `RankRule(; best = 0.2)`. `QuantileRule` is gone. One rule can now take a count from one end and a fraction from the other. |
| `RankRule(; best = 0, worst = 5)` | `RankRule(; worst = 5)`. A count is at least one, so `nothing` states a tail that takes no asset. |
| `HopCount(; n = HopCountQuantile(; q = 0.25))` and `PathLength(; dmax = PathLengthQuantile(; q = 0.25))` | `HopCount(; n = FractionOf(0.25))` and `PathLength(; dmax = FractionOf(0.25))`. The budgets do not move. `HopCountQuantile` and `PathLengthQuantile` are gone. `q = 0` is refused, and `CountOf(1)` states that hop budget. |
| `HopCount(; n = 2).n == 2` | `HopCount(; n = 2).n` is `CountOf(2)`. Read `.n.val` for the number of hops. A plain float, such as `HopCount(; n = 0.25)`, is a fraction, where v0.33 refused it. In `PathLength(; dmax = 0.25)` a plain number stays a radius. |
| `ConditionalValueatRisk(; alpha = ScenarioCount(; n = 25))`, and every other significance slot | `ConditionalValueatRisk(; alpha = CountOf(25))`. The level is `25 / T`, as before. `ScenarioCount` is gone. A plain number in `alpha` is still the level itself. |
| `JuMPOptimiser(; l2c = EffectiveAssetFloor(; fraction = 0.5))`, and the same in `linfc`, `lpc` and `ProgrammeAllocationSet` | `JuMPOptimiser(; l2c = FractionOf(0.5))`. The ceiling does not move. `EffectiveAssetFloor` is gone, and `CountOf(m)` states the floor as `m` effective assets. A plain number in `l2c` is still the ceiling itself. |
| `WildBootstrapMeanTest(; min_periods = 2.5)`, and the same `OverlapMeanTest` | Raises a `TypeError`. `min_periods` is a count of windows, so it is an `Integer`. |
| `ActiveAssetsUncertaintyAlgorithm(; active = 1 // 5)` | Builds and calibrates. v0.33 raised a `TypeError` when you built the algorithm, because `active` took an `Integer` or an `AbstractFloat` only. |

### [Arrays of rank three hold their observations last](@id migration-0-34-layout)

Every array of rank three that the library takes or gives holds its observations on its last axis, so the matrix of one observation is one contiguous block. A v0.33 array of shape `T × N × K` is a v0.34 array of shape `N × K × T`, and `permutedims(A, (2, 3, 1))` converts one. A matrix over observations, such as the returns `X`, the weights `W`, a mask, the factor returns `f` or a one-factor exposure, does not change.

| Where | v0.33 | v0.34 |
| --- | --- | --- |
| `Z` of `cross_sectional_regression`, `predict`, `cross_sectional_r2` and `mean_cross_sectional_r2`; the field `Ms` of `CrossSectionalFactorModel`; `Ms` of `factor_family_basis` and `reduce_exposures`, and the result of `reduce_exposures`; `B` of `factor_attribution`, `forecast_factor_correlation`, `plot_forecast_factor_correlation`, `exposure_ic`, the `exposure_*` diagnostics and the `cs_regression_*` diagnostics | `observations × assets × factors` | `assets × factors × observations` |
| `factor_exposure` of `OneHotExposure` and `CurrencyExposure`, and `B` of `cross_sectional_groups` | `observations × assets × levels` | `assets × levels × observations` |
| `cs_gram`, and a stack given to `expand_factor_covariance` or `reduce_factor_covariance` | `observations × factors × factors` | `factors × factors × observations` |
| `dropped_factor_weights(fcb)` with no observation index | `observations × constrained families × reduced factors` | `constrained families × reduced factors × observations` |
| `descriptor_scores(...).S` | `observations × assets × descriptors` | `assets × descriptors × observations` |
| `vals`, `omsk` and `pmsk` of a time-varying `TensorPanelField` or `TensorPanelInput`, and `panel_field_values` of such a field | `observations × assets × labels` | `assets × labels × observations` |
| `feature_matrix` and `panel_feature_matrix` of a time-varying panel, and the `Z` of `distance(::FeatureDistance, Z)` and `cor_and_dist(::FeatureDistance, Z)` | `observations × assets × features` | `assets × features × observations` |

A static `TensorPanelField` and a static feature matrix keep `assets × labels` and `assets × features`.

### [Results that move](@id migration-0-34-numbers)

- **The last bits of a few kernels on arrays of rank three.** The matrix of one observation is now contiguous, so a product on it runs in BLAS. The stack of `expand_factor_covariance`, a realised `factor_attribution`, the panel collapse of a meta-optimiser and the mean of `AggregateFeatures` can differ from v0.33 in the last bits. On a panel of 60 assets, 24 features and 300 observations, the mean of `AggregateFeatures` moves by `4e-16` relative and the panel collapse by `4e-16`. A realised `factor_attribution` of 20 assets moves by up to `4e-15`, in its unattributed remainder. A distance near zero amplifies the change of the mean, so the angular distance of `FeatureDistance(; alg = AggregateFeatures())` on that panel moves by `1e-13` relative to its largest entry. `AggregateDistances` at `dims = 2` moves by `3e-15`. The new layout keeps every value of a `CrossSectionalFactorPrior` fit bit for bit.
- **The default `lambda = PrecisionBlend()` of a `CrossSectionalFactorPrior` reads the effective count of the factor moments.** The rule gives the factor mean the weight `max(0, 1 - K / (T_e B))`. v0.33 took `T_e` as the count of observations. v0.34 takes the smaller of the effective counts that the factor prior states for its mean and its covariance, and an estimator that weights or decays its rows states fewer. So the weight falls, and it can reach `0`. On a panel of 60 assets, 4 industries and 300 observations, with a market, an industry and two style factors, the resolved `lambda` is `0.1700` in v0.33 and `0` in v0.34. With no return forecast, every expected return of that fit is then `0`. To keep the v0.33 `mu`, state the `lambda` of the v0.33 fit as a number, which `res.rr.lambda` of that fit gives.
- **`NearestQuantilePrediction`, `sort_by_measure` and `quantile_by_measure` orient each measure before they reduce a vector.** v0.33 reduced the raw risks and then applied one sign, so a vector of measures that disagree on orientation, which `NearestQuantilePrediction` admitted, gave a number with no orientation and a wrong path. v0.34 multiplies each measure by `-1` when a smaller value is better, before the reduction. The result depends on the orientation of the measures:
  - **Measures of which a smaller value is better**, one or a vector. Under `SumScalariser`, the three functions select and sort as in v0.33. A vector under `MaxScalariser` now selects and sorts by the best measure of each path, where v0.33 used the worst risk. Write `MinScalariser()` to keep the v0.33 result, and `MaxScalariser()` for the v0.33 result of `MinScalariser`. `LogSumExpScalariser` also moves.
  - **Measures of which a bigger value is better**, one or a vector. `sort_by_measure` sorts as in v0.33 under every scalariser. Under the default call with no sign, `NearestQuantilePrediction` and `quantile_by_measure` now read `q = 1` as the worst path. Write `1 - q` to keep the v0.33 path, when `q_kwargs` keeps `alpha` equal to `beta`, as the default does.
- **`GreedyAllocation` with a lot unit below one.** v0.33 rounded the first pass with `Base.round`, which rounds to a whole share under the default `kwargs`. So a target could round above itself and stop the first pass early. v0.34 floors the lot count of each target. The shares of such an allocation differ, and they are multiples of the lot unit. A lot unit that is a whole number gives the v0.33 shares. A lot unit above one that is not a whole number gives other shares too, because v0.33 rounded the first pass to a whole share: at a lot unit of `1.5`, v0.33 bought `218` shares where v0.34 buys `217.5`.
- **The `cash` of a finite allocation is the cash that the account holds after the trade.** v0.33 reported the cash that the long side did not spend. That number left out the cash that no side received: the cash outside a budget below one, and the cash of a book whose long cash the floor at zero of `ProceedsCollateral` sets. On `w = [0.3, 0.25, 0.15, 0.1]`, `prices = [12.3, 45.6, 7.89, 101.1]` and `cash = 10000`, the shares do not change, and `cash` is `2038.6`, where v0.33 gave `38.6`. Under `ProceedsCollateral`, `sum(cost) + cash + fees` is the input cash. Under `CashCollateral`, `sum(abs, cost) + cash + fees` is. A negative `cash` is money that the book borrows.
- **`performance_summary` of a prediction whose optimiser gives many portfolios gives one entry for each member.** v0.33 gave the scalar figures of the first member and dropped the others. Each field is now a vector with one entry for each member, and each member reads its own series, benchmark, turnover and weights. Read `ps.sharpe[1]` to keep the v0.33 number. The same holds for weights in a `VecVecNum`, and for an `OptimisationResult` of a frontier, which v0.33 refused.
- **`log_wealth_regret` of a prediction whose optimiser gives many portfolios gives one Result for each member.** v0.33 gave one `LogWealthRegretResult` for the first member and dropped the others. v0.34 gives a `Vector` of `LogWealthRegretResult`, one entry for each member. Each member meets its own benchmark series, and the `path_length` of an entry reads the targets of its own member of the comparator. Two sides with many members pair by index, and a different count of members raises a `DimensionMismatch`. A side with one series pairs with every member of the other side. Read `regs[1]` to keep the v0.33 number. A pair of single series gives one Result, as in v0.33.
- **A selection rule and a redundancy algorithm drop a non-finite score.** v0.33 compared a `NaN` through `isless` and `>`. `RankRule` and `QuantileRule` (now `RankRule` with a `FractionOf`) could then return an empty mask, `action = :drop` kept the `NaN`, `QuantileRule` counted it in the size of the universe, a `ThresholdRule` with one bound admitted an infinite score on the open side, `CorrelationComponents` and `ClusterGroups` kept no member of a group whose first member had a `NaN`, and `PairwiseCorrelation` dropped both assets of a pair with one `NaN`. In v0.34 a `NaN` or an infinite score is outside every tail and every band, under each `action`, and the partner of a `NaN` asset survives their pair. A selector with a risk measure raises a `DomainError` on a non-finite score of a column with no gap, as in v0.33, so the change reaches a direct call of `rule_keep` or `redundancy_keep`, and the `NaN` that `FoldRiskScorer` and `WeightMassScorer` write at an asset that too few folds scored.
- **A corrected weighted fit with no positive divisor is `NaN`.** A corrected fit on one observation of positive weight divides by zero, and the weighted mean of one value can differ from it by one unit in the last place. So v0.33 gave `Inf` where the fit with no weights gives `NaN`: `var(SimpleVariance(; w = aweights([w])), x)` was `Inf` in 493 of 2000 draws and `NaN` in the others. Frequency weights that sum to less than one gave a variance of zero or below, such as `-0.0` for `fweights([0.4])`. v0.34 gives `NaN` in each case, in `SimpleVariance`, in the weighted `cov` of `GeneralCovariance` and `Covariance`, and in `StdValue` and `VarValue`. A fit with a positive divisor gives the v0.33 number bit for bit.
- **`var(SimpleVariance(; w, cvg = CoveragePolicy()), x)` on one series reads `w`.** v0.33 ignored the weights of the vector arm with no message, and gave the variance with no weights. On 12 observations with analytic weights, v0.33 gave `0.0013162` and v0.34 gives `0.0011678`, the weighted variance.
- **The default drop score of `PairwiseCorrelation` and `CorrelationComponents` skips a correlation that is not defined.** Under a `ce` with no matrix repair, such as `Covariance()`, the correlation with a constant column is `NaN`, so in v0.33 the summary of every column was `NaN`. `PairwiseCorrelation` then dropped both assets of each correlated pair, and `CorrelationComponents` raised an `IsEmptyError`. v0.34 summarises the finite entries of each column, and a weighted `measure` loses the weight of each skipped entry. On a correlated pair `A`, `B`, an unrelated `C` and a constant `D`, both algorithms keep `["B", "C", "D"]`, where v0.33 kept `["C", "D"]` and raised. The default `ce = PortfolioOptimisersCovariance()` refuses the `NaN` in its repair, as in v0.33.
- **The correlation of a constant column is `NaN` on the diagonal too.** The correlation of an asset with zero variance is `0 / 0` at every asset, itself included. v0.33 gave such an asset `NaN` off the diagonal and one on it under `Covariance`, `GeneralCovariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedCovariance`, `ImpliedVolatility`, `SpearmanCovariance` and `KendallCovariance`, and a `NaN` diagonal under a `CoveragePolicy`. Now every one of them gives the `NaN` diagonal, as `DistanceCovariance` did. So `cor(Covariance(), X)[i, i]` is `NaN` for a constant column `i`, and `distance` of a covariance matrix with a zero variance gives a `NaN` row. A weighted `SimpleCovariance` correlation with fewer than two observations of positive weight is `NaN` at every entry, as the unweighted fit on one observation is. An estimator that defines the dependence of a constant, such as `GerberCovariance` or a shrinkage in `Covariance(; ce)`, keeps its values.
- **A constant other than zero gets the same `NaN` row.** The mean of a constant can differ from it by one unit in the last place, so under `Covariance`, `GeneralCovariance` and the default `PortfolioOptimisersCovariance`, cash at a constant return of `0.0005` has a variance of about `1e-38`, not zero. v0.33 gave its row a correlation of about `1e-18` with each asset and one on the diagonal, and `HierarchicalRiskParity` and `HierarchicalEqualRiskContribution` gave the cash the whole weight. Now the row is `NaN` at every entry for every constant, also under observation weights, where a column that is constant on the observations of positive weight counts. The fit drops the asset, as it drops cash at `0.0`. The normalised mutual information of `MutualInfoCovariance` gives every constant the `NaN` row too, under each bin rule.
- **`number_effective_assets`, and the `n_eff` of `performance_summary`, read the concentration of a book and not its leverage.** The function is `sum(abs, w)^2 / dot(w, w)`, where v0.33 took `1 / dot(w, w)`. The two forms give one value on every book whose absolute weights sum to one, such as a long-only book with a budget of one. Elsewhere the value moves: `[1.0, -1.0]` gives `2`, where v0.33 gave `0.5`, and a book of zeros gives `NaN`, where v0.33 gave `Inf`. `performance_summary` also gives `long_exposure`, `short_exposure`, `gross_exposure` and `net_exposure` for each entry that holds weights, and `DataFrame(ps)` writes them after `n_eff`, so a measure cannot take one of those names.
- **`currency_excess_index` holds a cash index across a gap inside its span.** A deposit accrues interest on every day, so a cash total-return index has a value at every observation from its first value to its last one. v0.33 divided by the gap, so the index was `NaN` on each holiday of the market of one cash index, and so was every currency factor of that observation. v0.34 holds the last value of the cash index there, so the index keeps the exchange-rate move of that day, and the observation that ends the gap carries the accrual of the whole gap. On `fx = [2.0, 2.5, 3.0]`, a cash index `[1.0, 1.0, 1.0]` and a base cash index `[1.0, NaN, 1.5]`, v0.33 gives `[2.0, NaN, 2.0]` and v0.34 gives `[2.0, 2.5, 2.0]`. A gap of `fx`, and a gap before the first value or after the last value of a cash index, stay gaps.
- **A `PriceGapFill` under `CarriedPrice` keeps an asset with no observed training price.** v0.33 gave such an asset no entry in the `PriceGapFillResult`. So `apply_preprocessing` on a later window left every gap of the asset open, also after its first price in that window, where `partial_fit_transform` filled the gap. v0.34 keeps the asset in `nx` with a `missing` seed, so the fill reads the prices of the later window alone, as the online step does. `nx` under `CarriedPrice` now names every asset of the training window, and `fit_preprocessing` of a stepped `PriceGapFill` keeps the same assets. On a training window where `B` has no price, and a later window where `B` is `[5.0, NaN, 6.0, 7.0]`, v0.33 gives `[5.0, NaN, 6.0, 7.0]` and v0.34 gives `[5.0, 5.0, 6.0, 7.0]`. A fill with a statistic, such as `MedianValue()`, still gives the asset no entry.
- **A product of fields of the asset panel takes the promoted type of its fields.** A side of `EWVolumeRatio` that names a vector of fields reads their product. v0.33 multiplied in the type of the first field, so a `Float32` first field cut a `Float64` second field to `Float32`. v0.34 promotes the types, as the sum of fields does. With a `Float32` field times a `Float64` field near one, each entry of the product moves by up to `1e-7` relative, and an `EWVolumeRatio` over 30 observations moves by about `1.3e-8` relative. A product of fields of one type does not move.
- **A walk-forward with a `BudgetCosts` or a `BudgetMarketImpact` in `bgt` charges each fold the cost of its own trade.** v0.33 did not pass the previous weights to `bgt`, so every fold charged the cost of the move from the caller's reference `w`, and not from the book that the fold trades from. v0.34 replaces the reference with the previous weights, as a `Turnover` does, and the folds run in order. On the returns `0.01 .* randn(StableRNG(7), 200, 5) .+ 0.0005`, with `BudgetCosts(; bgt = 1.0, w = fill(0.2, 5), vp = 0.05, vn = 0.05, up = 0.5, un = 0.5)` and seven folds of `IndexWalkForward(60, 20)` under `MaximumReturn`, v0.33 ends at `[0.243, 0, 0.7, 0, 0]` and v0.34 ends at `[0.498, 0, 0.454, 0, 0]`. Write `fixed = true` on the estimator to keep the v0.33 result.
- **A `BudgetCosts` or a `BudgetMarketImpact` budget is a ceiling, and the floor of a `BudgetRange` in its `bgt` bounds the invested weights alone.** v0.33 wrote `sum(w) + cost == bgt` on a split of the trade into a buy and a sale, and nothing kept one of the two at zero. So a programme that gained from cash bought and sold one asset together, and held the false charge as cash. v0.34 writes `sum(w) + cost <= bgt`, and `sum(w) >= lb` for a floor. The unused budget is cash. With every mean negative, `MaximumReturn` gave `[0.15, 0.25, 0.25, 0.197, 0.15]` and gives `fill(0.15, 5)`. `MinimumRisk` under `bgt = 1.0` gave `sum(w) = 0.9514`, and it now sells to cash. Bound the cash with `bgt = BudgetRange(; lb = 0.95, ub = 1.0)`, or pin `sum(w) + cost` with `xbgt = true` on a `BudgetCosts`, under a mixed-integer solver.
- **A `Frontier` sweep of `MeanRisk` with a Custom Objective Term counts the term once.** v0.33 added the term to the objective penalty each time the model got an objective, and the penalty kept every copy. A return or a risk frontier sets the objective of the minimum-risk end point, of one maximum-return end point for each swept term, and of the sweep. So the end points solved with the term counted once and twice, and each point of a one-term sweep with the term counted three times. Now each solve counts the term once, so the points and the span of the sweep move. A sweep with no `cobj`, and a solve with no `Frontier`, do not move.
- **A fallback leader of `FollowTheLeader` solves on the allocation set of the head.** The set enters the entry of each member of the fallback chain of a JuMP leader. v0.33 gave the set to the held optimiser alone, so a fallback leader solved without it. The re-solve also sets the net budget of the held optimiser, and of each fallback, to the budget of one. So a fallback with `bgt = nothing` holds weights that sum to one. A solver-free fallback of a `BestConstantRebalancedPortfolio` takes the bounds of a `BoundedAllocationSet`, as the held estimator does.
- **A semidefinite phylogeny of a `ProgrammeAllocationSet` binds in the re-solve of `FollowTheLeader`.** v0.33 gave a `Variance` of the leader the second-order cone, because the variance read the phylogeny of the block of the leader alone. The rows of the set then sat on a lift that no term held down and that took no penalty, so the weights did not move with the set's `p`. v0.34 marks the weights in phase 1 of each block that holds a semidefinite phylogeny, so every `Variance` on them takes the semidefinite formulation. A variance that the objective minimises then holds down the lift that the rows bind, as in a batch `MeanRisk` with the same phylogeny in its own `ple`. On 6 assets and 120 rows with two linked pairs and `p = 0.05`, the largest `w_i w_j` of a linked pair is `0.01997` in v0.33 and `1.6e-7` in v0.34, where the batch `MeanRisk` gives `1.9e-7`. A leader with no variance does not move.
- **A `Variance` ceiling of a `ProgrammeAllocationSet` in the re-solve of `FollowTheLeader` takes the semidefinite formulation when the leader holds a semidefinite phylogeny in its own `ple`.** The mark of the previous item reaches every variance on the weights, so the ceiling bounds the lift that the rows of that phylogeny bind. v0.33 gave the ceiling the second-order cone.
- **A `TimeDependent` schedule in a field of the leader of an online rule resolves at each fold.** v0.33 resolved the schedules in the fields of the head alone. Each re-solve of the leader then reset a schedule in it to its fold-less value, the `default` or the static default of the field, so its entries never ran, and no message said so. v0.34 resolves each schedule of the rule tree at the fold, also in a leader among the experts of an `ExpertMixture` and under a `FollowTheLeadingHistory`. A schedule that reads `ctx.w_prev`, such as a `PreviousWeightsFunction`, gets the weights of the previous fold, and a walk-forward then runs its folds in order. On 10 rows of three assets and five folds of `OnlineIndexWalkForward(5, 1)` or `IndexWalkForward(5, 1; expand_train = true)`, a `MeanRisk` leader with `wb = TimeDependent(fill(WeightBounds(; lb = 0.0, ub = 0.4), 5))` had a largest weight of `1.0` at each fold in v0.33, and has `0.4` in v0.34.
- **The `cobj` of a `ProgrammeAllocationSet` enters the re-solve of a `FollowTheLeader` leader.** v0.33 dropped it with no message, so a custom objective term on the set had no effect on the leader. v0.34 adds it once to the objective of the leader, as the same term on the held optimiser. On 40 rows of three assets, a term that costs 10 times the weight of the first asset gave `[1, 0, 0]` on the set in v0.33, and gives `[0, 1, 0]` in v0.34, the weights of the term on the held optimiser.
- **`plot_weight_stability` boxes the rows of `prediction_weights`.** v0.33 stacked the weights of each fold on the universe of the caller and labelled the boxes with the names of the first fold. A fold whose universe differs from the first fold now boxes each weight under its own name, as the composition plots do, and a failed fold is absent from every box.
- **A search over a `MultipleRandomised` scheme with no `seed` draws its folds from `rng` itself.** v0.33 drew one seed from `rng` and split the data for each candidate with that seed. v0.34 splits the data once and passes the folds to each candidate. So at the same `rng`, the search scores other folds than v0.33, and `rng` ends in another state. Every candidate still scores the same folds. A scheme with a `seed` gives the folds of v0.33.
- **`plot_portfolio_cumulative_returns` of a population draws one curve for each member.** v0.33 drew an empty figure. Each curve takes the label of its member, the key of the path that `portfolio_report` uses, and the keywords of the call, as the curve of a path does.
- **A `TimeDependent` schedule inside an `Online(pipe)` step of a `Pipeline` resolves at each fold.** v0.33 read such a step as a step with no schedule, so each fold of an online scheme ran the `default` of the schedule, and a schedule with too few entries ran with no message. v0.34 reads the step as the pipeline that it wraps, so the step gives the answer of `Online(pipe)` run alone, and a schedule whose count of entries is not the count of folds raises a `DimensionMismatch`. On 150 rows of four assets with `TimeDependent([EqualWeighted(), InverseVolatility(), EqualWeighted()]; default = EqualWeighted())` and `OnlineIndexWalkForward(60, 30)`, fold 2 gave the equal weights in v0.33, and gives the inverse volatility weights in v0.34.
- **`EWMean`, `EWVolumeRatio` and `DaysToCover` divide their state by the sum of its weights.** The state of the recursion starts at zero, so after `n` valid observations of an asset it is `1 - decay^n` times a weighted mean. v0.33 gave that state as it is. So every value of an asset with a short history, such as an asset listed late, was shrunk toward zero, and its days to cover was too large by the inverse. v0.34 divides by `1 - decay^n`, as `EWVolatility` already did. This holds for the presets `EWMomentum`, `EWShareTurnover` and `EWAmihudIlliquidity` too. On a constant share turnover of `0.01` and the default half-life of `21`, the first value of an asset listed late was `0.005` in v0.33, and is `0.01` in v0.34. Its first days to cover halves. The values converge to the v0.33 values as the count `n` grows.
  `debias = nothing` on `EWMean` or `EWMomentum` keeps the state undivided, as v0.33 did. On a panel that the restart of the next row does not move, it gives the v0.33 values bit for bit. For a volume ratio, multiply by `1 - decay^n`, and divide a days to cover by it.
- **An inactive observation restarts `EWMean`, `EWVolumeRatio` and `DaysToCover`.** v0.33 wrote `NaN` at an inactive cell and kept the state and the count of the asset. So an asset that delisted and listed again carried its history from before the delisting, and a finite value at an inactive cell advanced the state. v0.34 sets the state and the count to zero at an inactive cell, as `EWVolatility` and the beta Descriptors do, so the warm-up runs again after a relisting. With a `skip`, the recursion after the restart reads no return of an observation at or before the inactive one. This holds for the presets `EWMomentum`, `EWShareTurnover` and `EWAmihudIlliquidity` too. A panel whose assets stay active after their first listing, and whose inactive cells hold no finite value, keeps its numbers. No keyword gives the v0.33 values back.
- **The degrees of freedom of an idiosyncratic variance of a `CrossSectionalFactorPrior` read the active mask.** The variance restarts an asset where it turns inactive, but v0.33 counted every finite residual of the asset. So an asset that listed again kept the count of its rows before the delisting, and a delisted asset, whose variance is `NaN`, had the full count. On a synthetic panel of 80 assets and 420 observations, with 18 to 28 delisted assets by the draw, each delisted asset had about 113 degrees of freedom under the market factor alone, and about 96 with an industry factor and a size factor too. Each one now has `0`. The count of an exponentially weighted variance now reads the rows after the last inactive row of each asset. A variance estimator of your own reads the mask in its own method, see [If you extend the library](@ref migration-0-34-extending). A bound that `ResidualInflation` sets moves only on a panel with a delisting or a relisting.
- **The exponentially weighted beta Descriptors regress the observations of each asset alone.** v0.33 advanced the market mean and the market variance at every observation, and the covariance of an asset only at its own valid observations, from a mean that started at zero. So an asset that is listed late, or that misses observations, divided a covariance of its own observations by a variance of all of them, and its beta was biased toward zero.
  v0.34 keeps one set of weighted moments per asset, of the market, of the reference series of an `EWMacroSensitivity` and of the asset, over the valid observations of the asset, so the beta is the slope of a weighted regression with an intercept on those observations. On the parity panel of 80 observations and 12 assets, the asset listed at observation 21 has an `EWMarketBeta(; half_life = 8)` of `1.24` at observation 29, where v0.33 gave `0.906`. An asset listed on the whole panel moves too, because v0.33 started its means at zero, and that start keeps the weight `decay^n` after `n` observations. On the same panel, such an asset moves by up to `0.29` at the first value of `EWMarketBeta(; half_life = 8)`, at observation 8, and by up to `0.0028` at observation 40. With the default `EWMarketBeta()`, it moves by `0.007` to `0.032` over observations 60 to 80. The same rules give five more changes:
  - **An inactive observation resets the asset** in `EWBeta`, `EWMacroSensitivity` and `EWDownsideBeta`, as it did in the residual volatility. A relisted asset starts a new history, and its beta is `NaN` until it has the observations of a new warm-up: `max(2, min_obs)` for a market beta, `max(3, min_obs)` for the partial beta of an `EWMacroSensitivity`, and `min_obs` for an `EWDownsideBeta`. v0.33 resumed the state that it left.
  - **A window of `agg_obs > 1` averages the series of an asset over the same observations**, those where the asset is active and every series is finite. An inactive observation clears the open window of its asset.
  - **A beta is `NaN` where it has no denominator.** That is where the market does not vary over the observations of the asset, where the market falls short of the target of an `EWDownsideBeta` on none of them (v0.33 gave `0`), and where the market and the reference series of an `EWMacroSensitivity` are almost perfectly correlated. The partial beta needs three observations, or two where the market is constant, which the intercept then absorbs.
  - **The shrinkage of an `EWBeta` with a `group` weighs each beta against the sampling variance of the weighted least-squares slope**, which needs three observations. v0.33 divided the residual variance by twice the half-life. A beta with no finite variance turns `NaN` where its group shrinks it, and a group whose prior variance is zero keeps the lower bound of the weight.
  - **`EWResidualVolatility` forms a residual from the `beta_min_obs`-th observation of the beta**, and its warm-up counts the residuals. With the defaults and no missing return, the first value is at observation `69`, where v0.33 gave one at observation `60`.
- **The JuMP model of `MeanAbsoluteDeviation` is exact for every target of the deviations.** v0.33 registered the one-sided row `mad_t >= tgt - x_t` and reported `2 mean(mad)`, which is the mean absolute deviation only when the target is the mean of the net series. Under `mu = 0.0` the v0.33 model held `0.003182`, where the functor gives `0.003990`. v0.34 adds `mean(net_X) - tgt`, so the model and the functor differ by `2.6e-10` relative at most under every target. A portfolio with MAD and a target other than the mean moves. So does a portfolio whose prior mean is not the sample mean, such as a James-Stein mean, under the default target.
- **The entropic and the relativistic measures, the power-norm measures and the even moment model read no observation of zero weight.** The programmes of `ERM`, `RRM` and `PRM`, the JuMP models of `EntropicValueatRisk`, `RelativisticValueatRisk`, `PowerNormValueatRisk` and their drawdown and range forms, and the JuMP model of `LowOrderMoment(; alg = EvenMoment())` held one cone row for each observation, also for an observation of weight zero. Such a row holds no probability, but the row of a large loss stopped the solver far from the optimum, and the solver reported success. v0.34 builds the rows on the observations of positive weight. With a crash of `-0.3` on a zero-weight row of 150, the EVaR weights equal the weights without the row. At `p = 3` the v0.33 even moment model held `3.8389e-5`, where the functor gives `3.7756e-5`, and its weights moved by `6.5e-4`. With no zero weight, each model is the programme of v0.33.
- **`PRM` returns the largest loss with no solver where ``\alpha \pi^{-1/p} \le 1``.** The measure is then the largest loss. v0.33 solved the programme there, at the boundary of the cone, where a solver can stall and give `NaN`.
- **A `ub` on the gain tail of a `GenericValueatRiskRange` with a `DistributionValueatRisk` tail binds.** The v0.33 model bounded the negated value of the tail, so the bound did not bind the portfolio. v0.34 bounds `dot(mu, w) + z * g`, the value that the functor gives on `-w`. Under `MaximumReturn`, the gain tail is `0.017057` with no bound, and with `ub = 0.0085285` on the gain tail it is `0.0085285` at the optimum. A portfolio with such a bound moves.
- **`WorstRealisation` beside `Range` keeps its bound, and a second instance of a measure that reads no index warns.** `MaximumDrawdown`, `WorstRealisation`, `NoRisk`, `Range` and `BrownianDistanceVariance` register one risk expression in a model. In v0.33 a second instance of one of these types lost its bound and its scale with no message. In `[Range(), WorstRealisation(; settings = RiskMeasureSettings(; ub))]`, the `WorstRealisation` added no bound and no risk term, because both read one key. v0.34 builds the bound of `WorstRealisation` there, and its value at the optimum equals `ub`. A second instance of one type still has no effect, and it logs a warning that names its type and its settings.
- **`owa_rg(1)` is `[0.0]`.** v0.33 wrote `-1` and then `1` into the one entry, so it returned `[1.0]`, and the ordered weights range of one observation was that observation. `OWA_RG()` of one observation now gives `0.0`, as `Range` does. For `T >= 2` the weights do not change.
- **Three fits of the regime-adjusted moments move.** `LogRegimeAdjusted` with an `x` other than `1/2` scales the volatility by `exp(s / 2)`, where v0.33 took `exp(x s)`, which is correct only at `x = 1/2`. The raw statistic of `DiagonalTarget` for the first moment, `debias = nothing`, which v0.33 spelled `RawStatistic()`, divides by the mean of a ``\chi(n)`` law, ``\sqrt{2} \Gamma((n + 1) / 2) / \Gamma(n / 2)``. v0.33 divided by ``\sqrt{n}``, so at `n = 6` the raw statistic moves by the factor `1.08655` before the clip. Under the default `ExactDebias()`, the same fit moves by round-off alone, `7.4e-16` relative at most. A row with no valid asset counts as one lag of the HAC variance, where v0.33 skipped it, so the returns on the two sides of a holiday no longer read as adjacent. At `hac_lags = 2`, the variance of the first moment on a panel with a holiday moves by `0.14 %` at the median and by `0.47 %` at most.
- **`AngularDist`, and so the default `FeatureDistance`, keeps a `Float32` or a `BigFloat` input.** v0.33 promoted the type with `Float64`, so a `Float32` feature matrix gave a `Float64` distance matrix under every collapse. An `Int` or a `Rational` input still gives `Float64`.
- **`matrix_square_root(RidgeCholeskySquareRoot(), M)` keeps the type of a `Float32` matrix that needs a ridge.** v0.33 read the ridge as a `Float64`, so such a matrix got a `Float64` factor, where its plain factor is `Float32`.
- **`vcat` of two asset panels whose equal static fields have different element types promotes the type.** v0.33 took the element type of the first part, so a `Float32` field and an equal `Float64` field gave a `Float32` field. The field stays lazy.
- **A `DateWalkForward` with a negative `period_offset` keeps its last anchor.** v0.33 added the offset to the whole range of anchors. Under a calendar step the shifted range restarted its step from the shifted start, so it dropped an anchor in the last `abs(period_offset)` of the data, and the fold of that anchor. v0.34 shifts each date. On daily data from 2021-01-01 to 2021-02-25, with `period = Month(1)` and `period_offset = Day(-10)`, the anchor 2021-02-19 now opens a second test fold under `reduce_test = true`. The test windows are `[22:49, 50:56]`, where v0.33 gave `[22:56]`. A fixed step and a fixed offset, such as `Day` or `Week`, keep a `StepRange`.
- **`OptimalNumberClusters(; alg = SecondOrderDifference())` selects one cluster on two assets.** The ceiling of the count is `floor(Int, sqrt(2)) = 1`, and v0.33 selected `k = 2` on the hierarchical and on the non-hierarchical branch. v0.34 returns the ceiling, as `SilhouetteScore` and a stated `k` do.
- **`BayesianBlackLittermanPrior` forms its posterior mean before `mp` processes the covariance.** v0.33 formed the mean from the processed covariance. So a processing step that changes the covariance, such as `MatrixProcessing(; dn = Denoise())`, moved the mean, and the equation `mu == rr.M * fpr.mu + rr.b + rf` of its docstring failed by `0.0060`. The default `MatrixProcessing()` leaves a positive definite covariance unchanged, so a default fit does not move.
- **`OWAJuMP(; alg = MaximumEntropy())` maximises the entropy of the L-moment coefficients.** v0.33 maximised the entropy of an auxiliary vector that every feasible point let take the value `1/T`, so the objective did not depend on the weights, and the weights were where the solver stopped. So the two encodings, `RelativeEntropy()` and `ExponentialConeEntropy()`, gave weights `6.1 %` apart. v0.34 has one maximiser, and the weights of the two encodings differ by `2.7e-6` at most. The OWA weights of `MaximumEntropy` move. The default `so` resolves to `1e-3` under `MaximumEntropy`. At `so = 1`, Clarabel stopped short on 11 of 15 programmes of the new objective, and each of them fell back to `ncrra_weights`.
- **The radius of a distributionally robust measure reads the count of the rows that the measure holds.** This holds for `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalValueatRiskRange` and `DistributionallyRobustConditionalDrawdownatRisk`. v0.33 read the count of the observations behind the moments. Under a cap on the scenarios, `EmpiricalPrior(; max_scenarios)`, the rows are fewer, so the ball was too small. With `max_scenarios = 250` over 1250 observations, the radius of `ConcentrationRadius` and of `DualNormRadius` grows by `sqrt(5)`, and the radius of `DimensionalRateRadius` by `5^(1/N)` on `N` assets. The new field `n` of `CalibrationContext` carries the count, see [If you extend the library](@ref migration-0-34-extending). With no cap and no observation weights, the radius does not move.
- **`RateRadius` and `RateSignificance` read the count of the rows that the measure prices, and the observation weights.** v0.33 read the count of the observations behind the moments, and no observation weights. `RateRadius` now reads the count of its site, as the three rules of the row above do. `RateSignificance` reads the count that `CountOf` reads. With no cap on the scenarios and no observation weights, neither rule moves. Three cases move:
  - **A distributionally robust measure with `RateRadius` under a cap.** With `max_scenarios = 250` over 1250 observations, `RateRadius()` gives the radius `1 / sqrt(250) = 0.0632456`, where v0.33 gave `1 / sqrt(1250) = 0.0282843`. So the ball grows by `sqrt(5)`, and it equals the ball over the same 250 rows with no cap. `RateRadius` in a regularisation slot, `l1` or `linf`, under the cap does not move.
  - **A tail measure with `RateSignificance` under a cap.** Its level grows by `sqrt(5)` in the same way, from `c / sqrt(1250)` to `c / sqrt(250)`.
  - **Observation weights.** A robust measure or a regularisation slot with `RateRadius`, and a tail measure with `RateSignificance`, read the Kish count of the weights, where v0.33 read the count of the rows. On 250 rows with weights `0.99 .^ (249:-1:0)`, whose Kish count is `169.158`, both rules give `1 / sqrt(169.158) = 0.0768872`, where v0.33 gave `1 / sqrt(250)`.
- **A `MedianAbsoluteDeviation` with observation weights takes the weighted median of the absolute deviations.** v0.33 gave the deviations to `StatsBase.mad`, which reads no weights, so the weights moved the centre alone. A measure with no weights does not move.
- **`bigger_is_better` of a `NonOptimisationRiskRatio` follows its numerator, and `bigger_is_better(ThirdCentralMoment())` is `true`.** v0.33 gave `false` for each. So a search or a selection rule that scored on a ratio with a return numerator, such as `NonOptimisationRiskRatio(; r1 = MeanReturn(), r2 = ConditionalValueatRisk())`, or on the third central moment, put the worst candidate first. A ratio with a risk numerator still gives `false`.
- **`risk_contribution` divides each term by its own degree of homogeneity.** v0.33 read a ratio as a measure of degree one, and `VarianceSkewKurtosis` as one measure, so the contributions of a ratio of another degree and of `VarianceSkewKurtosis` did not sum to the risk. In v0.34 the contributions of a homogeneous measure sum to its risk. `EqualRisk` and a measure of degree zero give zero contributions.
- **`risk_contribution` gives the plain marginal contributions `w .* g` of a measure that is not homogeneous.** `g` is the gradient of the risk. v0.33 read the degree from the type of the measure alone, and divided by it. A fixed target other than zero, or a fixed fee, makes a measure not homogeneous, so no degree applies. These cases move:
  - A measure of degree 2, 3 or 4 with a fixed target other than zero: a `LowOrderMoment`, a `HighOrderMoment` or a `ThirdCentralMoment` with a number target or a `VecScalar` target with an offset, and a `TrackingRiskMeasure` with `SquaredL2Norm` against a benchmark other than zero. v0.33 divided by the degree.
  - A measure of degree other than one that reads the net returns, under a one-off fixed fee, which is `fl`, `fs` or `flq` without `AmortisedFees`, or under a periodic fee that does not cancel from its risk: a turnover against weights other than zero, `lq`, or an amortised fixed fee.
  - A ratio whose side is one of these measures.

  The contributions of these measures do not sum to the risk. A `RiskTrackingRiskMeasure` against benchmark weights of zero is its inner measure, so it divides by the degree of that measure, where v0.33 divided by one. Its contributions then sum to its risk.
- **`risk_contribution` and `risk_gradient` of a measure whose value is a solve read its worst-case distribution.** These are `EntropicValueatRisk`, `RelativisticValueatRisk` and `PowerNormValueatRisk`, their drawdown forms, their relative drawdown forms and their ranges, twelve measures in all, and every vector, ratio, tracking measure and `GenericValueatRiskRange` that holds one. v0.33 took a finite difference of one solve for each asset, and the gap of each solve was as large as the signal. So the contributions missed the risk: on the data of the review, `sum(rc) / risk` was `0.999957` for EVaR and `1.000159` for RLVaR. v0.34 solves once and differentiates the expected loss under the worst-case distribution. The contributions sum to the risk within `1e-6`, and `risk_gradient` equals a central difference within `2.4e-5`.
- **`ApproxOrderedWeightsArray` builds no p-norm cone for a weight vector with at most one entry strictly between its smallest and its largest value.** `owa_cvar` and `owa_wr` are such vectors, and so are both tails of `OWA_CVaR_RG`. v0.33 built the cones of every order in `p` for each vector. Such an optimum sits at the apex of every cone, and the default Clarabel stopped at `SLOW_PROGRESS`: the minimum-risk range of two CVaR tails gave `0.017781`, where the exact optimum is `0.017823`. v0.34 solves an exact linear programme for such a vector, and its value equals the exact optimum within `2.9e-8`. A vector with more inner entries, such as `owa_gmd` or `owa_tg`, keeps its cones and does not move.
- **`EqualRisk` keeps the element type of the weights.** v0.33 returned `inv(length(w))`, a `Float64`, for `Float32` weights.
- **The barrier of `NearOptimalCentering` reads both weight bounds.** v0.33 wrote `-log(w_i)` for each asset, so a lower bound other than zero added the hidden row `w_i > 0`, and the centre was not the analytic centre of the bounds. v0.34 writes `-log(w_i - lb_i)`. A portfolio with a lower bound other than zero moves. The default bounds `lb = 0` and `ub = 1` do not move.
- **`LogRiskBudgeting` with an orthant vector `z` drops the row `sum(z .* w) - k >= 0`.** No source states the row. It does not bind at the default budget of one, so only a portfolio whose gross exposure passes one moves.
- **A sweep on two terms of `VarianceSkewKurtosis` gives one portfolio for each pair of levels.** v0.33 swept the first `Frontier` and dropped the second with no message. A `Frontier(; N = 3)` on `vr` and on `kt` now gives nine portfolios, and the cap `max_frontier` counts the product.
- **Models (B) and (C) of `RelaxedRiskBudgeting` hold the factor `n` of their source, and `p` of Model (C) is its `λ`.** `RegularisedRelaxedRiskBudgeting` writes `ρ² >= n w'Σw`, where v0.33 wrote `ρ² >= w'Σw`, and `RegularisedPenalisedRelaxedRiskBudgeting` writes `ρ² >= n p z'Θz`, where v0.33 wrote `ρ² >= p z'Θz`. `n` is the count of the entries of the risk budget, and `Θ` is the diagonal of the covariance of `z`. Write `p / n` to keep the Model (C) of v0.33. No field keeps the Model (B) of v0.33. With a target return 1.2 and 1.5 times the return of the risk parity portfolio, Model (B) moves by `0.044` and `0.031`, and Model (C) at `p = 5` by `0.045` and `0.112`. `BasicRelaxedRiskBudgeting` does not move.
- **`RiskBudgeting` puts a floor on its scale variable `k`.** v0.33 left `k` free. The new field `kmin` defaults to `nothing`, which gives the floor `1e-4 / b`, with `b` the absolute upper end of the net budget, and zero for a budget of zero or an infinite budget. A negative `kmin` raises a `DomainError`. Where the floor does not bind, the solve moves within its precision: the pinned solves of the test suite moved by a median of `5e-5` to `1.6e-4`, and by `1.8e-2` at most.
- **A `Frontier` sweep under `MaximumRatio` solves its two end points on a model with `k = 1`.** v0.33 solved them on the ratio model, so at `rf = 0` every point of the sweep was the tangency portfolio, and at `rf > 0` the end-point solve failed. v0.34 builds a second model for the end points, and the sweep spans the range from the minimum-risk portfolio to the maximum-return portfolio. A level above the risk of the tangency portfolio still gives the tangency portfolio.
- **`RandomisedSearchCrossValidation` draws `n_iter` joint trials.** v0.33 drew `n_iter` values of each key and searched the grid of their product, so three keys gave up to `n_iter^3` candidates. v0.34 draws `n_iter` points of the joint grid. Over grids of vectors, it draws `min(n_iter, |Λ|)` distinct points, so on three keys of four values, `n_iter` of 3, 10, 64 and 200 gives 3, 10, 64 and 64 trials. With a distribution, each trial draws one value of each key, and a multivariate distribution gives one vector for each trial. The same `rng` gives the same trials. An `n_iter` at or above the size of a grid of vectors gives the grid search.
- **The functor of `Skewness` is the raw third moment of its coskewness matrix.** `expected_risk(Skewness(), w, pr)` gives `w' M3 (w ⊗ w)` of `pr.sk`, the value that a bound on the measure holds. v0.33 gave the standardised skewness of the returns of the portfolio. On 250 observations of 5 assets with a skewed asset, over a high order prior, v0.33 gave `0.0227` and v0.34 gives `2.92e-9`. Every reader of the functor moves, such as the span of a sweep on a skewness floor. Write `ThirdCentralMoment(; ve = SimpleVariance())` for the v0.33 value. The functor of `Kurtosis` reads `kt`, which each JuMP model of the measure read in v0.33 too, so the models do not move. Over a high order prior, its readers move by rounding alone: `expected_risk` by `1.0e-13`, `HierarchicalRiskParity` and `HierarchicalEqualRiskContribution` by `3.5e-14` at most, and `risk_contribution` by `6.4e-10`.
- **A weighted moment reads its effective count.** v0.33 read the count of the rows of `X` at each site that prices the sampling error of a weighted moment. v0.34 reads the Kish count `(sum(w))^2 / sum(w .^ 2)` of analytic or probability weights, `sum(f)` of frequency weights, and the count of the rows of a window. With no weights and with unit weights, 69 of 70 values do not move. The one that moves is a rolling window under a denoiser. These results move:
  - **A denoiser** over a weighted `Covariance`, `GeneralCovariance` or `DistanceCovariance`, over either exponentially weighted covariance, over a rolling or a seed `WindowedCovariance`, and the denoiser of a weighted `Cokurtosis` or `Coskewness`. A denoiser keeps the same factors at both counts when no eigenvalue lies between the two edges of the band of noise, so the matrix moves only when one eigenvalue does. On 90 observations, `WindowedCovariance(; window = 40)` under a denoiser moves by `1.79` relative, because the denoiser reads the 40 rows of the window.
  - **A prior with a weighted `me` or `ce`.** Its normal uncertainty sets, its calibration rules, the default `tau` of Black-Litterman and the denoisers of its assembled matrices read the Kish count. The normal sets of an entropy pooling or an opinion pooling prior read the Kish count of `w` in place of its perplexity, so they are wider.
  - **A `ShrunkExpectedReturns` over a weighted `me`.** `JamesStein`, `BayesStein` and `BodnarOkhrinParolya` price the error of the sample mean at the effective count of `me`. On the reference data of the test suite, three shrunk means over `SimpleExpectedReturns` with observation weights move by up to `6.8 %`, `10.6 %` and `62 %`. An unweighted mean keeps `T = size(X, 1)`, and its result does not move.
  - **A prior over a `StandardDeviationExpectedReturns` or a `VarianceExpectedReturns` with a weighted `ce`.** The mean states the count of the covariance of `ce`. So its normal mean set, its Black-Litterman `tau` and its calibration rules read a Kish count, such as `95.6`, where v0.33 read 200 rows.
  - **An `EmpiricalPrior` over a `PriorExpectedReturns` whose inner prior weights its mean or pools.** The outer mean states the count of the inner prior. So the normal uncertainty sets, the calibration rules and the default Black-Litterman `tau` of the outer prior read that count, where v0.33 read the rows. Under an inner mean with the weights `0.98 .^ (200:-1:1)` on 200 rows, the count is `95.58`. The moments do not move.
- **The bare `ImpliedVolatility()` does not repair a matrix that is not positive definite.** The v0.33 default held `mp = MatrixProcessing()`, which holds a `Posdef` repair. On 30 observations of 50 assets, the smallest eigenvalue was `1.7e-16` in v0.33 and is `-2.3e-19` in v0.34, and the entries move by `8.9e-17` at most. On 200 observations of 10 assets the matrix does not move. `PortfolioOptimisersCovariance(; ce = ImpliedVolatility(; …))` gives the v0.33 matrix, also as the `ce` of another estimator, such as `ClustersEstimator(; ce = PortfolioOptimisersCovariance(; ce = ImpliedVolatility(; ppy = 252)))`.
- **A table of prices with no gap and no field of the asset panel gives no asset panel.** `prices_to_returns` of such a table gives `pnl = nothing`, where v0.33 gave a panel whose masks were all true. A panel that holds its masks alone holds `pf = nothing`, where v0.33 held an empty vector. A table with a gap keeps a panel of its masks, and a table with a field of the asset panel keeps its panel. Code that reads `rd.pnl` of such data now reads `nothing`.
- **`CountOf` in a significance slot and `EntropyBudget` read the rows of the measure under a cap on the scenarios.** Under `EmpiricalPrior(; max_scenarios)` with no observation weights, the level of `CountOf(n)` is `n` over the count of the rows that the measure holds, and `EntropyBudget` reads the same count. v0.33 read the effective sample size of the observations behind the moments. In the test of the fix, v0.33 gave the level `0.02` where the rows give `0.1`, and an `EntropyBudget` paid `-2.716` on a budget of `-5`. With no cap, the level does not move.
- **The separate path of `RegimeAdjustedExpWeightedCovariance` with HAC lags scores an asset only on a built block.** With a `cor_decay` and `hac_lags > 0`, v0.33 wrote the block of the correlation only when every active asset had a diagonal. So a late listing kept the block of every other asset at the row before, and the next row scored those assets against it. v0.34 writes a zero row for an asset with no diagonal, and the other assets take their row. A covariance with one decay does not move.
- **The feature matrix of a categorical field of the asset panel with an observed mask holds one mask column.** The column is `"<name>::observed"`, where v0.33 gave one column for each level, such as `"sector=T::observed"`. The mask of a tensor with one label is `"<name>=<label>::observed"`.
- **`OWA_RG`, `OWA_CVaR_RG` and `OWA_TG_RG` return an `OrderedWeightsArrayRange`, and their optimum under `ApproxOrderedWeightsArray` moves toward the exact optimum.** v0.33 returned an `OrderedWeightsArray`. The value of each functor and the minimum risk under `ExactOrderedWeightsArray` do not move. On 100 observations of 8 assets, the exact value of each measure at the approximate optimum was above the exact optimum by `0.31 %`, `1.03 %` and `0.44 %` in v0.33. In v0.34 it is above it by `0.00 %`, `0.00 %` and `0.06 %`.
- **The `edof` of a `CrossSectionalFactorPrior` on a rank-deficient period counts the rank of the design.** Each period spends the rank of its design, where v0.33 spent its count of columns. A market column beside a one-hot industry block is such a design. On the panel of the test suite, with five columns of rank four, the `edof` of most assets is `96.316`, where v0.33 gave `93.319`.
- **A bound on `BrownianDistanceVariance` under `MaximumRatio` binds.** v0.33 bounded the risk expression, which is of degree two in the weights. Under the scale variable of the ratio such a row does not hold the bound, so the tangency portfolio could break it. v0.34 bounds the square root of the expression, which is of degree one, as `Variance` does. The bound then holds under `MaximumRatio`, and a `Frontier` on the measure sweeps the square root.
- **A JuMP solve with a risk bound or a return bound can stop at another point within the tolerance of the solver.** v0.34 divides each bound row by the size of its bound, and each anchor cone of `NearOptimalCentering` by the width of its region. A positive scale does not change the feasible set, so the optimum does not move, but the solver meets the rows on another path. At the default tolerances of Clarabel, the wealth of a point of a `MeanRisk` frontier at its return bound moves by `1.3e-5` against v0.33, and by `5.8e-7` at tolerances of `1e-12`. Its performance summary and its regret move with it. A ceiling of `NearOptimalCentering` on a measure such as `Kurtosis` or `EntropicValueatRisk`, which the unscaled rows broke at the default tolerances, holds on the cases of the review.
  A centring model that v0.33 stopped at `SLOW_PROGRESS` can solve: on the last 253 rows of `SP500.csv.gz`, with `r = UncertaintySetVariance(; ucs)` of a box set and the default Clarabel settings, v0.33 returned an `OptimisationFailure` and v0.34 solves.
- **A logarithmic return on a weighted prior reads the observation weights of the prior.** This holds for `expected_return(LogarithmicReturn(), w, pr)`, for `expected_risk` of an `ExpectedReturn` or an `ExpectedReturnRiskRatio` over a `LogarithmicReturn`, and so for each ratio and summary over a log return, on a prior with weights, such as an entropy pooling prior. v0.33 took the plain mean of `log1p.(X * w)`, where the JuMP model read the weights. On an entropy pooling prior with one view on a mean, `expected_return(LogarithmicReturn(), w, pr)` moves from `0.000556308` to `0.000982213`, and at the optimum of the model it equals the model within `1.9e-12` relative. A prior with no weights, an `ArithmeticReturn`, and `expected_risk` of a population of weight vectors do not move.
- **The warning of a JuMP optimiser that no solver finishes states each failed stage and its termination status.** v0.33 logged `Failed to solve optimisation problem.` and a pointer to `result.retcode.res`. v0.34 logs `Model could not be solved satisfactorily (n solver trial(s)).`, then one line for each failed stage of each solver, with the termination status in words, such as `INFEASIBLE: no solution satisfies every constraint`, and then the same pointer. Each failed trial in `res.retcode.res` holds `:termination_status`. The solve that builds a `JuMPResult` warned one line for each failed stage in v0.33 too, and it adds the line of the status. Each failed trial in its `trials` holds `:termination_status`. A test or a log filter that matches the v0.33 text must match the new text.
- **A `JuMPEntropyPooling` posterior puts no mass on a scenario of zero prior weight.** v0.33 wrote the relative entropy cone over every scenario. A zero prior weight forces a zero posterior weight only in exact arithmetic, so the solver gave such a scenario a small positive weight, and `kld` was `Inf`. On 60 scenarios with two of zero prior weight, the two posterior weights were `3.4e-10` and `8.3e-10` under a mean view, and `6.3e-10` and `3.4e-10` under a CVaR view inside its band. v0.34 fixes these weights at zero and writes the cone over the support alone, so `kld` is finite and equals the `kld` of `OptimEntropyPooling` to the tolerance of the solver. A prior that is positive on every scenario does not move. `LogEntropyPooling` now solves over such a prior, as [Calls that now answer](@ref migration-0-34-answers) states.
- **An `OptimEntropyPooling` fit gives the same posterior on each call.** The dual solve keeps the point of its last evaluation, and skips the update of the objective and the gradient when the next point is equal. v0.33 started that store as uninitialised memory. When a freed array of an earlier fit held the start point exactly, the first evaluation read a stale objective and gradient, so two equal `prior` calls in one process could give two posteriors. On four CVaR fits of `MeucciEntropyPoolingPrior`, each run 60 times after a loop that frees arrays, the v0.33 store gave 134 of 240 posteriors that differ from the fit that reads no stale store, by up to `1.5e-3`, and 2 of 240 fits raised `Entropy pooling optimisation failed`. v0.34 fills the store at the start point, and the same loop gives no difference and no error. A fit that did not read a stale store does not move.
- **`brinson_attribution` with one bound attributes the window of that bound.** v0.33 applied the window only when the call gave both `date0` and `date1`, and a single bound attributed the whole of `X` with no message. v0.34 applies each bound on its own. A call with `date0` alone runs from `date0` to the last observation, and a call with `date1` alone runs from the first observation to `date1`. Write `brinson_attribution(X, w, wb, asset_classes, col)` with no bound to keep the v0.33 number.
- **`expected_return` of an `ArithmeticReturn` with a fitted uncertainty set gives the worst-case return over the set.** v0.33 gave the nominal `dot(w, mu)`, where the model expression of the term, and each bound on it, is the worst case. So a return `Frontier` on such a term took its levels from the nominal return, and its last levels were above the largest worst case: on the last 253 rows of `SP500.csv.gz`, with an `L1UncertaintySet` of `CountOf(5)`, v0.33 swept `[0.013519, 0.030196]` and its last point was infeasible. v0.34 sweeps `[-0.001437, 0.022103]`, and every point solves.
  The value is the one that the functor of `UncertaintySetVariance` gives for a fitted set of the covariance. It reaches each ratio and each measure that reads the term, such as `expected_ratio` and `ExpectedReturn`, and the anchors of `NearOptimalCentering`. An optimiser fits an estimator in `ucs` once, before it builds the model, so the resolved terms in `res.jor.ret` hold the fitted set, and `expected_return(res.jor.ret, res.w, pr)` gives the worst case. An estimator in `ucs` outside an optimisation, and a term with no set, give the nominal return as in v0.33. To keep the v0.33 number, call `expected_return` on the same term with `ucs = nothing`.
- **`Accessors.set`, and a search, on a type whose constructor computes a field.** `LogRegimeAdjusted` computes `kappa` from `x` and `y`, `NormalEquationsFit` computes `coef` from its sums, and `CustomValueReturnForecastResult` and `TargetReturnForecastResult` set `hist` to `nothing`. v0.33 passed every field, the computed one too, to the positional constructor that `@concrete` writes, and that constructor skips the inner constructor. So the computed field kept its old value, and no check ran.
  `Accessors.@set la.x = 3.0` on `la = LogRegimeAdjusted()` kept `kappa = -1.2704`, where `LogRegimeAdjusted(; x = 3.0).kappa` is `1.6159`, and `x = -1.0` gave no error. `GridSearchCrossValidation` and `RandomisedSearchCrossValidation` write each candidate through `Accessors.set`, so a search over `x` or `y` fitted every candidate with the `kappa` of the start value. v0.34 calls the keyword constructor, which computes the field again and runs each check. A patch of the computed field raises an `ArgumentError` that names the fields to set.

### [If you extend the library](@id migration-0-34-extending)

- **Seven public types now subtype a root type, where v0.33 subtyped `Any`.** `AttributionComponent`, `AttributionBreakdown`, `AssetAttributionBreakdown`, `AssetFactorContribution` and `Resume` subtype `AbstractResult`. `CarriedPrice` and `PortfolioOptimisers.SubPortfolioUniverse` subtype `AbstractAlgorithm`. `PortfolioOptimisers.RangeTails`, which v0.33 did not have, subtypes `AbstractEstimator`. A method of your own on a root type now reaches them, and so do the library methods on the roots: the REPL shows each one field by field, and `length`, `iterate` and `getindex` treat it as a scalar. A method of your own that takes one of the seven and a root type in two positions can now be ambiguous.

- **A range of your own subtypes `PortfolioOptimisers.RangeRiskMeasure`, and the library builds it.** Every Range variant of the library subtypes `RangeRiskMeasure <: RiskMeasure`, a public type, where v0.33 subtyped `RiskMeasure`. A range of your own that decomposes into two point measures declares `PortfolioOptimisers.range_tails(r)` and `PortfolioOptimisers.range_risk_key(r)`, the key under which the model stores the expression of the sum. The method of `set_risk_constraints!` for a `RangeRiskMeasure` then builds both tails and registers their sum, so the range needs no builder of its own. v0.33 gave a range of your own no builder. `range_tails` of a measure that is not a range raises a `MethodError`, where v0.33 raised an `ArgumentError`. A range that fuses its tails still raises the `ArgumentError`.

- **A fill policy or a panel field input of your own takes the active mask in its own method.** `asset_panel` calls `panel_fill(alg, v, act, name)`, `panel_placeholder(alg, v, act)` and `panel_resolve(inp, amsk)`, as in v0.33. v0.33 also reached a policy that defined only `panel_fill(alg, v, name)` or `panel_placeholder(alg, v)`, and an input that defined only `panel_resolve(inp)`, through fallbacks that dropped the mask. These fallbacks are gone. Write `panel_fill(alg::MyFill, v, ::Option{<:AbstractVector{Bool}}, name)`, `panel_placeholder(alg::MyFill, v, ::Option{<:AbstractVector{Bool}})` and `panel_resolve(inp::MyInput, ::Option{<:AbstractMatrix{Bool}} = nothing)` to ignore the mask, or read it. A policy or an input with the v0.33 methods alone raises a `MethodError` in `asset_panel`. The library policies take `act = nothing` for a column with no mask, so `panel_fill(ForwardPanelFill(), v, nothing, name)` gives what `panel_fill(ForwardPanelFill(), v, name)` gave.

- **A method of yours that reads an array of rank three reads the observations last.** A method of `cross_sectional_regression` for an estimator of your own, of `unseen_member_design` for a rule of your own for an unseen member, of `factor_exposure` for an observed exposure of several factors, or of `attribution_leverage_split` for a rule of your own reads `Z[:, :, t]` where v0.33 read `Z[t, :, :]`, and gives an array of rank three with the observations last. See [Arrays of rank three hold their observations last](@ref migration-0-34-layout).
- **A rule of your own that reads the mean out of a recursion from zero** subtypes `AbstractZeroStartDebias`, which is public, and adds a method of `zero_start_mean(rule, s, decay, n)`, which is public too. `ExpWeightedExpectedReturns`, `EWMean` and `EWMomentum` take it in their `debias` field, and so do the three gradient transforms `GradientMomentum`, `RootMeanSquareGradient` and `AdaptiveMomentGradient`.
- **A gradient transform of your own returns its state with the transformed gradient.** `transform_gradient!(grad, gs, g)` returns `(gs, ĝ)`, the state of the transform after the period and the transformed gradient, where v0.33 returned `ĝ` alone and the rule kept the state that it passed in. Return the state that you wrote in place, as `return gs, ĝ`. A transform with the v0.33 return raises a `TypeError` at its first step. A transform with no method of `gradient_state_seed` keeps the state `nothing`, where v0.33 raised a `MethodError`. The three momentum transforms of the library keep a `PortfolioOptimisers.GradientAverageState`, which is public, with the count of the steps since the seed, where v0.33 kept a vector or a pair of vectors. A method of `learning_rate` for a schedule of your own that reads `st.gs`, the state of the transform in the state of the rule, reads `st.gs.v` and `st.gs.m` now.
- **A variance estimator of your own as the `ce` of `EWResidualVolatility` or `EWResidualDownsideVolatility` adds a method of `PortfolioOptimisers.reads_active_mask`, which is public.** The constructor refuses a `ce` that is not mask-aware, as [Calls that now raise](@ref migration-0-34-raises) states. It cannot see a method of `variance_series` over an asset panel that your type defines, so it refuses your type with an `ArgumentError`, where v0.33 called that method. If the method reads the active mask of each asset, add `PortfolioOptimisers.reads_active_mask(::MyVariance) = true`. A windowed series and a `PortfolioOptimisersCovariance` read the same method, and give your type the whole window.
- **A selection rule or a redundancy algorithm of your own drops a non-finite score.** A method of `rule_keep` for a subtype of `AbstractSelectionRule` returns `false` at every `NaN` and every infinite score, under every parameter of the rule. A method of `redundancy_keep` for a subtype of `AbstractRedundancyAlgorithm` returns `false` at every asset whose given score is not finite. A subtype of `AbstractAssetScorer` writes `NaN` at an asset that it cannot score, and the asset must not survive a selection.
- **The Gerber, Smyth-Broby and Gerber IQ algorithms and the shrinkage targets are not moment forms.** `GerberCovarianceAlgorithm`, `SmythBrobyCovarianceAlgorithm`, `GerberIQCovarianceAlgorithm` and `AbstractCovarianceShrinkageTarget` subtype `AbstractAlgorithm`, where v0.33 had `AbstractMomentAlgorithm`. A method that you wrote on `AbstractMomentAlgorithm` no longer reaches their members. An algorithm of your own in one of these families keeps working with the estimator that owns the family.
- **`DiscreteAllocation` and `GreedyAllocation`** have the fields `unit`, `sets` and `strict` before `fb`. `DiscreteAllocation` takes eight positional arguments, where v0.33 took five, and `GreedyAllocation` takes `unit`, `sets`, `strict` and `fb`, where v0.33 took `unit`, `args`, `kwargs` and `fb`. A method that names the type parameters of `DiscreteAllocation` by position moves, because `fb` is now the eighth. In the model of `DiscreteAllocation`, the integer variable is the lot count `z`, and `x` is the expression `lu .* z`. `finite_sub_allocation`, `finite_sub_allocation!` and `set_allocation_fees!` take the lot unit after the prices.
- **A collateral algorithm of your own needs a third method.** `ca(w, prices, cash, smoney, sfee, lmoney, lfee)` returns the cash that the account holds after both sides trade, and both allocators report it as `cash`. A rule with only the two v0.33 methods raises a `MethodError` when an allocator reports its cash. `ProceedsCollateral` returns `cash + smoney - sfee - lmoney - lfee`, and `CashCollateral` returns `cash - smoney - sfee - lmoney - lfee`. A `NaN` price in `prices` marks an asset with no price on the allocation date, and its weight in `w` is zero.
- **`FiniteAllocationInput`** has a field `upw` after `ca`, so its positional constructor takes nine arguments, where v0.33 took eight. The keyword constructor keeps every v0.33 keyword.
- **`EntropyPoolingPrior` and `MeucciEntropyPoolingPrior`** have a field `diagnose` after `opt`, so each positional constructor takes 18 arguments, where v0.33 took 17. The keyword constructors keep every v0.33 keyword. The default `diagnose = nothing` fits as v0.33 did. A solver, or a vector of solvers, in `diagnose` runs a feasibility programme over the scenarios before the entropy pooling solve, and a set of views that no posterior meets together raises a `DomainError` that names the view fields. The programme can cost more than the fit: on 1008 scenarios, from 1.6 to 69 times the time of the fit.
- **`GridSearchCrossValidation` and `RandomisedSearchCrossValidation`** have the fields `s_sca` and `n_best` after `scorer`. `n_best` is the count of the best candidates that the search keeps. `s_sca` reduces the values of a vector of search scorers in `scorer` to one value per candidate, and the default `nothing` gives the sum. They also have the field `rank_prediction` after `train_score`. With `rank_prediction = true`, the Result keeps the prediction that the search scored for each kept candidate, and the default `false` keeps none. Their positional constructors take three more arguments. The keyword constructors keep every v0.33 keyword, and `n_best = 1` with one scorer gives the v0.33 search.
- **`HighestMeanScore` has a field `scale`**, the weight of the scorer in a vector of search scorers. `HighestMeanScore()` gives `scale = 1.0`, and the scale is inert for one scorer, so a v0.33 search does not move. A method that dispatches on `HighestMeanScore` keeps working, and the type now has one type parameter. The constructor raises an `IsNonFiniteError` for a scale that is not finite.
- **`SearchCrossValidationResult`** has the fields `ranked`, `rank_idx`, `rank_scores`, `rank_predictions` and `path_ids` after `idx`, so its positional constructor takes 11 arguments, where v0.33 took 6. The keyword constructor keeps every v0.33 keyword, and the new keywords default to `[opt]`, `[idx]`, `nothing`, `nothing` and `nothing`. Under `EachValue()` in `r_sca` or `s_sca` of the search, `opt`, `idx`, `ranked`, `rank_idx`, `rank_scores` and `rank_predictions` hold one entry for each value, in a vector or a `K × L` matrix, and `test_scores` and `train_scores` hold one entry per measure under `r_sca = EachValue()`. So the bounds of these fields widen, and a method that dispatches on their types also meets these containers. Under `r_sca = PerCandidate(sca)` with a vector of measures, `test_scores` and `train_scores` also hold one entry per measure, and the other fields keep one ranking. A search of one value keeps the v0.33 types.
- **A search scorer of your own** can define `candidate_scores`, which is public, to give one value per candidate. The search then orders the candidates by it, and it can keep more than one. It refuses values of another length with a `DimensionMismatch`, and a `NaN` value with an `IsNonFiniteError`. A scorer that defines only the index form keeps working at `n_best = 1`, and a search at `n_best > 1` raises an `ArgumentError` that names the method to add.
- **A function scorer gives what a search scorer gives.** It gives a vector of one value per column of the score matrix, bigger is better, or the index of one winner, as in v0.33. The search reads the form from the return. A function that gives an index with `n_best > 1` raises an `ArgumentError` when the search runs, not when you build it. A scorer that gives an index raises an `ArgumentError` in a vector of scorers under a reduction in `s_sca`, and under `r_sca = PerCandidate(sca)`, because an index has no value to combine. Under `s_sca = EachValue()` it keeps its one winner, and its entry of `rank_scores` is `nothing`. A subtype with a `scale` field defines `PortfolioOptimisers.scorer_scale`, which is public, to give its weight in a vector. The fallback gives `1`.
- **Fewer type parameters on a Result.** A Result does not carry the type of an estimator in a type parameter, so a verb on it compiles one time for every configuration of the estimator. `MultiPeriodPredictionResult` has no type parameter for `opt`. `MeanRiskResult`, `RiskBudgetingResult`, `FactorRiskContributionResult`, `NearOptimalCenteringResult`, `HierarchicalRiskParityResult` and `SchurComplementHierarchicalRiskParityResult` have none for `r`. The fields keep their bounds and their values. A method that names the type parameters of these types by position moves. `Resume` has a second field, `opt`, the estimator that its Result carries, and its second type parameter is the type of that estimator. Dispatch on it in place of the fourth parameter of `MultiPeriodPredictionResult`.
- **No type parameter for a scalariser or a returns estimator.** `ResolvedJuMPOptimiser`, the `jor` of every JuMP optimisation Result, has none for `ret` and `sca`. It is `ProcessedJuMPOptimiserAttributes`, the `pa` of v0.33, see [Renamed keywords and changed defaults](@ref migration-0-34-renames). `HierarchicalRiskParityResult` has none for `sca`, and `HierarchicalEqualRiskContributionResult` has none for `ri`, `ro`, `scai` and `scao`. The fields keep their bounds and their values. A method that names the type parameters of these types by position moves.
- **`PredictionResult` has no type parameter for `res`.** Its three type parameters are the types of `rd`, `hw` and `idx`, and `res` keeps the bound `NonFiniteAllocationOptimisationResult` on the field. So the folds of every optimiser have one type, and `MultiPeriodPredictionResult` narrows its folds to that type: `eltype(p.pred)` is concrete, where v0.33 gave `PredictionResult`. Write `PredictionResult{<:Any, <:HeldWeightsResult}` in place of `PredictionResult{<:Any, <:Any, <:HeldWeightsResult}`, and `PredictionResult{<:PredictionReturnsResult{…}}` in place of `PredictionResult{<:Any, <:PredictionReturnsResult{…}}`. A `concrete_typed_array(p.pred)` by hand is no longer needed.
- **`LowOrderPrior` and `HighOrderPrior` have the field `eoc`, the effective number of observations of each moment.** It comes after `ens` in `LowOrderPrior` and after `skmp` in `HighOrderPrior`, so the positional constructors take 15 and 10 arguments, where v0.33 took 14 and 9. The keyword constructors give `eoc = (nothing, nothing)` when you omit it, and an entry of `nothing` means the number of rows of `X`. The property `pr.eoc` of a `HighOrderPrior` gives the four counts, the two of its low order prior first. `eoc` is not a type parameter, because an entry is `nothing` or a count by its value. So the type parameters are the 14 of `LowOrderPrior` and the 9 of `HighOrderPrior` of v0.33, in the same order, and a stated and an unstated count give one prior type.
- **`Stacking` stores a vector `opti` as a `Vector{OptE_Opt_TD}`.** v0.33 narrowed it to the union of the types of its elements, so each combination of inner optimisers gave a new type of `Stacking`. A method that dispatched on the element type of `opti` dispatches on each element. A mixed literal needs no `concrete_typed_array`.
- **An estimator of your own that holds a child on another axis than the assets.** The check of a `UniverseSets` walks the fields of each estimator that `asset_axis_fields` names. For a `@propagatable` struct with a `@vprop` field, these are the `@vprop` fields. For any other struct, these are all the fields that can hold an estimator, an algorithm or a vector. A struct of the second kind that holds a child that it fits on other data, such as the factor returns, defines `asset_axis_fields` for its type, and leaves that child out. Otherwise a correct universe in that child is refused.
- **`PerformanceSummaryResult`** has the fields `names`, `paths`, `members`, `date0` and `date1` before `n_periods`, `rf` after `compound`, and `n_eff`, `long_exposure`, `short_exposure`, `gross_exposure`, `net_exposure`, `measures` and `risk` after `turnover`. Its positional constructor takes 29 arguments, where v0.33 took 16. Build it with `performance_summary`, or with the new keyword constructor `PerformanceSummaryResult(; n_periods, ppy, …)`, which takes each field by name. The keyword constructor gives `nothing` to the keys and the dates, and an empty `NamedTuple` to `measures` and `risk`, when you omit them. In a summary of many entries, an omitted key or date is `nothing` at each entry. Both constructors check the values, as [Calls that now raise](@ref migration-0-34-raises) states.
- **`ClusterNode` has two type parameters, `ClusterNode{T, H}`, the types of `id` and `height`.** v0.33 had five, one for each field, so the type of a node held the shape of its subtree, and each new dendrogram compiled the methods that read it again. A method that names the type parameters of `ClusterNode` by position moves. `left` and `right` are `nothing` or a `ClusterNode{T, H}`, and the constructor raises a `DomainError` for a child of another id type or height type, which v0.33 accepted. `level` is an `Int`.
- **`CrossSectionalLinearRegression` and `CrossSectionalTargetRegression`** have a field `leverage` before `ex`, so their positional constructors take four and five arguments, where v0.33 took three and four. The keyword constructors keep every v0.33 keyword, and the default `leverage = true` runs the leverage check of v0.33.
- **`BudgetCosts` and `BudgetMarketImpact`** have a field `fixed` after their last field, and `BudgetCosts` has a field `xbgt` after `fixed`. So both positional constructors take eight arguments, where v0.33 took six and seven. The keyword constructors keep every v0.33 keyword, and `fixed = true` keeps the reference `w` at every fold, as in v0.33.
- **`JuMPOptimiser` holds its feasible set in a `ConstraintBlock`, in the field `cbe`.** The block holds the slots `wb`, `sbgt`, `gbgt`, `lt`, `st`, `lcse`, `cte`, `gcarde`, `sgcarde`, `smtx`, `sgmtx`, `slt`, `sst`, `sglt`, `sgst`, `tn`, `sets`, `tr`, `ple`, `ccnt`, `cobj`, `ss`, `card`, `scard`, `l2c`, `lpc`, `linfc`, `l1`, `l2`, `lp`, `linf` and `xbgt`. The positional constructor takes 11 arguments, `JuMPOptimiser(pe, slv, cbe, bgt, fees, ret, sca, sc, so, strict, cache)`, where v0.33 took 42. The keyword constructor keeps every v0.33 keyword, and it also takes `cbe`. A read such as `opt.wb`, a search key such as `"opt.wb"`, `Accessors.set` and a pipeline route into a slot give the values of v0.33. A method that names the type parameters of `JuMPOptimiser` by position moves, and so does code that reads a slot with `getfield(opt, :wb)`: read `opt.wb` or `opt.cbe.wb`. A path that names a slot, such as in an error message or in `group_frames`, now passes through the block, as `"opt.cbe.tr.tr"`.
- **`ProgrammeAllocationSet` holds its constraint kinds in a `ConstraintBlock`, in the field `cbe`, as `JuMPOptimiser` does.** `r`, `ret`, `sc` and `so` stay fields of the set. The positional constructor takes 7 arguments, `ProgrammeAllocationSet(pe, slv, cbe, r, ret, sc, so)`, where v0.33 took 38. The keyword constructor keeps every v0.33 keyword, and it also takes `cbe`. `set.wb` and `Accessors.set` give the values of v0.33. A method that names the type parameters by position moves, and so does a `getfield(set, :wb)` read: read `set.wb`. A path that names a slot passes through the block, as `"set.cbe.ple"`. A `TimeDependent` in a slot raises an `ArgumentError`, where v0.33 raised a `TypeError`: schedule the whole set.
- **A Custom Constraint or a Custom Objective Term of your own receives a `ResolvedJuMPOptimiser`.** Write `attrs::ResolvedJuMPOptimiser` where v0.33 wrote `attrs::ProcessedJuMPOptimiserAttributes`. `attrs.pr`, `attrs.fees`, `attrs.ret`, `attrs.wb` and the other resolved constraints of v0.33 read as before. The norm ceilings `l2c`, `lpc` and `linfc` and the penalties `l1`, `l2`, `lp` and `linf` are resolved in `attrs.cbr`, with each calibration rule replaced by its value, where v0.33 resolved them in `assemble_jump_model!` and held them on the optimiser alone. The four builders `set_weight_norm_2_constraints!`, `set_weight_norm_inf_constraints!`, `set_l1_regularisation!` and `set_linf_regularisation!` no longer check their number, because the stage 2 of the block, `resolve_constraint_block`, checks it.
- **`attrs.cbr` can be a vector.** When the head solves with more than one block, `attrs.cbr` is a vector of `ResolvedConstraintBlock`s with the block of the head first, and `attrs.wb` and the other forwarded reads give the block of the head.
- **A head of your own builds its weights and stops there.** `assemble_jump_model!` now adds the weight bounds and the budgets, in phase 1 of the block of the head, with the net budget `opt.bgt`. A head that called `set_weight_constraints!(model, attrs.wb, opt)` before `assemble_jump_model!` now raises an `ArgumentError` that names the key `w_lb` or `w_ub`, because the model registers the row twice: remove the call. A long-only head checks its bounds with `assert_long_only_weight_bounds(wb)`, where v0.33 passed `long = true` to `set_weight_constraints!`. That positional argument is gone.
- **`set_weight_constraints!` and the budget builders take `prefix`.** `set_weight_constraints!`, `set_budget_constraints!`, `set_long_short_budget_constraints!` and `set_gross_budget_constraints!` register their rows under the prefix of a block, and the default `Symbol("")` gives the names of v0.33. A `BudgetCosts` or a `BudgetMarketImpact` under a non-empty prefix raises an `ArgumentError`, because it registers shared entries. `assemble_allocation_set!` is gone. `set_block_constraints!` and `set_block_post_risk_constraints!` add a block, and `set_allocation_risk_return_bounds!` adds the ceilings and the floor of a `ProgrammeAllocationSet`.
- **A Custom Objective Term of a `ProgrammeAllocationSet` receives the `ResolvedConstraintBlock` of the set.** In a projection, `add_custom_objective_term!` gets the block Result of the set as `attrs`, where v0.33 gave `nothing`. The set also gives its `ccnt` and its `cobj` the price-adjusted allocation of the step through `factory`, as it gives its turnover and its tracking errors. `set_allocation_set_constraints!` returns the bounds of the step and the block Result, `(wb, cbr)`, where v0.33 returned `nothing`. On a `BoundedAllocationSet`, `cbr` is `nothing`.
- **A projection gives a set the price-adjusted allocation before it views the set at the investable mask.** The projection programme calls `factory(set, w)` on every asset, and then views the set at the mask of the step, as a JuMP head does. v0.33 viewed the set first, and then called `factory` with `w` on the mask. A Custom Constraint or a Custom Objective Term of your own that defines `port_opt_view` and holds `w` through `factory` now meets the view after `factory`, so its `port_opt_view` cuts `w` to the mask too. `set_allocation_set_constraints!` takes a three-argument form, `(model, set, cbr)`, which adds a block that the entry resolved. The four-argument and the five-argument forms resolve the step themselves and refuse an asset that the prior of the set cannot price, as in v0.33. `allocation_set_cobj` is gone, and `set_block_objective_terms!` adds the `cobj` of a block.
- **The rows of a set in a leader's model are registered under `blk_2_`.** The bounds and the short and gross budgets of a `ProgrammeAllocationSet` or a `BoundedAllocationSet` were anonymous rows in the model of a `FollowTheLeader` leader. The set is now the second block of the model, so its rows are `blk_2_w_lb`, `blk_2_w_ub`, `blk_2_sbgt` and the others, and a reader of the model can find them. The budget of one is the row `bgt` of the leader, because the re-solve sets the net budget of the leader to one. The return floor of a set clears its `rte`, so the floor no longer enters `ret_vec` of the leader. No weight moves, because the leader read `ret_vec` before the set added its floor.
- **A head of your own passes `blocks` to `assemble_jump_model!`.** A JuMP head that gets more than one block adds the rows of every block to its model, where it added the rows of its own block alone. Its `_optimise` takes the keyword `blocks` by name, gives it to `resolve_jump_optimiser`, and gives the same value to `assemble_jump_model!(...; blocks = blocks)`. Block `i` after the first registers its rows under the prefix `blk_i_`, so the second block gives `blk_2_w_ub`. A head of your own that leaves out the keyword of `assemble_jump_model!` adds its own block alone, as before. The unconstrained `NearOptimalCentering` adds the bounds and the budgets of each later block, and no other row of it.
- **A Custom Objective Term gets the objective of the model, once for each model.** `assemble_jump_model!` calls `add_custom_objective_term!` once, with its own `obj`, the declared objective of a `MeanRisk`. v0.33 called it in `set_portfolio_objective_function!`, once for each objective that the model got. So the end points of a `Frontier` sweep gave the term `MinimumRisk` and `MaximumReturn` as `obj`, and now give it the declared objective. A method that dispatches on `obj` to change the term at an end point no longer can. `set_portfolio_objective_function!` takes `(model, obj)`, where v0.33 took `(model, obj, optimiser, attrs)`. A head of your own that calls `assemble_jump_model!` gets its terms from it, and calls `set_portfolio_objective_function!(model, obj)`.
- **More entries of a JuMP model have a name.** A `BudgetCosts` registers its rows `wp_ub`, `wn_ub` and `cost_bgt_trade`, and a `BudgetMarketImpact` also registers `wip_pcone` and `win_pcone`, where v0.33 left them anonymous. The gain tail of a range of returns registers the negated series `gain_net_X`, and a drawdown measure registers the negated path `neg_dd`, under the prefix of the measure. A Custom Constraint of your own that registers one of these names in the same model raises an `ErrorException` of JuMP. The rows and the weights do not move.
- **A test of the mean of your own returns a `MeanTestResult`.** `mean_test` returns a `MeanTestResult`, which is public, where v0.33 returned the named tuple `(; t_stat, p_value, mean_ci_lower, mean_ci_upper)`. A method of `mean_test` for a subtype of `AbstractMeanTestEstimator` builds it with `MeanTestResult(t_stat, p_value, mean_ci_lower, mean_ci_upper)` or with the same four keywords. The constructor raises a `DomainError` for a p-value outside `[0, 1]` and for a lower bound above the upper bound, and a `NaN` passes. A caller that reads the fields by name, as `res.p_value` or `(; t_stat, p_value) = res`, does not change. A caller that calls `values`, `keys` or `merge` on the answer reads the four fields instead.
- **`factory` returns every value that has no method of its own.** `factory(a, args...; kwargs...) = a` takes `::Any`, where v0.33 took an estimator, an algorithm, a result or `nothing`, and raised a `MethodError` for any other value. A struct of yours with an `@fprop` field that holds data, or a covariance estimator of `StatsBase`, needs no method. The methods of `factory` that only returned their input on `StatsBase.CovarianceEstimator`, `AbstractBaseRiskMeasure`, `MomentMeasureAlgorithm`, `ValueatRiskFormulation`, `DimensionReductionTarget`, phylogeny estimators and results, a number with a weights vector, and an `AbstractRegressionTarget` with an `InterceptColumn` are gone, and the leaf gives the same answer. The array method takes an `AbstractArray` of any shape, where v0.33 took an `AbstractVector`.
- **A return forecast estimator of your own takes a last regression argument.** The prior calls `return_forecast(rfe, rd, csfm, cre)` with `cre` as `orthogonal_forecast_regression` gives it, `nothing` under every rule but `OrthogonalPartCalibration`. A member that reads no regression writes `return_forecast(rfe::MyMember, rd, csfm, ::Nothing = nothing)`, and a member that folds writes `return_forecast_step(rfe::MyMember, P, csfm, fs, ::Nothing = nothing)`. A member with only the three-argument method of v0.33 raises a `MethodError` in the prior.
- **A cross-sectional solve algorithm of your own takes six arguments in one method.** The regression calls `cross_sectional_solve(alg, A, y, t, F, ws)`, with the factorisation `F` that it took and the workspace `ws` of its task. v0.33 called a method of four arguments, `cross_sectional_solve(alg, A, y, t)`. Write `cross_sectional_solve(::MySolve, A, y, t, F = nothing, ws::NamedTuple = (;))`, and ignore the two slots when the member reads neither. A member with only the four-argument method raises a `MethodError` in the regression.
- **`resolve_deferred_quantities` takes a prior result.** A call with a second argument that is not an `AbstractPriorResult` raises a `MethodError`, where v0.33 returned the first argument. No caller in the library made such a call.
- **A cross-sectional solve algorithm of your own returns a `CrossSectionalSolveResult`.** `cross_sectional_solve` and `cross_sectional_target_solve` return a `CrossSectionalSolveResult`, which is public, where v0.33 returned the vector of the factor returns. The field `f` holds that vector. The field `edof` is new: the residual count of the fit, which the regression writes into `edof` of `CrossSectionalRegression`. A method for a subtype of `AbstractCrossSectionalSolveAlgorithm` builds it with `CrossSectionalSolveResult(f, edof)` or with the same two keywords. The constructor raises a `DomainError` for a residual count that is not finite, and a count below zero passes. A method that returns a vector, as in v0.33, or a named tuple raises a `MethodError` in the regression. A caller that used the vector reads `res.f`. A caller that compares two answers with `==` compares their fields instead.
- **A descriptor of your own that folds returns a `DescriptorStepResult`.** `descriptor_step` returns a `DescriptorStepResult`, which is public, where v0.33 returned the named tuple `(; de, D)`. A method for a subtype of `AbstractDescriptorEstimator` builds it with `DescriptorStepResult(de, D)` or with the same two keywords, from the estimator with its new state and the matrix of the descriptor. The carry fold of the prior reads it through `descriptor_carried`, which takes `nothing` or a `DescriptorStepResult`, so a method that returns the named tuple raises a `MethodError` in the fold. A caller that reads the fields by name does not change.
- **An unseen member rule of your own returns an `UnseenMemberDesignResult`.** `unseen_member_design` returns an `UnseenMemberDesignResult`, which is public, where v0.33 returned the named tuple `(; Z, P)`. A method for a subtype of `AbstractUnseenMemberRule` builds it with `UnseenMemberDesignResult(Z, P)`, or with the keywords `Z` and `P`, whose default is `()`. `P` is a vector or a tuple of the pairs `t => P_t`. The constructor raises a `DomainError` for a pair `t => P_t` whose `t` is not an observation of `Z`, and a `DimensionMismatch` for a `P_t` that is not square on the factor axis of `Z`. Build the type in a method of yours: the readers of the library read the two fields by name, so they do not refuse the named tuple, but they get no check of it. A caller that reads the fields by name does not change.
- **A rule of your own for an unknown entry returns a `LeverageSplitResult` and an `AttributionErrorsResult`.** `attribution_leverage_split` returns a `LeverageSplitResult` or `nothing`, and `attribution_leverage_errors` returns an `AttributionErrorsResult`. Both types are public. v0.33 returned the named tuples `(; assets, factors)` and `(; sys, factor, family)`. A method for a subtype of `AbstractUnknownEntryRule` builds them with `LeverageSplitResult(assets, factors)` and `AttributionErrorsResult(sys, factor, family)`, or with the same keywords. The defaults of `AttributionErrorsResult` are `nothing`, the answer of an attribution with no standard errors.
  The constructor of `LeverageSplitResult` raises an `ArgumentError` for marks that name no asset, because a rule that marks nothing answers `nothing`. The constructor of `AttributionErrorsResult` raises an `ArgumentError` when `sys` and `factor` are not both stated or both `nothing`, and when `family` is stated without `factor`. A method that returns a named tuple raises a `MethodError` in `attribution_leverage_nan` or in the realised attribution. The argument `ses` and the answers of `pass` are an `AttributionErrorsResult` too. A caller that reads the fields by name, as `s.assets` or `(; sys, factor) = ses`, does not change. `keys` of an answer raises a `MethodError`, and a destructure by position, as `assets, factors = s`, raises a `BoundsError`. Two answers are not `==`, because the types compare their vectors by identity, so compare their fields.
- **An orthogonal forecast fit of your own returns a `ForecastSplitResult`.** `orthogonal_forecast_rescale` returns a `ForecastSplitResult`, which is public, where v0.33 returned the named tuple `(; g, ap)`. A method for a subtype of `AbstractOrthogonalForecastFit` builds it with `ForecastSplitResult(g, ap)` or with the same two keywords. The constructor raises an `ArgumentError` when one part is `nothing` and the other is not. A method that returns the named tuple raises a `MethodError` in the prior. A caller that reads the fields by name does not change.
- **The buffer of `centring_lag_records` holds a `CentringLagRecord`.** Each record of the HAC term of an `EstimatedCentring` is a `CentringLagRecord`, which is private, with the fields `obs_count`, `valid` and `P`. v0.33 held the named tuple `(; obs_count, valid, P)`, with the same values. A method of `centring_lag_factor` of your own that reads a record by field name does not change. A method of `centring_lag_records` of your own that makes a buffer of the named tuple raises a `MethodError` when the fold pushes a record into it. Make the buffer with the element type `typeof(PortfolioOptimisers.CentringLagRecord(Int[], falses(0), P))`. A caller that calls `keys` or `merge` on a record raises a `MethodError`.
- **An online portfolio selection rule of your own takes the last slot of `online_update!` and of `rule_state_seed`.** Write `online_update!(alg::MyRule, st, w, x, rows, set, ::Option{<:AbstractVector} = nothing)` where v0.33 wrote the six-argument form, and `rule_state_seed(alg::MyRule, w, ::Option{<:AbstractAllocationSet} = nothing)` where v0.33 wrote the two-argument form. The last slots are the point at which an `ExpertMixture` asks its experts for a gradient, and the set of allowed weights that the head gives the seed. v0.33 had a generic method of each long form that dropped the slot, and v0.34 has none. A rule with only the six-argument form raises a `MethodError` as an expert of an `ExpertMixture`. A rule with only the two-argument form gets the default state `nothing` from the head. A first-order rule that gets `nothing` as the point of its gradient takes its own iterate.
- **A geometry of your own reaches the projection programme on a `ProgrammeAllocationSet`.** `project(proj::AbstractProjectionGeometry, set::ProgrammeAllocationSet, q, w)` solves the programme for every geometry, with the objective that `set_projection_objective!` writes for it. v0.33 had a method for each geometry of the library alone, so a geometry of your own raised a `MethodError` in `project`. It now raises the `MethodError` in `set_projection_objective!`, a private function, unless it has a method `project(proj::MyGeometry, set::ProgrammeAllocationSet, q, w)`, which is more specific than the method of the library.
- **A dynamic observation weight of your own returns one concrete weight type.** A moment risk measure now rebuilds itself with the weights that your `get_observation_weights` method returns. When the method infers a `Union`, as `eweights(1:n, lambda)` does, each call of the measure allocates 80 more bytes than before. Return one concrete type, as `eweights(n, lambda)` does, and the call allocates no more than before. The value does not change. The docstring of `DynamicAbstractWeights` shows the form.
- **A JuMP optimisation Result of your own declares its own property forwarding.** v0.33 defined `getproperty` and `propertynames` on `RJR_NRJR`, so a subtype of `RiskJuMPOptimisationResult` or `NonRiskJuMPOptimisationResult` read `res.w` and the fields of `jor` through its field `jr` with no declaration. These methods are gone, because they gave no `setproperties` method, and `Accessors.set` refused every patch of a `MeanRiskResult` or a `NearOptimalCenteringResult`. Write `@forward_properties MyResult begin forward(jr) end` after the struct, as each Result of the library does. A subtype without the block raises an error at its first read of `res.w`, because `w` is not one of its fields. The block gives `MeanRiskResult` and `NearOptimalCenteringResult` the names that the methods on `RJR_NRJR` gave, in the same order, and a patch of a field now gives a new Result. The names of `jor` are those of its v0.34 type, so a name of v0.33 that left `jor` is not a name of the Result either.

- **The carried states of the exponentially weighted beta Descriptors.** `EWBetaState` holds the `EWMoments` of each asset, the moments of the squared weights for the shrinkage, the open `EWReturnWindow`, the held betas and the count of the observations, and it is the state of an `EWBeta` too, where v0.33 used `EWBlockState`. `EWMacroSensitivityState` holds an `EWBetaState`, the constant-market flag of each asset and the two counts of the reference windows. `EWDownsideBetaState` holds the second moment of the market shortfall per asset in `vd`, a vector, and has no field `t`. A state of v0.33 does not fold into v0.34: fit the Descriptor again.
- **`CalibrationContext`** has a field `n` after `cs`, the count that the site prices, so its positional constructor takes five arguments, where v0.33 took four. The keyword constructor keeps every v0.33 keyword, and the default `n = nothing` reads the effective sample size of the prior, as v0.33 did. A radius rule of your own reads `ctx.n` where it is not `nothing`, as the radius rules of the library do.
- **A systematic repair of your own takes the count `T`.** The prior calls `systematic_processing!(srep, mp, sigma, X, T; kwargs...)`, with `T` the effective count of the observations, where v0.33 called the form of four arguments. Write `systematic_processing!(::MyRepair, mp, sigma, X, T::Real = size(X, 1); kwargs...)` for a subtype of `AbstractSystematicRepair`. A method with the v0.33 arguments alone raises a `MethodError` in the prior.
- **A variance estimator of your own takes the active mask in `variance_count`.** A `CrossSectionalFactorPrior` calls `variance_count(ve, X, amsk)`, a private function, with the active mask that its variance read, where v0.33 called `variance_count(ve, X)`. A method of your own with the two v0.33 arguments alone is not called there. The fallback then states no count, so the block records no degrees of freedom, and `ResidualInflation` raises an `IsNothingError` that asks for `dof`. Write `PortfolioOptimisers.variance_count(ve::MyVariance, X::PortfolioOptimisers.MatNum, amsk::Union{Nothing, AbstractMatrix{<:Bool}} = nothing)`. A looser bound on `X` or on `amsk` is ambiguous with the fallback, and the call raises a `MethodError`. When your variance restarts an asset where the mask turns `false`, count the rows after the last inactive row of the asset, as the exponentially weighted estimators of the library do.
- **A regression target of your own subtypes one of two families.** A target that subtypes `AbstractRegressionTarget` directly subtypes `AbstractUnpenalisedRegressionTarget` or `AbstractPenalisedRegressionTarget` now, both public. An unpenalised target takes every criterion of `StepwiseRegression`. A penalised target takes `:aic`, `:aicc` and `:bic`, as `ElasticNet` does. A target in neither family raises a `MethodError` in `StepwiseRegression` under the default `PValue()`, `:r2` and `:adjr2`.
- **`RiskBudgeting`** has a field `kmin` before `fb`, so its positional constructor takes six arguments, `RiskBudgeting(opt, r, rba, wi, kmin, fb)`, where v0.33 took five. The keyword constructor keeps every v0.33 keyword.

## From v0.34.0 to v0.34.1

### [Calls that now raise](@id migration-0-34-1-raises)

| Call | v0.34.0 | v0.34.1 |
| --- | --- | --- |
| `partial_fit!` of a `Coskewness` or a `Cokurtosis` whose `mp` has an `alg` step that reads the values of the sample, such as `mp = MatrixProcessing(; alg = LoGo(; de = Distance(; alg = VariationInfoDistance())))` or an algorithm of your own, or whose `mp` is a matrix processing estimator of your own | Folded the rows. The call with no data, `coskewness(ske)` or `cokurtosis(kte)`, then gave the step a matrix of zeros in place of the sample. Under a variation of information distance, `LoGo` raised a `DomainError` about a `NaN` distance, and the batch verb answered. | Raises an `ArgumentError` at the fold, as `partial_fit!` of a `PortfolioOptimisersCovariance` does. `supports_partial_fit` answers `false`, so a prior or a pipeline runs the batch verb over its own rows. Wrap the estimator in `Online` to fold it with the step. The new public trait `reads_sample_values` states which steps read the sample. A `LoGo` under a distance that reads the correlation matrix alone, such as the default `LoGo()`, reads none, so it still folds, and `partial_fit!` of a `PortfolioOptimisersCovariance` now folds it too. An algorithm of your own that reads no value of the sample folds when it adds `PortfolioOptimisers.reads_sample_values(::MyAlgorithm) = false` and a method `matrix_processing_algorithm!(alg::MyAlgorithm, sigma; kwargs...)` with no sample. A distance estimator or a distance algorithm of your own that reads the correlation matrix alone folds inside `LoGo` when it adds `PortfolioOptimisers.reads_sample_values(::MyDistance) = false`. |
| `descriptor` of `SalesToPrice()`, `GrossProfitability()`, `AssetTurnover()` or `SalesToEnterpriseValue()` over a panel with a negative sales figure on an active, observed cell | Divided the negative sales figure, as for any other number. `GrossMargin()` already refused it. | Raises a `DomainError` that names the field and the cell, as `GrossMargin()` does. Each of the four constructors sets `nonneg = [num]`, or `nonneg = [sales]` for `GrossProfitability`, because a sales figure below zero is a data error. A zero sales figure stays valid. To read the sales figure without the guard, build `PanelFieldRatio` with the same `num`, `den` and `gt0`, and no `nonneg`. |
| `descriptor` of `DebtToAssets()` over a panel with a negative debt on an active, observed cell | Divided the negative debt. `BookLeverage()` and `MarketLeverage()` already refused it. | Raises a `DomainError`, as `BookLeverage()` and `MarketLeverage()` do. `DebtToAssets` sets `nonneg = [num]`. To read the debt without the guard, build `PanelFieldRatio(; num = "total_debt", den = "total_assets", gt0 = ["total_assets"])`. |

## From v0.34.2 to v0.34.3

### [Results that move](@id migration-0-34-3-numbers)

- **A `RiskBudgeting` whose mixed-integer rows use a long and a short bit for each asset.** A short threshold `st`, a fixed fee, or `xbgt` beside another mixed-integer row builds these bits, on a model that splits the weights into a long and a short part. v0.34.2 applied the weight bounds, the thresholds and the fixed fees to the unscaled weights, which sum to `k` and not to the budget. A bound of one then held each weight under `1 / k`, so a book could come out equal-weighted, and a threshold did not hold on the weights that the optimiser returned. v0.34.3 scales each of them with `k`, as the long-only bits always did. A model whose thresholds v0.34.2 could meet only in the unscaled weights can now be infeasible.
- **A `RiskBudgeting` with `LowOrderMoment(; mu, alg = EvenMoment())` and a number or a `VecScalar` as `mu`.** v0.34.2 subtracted the target from the returns of the unscaled weights, so it read a target of `mu / k`. v0.34.3 scales the target with `k`, as the other algorithms of `LowOrderMoment` do.
- **A `RiskBudgeting` with an upper bound, `settings.ub`, on one of five risk measures.** They are a `Variance` in the semidefinite form, an `UncertaintySetVariance` with a box, an ellipsoid or a norm ball, a `Kurtosis`, a `LowOrderMoment` with `EvenMoment`, and a `VarianceSkewKurtosis` with a bound of its own or of a child. v0.34.2 compared the risk of the unscaled weights with `ub * k`, so the bound was too tight by a power of `k`, and a bound that does not bind could make the model infeasible. v0.34.3 bounds the risk of the weights that the optimiser returns. A second model of the risk states the bound, so a solve with such a bound is larger. A measure with no bound, and every other optimiser, builds the same model as before.
- **A `RiskTrackingError`, or a `RiskTrackingRiskMeasure` with an upper bound, on a tracked measure of degree two, under `MaximumRatio` or `RiskBudgeting`.** Such measures are a `Variance`, an `UncertaintySetVariance`, a `LowOrderMoment` with a second or an even moment, a `Kurtosis`, a `NegativeSkewness`, a `BrownianDistanceVariance`, a `VarianceSkewKurtosis` and a `TrackingRiskMeasure` with `SquaredL2Norm`. v0.34.2 compared the tracked risk of the unscaled weights with the bound times `k`, so the bound was too tight by a power of `k`. v0.34.3 bounds the tracked risk of the weights that the optimiser returns.
- **A `RiskTrackingRiskMeasure` with `DependentVariableTracking` in the objective, and a tracked measure of degree two, under `MaximumRatio` or `RiskBudgeting`.** v0.34.2 subtracted the benchmark risk times `k` from a risk of degree two. v0.34.3 states both at degree one.
- **A `RiskTrackingError` with a small `err`.** The row of the bound divides by its bound, as the other bound rows do, so a solver holds a bound that is smaller than its tolerance.
- **A `Frontier` in the `settings.ub` of a `RiskTrackingRiskMeasure` with `IndependentVariableTracking`.** The levels are evenly spaced in the units of the expression that the bound of the tracked measure acts on, as they are for the tracked measure itself. For a `Variance` these are the units of the deviation, where v0.34.2 spaced the levels in the units of the variance. The two ends of the span do not move.
- **A `FactorRiskContribution` with a `RiskTrackingError` or a `RiskTrackingRiskMeasure` of a `Variance` under `IndependentVariableTracking`.** v0.34.2 bounded the variance of the portfolio in place of the variance of the weight difference, so a bound could make the model infeasible. v0.34.3 reads the weight difference, and it refuses an `rc` on such a `Variance`.

### [Calls that now succeed](@id migration-0-34-3-success)

- **`DependentVariableTracking` of a measure with a quadratic risk expression**, such as `Variance()` without a semidefinite phylogeny. v0.34.2 logged a warning at the construction of a `RiskTrackingRiskMeasure`, and the solver refused the model. v0.34.3 states the risk with a rotated second-order cone, and the constructor logs no warning.

## From v0.34.4 to v0.34.5

### [Calls that now answer](@id migration-0-34-5-answers)

| Call | v0.34.4 | v0.34.5 |
| --- | --- | --- |
| A covariance estimator of another package, such as `StatsBase.SimpleCovariance(; corrected = true)`, in a slot that reads the variances of a matrix: the `ve` of `KendallCovariance`, `SpearmanCovariance`, `MutualInfoCovariance`, `LowerTailDependenceCovariance`, `DimensionReductionRegression`, `ImpliedVolatilityRegression`, `ElasticNet`, `FactorPrior`, `FactorBlackLittermanPrior` and `CrossSectionalFactorPrior`, and the `ce` of `EWVolatility` | Refused by the constructor | Runs. The fit reads the variances of the estimator, the diagonal of its covariance matrix. A covariance estimator of the library runs in each of these slots too. The estimator of another package gets no observation weights. A slot that reads the variance of one vector, such as the `ve` of `SecondMoment`, `HighOrderMoment`, `ThirdCentralMoment` and `WindowedVariance`, still takes a variance estimator alone. |
| `WindowedCovariance(; ce = StatsBase.SimpleCovariance())` in `cov`, `cor`, `var`, `std` or a variance series, and `PortfolioOptimisersCovariance(; ce = StatsBase.SimpleCovariance())` as the `ce` of `EWVolatility` or the `ve` of `CrossSectionalFactorPrior` | `MethodError` at the fit | Runs. |
| `DimensionReductionRegression(; ve = ExpWeightedVariance())`, or another `ve` with no field `me` | `FieldError` at the fit | Runs. The mean of the factors takes the weights of `retgt`. |
| `partial_fit!` of a `CrossSectionalFactorPrior` whose `ve` folds and is not an `ExpWeightedVariance` or a `RegimeAdjustedExpWeightedVariance`, such as `SimpleVariance()`, `Covariance()`, `GeneralCovariance()` or `ExpWeightedCovariance()` | `MethodError` at the first fit | Runs, and the call with no data equals the batch fit. A `ve` that is not mask-aware refuses a step with a gap with an `IsNonFiniteError`, as the batch fit does. |
| `var(ce)` and `std(ce)` with no data, for a covariance estimator that holds a partial-fit state | `MethodError` | The diagonal of `cov(ce)`, and its square root. |
| `partial_fit!` of a prior whose covariance is a `GeneralCovariance` or a `Covariance` over an estimator other than `StatsBase.SimpleCovariance`, such as `EmpiricalPrior(; ce = Covariance(; ce = MyCovariance()))` | `ArgumentError` at the fold | Runs. `supports_partial_fit` answers `false` for such an estimator, so the prior runs the batch verb over its own rows, as it does for the bare estimator. `partial_fit!` of the estimator itself still raises the `ArgumentError`. |
| `covariance_forecast_evaluation` of a covariance estimator of another package | `MethodError` | Runs, as for `GeneralCovariance(; ce = ce)`. |
| `partial_fit!(ce::GeneralCovariance, X; active_mask)`, and the carry of an `EmpiricalPrior` with `ce = GeneralCovariance()` over an asset panel that varies in time | `MethodError` | Runs. An inactive cell folds as a `NaN`, as in a `Covariance`. |

### [Results that move](@id migration-0-34-5-numbers)

- **`DimensionReductionRegression` with `ve = SimpleVariance(; me = nothing)` and weights in `retgt`** takes the mean of the factors under those weights. v0.34.4 took the mean with no weights, so the intercept that it rebuilt was not the intercept of the fit.
- **`var`, `std` and a variance series of a `GeodesicShrinkageCovariance` over an asset panel**, when its `ce` is mask-aware, such as `ExpWeightedCovariance()`, read the gaps of the sample, as its `cov` does. v0.34.4 removed each asset with a gap from the window and gave it `NaN`, where `cov` estimates it. An `EWResidualVolatility` now takes such an estimator as its `ce`.

### [If you extend the library](@id migration-0-34-5-extending)

- **A variance estimator of your own in `DimensionReductionRegression`** that holds a mean estimator in a field `me` adds a method `PortfolioOptimisers.standardisation_mean(ve::MyVariance, w) = ve.me`. Without it the mean of the factors takes the weights of `retgt`.
- **A variance estimator of your own that folds, in the `ve` of `CrossSectionalFactorPrior`**, gets the `active_mask` keyword alone in `partial_fit!`. Add a method of `PortfolioOptimisers.fold_mask_keywords` that gives the estimation mask too, if the fold reads it. A fold that reads the active mask adds a method of `PortfolioOptimisers.reads_active_mask` that returns `true`. Without it, a step with a gap raises an `IsNonFiniteError`.

## From v0.34.5 to v0.34.6

### [Concentration limits](@id migration-0-34-6-concentration)

A `ConstraintBlock` holds concentration rules, such as the UCITS 5/10/40 rule, in the new slot `conc`. Code that builds the block, its Result or an asset sets matrix estimator by keyword does not change.

- **`ConstraintBlock`** has the field `conc` after `sgst`, so its positional constructor takes 33 arguments, where v0.34.5 took 32. Pass `nothing` after `sgst`, or use the keyword constructor. The type parameters gain one entry after the one of `sgst`.
- **`ResolvedConstraintBlock`** has the field `conc` after `sgst`, so its positional constructor takes 33 arguments, where v0.34.5 took 32. The type parameters gain one entry after the one of `sgst`.
- **The show** of a `ConstraintBlock`, and of every optimiser that holds one, prints the row `conc ┼ nothing` after `sgst`. A doctest of your own that prints a `JuMPOptimiser` gains the row.
- **`AssetSetsMatrixEstimator`** has the field `on` after `val`, with the default `nothing`, so its type gains a second parameter. `AssetSetsMatrixEstimator(val)` still gives the v0.34.5 estimator. Its show prints the row `on ┴ nothing` last.
- **`asset_sets_matrix`** of an estimator takes the keyword `strict`, with the default `false`, and gives it to the names of `on`. A method of your own for a precomputed matrix that `asset_sets_matrix` reads must take keywords.
- **The exact cost budget**, a `BudgetCosts` with `xbgt = true`, names two rows of its model `cost_bgt_gd_ub` and `cost_bgt_gd_lb`, where v0.34.5 named them `cost_bgt_gz_ub` and `cost_bgt_gz_lb`. Under an objective that is not a ratio, the model holds no entry `cost_bgt_g`. Read the binaries from `cost_bgt_z` there.

## From v0.34.6 to v0.34.7

### [Views of a finite allocator](@id migration-0-34-7-allocators)

`DiscreteAllocation` and `GreedyAllocation` have the field `idx` after `sets`, with the default `nothing`. Code that builds them by keyword does not change.

- **`DiscreteAllocation`** takes nine positional arguments, where v0.34.6 took eight, because `fb` is now the ninth field. Pass `nothing` after `sets`, or use the keyword constructor. The type parameters gain one entry after the one of `sets`.
- **`GreedyAllocation`** takes five positional arguments, where v0.34.6 took three or four, because `fb` is now the fifth field and has no default. Pass `nothing` after `sets`, or use the keyword constructor. The type parameters gain one entry after the one of `sets`.
- **The show** of both types prints the row `idx ┼ nothing` after `sets`. A doctest of your own that prints an allocator gains the row.
- **An allocator with a `LotUnitEstimator`, after a selection.** `optimise` on the selected assets raised a `DimensionMismatch`, and with the `sets` viewed by hand it raised an `ArgumentError` under `strict`. Give `PortfolioOptimisers.port_opt_view(allocator, idx)` the index of the selection, and it buys the lots of the assets that remain.

## From v0.34.7 to v0.34.8

### [Calls that now answer](@id migration-0-34-8-answers)

| Call | v0.34.7 | v0.34.8 |
| --- | --- | --- |
| `prior` of an `OpinionPoolingPrior` with `alg = LogarithmicOpinionPooling()`, when an opinion of zero probability gives an observation a zero weight | `ArgumentError` | Runs. The opinion does not change the pool. |
| `prior` of an `OpinionPoolingPrior` with a large `p`, when the penalty takes the probability of every opinion below the smallest number | `ArgumentError` | Runs. The opinions nearest the consensus keep the probability. |

### [Calls that now raise](@id migration-0-34-8-raises)

| Call | v0.34.7 | v0.34.8 |
| --- | --- | --- |
| `OpinionPoolingPrior(; p = Inf)` | `ArgumentError` in `prior` | Raises a `DomainError` at the construction. |

### [Results that move](@id migration-0-34-8-numbers)

- **An entropy pooling prior with `OptimEntropyPooling`, the default optimiser, and a prior probability of zero** meets its views. With `alg = LogEntropyPooling()`, v0.34.7 stopped at the start of the solve and reported success, and the posterior missed the views. With `alg = ExpEntropyPooling()`, v0.34.7 could miss a view when an observation of zero prior probability held an extreme value. `JuMPEntropyPooling` had neither defect.
- **An `EntropyPoolingPrior` or a `MeucciEntropyPoolingPrior` with a prior probability of zero at an extreme return**, such as a crash that `w` removes, meets its views under every optimiser. v0.34.7 scaled each view with the return that the prior removes. A kurtosis view could miss its target by a third of it. An entropic value at risk view gave the prior back, with no error, or raised an error about the grid or about a `NaN` coefficient. The views now read the mean row of the other observations there, so the posterior moves by rounding when the removed returns are ordinary.

## From v0.34.9 to v0.34.10

### [Summaries and plots of weights read a gap as a prediction does](@id migration-next-summary-gap-filter)

#### [Results that move](@id migration-next-summary-gap-filter-numbers)

- **`performance_summary` of weights or of an optimisation result reads a gap in the returns as `predict` does.** The previous release multiplied the returns by the weights as they are, and `0 * NaN` is `NaN`. So one asset with a gap made the figures `NaN`, also an asset with a zero weight, and the `cvar` was a finite wrong number. Each return that is not finite is now zero. A gap at a zero weight gives no message. A gap at a weight that is not zero gives a warning that names the asset, and an `ArgumentError` under the new keyword `strict = true`. So `performance_summary(res, rd)` gives the figures of `performance_summary(predict(res, rd))`, except the three excess statistics, which only the prediction takes from the benchmark of `rd`. The figures of returns with no gap do not move. `plot_performance_summary` takes the same keyword.
- **`plot_portfolio_cumulative_returns`, `plot_drawdowns`, `plot_histogram`, `plot_rolling_drawdowns`, `plot_rolling_measure` and `plot_benchmark` of weights or of an optimisation result** read a gap in the same way, with a warning for a gap at a weight that is not zero, or an `ArgumentError` under the new keyword `strict = true`. `plot_portfolio_dashboard` reads a gap in the same way in its panels 2, 3 and 4, and takes the same keyword. `plot_histogram` dropped each row with a gap, and now it keeps the row. `plot_portfolio_cumulative_returns` of weights on a prior with a non-investable asset draws a finite curve. `plot_asset_cumulative_returns` does not change.

## From v0.34.10 to v0.34.11

### [Risk verbs read a gap as a prediction does](@id migration-next-risk-gap-filter)

#### [Results that move](@id migration-next-risk-gap-filter-numbers)

- **`expected_risk`, `risk_contribution`, `risk_gradient` and `factor_risk_contribution` of a `ReturnsResult`, and `expected_risk` of an optimisation result with a `ReturnsResult` or a matrix,** read a gap in the returns as `performance_summary` does. The previous release gave `NaN` for a moment measure, and a finite wrong number for a tail measure, with no message. Each return that is not finite is now zero, with a warning for a gap at a weight that is not zero, or an `ArgumentError` under `strict = true`. `factor_risk_contribution` of a prior reads the gaps of `original_X` in this way too. The train score of a search over an optimiser with no prior is now finite on returns with a gap. The figures of returns with no gap do not move. A bare matrix without a result, as in `expected_risk(r, w, X)`, keeps the old rule. For a gapped matrix, give a `ReturnsResult`, for example `ReturnsResult(; nx = nx, X = X)`.
- **`plot_risk_contribution`, `plot_factor_risk_contribution`, `plot_measures` and `plot_efficient_frontier`** draw these figures, and they take the keyword `strict`. `plot_measures` and `plot_efficient_frontier` bind each measure to the prior of the assets that it could estimate, so the default measures draw on a prior with a `NaN` asset, where the previous release raised an error. `plot_measures` of one weight vector draws one point, where the previous release raised an error.
- **`StepwiseRegression` and `DimensionReductionRegression` fit each asset on the observations where its return is finite**, and, through a `ReturnsResult` whose asset panel carries an active mask, where the mask is `true`. An asset that lists late gets the loadings of its own history, and no other asset changes. `DimensionReductionRegression` keeps one reduction of the factors over every observation. A column with no gap gives the same loadings as before. `factor_risk_contribution` of a `ReturnsResult` with a gap, and `plot_factor_risk_contribution`, raised a `BoundsError` under the default `StepwiseRegression`, and now they give the figures. An asset with no finite, active return raises an `IsNonFiniteError` that names it.
- **A cell that the active mask turns off is out of the fit of a regression also when its return is finite**, so the loadings of such an asset move. The loadings that `factor_risk_contribution`, a `FactorRiskContribution` optimisation and the exposure constraints fit from a `ReturnsResult` move with them.
- **A p-value search of `StepwiseRegression` that finds no p-value at any factor**, as for a return with no variance, gives the asset a model with the intercept alone, and a warning. The previous release raised a `BoundsError`.

## From v0.34.12 to v0.34.13

### [A `Frontier` on one tail of a range](@id migration-next-frontier-range-tail)

- **A `Frontier` in the `ub` of one tail of a `GenericValueatRiskRange`** takes its levels from the value of that tail at the two corner portfolios, in `MeanRisk` and in `NearOptimalCentering`. Before this change it took them from the value of the whole range, so the levels were too high and most points of the sweep were one portfolio. A range of your own, a subtype of `RangeRiskMeasure` that the generic builder builds, takes the same levels.

#### [If you extend the library](@id migration-next-frontier-range-tail-extending)

- **A `Frontier` on the gain tail of a range of your own** raises an `ArgumentError` when that tail reads the weights, the returns and the fees, a `WeightsReturnsFeesInput` measure, except a `ValueatRisk` with `DistributionValueatRisk`. Such a tail has no value on the negated portfolio, so the sweep cannot value its corners. Before this change the sweep took the span of the whole range.

## From v0.34.16 to v0.34.17

### [The walks enter the sides of a ratio measure](@id migration-next-ratio-data-benchmark)

#### [Calls that now succeed](@id migration-next-ratio-data-benchmark-success)

- **A `DataBenchmarkTracking` inside a `RiskRatio`, a `NonOptimisationRiskRatio`, a `MeanReturnRiskRatio` or an `ExpectedReturnRiskRatio`** reads the benchmark of the returns data. Before this release, `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `RiskLoss` and `expected_risk` raised an `ArgumentError`, because no reader bound it.
- **A ratio measure or an `ExpectedReturn` that holds per-asset data, with an asset that is not investable.** The data are a covariance matrix, benchmark weights, turnover weights or expected returns. Before this release, the call raised a `DimensionMismatch`, because it did not cut the parts of the measure to the investable assets.

#### [Results that move](@id migration-next-ratio-data-benchmark-numbers)

- **The walk-forward of an optimiser whose `RiskRatio` holds previous weights**, such as a `TurnoverRiskMeasure` or a `WeightsTracking` whose `fixed` is `false`, runs its folds in sequence and gives each fold the weights of the fold before. Before this release, the folds ran in parallel, and each fold read the weights that the caller gave.

#### [Warnings that are new](@id migration-next-ratio-data-benchmark-warnings)

- **A `RiskRatio` or a `NonOptimisationRiskRatio` that holds a reader with no `x_src`**, such as an `UncertaintySetVariance` whose uncertainty set has a prior of its own, in a head with a reader that states `x_src = ExcessSource()`. The head names the reader in its warning, as it does for the other measures. Such a reader that states `x_src = ExcessSource()` also drops the observations at which a vector benchmark has a gap.

#### [If you extend the library](@id migration-next-ratio-data-benchmark-extending)

- **A risk measure of your own that holds a tracking part** and adds a method of the internal `PortfolioOptimisers.bind_data_benchmark` also adds one of `PortfolioOptimisers.holds_data_benchmark`, which the bind of a vector and of a composite reads first. A measure that declares the part in `PortfolioOptimisers.deferred_slots` needs neither.

## From v0.34.17 to v0.34.18

### [Cardinality caps as a count or a fraction](@id migration-next-cardinality-caps)

The cardinality caps `card` and `scard` of `ConstraintBlock`, `JuMPOptimiser` and `ProgrammeAllocationSet`, and the `B` of `IntegerPhylogenyEstimator` and `IntegerPhylogeny`, take a `CountOf` or a `FractionOf`. A fraction resolves against the set that the fit sees, so `card = FractionOf(0.2)` keeps its meaning when a view or a resample reduces the universe, or when an asset leaves it. A plain `Integer` keeps its meaning, and the slot holds the same integer. A fraction rounds down, to at least one member.

| Call | The previous release | This release |
| --- | --- | --- |
| `JuMPOptimiser(; card = 0.2)`, and a plain real number between zero and one in `scard` or in `B` | A `TypeError` | Reads `FractionOf(0.2)`. |
| `JuMPOptimiser(; card = 3.0)` or `card = 1.0`, and the same in `scard` and `B` | A `TypeError` | Raises a `DomainError`. Write `3`, `CountOf(3)` or `FractionOf(1)`. |
| `IntegerPhylogeny(; A, B).B` with a `FractionOf` in `B` | A `TypeError` | A vector of integers, one cap for each row of the stored `A`. |
| A projection onto a `ProgrammeAllocationSet` that reads no rows, in a direct call of `project`, with a precomputed `lcse` or `gcarde` whose width is not the number of assets | The model raised the error | Raises the `DimensionMismatch` of the constraint width, as the same set raises it on rows. |
| `JuMPOptimiser(; smtx = [A, B], …)` with precomputed matrices and no `sets` | Raised a `MethodError` at the fit | Solves, as one precomputed matrix does. |

## From v0.34.18 to v0.34.19

### [Counts that a fraction gives](@id migration-next-fraction-readers)

Some readers of a fraction rounded the floating-point product of the fraction and the size, so the count could be one away from the count that the fraction states. They now compare the share of the count with the fraction. The default fractions and significance levels keep their counts, except in the row for the positions of `sbar = nothing`. There the sum of the prior probabilities rounded below `alpha`, and the window had two losses too many.

| Reader | Case | The previous release | This release |
| --- | --- | --- | --- |
| `NearestNeighbourMatch(; neighbours = FractionOf(0.29))` | 100 candidates | 28 neighbours | 29 |
| `IntegerConditionalValueatRiskView(; sbar = FractionOf(0.07))` | 100 observations | 8 losses | 7 |
| `IntegerConditionalValueatRiskView(; sbar = nothing)`, the floor of `2 * alpha * T` | `alpha = 0.07`, 100 observations | 15 losses | 14 |
| `IntegerConditionalValueatRiskView(; sbar = nothing)`, the positions at which the prior probabilities reach `alpha` | `alpha = 0.05`, 120 observations with equal probabilities | 14 losses | 12 |
| `RankRule(; best = FractionOf(0.575))`, and the same in `worst` | 100 assets | 57 assets | 58 |
| `LowerTailDependenceCovariance(; alpha = 0.07)` | 100 observations | 8 observations | 7 |
| `HillTailDecay` and `RadialTailDecay` at `alpha = 0.07` | 100 pooled values or distances | 8 values | 7 |
| `MCDCovariance(; alpha = 0.55, shr = MCDShrinkage())` | 100 observations | 56 observations | 55 |
| `MCDCovariance(; alpha = 0.58)` | 101 observations of one asset | 58 observations | 59 |

## From v0.34.19 to v0.34.20

### [The default big-M constant](@id migration-next-mip-big-m-scale)

- **The default big-M constant of a mixed-integer model, `ss = nothing`.** The previous release read `1000` times the largest weight bound `b`. This release reads the bound that the model holds on each term that the constant releases, with no factor of its own.
  - **Every weight bound finite, and a constant `k`**, as under `MinimumRisk`: the constant is `b`, the exact bound of each weight. A sub-group cardinality or threshold gates the sum of each group, so it takes its own constant, the largest group sum of `max.(abs.(lb), abs.(ub))`.
  - **Every weight bound finite, and a variable `k`**, under `MaximumRatio` or `RiskBudgeting`: the constant is the ceiling of `k` times `max(1, b)`. The ceiling is `10 N / g` for a `RiskBudgeting` of `N` assets, and `10 ohf / mean(max.(min(g, 1) .* mu .- rf, 0))` for a `MaximumRatio`, where `g` is the smaller of `abs(bgt)` and the gross exposure that the weight bounds and the budgets admit. `mu` is the vector of the return terms.
  - **An infinite bound** holds nothing, so the constant stays `1000 b`, or `1000` with no finite bound. Under a variable `k` it is at least the ceiling times `max(1, b)`.

  The rows of these models keep `k` at or below the constant. A small bound gave a constant below `k`, and a large bound under a free `k` gave a constant so far above the gated terms that the solver failed. A `MixedIntegerRiskBudgeting` with bounds of `±10`, `bgt = nothing` and `card = 5` was `INFEASIBLE` with Pajarito at `10^4`. Each new constant releases its rows, so the optimum does not change, but the solver can take another path to the same book, or return another book of equal objective. A stated `ss` does not change. Write `ss = 1000 * maximum(abs, bounds)` for the constant of the previous release.
- **A `BudgetCosts` or a `BudgetMarketImpact` in `bgt`** bounds the sum of the weights by the bound of its own `bgt`. The previous release read no bound from it. The big-M constant that an XatRisk measure derives is smaller for long-only weights, and for long-short weights with a short budget. The default `kmin` of a `RiskBudgeting` is `1e-4 / abs(bgt)`, and it was zero.

### [The price column of the Allocation table](@id migration-0-34-20-allocation-price)

- **The Allocation table of [`portfolio_report`](@ref) has the column `price`.** The columns are now `asset`, `shares`, `price`, `cost` and `weight`. The price of an asset is its cost divided by its shares, rounded to two decimal digits. A short position has a positive price. An asset with no share has the price `NaN`, which a writer shows as `—`. Code that reads this table by the name of a column does not change. Code that reads it by position finds `cost` and `weight` one column to the right.

## From v0.34.20 to v0.34.21

### [A time-series regression leaves a residual in each fit](@id migration-next-regression-saturated-fit)

#### [Results that move](@id migration-next-regression-saturated-fit-numbers)

- **`StepwiseRegression` and `DimensionReductionRegression` fit an asset whose model leaves no residual degree of freedom on the intercept alone, with a warning that names the asset.** Such a saturated fit happens when the asset has no more observations in the fit than its model has parameters. The previous release gave loadings that interpolate the returns, `edof = 0`, and a residual variance of zero, with no message. A factor prior then read the asset as a pure factor bet. The asset now gets a row of zero loadings, the mean of its returns as the intercept, and a positive `edof`. It happens to an asset that lists late and has few returns, and to every asset on a short sample, such as the first steps of an online rule. A fit that leaves a residual does not move.
- **The search of `StepwiseRegression` admits only a factor set that leaves a residual.** A saturated set has a residual of almost zero, so under `:aic`, `:bic` and `:r2` it scored best, and a backward search started from it. The search kept it, and the asset got interpolated loadings. The search now stops at the largest set that leaves a residual and that its criterion selects, so such an asset keeps its factors. A backward search whose full set saturates removes first the factor whose removal leaves the best set with a residual. When no set of one removal leaves a residual either, every candidate ties at the worst score, and no score ranks a removal. The backward search then takes the set of the forward search of the same criterion and target, with a warning that names the asset. On a sample with no more observations than factors, this happens to every asset, which the previous release gave the interpolated loadings of the full set.
- **A penalised fit with a residual count below one is saturated too.** Under `ElasticNet()` the count is a real number, and on fewer rows than columns it goes to almost zero and not below it. The previous release kept loadings that interpolate the returns, with an `edof` such as `2.3e-12` and no message. The asset now gets the intercept alone and the warning.
- **An asset with fewer than two finite and active returns raises an `IsNonFiniteError`** that names the asset and its count. The previous release fitted an asset with one return on the intercept alone, with `edof = 0`. **A sample of one observation raises an `ArgumentError`**, where `DimensionReductionRegression` raised a LAPACK error and `StepwiseRegression` fitted the intercept alone. Remove the asset from the sample, or fit over a longer window.

## From v0.34.21 to v0.34.22

### [The bounds of an asset give the side of its held bit](@id migration-next-held-bit-side)

#### [Results that move](@id migration-next-held-bit-side-numbers)

The weight bounds of each asset now give the side of its held bit in a mixed-integer model. The previous release read the short part of the model, so a held bit always gated a long weight. Numbers move in four classes of model, and every other model keeps its numbers.

- **A long threshold `lt` on a book whose bounds admit a short weight no longer forbids every short.** The previous release gave such a book one held bit for each asset, and each held asset had a weight of at least `lt`, so the book was long-only. The model now takes the long-short bundle where an entry admits both signs.
- **A short-only book is the mirror of a long-only book.** With `lt` alone, the previous release returned an infeasible model, and the book now solves. With `st` or a fixed fee, the book takes the held bundle, with `N` binaries in place of `2N`, and keeps its feasible set.
- **A `MixedIntegerRiskBudgeting` book with finite short bounds that do not bind** takes the orthant of the book with infinite bounds. The previous release forbade every short weight.
- **A `MixedIntegerRiskBudgeting` book with no threshold, cardinality or fixed fee** takes one sign bit for each asset and no gate rows. Its weights move inside the accuracy of the mixed-integer solve, up to `3e-4` relative on a book of 20 assets.

### [A net budget below zero needs a short budget](@id migration-next-negative-budget-short-budget)

#### [Calls that now raise](@id migration-next-negative-budget-short-budget-raises)

- **`JuMPOptimiser` with a net budget below zero and no short budget** raises an `IsNothingError`. This is a `bgt` below zero, or a `BudgetRange` whose `ub` is below zero, with `sbgt = nothing`. A `TimeDependent` schedule with such an entry raises too. The previous release failed only at the fold of that entry, and the constructor now raises. With no short budget, the long parts of the weights sum to the net budget on a book with a short side, and the weights themselves sum to it on a book with no short side. Neither sum can be below zero. So every such model was infeasible, and the solve returned an `OptimisationFailure`. Give a short budget: `bgt = -1, sbgt = 1` is a short-only book. A cost budget, `BudgetCosts` or `BudgetMarketImpact`, writes no row on the long parts, so it keeps its behaviour.

## From v0.34.23 to v0.34.24

### [A risk upper bound binds under `FactorRiskContribution`](@id migration-next-factor-risk-contribution-risk-bound)

- **A number in the `settings.ub` of a risk measure under `FactorRiskContribution`** now bounds the risk of the returned asset weights, as it does under `MeanRisk`. Before, the optimiser logged the warning "Risk upper bound … is not supported by `FactorRiskContribution`" and ignored the bound. Now the weights move when the bound is below the risk of the unbounded portfolio. A bound below the least risk that the constraints reach makes the solve fail, and the fallback runs. To keep the old weights, remove `ub` from the settings of the measure.
- **A `Frontier` or a vector in `settings.ub` under `FactorRiskContribution`** still raises an `ArgumentError`, because the optimiser solves its model once.

## From v0.34.25 to v0.34.26

### [A horizon prior leaves the arrays of its members](@id migration-next-horizon-prior-member-memory)

#### [Results that move](@id migration-next-horizon-prior-member-memory-numbers)

- **An `EmpiricalPrior` with a `horizon` converts copies of the moments of its members.** The previous release converted the arrays that the members returned, in place. A member can return an array that it holds: `CustomValueExpectedReturns` with a vector or a callable `val`, or an estimator of your own. The conversion then changed that array. So each later fit scaled the scaled moments again, and the `mu` of an earlier Result changed with no message. Now each fit gives the moments that the first fit of the previous release gave, and the array of the member keeps its values. A prior with no `horizon`, or with members that return new arrays, keeps its numbers.
- **`mean` of a `CustomValueExpectedReturns` with a vector `val` returns a copy of `val`.** A write into the result no longer changes the estimator.

### [An asset with no variance moves no regime statistic](@id migration-next-regime-asset-with-no-variance)

#### [Results that move](@id migration-next-regime-asset-with-no-variance-numbers)

These changes touch only a panel that holds an asset whose variance is at or below `min_val`, `1e-12` by default. An asset with a constant return, or a factor with structural zeros, is such an asset. Every other panel keeps its numbers.

- **The regime statistic of `RegimeAdjustedExpWeightedCovariance` scores no asset whose raw variance before the row is below `min_val`**, as `RegimeAdjustedExpWeightedVariance` already did. The previous release scored it. `DiagonalTarget` floored its variance at `min_val` and counted it, so the regime state and the multiplier moved. `PortfolioTarget` put almost all of the weight of its direction on the asset. Now the multiplier reads the other assets alone. This holds on the path with one decay and on the separate path.
- **On the separate path, the correlation of such an asset with every other asset is zero.** The previous release floored its diagonal mean at `min_val` before the root. Under HAC, or on pairs with uneven histories, the off-diagonal mean need not be near zero, and the clamp then reported a correlation of one.
- **The bias-corrected report of the separate path has zero off-diagonals for such an asset**, and its variance on the diagonal. The diagonal does not change.

### [The dates of a walk forward stay sorted](@id migration-next-walk-forward-dates-sorted)

#### [Calls that now raise](@id migration-next-walk-forward-dates-sorted-raises)

- **A `DateWalkForward` or an `OnlineDateWalkForward` whose `adjuster` returns dates out of order raises an `ArgumentError`** that names the adjuster. The previous release took the dates as they came. The search for the position of each date stops at the first date after the data, so the test windows of the split were out of order, with no message. The default adjuster, `identity`, keeps the order, and so does `period_offset`. Write an adjuster that returns its dates in increasing order.

## From v0.34.26 to v0.34.27

### [A Pipeline views each step at the assets that a universe step keeps](@id migration-next-pipeline-batch-view)

#### [Results that move](@id migration-next-pipeline-batch-view-numbers)

- **A step after an asset selector or a `MissingDataFilter` takes the values of the assets that the selector keeps.** A step states a value for each asset over the universe of the input data, because the selector picks its assets at each fit. The previous release gave the step to the fit as it was stated. A vector `WeightBounds`, a `NegativeSkewness` with its own coskewness, and every other value for each asset then met fewer assets than values, and the fit raised a `DimensionMismatch`, or read the values of the first assets. `fit` and `cross_val_predict` of a `Pipeline` now view each such step at the kept assets, in the order of the returns data, as `cross_val_predict` of an optimiser with `cols` does. A step with no value for each asset gives the same result as before.
- **A vector of the kept assets alone now raises a `BoundsError`.** The previous release fitted such a vector when the cut was the same at each fit, as for a `MissingDataFilter` that always drops one asset. This form worked only because the batch walk did not view the step. It failed with a selector that keeps other assets at each fold. State each value for an asset over the universe of the input data, with one entry for each asset of the input, and the walk keeps the entries of the assets that remain.
- **A nested `Pipeline` after a universe step views each of its steps too.** Its steps state their values over the universe of the input data of the outer `Pipeline`. The previous release fitted them as they were stated, and a vector `WeightBounds` in a nested optimiser raised a `DimensionMismatch`.
- **`fit(pipe)` with no data views the steps before and after the row owner too**, so `cross_val_predict` with an online scheme gives the weights of the batch walk for a pipeline whose optimiser follows a prior step.

## From v0.34.27 to v0.34.28

### [MultipleRandomised views a Pipeline at the assets of each path](@id migration-next-pipeline-subset-universe)

#### [Results that move](@id migration-next-pipeline-subset-universe-numbers)

- **`cross_val_predict` of a `Pipeline` with `MultipleRandomised` views each step at the assets of the path.** A step states a value for each asset over the assets of the data that the caller passes, as an optimiser does. The previous release fitted the steps as they were stated on the subset of each path. Each value for each asset, such as a vector `WeightBounds`, then met fewer assets than values, and a vector `WeightBounds` raised a `DimensionMismatch`. The view covers returns data and price data, the batch and the online walk, and `Online(pipe)`. A data step runs unchanged. A step with no value for each asset gives the same result as before.
- **A vector of `subset_size` entries now raises a `BoundsError`.** The previous release fitted such a vector on each path, but each path gave its entries to other assets. This form worked only because the path did not view the step. State each value for an asset over the universe of the input data, with one entry for each asset of the input, and each path keeps the entries of its own assets.

## From v0.34.29 to v0.34.30

### [A short budget range with no upper bound gives the long parts no upper row](@id migration-next-short-budget-range-upper-row)

#### [Results that move](@id migration-next-short-budget-range-upper-row-numbers)

- **A short budget `BudgetRange` with `ub = nothing` beside a net budget `BudgetRange` no longer caps the long parts at `bgt.ub`.** The previous release wrote the row `sum(lw) <= bgt.ub`. The short parts have no upper bound in this case, so the long parts have none either, and the row cut feasible books. For example, `bgt = BudgetRange(; lb = 0.5, ub = 1.0)` and `sbgt = BudgetRange(; lb = 0.2, ub = nothing)` refused a book whose long parts sum to `1.3` and short parts to `0.4`. With `bgt.ub` below zero, the row made the model infeasible, and the solve returned an `OptimisationFailure`. The model now has no such row, as the model of a number net budget beside the same short budget already had.
- **The same pair of ranges, with `lb = nothing` in the short budget, no longer writes the row `sum(lw) >= bgt.lb`.** The net row already implies it, and the feasible set does not change. The solver can take a different path to the same optimum.

## From v0.34.30 to v0.34.31

### [The factor prior of a CrossSectionalFactorPrior reads an unfitted factor return as a gap](@id migration-next-cs-prior-unfitted-factor-returns)

#### [Results that move](@id migration-next-cs-prior-unfitted-factor-returns-numbers)

- **The factor prior `pe` of a `CrossSectionalFactorPrior` gets `NaN` where the regression of an observation fits no factor return.** Three cases make such a return: a factor that no asset of positive regression weight loads on at the observation, such as an industry after its last asset delists; a member of a constrained family that no asset of the observation loads on; and a column that `DependentColumnDrop` dropped. Before, `pe` read the value that the regression stated, zero or the answer of the solve, as an observation. A run of such zeros pulled the variance of the factor down, and under `RegimeAdjustedExpWeightedCovariance` it moved the regime multiplier of every factor.
- **Now the default `ufmask = MaskedUnfittedReturn()` gives `pe` a gap there.** The default `pe` estimates the moments of a factor from the observations it has. A plain `pe`, such as `EmpiricalPrior()`, states no moment for a factor with a gap, so an asset that loads on it gets no finite moment and the optimiser leaves it out, as for a gap of an observed factor. The factor returns of the block, `fpr.X` and the asset scenarios keep the stated value. A fit where every factor return is fitted gives the same result as before.
- **The matrix processing `f_mp` reads the same gaps as `pe`**. A step of `f_mp` that reads the values of the factor returns, such as `LoGo(; de = Distance(; alg = VariationInfoDistance()))`, read the stated value as an observation, so it read a different sample than `pe`. It now bins each pair of factors over the observations where both returns are fitted. A step that reads only the covariance, as under the default `f_mp`, gives the same result as before. Two factors with no fitted observation in common have no distance, so `LoGo` now raises a `DomainError` there. This happens under `DependentColumnDrop` when the dropped member of a family moves from one level to another. Use a distance that reads the correlation matrix alone, or `ufmask = UnmaskedUnfittedReturn()`.
- **`ufmask = UnmaskedUnfittedReturn()` gives the result of the previous release.**

#### [New](@id migration-next-cs-prior-unfitted-factor-returns-new)

- **`CrossSectionalRegression` has the field `uf`**, the mark of each unfitted factor return, `observations × factors`. A `CrossSectionalFactorPrior` writes it. A result of `cross_sectional_regression` and a result that a caller builds leave it at `nothing`. The field comes last, so the positional constructor takes nine arguments, where the previous release took eight, and the type gains a ninth parameter, last. Pass `nothing` after `lv`, or use the keyword constructor, which keeps every keyword of the previous release. The show prints the row `uf ┴ nothing` last.
- **`CrossSectionalFactorPrior` has the field `ufmask` after `l1mask`**, so its positional constructor takes 32 arguments, where the previous release took 31. The keyword constructor keeps every keyword of the previous release. The type parameters gain one entry after the one of `l1mask`, so a method that dispatches on the position of a later type parameter moves. The show prints the row `ufmask` after `l1mask`.

## From v0.34.31 to v0.34.32

### [A view of a UniverseSets takes the value type of its entries](@id migration-next-universe-sets-view-value-type)

#### [Calls that now answer](@id migration-next-universe-sets-view-value-type-answers)

- **`port_opt_view` of a `UniverseSets` whose dictionary holds views no longer raises.** The previous release made the dictionary of the view with the value type of the old dictionary. A view of a group has another index type, so the view raised a `MethodError`. A user meets it with `UniverseSets(; dict = Dict("nx" => rd.nx))`, when `rd` is a row view of a `ReturnsResult`. An `EntropyPoolingPrior` with such a `sets` raised in its fit.
- **A fit no longer raises when it writes an entry on such a `sets`.** The entry of a fit writes the names of the assets that it cannot invest in, and a `NestedClustered` writes the names of its synthetic assets on the sets of its outer optimiser. Each write copied the dictionary with its old value type, and a `Vector` of names raised a `MethodError` in a dictionary of views. The copy now takes a value type that holds the new entry.

#### [Calls that return another type](@id migration-next-universe-sets-view-value-type-returns)

- **A view of a `UniverseSets` holds a view of each asset group, and copies no group.** The value type of the new dictionary is the type join of its entries. A dictionary of `Vector{String}` values gives `AbstractVector{String}` values, and each `xkey`-prefixed entry is a `SubArray` of the original group. The previous release copied each such entry into a `Vector`. Code that changes a group of the view in place now changes the group of the original `UniverseSets`. Call `collect` on the entry first.
- **A view of an estimator or a prior that holds a `UniverseSets` has another type than the estimator**, such as `port_opt_view(pe, i)` of an `EntropyPoolingPrior` with `sets`, or of an optimiser whose `sets` is set. Its `sets` holds a dictionary of another value type, so the type parameter of the field changes. The previous release kept the type when each group was a `Vector`. A container whose element type you take from the estimator, such as `Union{typeof(pe1), typeof(pe2)}[...]` or `Vector{typeof(pe)}`, cannot hold the view and raises a `MethodError`. Take the element type from the views, or let Julia infer it, as `[port_opt_view(pe1, i), port_opt_view(pe2, i)]` does.

## From v0.34.32 to v0.35.0

### [A frontier sweep and its fallback](@id migration-next-frontier-fallback)

#### [Return codes that change shape](@id migration-next-frontier-fallback-retcodes)

- **`NearOptimalCentering` gives one return code for each point of a frontier sweep**, as every other optimiser that sweeps does. `res.retcode` of a sweep was one code, and it failed when one point failed. Write `all(rc -> rc isa OptimisationSuccess, res.retcode)` in place of `res.retcode isa OptimisationSuccess`. A solve of one portfolio keeps its one code. A point whose anchor is infeasible now fails alone. It made every point of the sweep fail in the previous release.

#### [Calls that now raise](@id migration-next-frontier-fallback-raises)

An optimiser with a frontier sweep and a fallback `fb` gave the result of the fallback, also when every point of the sweep solved. It now gives the sweep when one point or more solved, and the fallback runs only when no point solved. These calls get the sweep where they got the one portfolio of the fallback.

| Call | The previous release | This release |
| --- | --- | --- |
| `NestedClustered` or `Stacking` with an inner optimiser that holds a frontier sweep and a fallback | Ran on the portfolio of the fallback | `ArgumentError`, as with no fallback. An inner optimiser gives one portfolio. |
| A walk-forward of an optimiser that holds a frontier sweep and the fallback `PreviousWeights()` | Ran the fallback on every fold | `ArgumentError` at the fold after a solved sweep, because a sweep gives no one portfolio as the previous weights. Optimise one portfolio per fold, or use a fallback that reads no previous weights. |
| `sort_by_measure` of a population whose paths hold a frontier sweep | An empty vector | `ArgumentError`. A path that holds a sweep has one score for each point and no rank. |
| `quantile_by_measure` and `NearestQuantilePrediction` of such a population | `ArgumentError` that named an empty data vector | `ArgumentError` that names the sweep |

## From v0.35.0 to v0.35.1

### [One fitted set for an UncertaintySetVariance](@id migration-next-ucs-variance-fitted-set)

#### [Results that move](@id migration-next-ucs-variance-fitted-set-numbers)

Each entry is about an `UncertaintySetVariance` with an estimator in `ucs`, such as the default `NormalUncertaintySet()`. A measure with a fitted set gives the same numbers as before. A `JuMP` optimiser now fits the set once, and every part of the optimisation reads it. In the previous release only the rows of the model read the set, and the other parts read the nominal variance.

- **A `Frontier` in `settings.ub`** spans the worst-case variance of the two corner portfolios. The previous release took the levels from the nominal variance, so the first point of the sweep was infeasible.
- **`RiskTrackingRiskMeasure` and `RiskTrackingError` with `DependentVariableTracking`** compare the worst-case variance of the portfolio with the worst-case variance of the benchmark. The previous release compared it with the nominal variance of the benchmark.
- **The field `r` of the result of a `JuMP` optimiser** holds the fitted set. So `expected_risk(res.r, res.w, res.pr)` gives the worst case that the optimiser read, where the previous release gave the nominal variance.
- **`NearOptimalCentering` with an estimator that reads the prior result**, such as `NormalUncertaintySet(; pe = nothing)` or `OrthogonalUncertaintySet()`, computes the risks of its anchors on the worst case. The previous release computed them on the nominal variance, and fitted the set again for each anchor.

#### [Calls that now succeed](@id migration-next-ucs-variance-fitted-set-success)

- **`NearOptimalCentering` with a risk measure that holds per-asset data, or an `UncertaintySetVariance` with an estimator, and an asset that is not investable.** The previous release raised a `DimensionMismatch`, because it did not cut the risk measure to the investable assets.
- **A `ProgrammeAllocationSet` whose ceiling `r` or tracking error `tr` holds an `UncertaintySetVariance` with an estimator that has its own `pe`.** The previous release raised an `IsNothingError`, because the fit got no rows.
- **A `RiskTrackingError` whose measure holds an estimator in a slot**, such as `Variance(; sigma = PortfolioOptimisersCovariance())`, raised a `MethodError` in the previous release.

#### [If you extend the library](@id migration-next-ucs-variance-fitted-set-extending)

- **`PortfolioOptimisers.ucs_risk_measure(r, rd)`**, an internal function, takes the prior result too: `ucs_risk_measure(r, rd, pr)`.

## From v0.35.1 to v0.35.2

### [A bound vector with an infinite entry writes no row for that entry](@id migration-next-infinite-bound-entry-row)

#### [Calls that now answer](@id migration-next-infinite-bound-entry-row-answers)

- **A model whose budget scale `k` is a variable, with a bound vector that holds finite entries and infinite entries, now solves.** Such a model is the model of a `MaximumRatio` objective, of a `MixedIntegerRiskBudgeting` or `LogRiskBudgeting` formulation, or of another objective that solves for the weights times `k`. The previous release wrote each entry of the vector into the row, also an infinite entry, so the row gave `k` the coefficient `Inf`. The solver then stopped with `NUMERICAL_ERROR`, and `optimise` returned an `OptimisationFailure`. Each row now reads the finite entries of its bound alone. The fix holds for these bounds:

  - the `lb` and the `ub` of a `WeightBounds`, the rows `w_lb` and `w_ub`, also in a constraint block;
  - the `val` of a `Turnover`, the row `ctn_<i>`, where `+Inf`, for example from `dval = Inf` of a `TurnoverEstimator`, gives its asset no bound;
  - the `up` and the `un` of a `BudgetCosts` and of a `BudgetMarketImpact`, the rows `wp_ub` and `wn_ub`.

  A `Turnover` whose `val` is `Inf` or holds only infinite entries, and a `BudgetCosts` or a `BudgetMarketImpact` whose `up` or `un` is `Inf` or holds only infinite entries, gave `k` the coefficient `Inf` too. These now write no row, and the model solves.

  A bound whose entries are all finite gives the same row as before, with the same build time and allocation. A `WeightBounds` side whose entries are all infinite writes no row, as before.

#### [Calls that now raise](@id migration-next-infinite-bound-entry-row-raises)

- **`BudgetCosts(; xbgt = true)` with an infinite entry in `up` or in `un` raises a `DomainError`.** With `xbgt = true` a binary variable gates the buy and the sale of each asset, and the row of the gate multiplies the bound of the trade by the gate. An infinite bound gave the gate the coefficient `Inf`, and the solver failed. Give finite trade bounds, or set `xbgt = false`.

#### [Results that move](@id migration-next-infinite-bound-entry-row-numbers)

- **A model with a number `k` and a bound vector or a scalar bound with an infinite entry has fewer entries in the row `w_lb`, `w_ub`, `ctn_<i>`, `wp_ub` or `wn_ub`.** The previous release wrote the infinite entries as constants of the row, and the feasible set does not change. The solver can take a different path to the same optimum. A `Turnover` whose `val` is the number `Inf` now writes no row `ctn_<i>`, and a scalar `up` or `un` of `Inf` writes no row `wp_ub` or `wn_ub`.

## From v0.35.2 to v0.35.3

### [The fitted set of an uncertainty set variance](@id migration-next-hierarchical-set-variance)

#### [Results that move](@id migration-next-hierarchical-set-variance-numbers)

Each entry is about an `UncertaintySetVariance` with an estimator in `ucs`, such as the default `NormalUncertaintySet()`. A measure with a fitted set gives the numbers of the previous release. The previous release fitted the set in each `JuMP` optimiser, and the readers that build no model read the nominal variance.

- **`HierarchicalRiskParity` and `HierarchicalEqualRiskContribution`** fit the set once on the returns data and the prior of the optimisation, and allocate on the worst case. The previous release allocated on the nominal variance, so the default `UncertaintySetVariance()` gave the weights of `Variance()`. The same holds for an `UncertaintySetVariance` inside a `RiskRatio`, a `RiskTrackingRiskMeasure` or a vector of measures. An estimator with its own `pe` reads the returns data, so a call with a prior result in `opt.pe` and no returns data raises an `IsNothingError`. Pass the returns data, or set `pe = nothing` in the estimator, which then reads the prior result. An estimator that draws samples gives other weights at each call, unless it states a seed.
- **`RiskLoss`** takes the gradient of the worst case, for an `UncertaintySetVariance` and for an `ArithmeticReturn` with an estimator in `ucs` inside an `ExpectedReturn` or an `ExpectedReturnRiskRatio`. The previous release took the gradient of the nominal value.

#### [If you extend the library](@id migration-next-hierarchical-set-variance-extending)

- **`EllipsoidalUncertaintySet` has a fifth field, `chol`**, the optional factor of its shape matrix. The field comes last, and the type gains a fifth parameter, last. The keyword constructor keeps every keyword of the previous release and takes the new keyword `chol`, with the default `nothing`. The positional constructors of three and four arguments do not change. The show prints the row `chol ┴ nothing` last. `factory` and the `JuMP` optimisers of an `UncertaintySetVariance` fill it under the `mtx_sqrt` of the measure, so `factory(r, pr).ucs` is a new set and not the set that `r` holds. The value and the model read the factor, and a factor that you state wins over `mtx_sqrt`. A matrix with no square root under `mtx_sqrt` now raises its `LinearAlgebra.PosDefException` in `factory` or in the fit of the set, where the previous release raised it at the first value or at the build of the model.

## From v0.35.3 to v0.36.0

### [Online steps that cannot price an asset](@id migration-next-unpriced-online-step)

An online step removes an asset that its loss or its forecaster cannot price, and the allocation holds a zero there, as a batch optimiser does. This happens under a `RiskLoss`, and under a rule that reads a forecast, when the rows hold no return of the asset or a gap that the prior or the forecaster does not read. Runs on rows with no gap do not move.

- **A `MirrorDescent` or an `AdaptiveSubgradient` on a `RiskLoss`.** The previous release gave the asset a zero gradient, so a step could move the book to it. The Result then held `NaN` weights, or the whole book on that asset when the returns had no asset panel. This release gives the book of the same rule over the assets that the loss prices. The gradient reads that book, renormalised, where the previous release read the weights of those assets with no renormalisation. The iterate of a `MirrorDescent` keeps its weight at the asset, and the asset comes back at that weight.
- **`ForecastReversion`, `ForecastTracking`, `KernelTrendTracking`, `TransactionCostOptimisation`, `ShortTermSparsePortfolio` and every rule that builds one of them, such as `MovingAverageReversion`.** The previous release read the forecast of the asset as one. This release takes the step over the other assets. A plain forecaster with a gap in its window gives the asset no forecast, so the asset stays out until the window clears. A plain forecaster that folds gives it none from the first gap on. Give the rule a mask-aware forecaster, such as `ExpWeightedExpectedReturns`, to keep it.
- **Bounds that do not reach the budget over the priced assets** hold the step, and the head warns.
- **`PortfolioOptimisers.loss_gradient` of a `RiskLoss`** is `NaN` at an asset that the loss cannot price, where the previous release gave zero. An objective of your own can give `NaN` too, and the rule then removes the asset.
- **`PortfolioOptimisers.forecast_relative`** is `NaN` at an asset that the forecaster cannot price, where the previous release gave one. It is one in every asset when the forecaster prices none. A rule of your own that reads it takes `PortfolioOptimisers.investable_mask` of the forecast, and passes the mask to `PortfolioOptimisers.project` as the last argument.
- **A moment estimator of your own in the prior of a `RiskLoss`** whose answer for an asset reads an input other than the returns and the masks of the asset panel adds the method `PortfolioOptimisers.mask_reads_returns(est::MyEstimator) = false`. A restart of a first-order rule skips the fit of the prior on a window with no gap when the new public trait `mask_reads_returns` of the prior is `true`, which it is for the default `EmpiricalPrior`.
- **A set of your own in the `set` slot of the head** needs a method of `PortfolioOptimisers.port_opt_view(set, i, args...)`, because such a step projects onto the view of the set at the assets that it prices.

## From v0.36.0 to v0.37.0

### [Settings of a risk ratio](@id migration-next-risk-ratio-settings)

`RiskRatio` has the field `settings` before `r1`, with the default `HierarchicalRiskMeasureSettings()`, as `NonOptimisationRiskRatio` has. Code that builds it by keyword does not change.

- **`RiskRatio`** takes three positional arguments, where the previous release took two. Write `RiskRatio(HierarchicalRiskMeasureSettings(), r1, r2)`, or use the keyword constructor. The type parameters gain one entry before the one of `r1`.
- **The show** of a `RiskRatio` prints the rows of `settings` first. A doctest of your own that prints the measure gains the rows.
- **A vector of measures that holds a `RiskRatio`** in `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `expected_risk`, `risk_contribution`, `risk_gradient` or a score of a search raised a `FieldError`. It now runs, and `settings.scale` weights the ratio. A single `RiskRatio` gives the same numbers as before.

## From v0.37.0 to v0.38.0

### [A range builds each tail on its own side](@id migration-next-range-tail-side)

- **A range of your own whose tail is a range, or an `OrderedWeightsArray` or `ValueatRiskRange` as its gain tail,** builds each tail on its own side. The previous release built both tails of an inner range on one side, and it built the loss side of an OWA measure with `ExactOrderedWeightsArray` or `SortingNetworkOrderedWeightsArray`, and of a `ValueatRiskRange` with `DistributionValueatRisk`. The model then optimised a value that was not the value of the range.
- **A range of your own with an `UncertaintySetVariance` as a tail** takes an estimator as the `ucs` of that tail. The previous release raised a `MethodError`. The range fits the set before it builds the tail, so a `Frontier` on the tail spans the worst case of the fitted set, as the `Frontier` of a measure of the optimiser does.
- **A `Frontier` on the gain tail of a range of your own** sweeps a tail that is a `LowOrderMoment` with one value on both sides, a range that reads the weights, or a `ValueatRiskRange` with `DistributionValueatRisk`. The previous release raised an `ArgumentError` for these tails, as [its text](@ref migration-next-frontier-range-tail-extending) states. Every other tail that reads the weights, the returns and the fees still raises it, and its message now names these tails.

#### [If you extend the library](@id migration-next-range-tail-side-extending)

- **The gain tail of a `PortfolioOptimisers.RangeTails`** must be a measure that `PortfolioOptimisers.supports_gain_tail` answers `true` for. The constructor refuses any other with an `ArgumentError`, such as a drawdown measure, a `LowOrderMoment` that reads one side of the deviations or a target that holds a scalar, `NegativeSkewness`, a tracking measure or `TurnoverRiskMeasure`, whose builder built the loss tail a second time in the previous release. A measure of your own whose `set_risk_constraints!` reads the keyword `loss` declares `PortfolioOptimisers.supports_gain_tail(::MyRisk) = true`, and so does a range of your own that fuses its tails.
- **`PortfolioOptimisers.gain_tail_risk` is public.** It gives the value of a tail on the negated portfolio, which a `Frontier` on the gain tail reads at its corners. A fee keeps its sign when the weights change sign, so the library has no generic value of a measure that reads the weights, the returns and the fees. A measure of your own of that kind, also a range of your own that fuses its tails, declares `PortfolioOptimisers.gain_tail_risk(r::MyRisk, w, X, fees, ::PortfolioOptimisers.WeightsReturnsFeesInput)` to be the gain tail of a range with a `Frontier`. The error of `range_tails` for a range that fuses names this method.

## From v0.38.0 to v0.39.0

### [The objective and the bound of a range read each tail](@id migration-next-range-tail-objective)

- **A range of your own with a tail of degree two, such as a `Kurtosis`, a `Variance` or an even `LowOrderMoment`,** gives the objective the risk of that tail when the tail has a `ub`. The previous release gave the `RiskBudgeting` objective the model of the bound, so the weights moved with a bound that did not bind. A lifted variance in such a range maximises the Sharpe ratio under `MaximumRatio`, and it removes the penalty of a `SemiDefinitePhylogeny`, as a `Variance` alone does.
- **The `ub` of a range of your own with a tail of degree two** bounds the value of the range under `RiskBudgeting` and `MaximumRatio`. The previous release compared a risk of the unscaled weights with it, so a bound above the value of the range could make the model infeasible.

#### [If you extend the library](@id migration-next-range-tail-objective-extending)

- **A tail of a range of your own that has a `ub`** needs a keyword constructor, because the range rebuilds the tail to ask for the expression of its bound. The risk measures of the library have one.
- **A risk measure of your own whose `set_risk_constraints!` reads `settings.rke` to choose its model** takes the keyword `term::RiskMeasureSettings = r.settings`, and reads `rke` and `scale` from `term`. A range gives its own settings to its tails in that keyword.
- **`PortfolioOptimisers.TrackedRiskBound`** has a seventh field, `ub`, the own bound of the measure.

## From v0.39.1 to v0.40.0

### [A view of a finite allocation has no idx, and a view of a fee is a selection](@id migration-next-finite-allocation-view)

#### [Views of a finite allocation](@id migration-next-finite-allocation-view-allocators)

`DiscreteAllocation` and `GreedyAllocation` no longer have the field `idx`. A view of an allocator is the view of every other optimiser: `port_opt_view` slices `unit` and `sets` and views `fb`. `FiniteAllocationInput` has a view too, so give one index to both.

- **`DiscreteAllocation`** takes eight positional arguments, where the previous release took nine. Remove the argument after `sets`, or use the keyword constructor. The type parameters lose the entry after the one of `sets`.
- **`GreedyAllocation`** takes four positional arguments, where the previous release took five. Remove the argument after `sets`, or use the keyword constructor. The type parameters lose the entry after the one of `sets`.
- **The show** of both types loses the row `idx ┼ nothing`.
- **The keyword `idx`** raises a `MethodError`. View the allocator instead.
- **A `LotUnitEstimator` that names an asset that the view left out** raises an `ArgumentError` under `strict`, and logs a warning otherwise, as a name-keyed constraint of a viewed `MeanRisk` does. The previous release gave no diagnostic. A group keeps the members that the view kept, and a member that the view left out gives the same diagnostic. Resolve the unit on the whole universe first: `LotUnit` from `lot_unit_constraints(unit, sets; strict = true)` has no name left to resolve.
- **A `key` of a `LotUnitEstimator`** that names another universe must start with the `xkey` of the `sets`, so that the view slices it, as the docstring of `UniverseSets` states. The previous release also followed a view with any key.
- **`UniformValues` as a lot unit** reads the number of assets of the view.

#### [The fee of a finite allocation](@id migration-next-finite-allocation-view-fee)

`FiniteAllocationInput` sends its fee through `investable_fees_view`, as every continuous optimisation does.

- **A fee that you reduced by hand** states its mask in its own field: `Fees(; l, lq, imsk)`. The previous release marked it with the `imsk` of the input. An unmarked fee with a vector that is not as long as `w` raises a `DimensionMismatch` at the construction.
- **An unmarked fee with `lq` or `flq`, and no mask,** charges no exit, because no asset left. The previous release charged the whole book as a forced exit.
- **An unmarked fee over the whole universe, with a mask,** now answers. The previous release raised a `DimensionMismatch` in `optimise`.
- **The internal functions** `mark_fees` and `two_axis_fees_view` are gone.

#### [The view of a fee](@id migration-next-finite-allocation-view-fee-view)

`port_opt_view` of a `Fees` or a `FeesEstimator` slices every term at the index, `lq` and `flq` included. The previous release sliced `lq` and `flq` at the assets outside the index when the call had a matrix, and kept them whole when it had none. `investable_fees_view` is the one function that puts them on the assets that left, and it raises a `DimensionMismatch` for a mask or a fee of another width.

- **Results that move.** An optimiser with `lq` or `flq`, viewed at a selection of assets, in a window that an asset of the selection leaves. This is the case of `cross_val_predict` with `cols`, and of a view by hand. It charged the exit at the rate of another asset. A `WeightsTracking` with `lq` or `flq` in its fees charged the whole book in a window that no asset left, and the other assets in a cluster. It now charges the exits of its own universe.
- **`MultipleRandomised`, `cross_val_predict` with `cols`, and a `Pipeline` with an asset selector under an online walk-forward** give the view of the optimiser the matrix before the cut. A `NegativeSkewness` with its own `sk` and `V` raised a `BoundsError`, or read the columns of other assets.
- **A `port_opt_view` method of your own** that slices a fee needs no matrix. A method that must know that the assets outside the index left can dispatch on `PortfolioOptimisers.InvestableIndex`.

## From v0.40.0 to v0.41.0

### [A meta-optimiser keeps the sub-portfolios that solved](@id migration-next-min-solved)

#### [A field that is new](@id migration-next-min-solved-field)

- **`NestedClustered`, `Stacking` and `SubsetResampling` take `min_solved = FractionOf(1)`**, the number of sub-portfolios that must solve. The default asks for every one, as the previous release did. With `min_solved = FractionOf(0.5)` or `CountOf(1)`, a meta-optimiser drops the sub-portfolios that failed and gives an answer from the others. The field is after `wf`, so a positional constructor call takes one more argument. Write the call with keywords. The type parameters gain one entry after the one of `wf`, so a method that dispatches on the position of a later type parameter moves. The show prints the row `min_solved` after `wf`.

#### [Calls that now answer](@id migration-next-min-solved-answers)

| Call | Previous release | This release |
| --- | --- | --- |
| A fold of a cross-validation whose optimiser failed, or a `NestedClustered` or a `Stacking` with a failed inner solve, when the returns data has `iv` | `DomainError` | A failed fold with a zero `iv`, or a failed result whose fallback runs. |
| A `NestedClustered` or a `Stacking` under `CombinatorialCrossValidation`, when a candidate has a failed fold in every path | `ArgumentError` that named an empty data vector | The outer problem drops the candidate. The return code reads its full-sample solve alone, so a candidate whose full-sample solve succeeds gives a success with no warning. |
| A `NestedClustered` or a `Stacking` whose every inner solve fails | `IsEmptyError` from the prior of the outer optimiser | A failed result whose fallback runs. |
| A portfolio with no position, when the returns data has a vector `ivpa` | `DomainError` | Its collapsed `ivpa` is the mean of the vector. |

## From v0.41.1 to v0.42.0

### [A gate of a binary needs a finite bound](@id migration-next-mip-finite-bounds)

A mixed-integer slot gates each weight with a binary variable: `card`, `gcard`, `scard`, `sgcard`, a threshold, a fixed fee or an integer phylogeny. The row of the gate needs a finite bound. Before, a bound of `nothing` or `Inf` gave no row, so the binary bound nothing, the slot constrained nothing, and the retcode was `OptimisationSuccess`. A bound vector with one infinite entry gave an `Inf` coefficient, and the solver refused the model.

- **A JuMP optimiser with such a slot and a bound that is not finite** now raises an `ArgumentError` that names the entry. Give finite weight bounds. This holds for each optimiser that takes the slot, and for a `JuMPWeightFinaliser` with a slot on a head whose default is `wb = nothing`: `RandomWeighted`, `NestedClustered`, `Stacking` and `SubsetResampling`.
- **A model that pins its decomposition**, with `xbgt = true` or with `MixedIntegerRiskBudgeting`, still solves, and the gate keeps the finite entries alone. Under `xbgt = true`, and under `MixedIntegerRiskBudgeting`, the rows of the pin bind the binaries with the big-M `ss`. When each asset has a long bit and a short bit, the row of the pin takes the smaller of `ss` and the finite bound of its side, and `ss` where that bound is not finite or admits no weight on its side. The rows admit the same integer solutions, and the relaxation is tighter. The path of the solve changes, so the book can move when the gap tolerance of the solver admits more than one book.
- **Each `MixedIntegerRiskBudgeting` book** now holds each asset with one sign, on a side that the bounds of each call open. The row of the logarithm makes each weight nonzero, so an integer solution with an inactive asset, or with the bit of a side that the bounds close, has no book. The continuous subproblem of such a solution has no certificate of infeasibility. On some machines, the outer approximation took duals above `1e15` from it, and HiGHS stopped the solve with an error (Status -1). The new rows remove these integer solutions, so the optimum does not change. A book with one bit for each asset gets the row where its bounds close a side, so with long-only bounds, such as the default bounds, each bit is one. A cardinality below the number of assets now gives the termination status `INFEASIBLE` in the first mixed-integer problem, where the solve failed before.
- **A later block on a `MixedIntegerRiskBudgeting` head**, such as the block of a `ProgrammeAllocationSet`, now adds the row of its own bounds to the bits that it reads, and a block with bits of its own takes the signs of the head. Before, a block could close a side that the bits of the head kept, or give an asset a sign that is not the sign of the head, and the integer solution had no book. The optimum does not change. The path of the solve changes for each book of these two items, so the book can move when the gap tolerance of the solver admits more than one book.
- **A later block on a model that pins its decomposition**, such as the block of a `ProgrammeAllocationSet` in the model of a leader, can hold bits of its own, for example a cardinality on a `MixedIntegerRiskBudgeting` head with no such row. Before, the pin bound only the bits of the head, so with an infinite bound no row bound the bits of the block, and its slot constrained nothing. Now the pin binds the bits of each block.
- **`BudgetCosts` and `BudgetMarketImpact`** now refuse a number in `bgt` that is not finite, with an `IsNonFiniteError`, as `JuMPOptimiser`, `ConstraintBlock` and `BudgetRange` do. A budget bound is finite or `nothing`, and `nothing` states no bound.
- **A group cardinality or a group threshold** gave a `NaN` coefficient when an asset outside the group had an infinite bound. Now the bound of a group sums the bounds of its own assets.

### [The block of a weight finaliser](@id migration-next-weight-finaliser-block)

`JuMPWeightFinaliser` now holds a `ConstraintBlock` in the new field `cbe`, so a clustering or naive optimiser takes each slot of a block, such as `card`, `conc`, `lcse` or `tn`. A finaliser that states no slot gives the weights of before. Code that builds it by keyword does not change.

- **`JuMPWeightFinaliser`** now takes five positional arguments, `slv`, `cbe`, `sc`, `so` and `alg`, where it took four before. Write `JuMPWeightFinaliser(slv, ConstraintBlock(; wb = nothing), sc, so, alg)`, or use the keyword constructor. The type parameters gain one entry after the one of `slv`, and the show of the finaliser prints the rows of `cbe`.
- **A `ConstraintBlock` with a slot keyed by name and no `sets`** raised an `IsNothingError` at its construction before. Now the constructor of its owner raises it: `JuMPOptimiser`, `ProgrammeAllocationSet`, or the optimiser that holds the finaliser.
- **A `JuMPOptimiser` or a `ProgrammeAllocationSet` with no `sets`** now refuses, in its constructor, a `RiskTrackingError` that tracks a `Variance` whose `rc` is keyed by name. Before, the fit raised. A `JuMPWeightFinaliser` resolves such rows over the `sets` of its optimiser.
- **The numbers of a JuMP optimiser with a `TrackingError` and fees move.** Every risk measure of the optimiser read the gross returns before, because the tracking row registered the returns before the fees. Now each one reads the returns net of fees. A fixed fee beside a tracking error raised a `KeyError` on `:fee_fa` before, and now it solves. A tracking error of a `ProgrammeAllocationSet` inside the model of a leader now reads the fees of the leader, as its risk ceilings did already.
- **A weight finaliser of your own** now takes the context of the head. Write `PortfolioOptimisers.opt_weight_bounds(wf::MyFinaliser, wb, w, ctx...)` where you wrote `opt_weight_bounds(wf::MyFinaliser, wb, w)` before. The context is `pr`, `rd`, `sets`, `fees` and `strict`.
- **A deviation of your own for `JuMPWeightFinaliser`**, a subtype of `JuMPWeightFinaliserFormulation`, now gives its deviation to `PortfolioOptimisers.set_divergence_objective!`, so the penalties of the block join the objective. A method that sets the objective itself still runs, and it ignores a penalty.

## From v0.42.0 to v0.43.0

### [The rule for the weight of an asset with no price is a weight redistribution rule](@id migration-next-weight-redistribution)

The family that moves the target weight of an asset with no price in a finite allocation has a general name. A rule of the family reads a mask of assets, and moves the weight of each masked asset to the other assets of its side. A finite allocation gives it the mask of its assets with a `NaN` price, as before. The numbers do not change.

| Previous release | This release |
| --- | --- |
| `PortfolioOptimisers.AbstractUnpricedWeightAlgorithm` | `PortfolioOptimisers.AbstractWeightRedistributionAlgorithm` |
| `PortfolioOptimisers.unpriced_weights` | `PortfolioOptimisers.redistribute_weights` |
| The keyword and field `upw` of `FiniteAllocationInput` | `wr` |
| The internal alias `UnpricedAlg_Func` | `RedistributionAlg_Func` |
| The internal function `unpriced_side_weight` | `redistribution_side_weight` |
| The internal function `assert_unpriced_rule` | `assert_redistribution_rule` |

`ProportionalRedistribution`, `EvenRedistribution`, `AssetRedistribution` and `SideRedistribution` keep their names.

The previous release:

```julia
fai = FiniteAllocationInput(; w = w, prices = prices, upw = ProportionalRedistribution())
```

This release:

```julia
fai = FiniteAllocationInput(; w = w, prices = prices, wr = ProportionalRedistribution())
```

- **The keyword `upw`** of `FiniteAllocationInput` raises a `MethodError`. Write `wr`. A positional call does not change.
- **The field `upw`** is the field `wr`. Code that reads `fai.upw` reads `fai.wr`.
- **The show** of a `FiniteAllocationInput` prints the row `wr` in place of the row `upw`.
- **The message** of the `ArgumentError` that a rule with a wrong answer raises names a masked asset, where it named an unpriced asset.
- **A rule of your own** subtypes `PortfolioOptimisers.AbstractWeightRedistributionAlgorithm`. Its call method does not change.

## From v0.43.0 to v0.44.0

### [The model of `BrownianDistanceVariance`](@id migration-next-brownian-distance-bound-scale)

- **The default formulation changed.** `BrownianDistanceVariance()` now takes `alg2 = SortingNetworkOrderedWeightsArray()`. Before this change it took `alg2 = NormOneConeBrownianDistanceVariance()`. The default of `alg1` stays `QuadRiskExpr()`. The old default wrote the square of the sum of the distances into the objective, so its quadratic matrix was dense in the ``T^2`` distances. On 5 assets it took 33 s at ``T = 50``, and at ``T = 100`` the process ran out of memory at 5.4 GB. The new default solves ``T = 300`` in less than 8 s, and ``T = 600`` on 20 assets in about one minute. To keep the old pair rows, pass `alg2 = IneqBrownianDistanceVariance()` or `alg2 = NormOneConeBrownianDistanceVariance()`.
- **The model states the closed form ``2 \sigma^2 + \bar{D}^2``.** The variance term reads the centred returns, so it needs no distance variable. Only the mean distance needs rows, and `alg2` now selects them. `alg2` also takes `ExactOrderedWeightsArray()` and `SortingNetworkOrderedWeightsArray()`, because the mean distance is an ordered weighted average of the returns. `alg1` also takes `SquaredSOCRiskExpr()`. The functor and the optimum do not change. The weights of a solve move at the tolerance of the solver: by up to `9e-5` relative on 20 assets at the default tolerances of Clarabel, where the old and the new weights are both within `3e-4` of a solve at `1e-11`.
- **The registered keys of the model changed.** `Dt` is now a vector of the ``T (T - 1) / 2`` distances of the pairs ``i > j``, and only the two pair formulations register it and `Dx`. Before this change the model registered `Dt` as a symmetric ``T \times T`` matrix. The model now registers `bdvariance_md`, the mean distance, `bdvariance_md_ub`, the expression of the rows that bounds it, `bdvariance_mu`, the mean return, and `bdvariance_xc`, the scaled centred returns. Under `RSOCRiskExpr`, `tDt`, `tsum_Dt`, `rsoc_Dt` and `rsoc_sum_Dt` are now `t_bdvariance_var`, `t_bdvariance_md`, `rsoc_bdvariance_var` and `rsoc_bdvariance_md`, and they hold ``2 \sigma^2`` and ``\bar{D}^2``.
- **`RiskBudgeting` with a bound on the measure** stops Clarabel at `SLOW_PROGRESS` with the default settings of Clarabel, before this change and after it. The docstring of `BrownianDistanceVariance` states the measurement and the setting `"min_switch_step_length" => 1e-3`, with which every measured case solves.

#### [If you extend the library](@id migration-next-brownian-distance-bound-scale-extending)

- `set_brownian_distance_variance_constraints!` is now `set_brownian_distance_mean!`. It takes the asset returns, the net returns and ``T``, and it returns the expression of the mean distance. `set_brownian_distance_risk_constraint!` takes the scaled centred returns and the mean distance in place of the distance matrix and ``1 / T^2``. `set_brownian_distance_bounds_expr!` takes no ``T``.

## From v0.44.0 to v0.45.0

### [A Pipeline turns its weights into share counts](@id migration-next-weights-to-shares)

A `WeightsToShares` step at the end of a `Pipeline` turns the target weights of the optimisation step into share counts at the last price, so one `fit` goes from price data to share counts. These changes can reach code that you wrote for the previous release.

| Previous release | This release |
| --- | --- |
| `PipelineContext` has seven slots and seven type parameters, with `opt` last | It has eight of each, with the slot `allocation` after `opt`. `PIPELINE_SLOTS` holds `:allocation` too |
| A positional call of `PipelineContext` passes seven arguments | It passes eight. The keyword constructor takes `allocation = nothing` |
| `PipelineResult` has the fields `names`, `results` and `ctx`, and three type parameters | It also has the field `mws` and a fourth type parameter. The three-argument positional form still works, with `mws = nothing` |
| A bare `GreedyAllocation` or `DiscreteAllocation` in `steps` writes the `:opt` slot | It writes the `:allocation` slot, and runs as `WeightsToShares(; alg = it)` |
| A `PipelineStep` that wraps a `GreedyAllocation` or a `DiscreteAllocation` declares `writes = :opt` | It declares `writes = :allocation`. `writes = :opt` raises an `ArgumentError` |
| The internal check `assert_opt_last` | `assert_terminal_order`, which also places the allocation step |

`res.w` is still the target weights, and `res.ctx.allocation` holds the allocation result. `mws` is the weights source that `predict` scores, and `nothing` when no allocation step ran.

A pipeline with an allocation step reads prices, so `fit`, `cross_val_predict`, `search_cross_validation` and `partial_fit!` refuse returns data with an `ArgumentError`. Its `predict` and its `cross_val_predict` score the realised weights of the share counts by default, `mws = RealisedWeights()`. The weights that a walk-forward threads into the next fold follow the scored weights. Write `WeightsToShares(; mws = TargetWeights())` to score the target weights.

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

- **A positional call** of `PipelineContext` with seven arguments raises a `MethodError`. Add `nothing` for the slot `allocation`, or use the keyword constructor.
- **A method** that names all the type parameters of `PipelineContext` or of `PipelineResult` names one more.
- **A step that wraps an allocator** in a `PipelineStep` declares `writes = :allocation`.

## From v0.45.0 to v0.46.0

### [Graph distances, Exogenous Graphs, dependency exposure and seriation](@id migration-next-graph-distances)

#### [Renamed keywords and changed defaults](@id migration-next-graph-distances-renames)

| Before | Now |
| --- | --- |
| The keyword `branchorder::Symbol` of `clusterise`, `phylogeny_matrix`, `optimise` of `HierarchicalEqualRiskContribution`, `NestedClustered`, `Stacking` and `SubsetResampling` | The field `branchorder` of the algorithm: `ClustersEstimator(; alg = HClustAlgorithm(; branchorder = BarJosephOrder()))` or `DBHT(; branchorder = ROrder())`. The three Symbols become singletons: `:optimal` is `OptimalLeafOrder()`, the default, `:barjoseph` is `BarJosephOrder()`, and `:r` is `ROrder()`. `nothing` gives the tree order. Each method refuses the keyword or absorbs it, as follows. `clusterise(cle, X)` of `HClustAlgorithm`, of `DBHT` and of a `NetworkClustersEstimator`, and `phylogeny_matrix(cle, X)` of a clustering estimator or result, raise a `ConflictingArgumentError` that names the field. `clusterise(cle, pr)` and `phylogeny_matrix(cle, pr)` over a prior result raise a `MethodError`, as each graph verb does. `optimise` absorbs the keyword in its `kwargs...`, so the call runs with the default order: move the order into the algorithm. |
| `DBHTs(D, S; branchorder = :optimal)`, and a Symbol with no method of its own, such as `:default`, to keep the merges that the hierarchy built | `DBHTs(D, S; branchorder = OptimalLeafOrder())`, and `branchorder = nothing` to keep the merges. A Symbol raises a `TypeError`. |
| `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` pinned the optimal leaf order, and a `branchorder` keyword had no effect | They read the leaf order of the branch order of their clustering algorithm. The default, `OptimalLeafOrder()`, gives the weights of the earlier release. A clustering with `branchorder = nothing` gives the tree order, the order of a SciPy linkage matrix. |
| `HClustAlgorithm(; linkage = :ward)`, the default, and `:single`, `:complete`, `:average` | `HClustAlgorithm(; linkage = WardLinkage())`, `SingleLinkage()`, `CompleteLinkage()`, `AverageLinkage()`. The tree is the same tree. A Symbol raises a `TypeError` at construction, where the earlier release built `HClustAlgorithm(; linkage = :nonsense)` and `clusterise` raised. |
| `HClustAlgorithm(; linkage = :ward_presquared)` | `HClustAlgorithm(; linkage = WardLinkage(; presquared = true))`. |
| No WPGMA, centroid or median linkage | `WeightedLinkage()`, `CentroidLinkage()` and `MedianLinkage()` give the trees of SciPy. The centroid and median trees have inversions, see [The cut of a dendrogram](@ref migration-next-graph-distances-cut). |
| `FeatureDistance()` measured with `AngularDist()`, `acos(cos) / π`, and its `sim` was `AngularSimilarity()` | `FeatureDistance()` measures with the new `ChordDist()`, `sqrt((1 - cos) / 2)`, and its `sim` is the new `ChordSimilarity()`, `1 - 2D²`. The chord is Euclidean, so the default Ward linkage is correct on it, and the angle is not Euclidean. Every distance moves, and the order of the pairs stays, because both metrics fall as the cosine rises. A single or a complete linkage gives the same tree with other heights. A Ward or an average linkage can give another tree, and so other weights. Write `FeatureDistance(; metric = AngularDist())` for the distances of the earlier release. |
| `RegressionPanel()`, a singleton type with no field, named its panel field `"loadings"` | `RegressionPanel(; name = nothing)` has one field, `name`. `nothing` gives `"loadings"`, and a non-empty string replaces it, so `FeatureDistance(; ape = RegressionPanel(; name = "beta"), sel = ["beta" => "mkt"])` selects one column. `RegressionPanel()` gives the panel of the earlier release. The positional constructor takes the name, `RegressionPanel(nothing)`, and the type has one parameter. A method that dispatches on `RegressionPanel` does not change. An empty string raises an `IsEmptyError`. |
| `PhylogenyPanel(; pl, alg)` named its panel field `"proximity"` | `PhylogenyPanel(; pl, alg, name = nothing)`. `nothing` gives `"proximity"`, and a non-empty string replaces it. The positional constructor takes three arguments, `PhylogenyPanel(pl, alg, name)`, and the type gains a third parameter. Its show prints the row `name ┴ nothing` last. An empty string raises an `IsEmptyError`. |
| The show of a parametric type whose every field holds `nothing`, such as `Proximity(; decay = nothing)`, printed the type parameters: `Proximity{Nothing}()` | It prints the name alone, `Proximity()`, as the show of a type with fields does. |
| `HierarchicalOptimiser(; cle = …)` for `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` | `HierarchicalRiskParity(; ser = HierarchicalSeriation(; cle = …))`, and the same keyword `ser` of `SchurComplementHierarchicalRiskParity`. `HierarchicalOptimiser` has no field `cle`, so the keyword raises a `MethodError`. The default `ser = HierarchicalSeriation()` gives the weights of the earlier release. `ser` also takes `SpectralSeriation()`, an order with no tree, or `FixedSeriationResult(; order)`, an order that you state. |
| `HierarchicalOptimiser(; cle = …)` for `HierarchicalEqualRiskContribution` | `HierarchicalEqualRiskContribution(; cle = …)`. HERC holds its clustering itself, and the weights do not change. |
| `res.clr` of a `HierarchicalRiskParityResult` or a `SchurComplementHierarchicalRiskParityResult` | `res.ser.clr` under the default seriation: `res.ser` is a `HierarchicalSeriationResult`, which holds the clustering in `clr` and the order in `order`. A spectral or a stated order has no clustering, so read `res.ser.order`. `res.clr` raises an `ErrorException` for a missing field. `res.clr` of a `HierarchicalEqualRiskContributionResult` does not change. |
| `TimeDependent` schedule on `HierarchicalOptimiser(; cle = …)` | A schedule of seriations on `HierarchicalRiskParity(; ser = …)` or `SchurComplementHierarchicalRiskParity(; ser = …)`, or of clusterings on `HierarchicalEqualRiskContribution(; cle = …)`. |
| `plot_network(pl, res::OptimisationResult; rd = pr)`, where the keyword `rd` took a prior result or a returns result | `plot_network(pl, res; pr = pr)` for the prior, and `plot_network(pl, res; rd = rd)` for the returns data, which an `ExogenousNetwork` reads. Pass both to draw a network over an exogenous graph from a prior of your own. A returns result in `rd` alone gives the figure of the earlier release. A prior in `rd` raises a `TypeError`. |
| A `SpectralSeriation` in the optimisation step of a `Pipeline`, under `OnlineIndexWalkForward` or `OnlineDateWalkForward`, fitted each fold with no memory of the last fold | It keeps the memory of the last fold, as a bare HRP or Schur does, so the order of a fold can change, and so its weights. The memory is over the input universe of the pipeline, with `NaN` at an asset that an asset selector did not select. A `cache` that you state in the optimisation step of a pipeline is over the input universe too, and each fit views it to the assets that the steps before it keep. |
| `port_opt_view` of a `Stacking` or a `NestedClustered` sliced the outer optimiser `opto` with the asset indices, so a weight bound of `opto` for each inner optimiser or cluster raised a `BoundsError` | `opto` stays unchanged, because it solves over one synthetic asset for each inner optimiser or cluster. An asset view of a `Stacking`, as a `SubsetResampling` takes, keeps such a bound. |
| A Pipeline step that writes a clustering, with HRP | The clustering goes into the `cle` of the `HierarchicalSeriation` in `ser`, where the earlier release put it into `opt.cle`. A Pipeline now also gives it to Schur, which the earlier release left out, and to HERC, through its own `cle`. A spectral seriation reads no tree, so it takes no clustering. |

#### [The cut of a dendrogram](@id migration-next-graph-distances-cut)

`Clustering.cutree(clr.res; k)` throws a `BoundsError` on a tree of `CentroidLinkage()` or `MedianLinkage()` with an inversion, a merge lower than a merge below it, because it replays the merges in the order of their raw heights. Write `cut_dendrogram(clr.res, k)`. It cuts in the order of the cophenetic heights, so it always gives `k` clusters. On a tree with no inversion, it gives the labels of `Clustering.cutree`, so every result of the earlier release stays. `assignments(clr)`, the number of clusters, HERC and `ROrder()` read it. `clr.res.heights` keeps the raw heights, and `cophenetic_heights(clr.res)` gives the monotone form.

#### [The returns data hold Exogenous Graphs](@id migration-next-graph-distances-graphs)

`ReturnsResult` and `PricesResult` hold named Exogenous Graphs: the names `ng` and one `ExogenousGraph` or `ExogenousGraphSeries` for each name in `G`. The keyword constructors take both with the default `nothing`, so code that builds the two types by keyword does not change.

- **`ReturnsResult`** has the fields `ng` and `G` after `E`, so its positional constructor takes fourteen arguments, `ReturnsResult(nx, X, nf, F, nb, B, ne, E, ng, G, ts, iv, ivpa, pnl)`, where the earlier release took twelve. Pass `nothing, nothing` after `E`, or use the keyword constructor.
- **`PricesResult`** has the fields `ng` and `G` after `E`, so its positional constructor takes ten arguments, `PricesResult(X, F, B, E, ng, G, iv, ivpa, pnl, span)`, where the earlier release took eight.
- **The type parameters** of both types gain two entries after the one of `E`. A method that names `ReturnsResult{…}` or `PricesResult{…}` with the parameters after `E` adds two `<:Any` entries.
- **The show** of both types prints the two fields `ng` and `G` after `E`. A doctest of your own that prints a `ReturnsResult` gains the two rows `ng ┼ nothing` and `G ┼ nothing`.
- **A returns result of your own** that subtypes `AbstractReturnsResult` holds no graph unless it adds the two fields. The user verbs read the graphs of a `ReturnsResult` and a `PricesResult` only.
- **`PredictionReturnsResult`**, the `rd` of a fold, has the fields `ng` and `G` after `E` too. A fold keeps the graphs of its test rows, so `dependency_exposure(pred)` reads the graph in force at each row of the fold. The positional constructor takes thirteen arguments, `PredictionReturnsResult(nx, X, nf, F, nb, B, ne, E, ng, G, ts, iv, ivpa)`, where the earlier release took eleven, and the type gains two parameters after the one of `E`. The keyword constructor takes both with the default `nothing`. The series of a path, `MultiPeriodPredictionResult.mrd`, holds no graph.

#### [The slot of the linear constraints](@id migration-next-graph-distances-position)

The slot `lcse` also takes a `PositionConstraintEstimator` and its Result `PositionConstraint`, so a row can cap the gross, long or short position of a group, a factor or a node of a graph. A configuration without one does not change.

- **The resolved slot `lcsr`** of a `ResolvedConstraintBlock` can hold a `PositionConstraint` beside a `LinearConstraint`. Code that reads `lcsr.ineq` under a `PositionConstraintEstimator` reads `lcsr.lc.ineq`.
- **A vector `lcse` with an entry that wraps a vector, or with an entry whose every row dropped,** raised a `TypeError` at the resolution of the block. The resolved slot now holds the constraints of every entry in one vector, and leaves out a dropped entry.
- **`xbgt = true` in a block after a long-only block**, such as a `ProgrammeAllocationSet` in the model of a long-only leader, pins the parts that the block makes of its own. The earlier release ignored `xbgt` there, so a floor of `gbgt`, or of a `PositionConstraintEstimator`, held on the parts and not on the realised weights. The pin adds one binary for each asset, so such a model needs a mixed-integer solver.

#### [If you extend the library](@id migration-next-graph-distances-extending)

- **A position reading of your own, a subtype of `AbstractPositionReading`,** also reads a long-only book. A `ConcentrationLimit` read the weights there for every reading. It now calls `position_reading(pos, w, w, zeros)`, so a reading of the short part is zero.
- **An extension of `set_linear_weight_constraints!`** passes the weight bounds of its block in the keyword `wb` when it holds a `PositionConstraint`.
- **A branch order of your own is a subtype of `AbstractBranchOrder`**, which is public, with a method `PortfolioOptimisers.order_branches!(hmer::Clustering.HclustMerges, D, ::MyOrder)`. A method of `order_branches!(hmer, D, ::Val{:my_order})` is not called any more.
- **A linkage of your own is a subtype of `AbstractLinkage`**, which is public, with a method of `PortfolioOptimisers.linkage_symbol` for its label. A Lance-Williams linkage adds a method of `PortfolioOptimisers.lance_williams_update` and runs in the generic algorithm of the library. Any other linkage adds a method of `PortfolioOptimisers.linkage_merges` that returns its merges.
- **A seriation of your own is a subtype of `AbstractSeriationEstimator`**, which is public, with a method `PortfolioOptimisers.seriate(ser::MySeriation, X::PortfolioOptimisers.MatNum; dims::Int = 1, kwargs...)` that returns a subtype of `AbstractSeriationResult` with the property `order`. HRP and Schur read nothing else.
- **A rule of your own for an unknown entry, a subtype of `AbstractUnknownEntryRule`,** keeps its six methods for a factor attribution. The family has a second job: the rule of a `GraphUnion` and of `graph_union` for a part that has no graph in force. Your rule raises a `MethodError` there until it adds a method `PortfolioOptimisers.union_parts_in_force(rule::MyRule, known::AbstractVector{Bool})`, which returns the positions of the parts that the union sums, or `nothing` when the union is unknown. `KindwiseUnknown` has no such method.
- **A source of previous weights of your own, a subtype of `AbstractPreviousWeightsSource`,** keeps its methods for the fold loop. The family has a second job: the `src` of a `DependencyExposure`, which names the weights of a fold that the exposure describes. Your source raises a `MethodError` in `dependency_exposure` until it adds a method `exposure_weights(src::MySource, pred::PredictionResult, j::Integer = 1)`, which returns the rows of weights of member `j` and the row of the fold of each.
- **A constraint space of your own, a subtype of `AbstractConstraintSpace`,** can return a `PortfolioOptimisers.ConstraintBasis` from `constraint_space_basis`, with `nothing` as the key. The basis holds the matrix and the names of its columns, so the space needs no regression result and no key of a `UniverseSets`. Two optional methods join the interface: `PortfolioOptimisers.assert_space_constraint(space::MySpace, lce)` refuses a wrapped constraint at construction, and `PortfolioOptimisers.pipe_reads(space::MySpace)` states the slots of a pipeline step, `(:returns, :prior)` by default.
- **A separation of your own, a subtype of `AbstractSeparationAlgorithm`,** measures over an `ExogenousNetwork` when it adds two methods: `PortfolioOptimisers.separation_graph(sep::MySeparation, nte::ExogenousNetwork, X; kwargs...)`, and `PortfolioOptimisers.vertex_separations(sep::MySeparation, g, v)`, the separations from the vertex `v`. Over a `NetworkEstimator` it needs no new method.
- **A static graph and a series of graphs share the supertype `PortfolioOptimisers.AbstractExogenousGraph`.** The field `G` of a `ReturnsResult`, a `PricesResult` and a `PredictionReturnsResult` takes a vector of it, so a method of your own that takes an entry of `G` dispatches on it. `G = Any[g]` raises a `TypeError`. The family is closed: the views, the joins and the consumers read `ExogenousGraph` and `ExogenousGraphSeries` only.
- **A consumer of a graph of your own** reads the entries of its `ng` through `graph_names`, and an entry can be a `GraphUnion` as well as a name or `nothing`. The entry check of the user verb walks each entry with `PortfolioOptimisers.assert_consumer_entry`, which checks each part of a union. To read a union in a fit, call `PortfolioOptimisers.consumer_graph(consumer, rd, gu, dir)` with the single direction `dir` of the consumer. It gives one `ExogenousGraph`, as `consumer_graph(consumer, rd, name)` does for a name.
- **`HClustAlgorithm`** takes two positional arguments, `HClustAlgorithm(linkage, branchorder)`, where the earlier release took the `Symbol` of the linkage alone. The type gains a second parameter, the type of `branchorder`.
- **`DBHT`** takes three positional arguments, `DBHT(sim, root, branchorder)`, where the earlier release took two. The type gains a third parameter, the type of `branchorder`.
- **`HierarchicalOptimiser`** has no field `cle`, so its positional constructor takes eight arguments, `HierarchicalOptimiser(pe, slv, wb, fees, sets, wf, strict, cache)`, where the earlier release took nine, with `cle` second. Its type parameters move by one, so a method that dispatches on the type of `slv` or of a later field reads the parameter before the one that it read.
- **`SchurComplementHierarchicalRiskParityResult`** holds the seriation result `ser` in the third place, where the earlier release held the clustering result `clr`. `ser` is an `AbstractSeriationResult`, and it does not take `nothing`, which `clr` took.
- **A method that dispatches on the type parameters of `HierarchicalRiskParity`, `SchurComplementHierarchicalRiskParity` or `HierarchicalEqualRiskContribution`** reads one more parameter: the field `ser`, or `cle` for HERC, is the second field, so the risk measure of HRP and the parameters of Schur are the third parameter. The positional constructors take the new field in the second place, and the positional constructors of `HierarchicalResult`, `HierarchicalRiskParityResult` and `HierarchicalEqualRiskContributionResult` move `clr` out of the core into the HERC Result and put `ser` into the HRP Result.

### [An integer `max_k` is the ceiling itself](@id migration-next-integer-max-k)

An integer `max_k` of `OptimalNumberClusters` now sets the ceiling of the number of clusters to `max_k`, lowered to the number of assets `N` when it is larger. Before, the ceiling was `min(floor(Int, sqrt(N)), max_k)`, so a `max_k` above `sqrt(N)` had no effect. `max_k = nothing` keeps the ceiling `floor(Int, sqrt(N))`, and a rule in `max_k` keeps its meaning.

So a stated count above `sqrt(N)` now takes effect when `max_k` states it too. At 10 assets, `floor(Int, sqrt(10))` is `3`. This estimator gave 3 clusters before. It now gives 5, when the tree admits a cut into 5 clusters:

```julia
onc = OptimalNumberClusters(; max_k = 5, alg = 5)
```

This one gives 3 clusters, before and now:

```julia
onc = OptimalNumberClusters(; alg = 5)
```

The automatic selections, `SecondOrderDifference` and `SilhouetteScore`, now score every count up to an integer `max_k`. A `max_k` above `sqrt(N)` can then select a larger count than before.

To keep the old ceiling, state `max_k = N -> min(floor(Int, sqrt(N)), k)` in place of `max_k = k`.

### [The centre count and a rule for the ceiling of `OptimalNumberClusters`](@id migration-next-optimal-number-clusters-rule)

- **`SecondOrderDifference` takes `centre`.** `SecondOrderDifference(; centre = true)` selects the centre count of the three counts that a second-order difference reads, the discrete curvature at the count that it names. The default `centre = false` selects the smallest of the three counts, as before this change, so the default count does not move.
- **`OptimalNumberClusters` takes a rule in `max_k`.** A `Function` of the number of assets `N` now returns the ceiling, and the selection lowers it to `N` when it is larger. Before this change `max_k` took an integer or `nothing`, and the ceiling was never above `floor(Int, sqrt(N))`. `nothing` keeps that meaning. An integer is now the ceiling itself, lowered to `N` when it is larger.
- **The count of a common implementation of the two-order difference gap statistic.** `OptimalNumberClusters(; max_k = N -> max(7, round(Int, sqrt(N)) - 1), alg = SecondOrderDifference(; alg = MeanValue(), centre = true))` reads the cuts into ``1`` to ``\min(N, \max(8, \mathrm{round}(\sqrt{N})))`` clusters, and it selects the count of that implementation on every tree whose cuts are the same in both.
- **The positional constructor of `SecondOrderDifference` takes two arguments.** `SecondOrderDifference(alg)` is now `SecondOrderDifference(alg, centre)`. The keyword constructor is the same.

### [A distance matrix from the caller](@id migration-next-precomputed-distance)

`PrecomputedDistance(; D, S = nothing, nx = nothing)` is a new member of `AbstractDistanceEstimator`. It gives a distance matrix that the caller measured to every reader of a distance: `seriate`, `partial_fit!`, `clusterise`, the hierarchical optimisers, a `BlendDistance`, the networks of the phylogeny and centrality constraints, the asset selection and a `LoGo` inside a prior. Before, a matrix from another source reached only the internal kernels.

```julia
de = PrecomputedDistance(; D = D, nx = rd.nx)
optimise(HierarchicalEqualRiskContribution(; cle = ClustersEstimator(; de = de)), rd)
seriate(SpectralSeriation(; de = PrecomputedDistance(; D = D)), D)
```

`nx` names the asset of each row of `D`. A reader of a fit then selects the rows and the columns of the assets of its call by name, as a `FeatureDistance` selects the assets of its panel. So a fit over a subset of the assets reads the distances of that subset at any depth. The subset can be a cluster of a `NestedClustered`, a view of an optimiser, or the assets that a fit keeps after a drop. The reader can be one that no view reaches, such as a network inside a constraint or a `LoGo` inside a prior. Without `nx`, `D` holds the assets of the call in their order, and a direct call passes a matrix for the number of assets alone.

A `NaN` diagonal entry of `D` marks an asset that is not investable, and a fit drops it.

Two behaviours change with it:

- The `partial_fit!` of a `SpectralSeriation` drops an asset that the distance reader refuses, and keeps `NaN` for it in the memory. Before, it raised a `DistanceReaderRefusalError`. A direct `seriate` and `clusterise` still raise it.
- The view of `HierarchicalEqualRiskContribution`, `NestedClustered` and `HierarchicalSeriation` over a subset of the assets now views the clustering estimator, and so the distance estimator in it. A clustering result stays unchanged, as before.

## From v0.46.0 to v0.47.0

### [ThresholdWeightFinaliser takes a retry rule and the switch net](@id migration-next-threshold-retry-rule)

`ThresholdWeightFinaliser` gains two fields. Their defaults keep each result of a call that names neither field.

| Before | Now |
| --- | --- |
| After a side moves its last held asset, the finaliser tries the other choice when the run fails, and the first run that succeeds stands | The field `retry` holds that rule, `FailureRetry()` by default. `BudgetRetry()` also tries the other choice after a run that moves a mass to cash, and a run that keeps the budget wins. `LeastCashRetry()` keeps the run of the least mass in cash. `retry = nothing` tries no other choice |
| A side whose rule is `nothing` sets the mass that it frees against the mass that it lifts to its floors and its thresholds | The field `net` holds that reading, `true` by default. `net = false` sends each freed mass to cash, and each lift is a deficit for the rule of the other side or for `d_src` |
| The positional constructor takes `lt`, `st`, `wr` and `d_src` | It also takes `retry` and `net`, in that order. The keyword constructor takes both, with their defaults |

A rule of your own subtypes `AbstractRetryRule` and implements `retry_cost`, the cost of a run that succeeds with a mass in cash.

Before:

```julia
wf = ThresholdWeightFinaliser(Threshold(0.05), nothing, nothing, NoDeficitSource())
```

Now:

```julia
wf = ThresholdWeightFinaliser(Threshold(0.05), nothing, nothing, NoDeficitSource(),
                              FailureRetry(), true)
wf = ThresholdWeightFinaliser(; lt = Threshold(0.05), wr = nothing,
                              retry = BudgetRetry(), net = false)
```

## From v0.47.0 to v0.48.0

### [SCovariance takes a rule for a degenerate start, and a Tyler intensity rule takes the centre of the fit](@id migration-next-robust-scatter-singular)

`SCovariance` gains the field `degenerate`. Its default keeps each result of a call that does not name the field, and a call that raised at a degenerate start now fits when another start is not degenerate.

| Before | Now |
| --- | --- |
| A start of the S search whose `RockeRho` weights keep no more than `p` observations makes the fit raise a `DomainError` that the scatter is singular, also when other starts fit | The field `degenerate` holds the rule for such a start. Its default, `DropDegenerateStart()`, drops the start, and the fit raises a `DomainError` that names the cause only when it drops every start. `degenerate = nothing` drops no start: the search raises a `DomainError` that names the cause at the first such start. `MMCovariance` reads the rule of its field `s` |
| The positional constructor of `SCovariance` takes `me`, `rho`, `bdp`, `alg`, `q` and `cache` | It takes `degenerate` after `alg`. The keyword constructor takes it with its default |
| A search of your own implements `s_refine(alg, rho, X, starts, fixed, k, b)` | It implements `s_refine(alg, rho, X, starts, fixed, k, b, degenerate)`, and passes `degenerate` to `s_isteps`, which is public now |
| A rule of your own for `TylerShrinkage` subtypes `AbstractRobustShrinkageIntensity` and implements `tyler_intensity(rule, alg, W, w)`, with four arguments | It implements `tyler_intensity(rule, alg, W, w, centre)`. `centre` is the centre of the fit, the zero vector in the coordinates of `W`, or `nothing` when the fit solves the location. A rule that does not read the centre ignores it. The fit calls the method with five arguments alone, so a rule with the method of four arguments raises a `MethodError` |

A rule of your own for a degenerate start subtypes `AbstractDegenerateStartRule` and implements `degenerate_start_scale`, the M-scale that the search gives to the start.

With no fixed centre, the fit checks the fit with the joint location at the intensity of each rule, a rule of your own included. When that fit does not converge, the fit takes the smallest larger intensity at which it converges. An intensity that is a number stays as it is.

Before:

```julia
ce = SCovariance(nothing, RockeRho(), 0.5, DetS(), 0.975, nothing)
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w)
    return 0.3
end
```

Now:

```julia
ce = SCovariance(nothing, RockeRho(), 0.5, DetS(), DropDegenerateStart(), 0.975, nothing)
ce = SCovariance(; rho = RockeRho(), degenerate = nothing)
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre)
    return 0.3
end
```

## From v0.48.0 to v0.49.0

### [MCDCovariance takes a rule for an exact fit](@id migration-next-mcd-exact-fit-rule)

`MCDCovariance` gains the field `exact_fit`, `DropExactFit()` by default. A call that does not name the field returns the same result as before, where it returned one. Where it raised on an exact fit, it now returns a fit. The default is a bug fix, not a break: it turns a raise into a fit and moves no result. The positional constructor of `MCDCovariance` and the method `mcd_refine` of a search of your own do break, as the table states.

| Before | Now |
| --- | --- |
| A search that reaches `h` observations on a hyperplane, an exact fit, makes the fit raise a `DomainError` that the scatter is singular | The field `exact_fit` holds the rule for an exact fit, `DropExactFit()` by default. `DropExactFit()` keeps the best subset that is not an exact fit, and the fit raises only when each start is an exact fit. Its reweighting step keeps the last fit that is not an exact fit. `exact_fit = nothing` raises a `DomainError` that names the exact fit and the rule |
| The positional constructor of `MCDCovariance` takes `me`, `alg`, `alpha`, `shr`, `ssc`, `rw`, `q` and `cache` | It takes `exact_fit` after `alg`. The keyword constructor takes it with its default |
| A search of your own implements `mcd_refine(alg, Z, starts, h, fixed, reg)` | It implements `mcd_refine(alg, Z, starts, h, fixed, reg, exact)`, and passes `exact` to `mcd_csteps` |

A rule of your own subtypes `AbstractExactFitRule` and implements `exact_fit_objective`, the objective that the search gives to a start that reaches an exact fit.

Before:

```julia
ce = MCDCovariance(nothing, DetMCD(), 0.5, nothing, MCDSmallSampleCorrection(),
                   MCDReweighting(), 0.975, nothing)
```

Now:

```julia
ce = MCDCovariance(nothing, DetMCD(), DropExactFit(), 0.5, nothing,
                   MCDSmallSampleCorrection(), MCDReweighting(), 0.975, nothing)
```

A fit that raises on an exact fit, as before, sets `exact_fit = nothing`:

```julia
ce = MCDCovariance(; exact_fit = nothing)
```

## From v0.49.0 to v0.50.0

### [The bisquare rho takes the right side of a finite sample](@id migration-next-bisquare-consistent-right-side)

`BisquareRho` gains the field `rhs`, the rule for the right side `b` of the equation of the M-scale. The constant `c²` of the rho comes from the same `b`. The default `FiniteSampleRightSide()` takes `b = bdp (1 - p/n)`, the right side that `RockeRho` already takes. The old rule `b = bdp` is `AsymptoticRightSide()`.

Under the old rule, the S estimate at `bdp = 1/2` need not exist on a window of `n <= 2p` observations of `p` assets. The search then returned a local solution, and more starts of `FastS` gave a smaller determinant. Under the new default, the estimate exists on every window of `n > p` observations, and more starts of the search do not take its determinant towards zero.

| Before | Now |
| --- | --- |
| `BisquareRho()` takes `b = bdp`, and `c²` at `bdp` | It takes `b = bdp (1 - p/n)`, and `c²` at that `b`. `BisquareRho(; rhs = AsymptoticRightSide())` takes `b = bdp` |
| `BisquareRho` has no field, and prints as `BisquareRho()` | It has the field `rhs`, and prints the rule |
| `s_tuning(BisquareRho(), bdp, n, p)` does not read `n` | It reads `n` through `s_right_side(rho.rhs, bdp, n, p)` |
| The default S and MM estimates match the default call of `CovSest` and `CovMMest` of the R package `rrcov` | They match `CovSest(bdp = (n - p)/(2n))` and `CovMMest(bdp = (n - p)/(2n))` |

#### Results that move

Each result of a default `SCovariance` or `MMCovariance` moves, and so does each result of an estimator, a prior or an optimisation that reads one of them. A `RockeRho` and an `MCDCovariance` with `BisquareReweighting` do not move. The estimate moves towards the sample covariance, more so on a short window, because a small `b` gives a large `c²`.

| Sample | S estimate | MM estimate |
| --- | --- | --- |
| 100 observations of 3 assets, 5 outliers | 3.7 % | 0.7 % |
| 1000 observations of 3 assets | 0.03 % | below 0.01 % |
| 500 observations of 10 assets | 0.1 % | 0.01 % |
| 50 observations of 10 assets | 5.3 % | 0.2 % |
| 30 observations of 10 assets | 16 % | 0.7 % |
| 13 to 20 observations of 10 assets | 27 % to 39 % | 26 % to 30 % |
| 25 observations of 5 assets | 16 % | 2.1 % |
| 15 observations of 5 assets | 30 % | 6 % |
| 7 to 10 observations of 5 assets | 44 % to 50 % | 27 % to 48 % |

Each value is the median of `norm(new - old) / norm(old)` of the covariance over 5 normal samples with a random covariance, except the first row, which is one sample. The value changes much from sample to sample on a short window. At 15 observations of 5 assets, the 5 samples give 3.5 % to 42 %.

#### Get the old results back

Name the old rule in the rho of the S estimate:

```julia
ce = SCovariance(; rho = BisquareRho(; rhs = AsymptoticRightSide()))
ce = MMCovariance(; s = SCovariance(; rho = BisquareRho(; rhs = AsymptoticRightSide())))
```

This rule gives the old results bit for bit.

## From v0.50.0 to v0.51.0

### [ConditionNumberIntensity takes a rule for a joint fit that fails](@id migration-next-condition-number-joint-rule)

`ConditionNumberIntensity` gains the field `joint_fit`. Its default, `ClimbJointFit()`, keeps each result of a call that does not name the field.

| Before | Now |
| --- | --- |
| With a `TylerShrinkage` and no fixed centre, when the fit with the joint location does not exist or does not converge at the intensity of the rule, the rule searches upward for an intensity at which that fit converges and meets `max_cond` | The field `joint_fit` holds the rule for that case. Its default, `ClimbJointFit()`, does the same search. `FixPilotCentre()` keeps the intensity and fits the shape at the pilot centre, the coordinatewise weighted median. `BisectJointFit()` reads the joint fit at each step of its search. `joint_fit = nothing` raises a `DomainError` that names the cause |
| The positional constructor of `ConditionNumberIntensity` takes `max_cond` | It takes `joint_fit` after `max_cond`. The keyword constructor takes it with its default |

A rule of your own subtypes `AbstractJointFitRule` and implements `joint_rule_fit`, which returns the intensity of the fit and the fit at that intensity, or `nothing` in place of the fit.

Before:

```julia
rule = ConditionNumberIntensity(50)
```

Now:

```julia
rule = ConditionNumberIntensity(50, ClimbJointFit())
rule = ConditionNumberIntensity(; joint_fit = FixPilotCentre())
```

## From v0.51.0 to v0.52.0

### [Online steps at an inactive asset](@id migration-next-inactive-online-step)

An online step removes an asset that the asset panel marks inactive at the row, and the allocation holds a zero there. The previous release read the asset as cash, with a price relative of one, so a step could move the book to it and the Result then held `NaN` weights. A finite return of an inactive asset is not read either, where the previous release read it. On a panel with an asset that never lists, the book of every rule is now the book of the same rule over the other assets. Runs on a panel with no inactive asset, and runs with no panel, do not move, except the restart below.

- **Every rule of an `OnlinePortfolioSelection` head** moves on a panel with an inactive asset. `BuyAndHold` on the default set moves only when an asset lists again: it enters at the weight that the iterate kept, where the previous release compared that weight with the growth of the other assets.
- **A `FollowTheLeader`** holds no asset that is inactive at the row, also when the sample has every return of it. It also holds no asset that its leader cannot price on the sample, also at `gamma > 0`, so an asset that lists again comes back when the leader prices it.
- **`SelfConfidentRate`** reads the log of the number of active assets.
- **A rule of your own** gets a `PortfolioOptimisers.MarkedRelatives` in `x` at a row with an inactive asset. It holds `NaN` at that asset, where the previous release gave one. A row with no inactive asset gives a plain vector, as in the previous release. Take `imsk = PortfolioOptimisers.relative_mask(x)`, which is `nothing` for a plain vector, take the step on the assets of the mask, and pass the mask and the step of the row to `PortfolioOptimisers.project` as its last two arguments. `PortfolioOptimisers.price_adjusted_allocation` reads the `NaN` as one. A `NaN` that the rule does not remove gives an `OptimisationFailure`. A direct call of `online_update!` marks an inactive asset with `PortfolioOptimisers.MarkedRelatives(x, imsk)`, and a plain vector with `NaN` in it is not marked.
- **`online_update!` of `BuyAndHold`, `AggregatingAlgorithm` and `SwitchingWeighting`** reads a state. Write `PortfolioOptimisers.rule_state_seed(alg, w)` where you wrote `nothing`. The update writes the state in place and returns it, so copy a state that you keep with `copy`.
- **An asset that lists again comes back at the weight that the state of the rule kept, under every rule.** The new field `relist` of `OnlinePortfolioSelection` holds the rule, `ResumeRelisting()` by default. `PassiveAggressiveMeanReversion`, `ConfidenceWeightedMeanReversion`, `AntiCorrelation`, `AdaptiveSubgradient`, `FollowTheLeader` at `gamma > 0` and every rule that reads a forecast now keep an iterate, where they stepped from the zero of the book. `WeakAggregatingAlgorithm` and `TopK` add the log of the return of the fund to the wealth of an inactive asset, where they added zero. `NewtonStep` gives an inactive asset the gradient of the learner, one under log wealth. An asset that a `RiskLoss` or a forecaster of the rule cannot price is parked in the same way. Write `relist = ResetRelisting()` to put the asset back at its share of `w0`, or of the uniform start, and `BuyAndHold(; relist = ZeroRelisting())` to never buy it again.
- **The state of `PassiveAggressiveMeanReversion`, `AntiCorrelation`, `FollowTheLeader` and every rule that reads a forecast** is an `AllocationIterateState`, where it was `nothing` or the `ForecasterState` of the forecaster. The state of a forecaster is in its field `st`. A direct call of `online_update!` with the state `nothing` still runs, keeps no iterate, and returns `nothing` as the state. `ConfidenceWeightedMeanReversionState` and `AdaptiveSubgradientState` gain the iterate as their last field `u`.
- **A book whose every asset departs** restarts on the active assets, and the iterate keeps the weights of the departed assets in proportion beside the mass of a whole book on the active assets, so an asset of the book comes back with a weight that is not zero. The previous release held such a book of `BuyAndHold` in cash, so its Result failed and the fallback answered. The new field `restart` of `OnlinePortfolioSelection` decides where the step starts: `UniformRestart()` by default, at the uniform allocation over the active assets, or `StartAllocationRestart()`, at `w0` over them. `restart = nothing` holds the book, as the previous release did, so the fallback answers.
- **A restart of an `ExpectationMaximisation` on a `DoublingTrickRate`** projects the start onto the set again, as the restart of a `MirrorDescent` does. So it meets a turnover ceiling of a `ProgrammeAllocationSet`.
- **`optimise(opt)` with no data, on a head whose bounds at the active assets do not reach the budget,** gives an `OptimisationFailure`, and the fallback answers it. The previous release renormalised the held book over the active assets, so the Result broke the bounds of its own set.
- **The Euclidean and diagonal projections under bounds other than the simplex** renormalise a raw step that is in the set up to rounding, as the projection onto the simplex does. A zero weight then stays exactly zero, and the weights move by a rounding at most.

### [The step of an online head is an argument](@id migration-next-projection-step-argument)

The head of an `OnlinePortfolioSelection` gives each rule the step of the row as an argument. The previous release put the step in a task-scoped value, which each reader of the step looked up. The lookup cost time and memory at each row with an inactive asset. No result moves. A rule, a schedule or a gradient predictor of your own changes its signature.

- **`online_update!` of a rule of your own** takes the step of the row as the slot after `set`, and the gradient point moves after it: `online_update!(alg, st, w, x, rows, set, step = nothing, point = nothing)`. The head and an `ExpertMixture` call the method with the step, so a method without the slot gives a `MethodError`. Pass `step` on to each call that takes it.
- **`PortfolioOptimisers.project` at a mask** takes the mask and the step as its last two arguments: `project(proj, set, q, w, imsk, step)`. Write `nothing` for the mask of a row with no inactive asset. A set of your own still adds the method `project(proj, set, q, w)`, and the six-argument form calls it.
- **The four-argument `project` onto a `BoundedAllocationSet`** returns the root of the projection, in each geometry with no programme: `EuclideanProjection`, `EntropicProjection`, `LogBarrierProjection`, `TsallisProjection` and `DiagonalProjection`. The six-argument form checks the budget of the root and holds the step when the root misses it. The previous release checked the budget in the four-argument form. A direct call of the four-argument form gives the root, also when its sum misses one, and no warning.
- **`rule_state_seed` of a rule that holds allocations of its own** takes the step as its fourth argument: `rule_state_seed(alg, w, set = nothing, step = nothing)`. It projects each allocation with `step`.
- **`schedule_update!` of a learning-rate schedule of your own** takes the step as its fifth argument: `schedule_update!(sched, s, w, x, step)`.
- **`predict_gradient!` of a gradient predictor of your own** takes the step as its last argument.
- **`PortfolioOptimisers.forecast_relative`** takes the step as its fifth argument, `forecast_relative(me, st, x, rows, step)`. With the step, it reads the rows in the frame of the head. Write `nothing` outside a fold.
- **`ProgrammeAllocationSet`** has the new keyword `strict`, `false` by default. Under `strict = true`, no distance reader of the set refuses an asset, and the prior of the set prices every asset that the head keeps. The online head that holds the set adds its own `strict` flag, so the head refuses as in the previous release. A set with `strict = true` now refuses outside an online head too, for example in the `blocks` of a JuMP head.

### [Every field that holds a threshold is named `t`](@id migration-next-threshold-field-names)

`GerberCovariance`, `PairwiseCorrelation` and `ConcentrationLimitEstimator` name their threshold `t`. Four types used other names, and they now use `t` too. Each old keyword is gone, so a call that states it raises a `MethodError`. State the new name with the same value. The numbers do not move.

| Type | Old field and keyword | New field and keyword |
| --- | --- | --- |
| `CrossSectionalFactorPrior` | `th` | `t` |
| `RegressionSlope` | `threshold` | `t` |
| `GaussianWeightedDoubleEstimate` | `cutoff` | `t` |
| `MissingDataFilter` | `col_thr`, `row_thr` | `col_t`, `row_t` |

- **The keywords of the forecast rules that build these types** follow them. `LocalAdaptiveLearning(; threshold = 0.1)` is `LocalAdaptiveLearning(; t = 0.1)`, and `GaussianWeightingReversion(; cutoff = 0.005)` is `GaussianWeightingReversion(; t = 0.005)`.
- **`MissingDataFilterResult` holds `row_t`**, where it held `row_thr`.
- **The message of a threshold outside its range** names the new field, such as `0 <= t <= 1` for `CrossSectionalFactorPrior` and `0 <= col_t <= 1` for `MissingDataFilter`. So does the message of the carry rule of `CrossSectionalFactorPrior`: "`t = 0.2` estimates the idiosyncratic correlation again over every row".
- **A keyword of a function keeps its name.** `idio_tail_rate`, `idio_calibration_summary`, `factor_model_summary`, `cs_regression_t_stat_exceedance_rate`, their plots and the report keep `threshold` and `weight_threshold`. In `cs_regression_t_stat_exceedance_rate`, `t` already names the t-statistics.

### [A window in which no asset can be priced gives a failed solve](@id migration-next-uncovered-window-failure)

A fit prices only the assets that hold a finite return and an active listing at every row of its window. When the window holds no such asset, an optimiser now returns an `OptimisationFailure`. The previous release raised an `IsEmptyError`, and one such fold stopped a whole walk-forward. The failure lets the fallback chain run, and a fold with no fallback that succeeds holds its book. An online reader falls back on the same window, so batch and online now follow one rule. A direct call of a prior or of a moment verb still raises the `IsEmptyError`.

- **`optimise(opt, rd)` over a window in which no asset can be priced** returns a `NaiveOptimisationResult` whose `retcode` is an `OptimisationFailure`. Its weights are `NaN` at every asset, and `retcode.res` states the reason with the message of the refusal. The previous release raised an `IsEmptyError` from the fit. Code that caught that error from `optimise` reads the return code instead: `isa(res.retcode, OptimisationFailure)`. A fallback in `fb` now answers such a window. This holds for every optimiser, for example `MeanRisk`, `HierarchicalRiskParity`, `EqualWeighted`, `RandomWeighted`, `BestConstantRebalancedPortfolio` and `BudgetedHindsightPath`.
- **The optimiser reads the window as its prior does.** A prior that states `x_src = ExcessSource()` reads the returns less a matrix benchmark. A gap of the benchmark at a cell is then a gap of the asset of the cell. A window where each asset has a gap of the benchmark at some row prices no asset for that prior, and the solve fails. The same window solves for a prior that reads the raw returns.
- **An online walk-forward over a prior that folds its moments** follows the same rule. `optimise(opt)` with no data, after `partial_fit!` steps, gives the failure of the batch solve over the folded rows. The previous release raised an `ArgumentError` from the repair of a covariance that held no finite entry. `prior(pe)` with no data raises the `IsEmptyError` of the batch prior over the same rows.
- **A batch fit over a window of one row** returns the estimate with `NaN` at every entry of the covariance, as the fit from a state does. This holds for `prior` of `EmpiricalPrior` and `HighOrderPriorEstimator`, and for `cov` and `cor` of `PortfolioOptimisersCovariance`. The previous release raised an `ArgumentError` from the repair of that covariance, in the batch fit alone. So a `CrossSectionalFactorPrior` with `ve = PortfolioOptimisersCovariance()` or `ve = WindowedCovariance()`, and an `EWVolatility` with such a `ce`, now fit, with `NaN` in row `1` of their variance series, as with the inner estimator of the composite. The previous release raised that `ArgumentError` from row `1`.
- **A window over which the prior prices no asset** gives the same failed solve, also when every asset holds a finite return at every row. A window of one row is such a window, and so is a window in the warm-up of a moment estimator. The previous release raised the error of `investable_mask` from `optimise`, and no fallback ran.
- **`investable_mask` raises a `NoInvestableAssetError`** when no asset of a prior result is investable. The previous release raised an `IsEmptyError`. Code that catches the refusal from `investable_mask` catches the new type.
- **A prior never raises for a window that it covers and whose assets it cannot price.** It returns the estimate with `NaN` at every asset, and so does a prior that wraps it. A Black-Litterman prior, an entropy pooling prior or a `HighOrderFactorPriorEstimator` over an `EmpiricalPrior` in its warm-up returns the estimate of the prior that it wraps, with no view. The previous release raised an `IsEmptyError` from `investable_mask`. Code that caught that refusal from `prior` calls `investable_mask` on the result, which raises the `NoInvestableAssetError`. A `Pipeline` whose prior step is such a prior now falls back, where the previous release raised, and an `OpinionPoolingPrior` with one opinion in its warm-up answers with the other opinions.
- **`prior` of a `CrossSectionalFactorPrior` returns the estimate with `NaN` at every asset** when no asset is investable at the latest observation of its window, for example when every idiosyncratic variance is still in its warm-up. A warning names the cause. The previous release raised an `IsEmptyError`. Code that caught that refusal from `prior` calls `investable_mask` on the result. `optimise` over such a window now fails, and the fallback answers, where the previous release raised. So does `optimise(opt)` with no data after `partial_fit!` steps over the same rows.
- **A fit whose reader refuses every asset that the prior kept raises a `NoInvestableAssetError`**, where the previous release raised an `IsEmptyError`. A distance reader refuses an asset with zero variance, a plain graph reader an asset with a gap in the rows that it reads, and a `FeatureDistance` an asset with no feature value in the window. `optimise` over a window that covers every asset, such as a window of constant returns under `HierarchicalRiskParity`, now fails, and the fallback answers, where the previous release raised. Code that catches the refusal from `graph_reader_mask`, `distance_reader_refusal_mask` or `feature_readable_mask` catches the new type.
- **`prior` of a `FactorPrior` or a `FactorBlackLittermanPrior` over a factor prior in its warm-up** returns the estimate with `NaN` at every entry of `mu` and `sigma`, as an `EmpiricalPrior` in its warm-up does, also over a window that covers every asset. Its `X` holds the returns, and it fits no regression, so `rr` and `fpr` are `nothing`. The previous release raised an `ArgumentError` from the repair of the lifted covariance. A prior that wraps such a prior, such as a `HighOrderFactorPriorEstimator`, a Black-Litterman prior or an entropy pooling prior, returns that estimate, where it raised the same `ArgumentError`. An `AugmentedBlackLittermanPrior` whose factor prior alone is in its warm-up returns `NaN` at every entry of `mu` and `sigma`. `optimise` over such a window now fails, and the fallback answers, where the previous release raised.
- **`prior` of a `CrossSectionalFactorPrior` whose factor prior determines the moments of no asset** returns the estimate with `NaN` at every asset, and a warning names the cause, where the previous release raised an `IsNonFiniteError`. A factor prior in its warm-up gives this case. Code that caught that refusal from `prior` calls `investable_mask` on the result. `optimise` over such a window now fails, and the fallback answers, where the previous release raised.
- **A factor prior over a window of one row** returns the same estimate with `NaN` at every entry of `mu` and `sigma`. This holds for `FactorPrior`, `FactorBlackLittermanPrior` and every prior that wraps a `FactorPrior`. The previous release raised the `ArgumentError` of the regression, which needs two observations for its intercept, from `prior` and from `optimise`, and no fallback ran. `optimise` over such a window now fails, and the fallback answers. A direct call of `regression` over one row still raises that `ArgumentError`.
- **`prior` of a `CrossSectionalFactorPrior` over a window too short for its exposure lag** returns the estimate with `NaN` at every asset over the rows of the window, and a warning names the cause. A window that leaves fewer than two factor returns after the Descriptor warm-up and the lag is such a window. The previous release raised an `ArgumentError` from `prior`, from `optimise`, from a `Pipeline` and from `prior(pe)` with no data after `partial_fit!` steps over the same rows, and no fallback ran. `optimise` over such a window now fails, and the fallback answers.
- **`prior` of a `CrossSectionalFactorPrior` over a window that lies wholly inside the Descriptor warm-up** returns the estimate with `NaN` at every asset over the rows of the window, and a warning names each factor with no finite factor exposure. The previous release raised an `ArgumentError` from `prior`, from `optimise`, from a `Pipeline` and from `prior(pe)` with no data after `partial_fit!` steps over the same rows, and no fallback ran. `optimise` over such a window now fails, and the fallback answers. A direct call of `PortfolioOptimisers.cross_sectional_warmup` still raises that `ArgumentError`.
- **`prior` of an `EmpiricalPrior` whose mean or covariance estimator needs more observations than the window holds** returns the estimate with `NaN` at every entry of `mu` and `sigma`, and a warning names the cause. The previous release raised the error of the estimator from `prior`, from `optimise`, from a `Pipeline` and from `prior(pe)` with no data after `partial_fit!` steps, and no fallback ran.
  These estimators have such a limit: `MCDCovariance`, `TylerCovariance`, `SCovariance` and `MMCovariance` over no more observations than covered assets, or over one observation with a shrinkage, a `RobustExpectedReturns` over one of them, `ShrunkExpectedReturns` with `BodnarOkhrinParolya` over no more observations than covered assets, `RankOneCovariance` and `DistanceCovariance` over one observation, and an `ImpliedVolatility` with `ImpliedVolatilityRegression` over fewer than five of its windows.
  A wrapper such as `PortfolioOptimisersCovariance` gives the estimate for the estimator that it holds, and an `SCovariance` or `MMCovariance` with the start `RobustStartS` gives it for the estimator of its start. A windowed estimator, such as `WindowedCovariance`, gives it for the estimator that it holds over the rows of its window. `optimise` over such a window now fails, and the fallback answers. A direct call of each estimator still raises its error. An estimator of your own with such a limit adds a method of `PortfolioOptimisers.fit_rows_message` to join this rule.
  The default `MCDCovariance()` has a second limit: its small-sample correction has no positive factor over some short windows. With the default `alpha = 0.5`, every window of 7 to 15 observations of 6 assets is such a window, and so is every window of 501 to 686 observations of 500 assets. A `TylerShrinkage` with a fixed `intensity` at which the shape of the window does not exist, and an `SCovariance` or `MMCovariance` with a `RockeRho` whose `arp` gives no width for the covered assets, have such a limit too.
- **`prior` of a `HighOrderPriorEstimator` or a `HighOrderFactorPriorEstimator` whose coskewness or cokurtosis estimator holds a mean estimator that needs more observations than the window holds** returns the estimate with `NaN` at every entry of `mu` and `sigma`, with no co-moment, and a warning names the cause. A `Coskewness(; me = RobustExpectedReturns())` over 8 observations of 5 assets is such a case, and so is a mean of the residuals of a `HighOrderFactorPriorEstimator` with `rsd = true`. The previous release raised the error of the mean estimator from `prior` and from `optimise`, and no fallback ran. `optimise` over such a window now fails, and the fallback answers. A co-moment over such a mean has no fold: `partial_fit!` refuses it, as before.
- **`prior` of a `CrossSectionalFactorPrior` with `t > 0` whose `ce` needs more observations than the window holds**, such as `MCDCovariance()` over 19 observations of 30 assets, returns the estimate with `NaN` at every asset, and a warning names the cause. The previous release raised the error of the scatter from `prior`, from `optimise` and from `prior(pe)` with no data after `partial_fit!` steps, and no fallback ran. `optimise` over such a window now fails, and the fallback answers.
  The scatter now counts only the observations that hold a finite standardised residual. The previous release wrote zero into each cell of an observation in the warm-up of every variance. A robust scatter then read the same point at each such observation, and it raised over a longer window too, such as 90 observations of 40 assets. A `ce` with a finite fill, such as `Covariance()`, now leaves out these observations too, so its `sigma` moves over a window that starts in the warm-up.
- **`prior` of a `CrossSectionalFactorPrior` with `t > 0` and a robust `ce` over a window with a late listing or a delisting** returns the estimate, where the previous release could raise a `DomainError`. A robust scatter, or a `ce` that holds one, now reads only the assets that are active at every observation of the window. Each other asset takes the diagonal.
  The previous release wrote zero into the cells of a late listing before it listed and over the warm-up of its variance. The rows of the scatter then lay on a hyperplane. `MCDCovariance()`, `SCovariance()` and `MMCovariance()` raised a `DomainError` over 120 and 200 observations of 40 assets with late listings. The shrunk MCD and Tyler scatters raised over 60.
  The `sigma` of a robust `ce` moves over a window with a listing or a delisting, because such an asset correlates with no asset. A missing return of an asset that is active at every observation still takes zero, so a window with no listing gives the same `sigma`. An estimator of your own that needs data in general position adds a method of `PortfolioOptimisers.needs_general_position` to join this rule. An asset that is active at every observation can still hold a block of gaps, such as the only member of an industry, or an asset that lists inside the warm-up of a descriptor. The scatter also leaves out each asset whose standardised return is finite at no more than half of the observations that it keeps. Such an asset takes the diagonal too. The previous release raised over 150 observations of 40 assets with late listings and a `RollingLogReturn` descriptor of 60 observations. It also raised over 200 observations of 40 assets in 16 industries.
  The new keyword `mincore` of `CrossSectionalFactorPrior` states that part as a `CountOf` of the kept observations or a `FractionOf` of them. The default `FractionOf(0.5)` gives the rule above. `FractionOf(1)` keeps only the assets that are finite at every kept observation. `nothing` states no bound, and a robust `ce` can then raise as in the previous release.
  The new keyword `scomp` of `CrossSectionalFactorPrior` states the correlation of a pair with an asset outside the scatter. `DiagonalCompletion()`, the default, gives it none, as above. `PairwiseCompletion()` fits `ce` on the two assets over the rows at which both are finite, when they share at least `minobs` such rows. `minobs` is a `CountOf` of rows or a `FractionOf` of the rows that the scatter keeps, and `CountOf(30)` by default. The `pdm` of the prior then repairs the matrix. A pair whose fit warns, such as a Tyler fit that does not converge, or whose fit refuses its rows, takes no correlation, and one warning names each such pair. A late listing then correlates with the assets that it trades beside. The rule costs nothing over a window in which the scatter reads every asset.
  The positional constructor of `CrossSectionalFactorPrior` takes `scomp` and then `mincore` after `pdm`. A call by keyword is unchanged.
- **`minra` of `CrossSectionalFactorPrior` takes a `CountOf` of assets or a `FractionOf` of the assets of the window.** A plain number is a shorthand: `minra = 40` is `CountOf(40)`, and `minra = 0.25` is `FractionOf(0.25)`, which asks for a quarter of the assets, rounded up. The previous release took an integer alone. The field now holds the `CountOf`, so code that read `pe.minra` as a number reads `pe.minra.val`. The default `nothing` still gives `max(2K, 30)`.
- **An optimiser whose clustering, network, seriation, centrality or phylogeny estimator holds a moment estimator that needs more observations than the window holds** returns a failed solve, and the fallback answers. `HierarchicalRiskParity(; ser = HierarchicalSeriation(; cle = ClustersEstimator(; ce = MCDCovariance())))` over 8 observations of 5 assets is such a case, and so is a `JuMPOptimiser` with `ple = SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator(; ce = MCDCovariance()))` over 4 observations of 5 assets. The optimiser reads the limit on the assets that its fit keeps, and `retcode.res` names the cause. The previous release raised the error of the estimator from `optimise`, and no fallback ran. An online head whose `ProgrammeAllocationSet` holds such a reader trades nothing at a step whose rows are too few for it. It trades from the first step whose rows allow the fit. A direct call of a graph verb, such as `clusterise`, still raises the error of the estimator.
- **`mean` of `ShrunkExpectedReturns` over a covariance that is not finite** returns `NaN` at every asset. The covariance of one row is such a covariance, and so is the covariance of a window in the warm-up of an exponentially weighted estimator. The previous release raised the LAPACK `ArgumentError` `matrix contains Infs or NaNs` with `JamesStein` and `BayesStein`, and with `BodnarOkhrinParolya` over more observations than assets. `prior` of an `EmpiricalPrior` over such a window now prices no asset, and the fallback of `optimise` answers.
- **`prior` of a `HighOrderPriorEstimator` or a `HighOrderFactorPriorEstimator` whose coskewness or cokurtosis holds a mean estimator that gives no finite value over the window**, such as a `ShrunkExpectedReturns` over a covariance that is not finite, returns the estimate with `NaN` at every entry of `mu` and `sigma`, with no co-moment, and a warning names the cause. The previous release raised the LAPACK `ArgumentError` `matrix contains Infs or NaNs` from `prior` and from `optimise`, and no fallback ran. `optimise` over such a window now fails, and the fallback answers. A direct `cokurtosis` or `coskewness` over such a mean returns the co-moment with `NaN` at every entry.
- **`prior` of a `CrossSectionalFactorPrior` whose spanned shrinkage `lambda` is `SteinShrinkage(; alg = BodnarOkhrinParolya())`** returns the estimate with `NaN` at every asset, with a warning, when the effective sample size of its factor prior is not above the rank of the factor covariance. The previous release raised a `DomainError` from `prior` and from `optimise`. A direct call of the rule still raises it.
- **`prior` of a `LowDimensionEnsemblePrior` over fewer than three rows** returns the estimate with `NaN` at every entry of `mu` and `sigma`. The previous release raised an `ArgumentError` from `prior` and from `optimise`, and no fallback ran. `optimise` over such a window now fails, and the fallback answers.
- **A factor prior that states no moment for some factors** gives `NaN` at each asset that loads on such a factor, and the moments of the other assets. This holds for `FactorPrior`, `FactorBlackLittermanPrior`, `BayesianBlackLittermanPrior` and `AugmentedBlackLittermanPrior`, and for every prior that wraps a `FactorPrior`. A Black-Litterman view that reads such a factor is dropped. The fit reports its drops once, and names each factor: at the `@info` level when a view is left, and at the `@warn` level when the drops remove the last view. A regression that loads each asset on every factor, such as `DimensionReductionRegression`, determines no asset, so the prior returns the estimate with `NaN` at every asset. The previous release raised a LAPACK `ArgumentError` from `prior` and from `optimise`, and no fallback ran.
- **A refusal for another reason still raises.** When the window prices an asset, an `IsEmptyError` of the solve passes through unchanged.
- **`split(mrcv::MultipleRandomised, rd, opt)`** draws each subset from the assets that `opt` can price over the window of the path. `cross_val_predict(opt, rd, mrcv)` passes its optimiser. With a prior that reads the returns less a matrix benchmark, an asset with a gap of the benchmark is no longer drawn. A seeded split on such data gives different subsets from the previous release. `split(mrcv, rd)` with no optimiser reads the raw window, as before.
- **A `Pipeline` under `MultipleRandomised`** draws each subset from the assets that its prior step can price, or its optimiser when it has no prior step. `cross_val_predict(pipe, rd, mrcv)` passes the pipeline, and `split(mrcv, rd, pipe)` takes it. A step before the prior that changes the returns, such as a filter of missing data, keeps the raw draw. Price data keeps the raw draw too.
- **A grid search and a `WeightMassScorer` under `MultipleRandomised`** draw each subset from the assets that every candidate can price, because the candidates share one split. A `WeightMassScorer` offers a candidate only the assets that every candidate can price, under any scheme. An asset with a gap of the benchmark for a prior that reads the returns less a matrix benchmark then gets no score, where the previous release scored it as a weight of zero.
- **The message of the refusal of a window in which no asset can be priced** names a gap of a matrix benchmark as a gap of the asset, for a prior that reads the returns less the benchmark. The error type is the same.

## From v0.52.4 to v0.53.0

### [A robust scatter that cannot fit the values of its data raises a `SingularFitError`](@id migration-next-singular-fit-error)

A robust scatter needs data in general position. Over some windows it cannot fit the values: the observations lie on a hyperplane, a column is constant, the location approaches an observation, or each start of a search reaches a singular scatter. The default `TylerCovariance()` gives such a fit over a quarter to three quarters of short Gaussian windows, such as 5 observations of 3 assets. The fit now raises a `SingularFitError`, a subtype of `PortfolioOptimisersError`, that names the cause. Before, it raised a `DomainError`, and no prior or solve caught it.

- **A direct call of `cov`, `cor`, `mean` or `fit`** on `TylerCovariance`, `MCDCovariance`, `SCovariance`, `MMCovariance` or a `RobustExpectedReturns` over one of them raises a `SingularFitError` over such a window. Before, it raised a `DomainError` with the same text. Code that catches the error from such a call catches the new type: `err isa SingularFitError`. These fits raise it:
  - `TylerCovariance` whose shape becomes singular in its fixed point, and a `ConditionNumberIntensity` that finds no intensity at which the fit with the joint location converges, under each `joint_fit` rule and with `joint_fit = nothing`.
  - `MCDCovariance` over a constant column, over a scatter that is singular, when each start of its search is an exact fit, and at the first exact fit under `exact_fit = nothing`.
  - `SCovariance` and `MMCovariance` whose weighted scatter is singular, when every start of the S search is degenerate, and at the first degenerate start under `degenerate = nothing`.
  - An `MCDShrinkage` or a `TylerShrinkage` whose target rule builds a target that is not positive definite from the robust pilot.
  - Each of them about a fixed centre that is not finite, such as a `mean` keyword with a `NaN` entry. The previous release did not return from such a fit.
- **A weighted fit over a window where no observation weight is above zero** raises a `SingularFitError` that names the cause: `SimpleExpectedReturns`, `MedianExpectedReturns`, `Covariance`, `SimpleVariance`, `DistanceCovariance`, `Coskewness`, `Cokurtosis`, the windowed estimators and the weighted regressions. A view that cuts fixed weights to the window can give such weights, and so can a `DynamicAbstractWeights`. Before, the fit returned `NaN` with no cause, `MedianExpectedReturns` and a weighted regression raised an `ArgumentError` that did not name the weights, and a prior over such an estimator raised a `DomainError` on its observation count, so no fallback ran. An `EmpiricalPrior`, a `HighOrderPriorEstimator` and the other priors that catch a `SingularFitError` now give the `NaN` estimate with the cause, and a solve over them falls back.
  A covariance forecast evaluation leaves the step of such a window unscored, and an asset selector keeps every asset of the window, each with a warning that names the cause. The regression of a `FactorPrior` still raises, now with the cause.
- **A limit on the rows still raises a `DomainError`.** A robust scatter over no more observations than assets, a small-sample correction with no positive factor, and a fixed intensity at which the shape of the window does not exist are such limits. A prior reads them before its fit, as before. `MCDShrinkage(; intensity = 0)` over a subset that is too small is such a limit too. Its fit raised the `DomainError` of an exact fit from its search, and no prior read the limit. It now raises a `DomainError` that names the size of the subset, and a prior over such a window gives the `NaN` estimate with that cause.
  The limit reads whether the centre is fixed, by `me` or by the `mean` keyword: the scatter of a subset needs more observations than assets about its own mean, and as many about a fixed centre off the affine hull of the observations, such as a median. A fixed centre in the hull, such as the sample mean or the location of an `MCDCovariance`, an `SCovariance`, an `MMCovariance` or a `TylerCovariance` with no fixed centre, keeps the limit of a free centre, because the scatter about it has the rank of the scatter about the own mean.
  The new public trait `centre_in_affine_hull` answers from the type of the expected returns estimator. A `TylerCovariance` under `ConditionNumberIntensity(; joint_fit = FixPilotCentre())` can return its pilot centre, a coordinatewise median, so its location answers `false`. An estimator of your own answers `false` with no method, and keeps the limit of a centre off the hull. With a fixed centre off the hull, `MCDCovariance`, `SCovariance` and `MMCovariance` now fit a window of as many observations as assets, which the previous release refused in error.
  A `Covariance` fits a robust inner estimator at the centre of its own `me`, so the inner limit reads that centre: with a median as `me`, such a window now fits, and with the default sample mean, the fit and a prior refuse it with the cause of the rows. The default small-sample correction of the MCD and the default right side of the S estimate still refuse such a window, and a prior reads that cause. A prior reads the start of `RobustStartS` at the centre of its S estimate, which the fit passes to the start.
- **`prior` of an `EmpiricalPrior`, a `HighOrderPriorEstimator`, a `HighOrderFactorPriorEstimator` or a `CrossSectionalFactorPrior`** whose robust estimator cannot fit the values of the window returns the estimate with `NaN` at every entry of `mu` and `sigma`, and a warning names the cause. This holds for the batch fit and for `prior(pe)` with no data after `partial_fit!` steps. Before, the `DomainError` reached the caller of `prior`, of `optimise` and of a `Pipeline`, and no fallback ran. `optimise` over such a window now fails, and the fallback answers.
- **`optimise` whose clustering, network, seriation, centrality or phylogeny estimator holds a robust scatter that cannot fit the values of the window** returns a failed solve, and the fallback answers. `retcode.res` names the cause. Before, `optimise` raised the `DomainError`. An online head whose `ProgrammeAllocationSet` holds such a reader trades nothing at that step, and a forecast rule whose mean estimator cannot fit the rows reads a flat forecast, as over a window that covers no asset.
- **The pairwise fit of a `PairwiseCompletion`** gives no correlation to a pair whose fit raises a `SingularFitError`, as it did for the `DomainError`.

## From v0.53.1 to v0.53.2

### [A risk measure takes observation weights that sum to zero, and its evaluation raises a `SingularFitError`](@id migration-next-risk-measure-zero-weight-window)

A view of a risk measure cuts its observation weights to the observations that it keeps. A solve over a window with a gap in its returns, the step of a `Pipeline` group and an online head make such views. Valid weights cut to the observations of zero weight sum to zero. The constructor of each risk measure refused such weights with a `DomainError`, so the view raised inside the solve, and no fallback ran. Weights that sum to zero over a window are a value of the window, so the constructor now accepts them, and the evaluation raises.

- **The constructor of a risk measure that takes `w` accepts weights that sum to zero**, such as `ConditionalValueatRisk(; w = aweights(zeros(T)))`. It still refuses empty, negative and non-finite weights with the errors of the previous release. Code that catches the `DomainError` of the constructor for such weights gets no error there.
- **The evaluation of such a measure raises a `SingularFitError`** that names the cause: a direct call of the measure, `expected_risk`, and the build of a JuMP model. A `DynamicAbstractWeights` that resolves to zeros raises it too, where it raised a `DomainError`. Code that catches the error catches `err isa SingularFitError`.
- **`optimise` whose risk measure has no weight above zero over its window** returns a failed solve, and its fallback answers. `retcode.res` names the cause. This holds for the weights that you state and for the weights that a view cuts. Before, the constructor or the view raised the `DomainError`, and no fallback ran.
- **A weighted `MedianValue` over a sample with no weight above zero** answers `NaN`, as a weighted `MeanValue` does. Before, the weighted median of StatsBase raised.

## From v0.53.3 to v0.54.0

### [The unpriced asset rule of an online head](@id migration-next-unpriced-asset-rule)

An `OnlinePortfolioSelection` head has the new field `unpriced`, which decides what a step does when a reader of the step cannot price an asset that the panel marks active. `DropUnpricedAsset()`, the default, trades the step without the asset, as the previous release did. `HoldWholeStep()` holds the whole step instead. Runs with the default rule do not move, except the hold below.

- **The positional constructor of `OnlinePortfolioSelection`** takes `unpriced` after `restart`: `OnlinePortfolioSelection(alg, set, w0, relist, restart, unpriced, fees, fb, x_src, strict, cache)`. A call with the old ten arguments raises a `MethodError`. The keyword constructor takes `unpriced = DropUnpricedAsset()` by default, so a call with keywords does not change. The type parameters gain one entry after the one of `restart`, so a method that dispatches on the position of a later type parameter moves. The show prints the row `unpriced` after `restart`.
- **The positional constructor of `PortfolioOptimisers.ProjectionStep`** takes `unpriced` and `amsk` after `restart`: `ProjectionStep(rows, ts, x_src, relist, restart, unpriced, amsk, w0, held)`, where the previous release took seven arguments. Pass `DropUnpricedAsset()` and `nothing` after `restart`, or use the keyword constructor, which takes `unpriced = DropUnpricedAsset()` and `amsk = nothing` by default. The type parameters gain two entries after the one of `restart`.
- **A step whose readers of a programme set leave no asset holds.** The previous release raised an `IsEmptyError` out of the head in the middle of a run in two cases: the exposure rows of the set covered no asset that the rule keeps, as at a row at which every other asset departs and an asset lists, and the prior of the set priced no asset of the mask of the rule. The step is now a held step, as for a programme that does not solve, and the fold goes on.
- **`PortfolioOptimisers.allocation_set_priced_mask` and `PortfolioOptimisers.exposure_fit_mask`** raise a `NoInvestableAssetError` when no asset stays, where they raised an `IsEmptyError`, as a graph reader and a distance reader already did. A batch head with the block of such a set in its `blocks` gives an `OptimisationFailure` on it, so its fallback answers. Catch `NoInvestableAssetError` where you caught `IsEmptyError`.

## From v0.54.3 to v0.54.4

### [Observation weights with no entry above zero at more sites](@id migration-next-zero-weight-sites)

A view that cuts fixed weights to a window, a shared series gap and a `DynamicAbstractWeights` can give observation weights with no entry above zero. The previous release gave such weights a `SingularFitError` at the weighted moment fits and at the risk measures. More sites now give them the same meaning, so a prior gives the `NaN` estimate with the cause and a solve falls back. Three direct calls that returned `NaN` over such weights now raise the error:

- **A weighted fit with a `CoveragePolicy`** raises a `SingularFitError` when no asset has an observation of positive weight: `mean`, `var`, `std`, `cov`, `cor`, `coskewness` and `cokurtosis` of `SimpleExpectedReturns`, `SimpleVariance`, `Covariance`, `Coskewness` and `Cokurtosis`. Before, it returned `NaN` at every entry. An asset with no observation of positive weight among assets that have one is still `NaN`.
- **`expected_return` of a `LogarithmicReturn`** over such weights raises a `SingularFitError`, where it returned `NaN`. So does each measure that reads it, such as `ExpectedReturn` and `ExpectedReturnRiskRatio`.
- **A `FeatureDistance` with `AggregateFeatures(; alg = MeanCollapse())` or `AggregateDistances`** raises a `SingularFitError` over such weights, where its distances were `NaN`.

Code that reads such a `NaN` reads the error instead: catch `err isa SingularFitError`.

## From v0.54.5 to v0.55.0

### [The counts of a prior result take the element type of its moments](@id migration-next-prior-count-types)

`LowOrderPrior` and `HighOrderPrior` have a new first type parameter, the element type of their moments. The type of a prior result no longer depends on which count in `eoc` is `nothing`, or on whether `ss_gaps` holds marks. So inference gives the refit of an online `EmpiricalPrior` a union of concrete result types, where it gave an abstract type before.

- **A count in `eoc` has the element type of `mu` and `sigma`.** The constructor converts each count that is not `nothing`. A `Float64` prior with a scenario cap, fitted over 1250 observations, states `(1250.0, 1250.0)`, not `(1250, 1250)`. A comparison with `==` gives the same answer as before. Code that uses a count as an integer, for example as the end of a range, converts it first: `Int(pr.eoc[1])`. An entry of `nothing` stays `nothing`.
- **`ss_gaps` is a `BitVector` or `nothing`.** The constructor converts another vector of `Bool` to a `BitVector`. A prior that the library fits already stores a `BitVector`.
- **Code that names the type parameters of a prior result by position** moves the position of each field of a `HighOrderPrior` by one, because the element type comes first. In a `LowOrderPrior`, the fields from `X` to `x_src` move by one. `ss_gaps` has no type parameter now, so the type of `pc` keeps its position, the last. `LowOrderPrior{<:Any, <:Matrix}` names the type of `X`. The library has no such method.

## From v0.55.0 to v0.55.1

### [An estimator in a slot of a risk measure that cannot fit the rows of the window](@id migration-next-deferred-quantity-rows)

A risk measure can hold an estimator in a slot such as `sigma`, `mu`, `sk`, `kt` or `pe`, and fits it at the solve. Some estimators need more observations than the window holds: a robust scatter such as `TylerCovariance`, `MCDCovariance`, `SCovariance` or `MMCovariance`, a `RobustExpectedReturns`, the Bodnar-Okhrin-Parolya `ShrunkExpectedReturns`, and an estimator that holds one of them. A prior estimator over such a window gives the `NaN` estimate. The measure then has no value over the window. The fit of the quantity now reads the row limit of its estimator, and raises a `NoInvestableAssetError` that names the cause. It raises the same error when a prior estimator in the slot prices no asset of the window.

- **`optimise` with such a measure** returns its fallback over the window, and the failure in `res.fb` names the cause. Before, the solve raised the `DomainError` of the estimator, or a `PosDefException` for a prior estimator in the slot, and no fallback ran. This holds for a `JuMPOptimiser` head, a hierarchical head, a risk bound and an online step.
- **A risk ceiling of a `ProgrammeAllocationSet` with such a quantity** holds the step of an online head, and the run goes on. Before, the step raised the error of the estimator, and the run stopped.
- **`expected_risk(r, w, pr)` and `factory(r, pr)`** with a prior estimator in a slot raise a `NoInvestableAssetError` over a window where that prior prices no asset. Before, `Variance`, `StandardDeviation` and `ValueatRisk` with `DistributionValueatRisk` returned a `NaN` risk, and a prior estimator in a `mu` slot raised an `IsNonFiniteError`.
- **The same calls with a moment estimator in a slot** raise a `NoInvestableAssetError` over a window with too few rows, in place of the `DomainError` of the estimator. A direct call of `cov` or `mean` on the estimator keeps its `DomainError`.

Code that reads the `NaN` risk, or catches the `DomainError` from `expected_risk` or `optimise`, catches `err isa NoInvestableAssetError` instead.

### [A covariance matrix with no square root, and a rule with no value over the window](@id migration-next-singular-fit-errors)

An estimator need not give a positive semidefinite covariance matrix, such as a `DistanceCovariance` on a short window. A rule in a slot of a risk measure or of a constraint can also have no value over a window. These cases now raise the errors that a solve catches, so its fallback chain runs. A solve that raised now falls back.

- **`matrix_square_root`** raises a `SingularFitError` that names the algorithm, the cause and the remedy, under every algorithm. Before, it raised a `LinearAlgebra.PosDefException`.
- **The value of a risk measure over such a matrix** raises a `SingularFitError` when the variance of the weights is negative beyond rounding. This holds for `Variance`, `StandardDeviation`, `UncertaintySetVariance`, `NegativeSkewness`, `Kurtosis`, `VarianceSkewKurtosis` and `ValueatRisk` with `DistributionValueatRisk`. Before, `Variance` returned the negative value, and the other measures raised a `DomainError`. A negative variance within rounding is now zero.
- **`SchurComplementHierarchicalRiskParity` with `MonotonicSchurComplement`** over such a matrix falls back. Before, its search could pick a negative variance and return its weights. **A `VarianceFraction` radius** over such a matrix raises a `SingularFitError`, in place of the `DomainError` of a negative radius. **`SchurComplementHierarchicalRiskParity` with `NonMonotonicSchurComplement`** raises a `SingularFitError` when an augmented block is not positive definite at `gamma`, with or without the repair of `flag`, so the solve falls back. Before, it raised an `ArgumentError`.
- **`covariance_forecast_evaluation` and `covariance_forecast_step`** leave a step unscored, with a warning, when its forecast is not positive definite. The step has `n_valid = 0` and `NaN` diagnostics, as a step with no active asset has. Before, the step raised a `LinearAlgebra.PosDefException`, and the evaluation stopped.
- **`FactorPrior`, `FactorBlackLittermanPrior` and `CrossSectionalFactorPrior`** give the `NaN` estimate with a warning when a factor covariance matrix or an idiosyncratic block has no square root. Before, `prior` raised a `PosDefException`.
- **A rule whose cause is a value of the window** raises a `SingularFitError`: the tail index and the order statistics of `HillTailDecay` and `RadialTailDecay`, the band of `EntropyBudget`, the two scales of `TailTermParity`, and a whitening of the sample. Before, it raised a `DomainError`.
- **A rule whose cause is a count of the window** raises a `NoInvestableAssetError`: the count `k` of `HillTailDecay` and `RadialTailDecay`, a `CountOf` or a `RateSignificance` whose level is not below one, and a `CountOf` floor of a norm ceiling above the assets of the window. Before, the rule raised a `DomainError`, or the risk measure raised the `DomainError` of its level.

A refusal of the configuration keeps its error. Code that catches the `PosDefException`, the `DomainError` or the `ArgumentError` from these calls catches `err isa SingularFitError` or `err isa NoInvestableAssetError` instead. Code that reads the forecast evaluation filters the steps with `n_valid > 0`.

## From v0.55.2 to v0.56.0

### [The counts of a Tyler fit](@id migration-next-tyler-counts)

`TylerCovariance` gains the field `iters`, the largest number of iterations of the fit, 1000 by default. `TylerShrinkage` gains the field `n_steps`, the number of bisection steps of a search of the intensity, 10 by default. The defaults are the numbers of the previous release, so no result moves.

| Before | Now |
| --- | --- |
| A rule of your own for `TylerShrinkage` implements `tyler_intensity(rule, alg, W, w, centre)` | It implements `tyler_intensity(rule, alg, W, w, centre, counts)`. `counts` is a `PortfolioOptimisers.TylerCounts`, which holds `iters` and `n_steps`. A rule that solves no shape and does no search ignores it |
| A rule of your own for the `joint_fit` of `ConditionNumberIntensity` implements `joint_rule_fit(rule, cn, alg, W, w)` | It implements `joint_rule_fit(rule, cn, alg, W, w, counts)`, and passes `counts` to `tyler_intensity` |
| The positional constructor of `TylerCovariance` takes `me`, `ve`, `shr`, `w`, `q` and `cache` | It takes `iters` after `shr`. The keyword constructor takes it with its default |
| The positional constructor of `TylerShrinkage` takes `alg`, `tgt` and `intensity` | It takes `n_steps` after `intensity`. The keyword constructor takes it with its default |

The fit passes `counts` in every call, so a rule that has only the method of the previous release raises a `MethodError`.

Before:

```julia
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre)
    return 0.3
end
```

Now:

```julia
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre, counts)
    return 0.3
end
ce = TylerCovariance(; iters = 5000, shr = TylerShrinkage(; n_steps = 15))
```

### [The counts of an MCD, an S and an MM fit](@id migration-next-robust-counts)

`MCDCovariance`, `SCovariance` and `BisquareReweighting` gain the field `iters`, the largest number of steps of the fit. `SCovariance` gains the field `scale_iters` too. The defaults are the numbers of the previous release, so no result moves:

- `MCDCovariance(; iters = 200)` limits the concentration steps from each start of the search.
- `SCovariance(; iters = 1000)` limits the I-steps from each start of the search.
- `SCovariance(; scale_iters = 1000)` limits the steps of each M-scale. The M-scale ranks the starts of the search, so a small number can make the search keep another start.
- `BisquareReweighting(; iters = 1000)` limits the steps of the M-step, in an `MMCovariance` and in an `MCDCovariance` that reweights with it.

An `MMCovariance` has no field of its own. The fields of its `s` limit the first part, and the `iters` of its `rw` limits the second part.

| Before | Now |
| --- | --- |
| The positional constructor of `MCDCovariance` takes `me`, `alg`, `exact_fit`, `alpha`, `shr`, `ssc`, `rw`, `q` and `cache` | It takes `iters` after `exact_fit`. The keyword constructor takes it with its default |
| The positional constructor of `SCovariance` takes `me`, `rho`, `bdp`, `alg`, `degenerate`, `q` and `cache` | It takes `iters` and `scale_iters` after `degenerate`. The keyword constructor takes them with their defaults |
| The positional constructor of `BisquareReweighting` takes `eff` and `target` | It takes `iters` after `target`. The keyword constructor takes it with its default |
| A search of your own calls `mcd_csteps` in its `mcd_refine`, and reads `(idx, obj)` | `mcd_csteps` returns `(idx, obj, done)`. `done` states whether the steps converged. Code that takes the `last` of the tuple takes its second entry instead |
| A search of your own implements `s_refine(alg, rho, X, starts, fixed, k, b, degenerate)` | It implements `s_refine(alg, rho, X, starts, fixed, k, b, scale_iters, degenerate)`. The fit does not call the old method, and it then keeps every start without an error |
| `s_isteps(rho, X, mu, S, fixed, k, b, maxsteps, degenerate)` returns `(mu, V, s, done)` | `s_isteps(rho, X, mu, S, fixed, k, b, maxsteps, scale_iters, degenerate)` returns `(mu, V, s, done, sdone)`. `sdone` states whether the M-scale converged. A search of your own passes the `scale_iters` that its `s_refine` gets |

An MCD fit whose concentration steps do not converge in `iters` steps now warns. The previous release returned the last subset without a warning. A fit at the default reaches 200 steps only in a rare case. An S fit warns in the same way when the M-scale of a start does not converge in `scale_iters` steps.

Before:

```julia
ce = SCovariance(nothing, RockeRho(), 0.5, DetS(), DropDegenerateStart(), 0.975, nothing)
```

Now:

```julia
ce = SCovariance(nothing, RockeRho(), 0.5, DetS(), DropDegenerateStart(), 1000, 1000,
                 0.975, nothing)
ce = MMCovariance(; s = SCovariance(; iters = 5000), rw = BisquareReweighting(; iters = 5000))
```

### [A weighted Tyler fit with no fixed centre](@id migration-next-tyler-weighted-joint-fit)

A `TylerCovariance` with no fixed centre (`me = nothing`) solves the location with the shape. With unequal observation weights, the shape about the joint location exists only above the intensity `1 - (W - w_max)/(p w_max)`, where `W` is the total weight and `w_max` the largest weight. Below the exact intensity, which also reads the data, the iterations converged on the observation of the largest weight, and the shape depended on rounding. The calls below returned a value in the previous release and now raise. With equal weights, only the second one can raise.

- **A fixed intensity of `PenalisedShrinkage` at or below the new bound** raises a `DomainError` that names the bound, before the fit. The previous release refused only the intensities at or below `max(1 - W/(p w_max), 1 - (n - 1)/p)`, and with more observations than assets only the first term. Between the two bounds it could return a fit on the observation of the largest weight. A prior reads the cause before its fit and gives the `NaN` estimate.
- **A fixed intensity at which the joint location converges or stalls on an observation, or on a run of equal observations, that the others do not hold in balance** raises a `SingularFitError` that names the cause, with either form of the shrinkage. So does `ConditionNumberIntensity(; joint_fit = nothing)` on such a fit. The previous release returned the fit on that observation, after a warning that the fixed point did not converge when the iterations stalled. Fix the centre with `me`, or use a larger intensity.
- **`TylerCovariance` with no shrinkage (`shr = nothing`)** raises a `DomainError` before the fit when the weights give one observation too large a share: about the joint location when `W - w_max < p w_max`, and about a fixed centre when `W <= p w_max`. The previous release could warn that the fit did not converge and return the last iterate. A prior reads the cause before its fit.

`OracleIntensity` with `PenalisedShrinkage` and a fixed centre (`me`) also raises in a new case: a `SingularFitError` when its intensity is at or below the bound of a line through the centre. A run of equal rows away from the centre gives such a line, such as days with no return about a centre at the median. Its bound is `1 - W'/(p w_L)`, where `w_L` is the weight of the run and `W'` the weight of the observations away from the centre. The previous release read its pilot from the Tyler shape. That shape does not exist once the run holds a share of `1/p` of the weight, and the rule returned an intensity near one. A prior catches the error and gives the `NaN` estimate. Use another rule, such as `ConditionNumberIntensity()`, or the joint location with `me = nothing`.

## From v0.56.4 to v0.56.5

### [The scales of a JuMP model are positive](@id migration-next-solver-scale-positive)

Each row of a JuMP model has the form `sc * (e) <= 0`, and the objective is multiplied by `so`. A negative `sc` turned each row `e <= 0` into `e >= 0`, and a zero `sc` turned each row into `0 <= 0`. A negative `so` turned a minimisation into a maximisation, and a zero `so` removed the objective. The solver then returned weights for another problem, with no error. The calls below returned a value in the previous release and now raise a `DomainError`:

- **`JuMPOptimiser` and `ProgrammeAllocationSet`** with an `sc` or an `so` that is zero, negative, `NaN` or infinite.
- **`JuMPEntropyPooling`** with an `sc1` or an `so` that is zero or infinite, or with an infinite `sc2`, which put an infinite coefficient in the objective. A negative or `NaN` value already raised.
- **`OptimEntropyPooling`** with an `sc1` that is zero or infinite. A negative or `NaN` value already raised.
- **`JuMPWeightFinaliser` and `DiscreteAllocation`** with an `sc` or an `so` that is infinite. A zero, negative or `NaN` value already raised.

Write a finite positive scale. The default of `sc`, `so` and `sc1` is one. A zero `sc2` keeps its meaning: it drops the fixed rows of the earlier stages of a staged entropy pooling.

## From v0.56.5 to v0.56.6

### [The dependence estimators read the observation weights](@id migration-next-weighted-dependence)

A dependence estimator holds a variance estimator in its `ve` field, and `factory(ce, w)` gives the observation weights `w` to it. In the previous release, the estimators below used those weights for the standard deviations alone. Their statistic counted each observation once, so a weighted prior got an unweighted correlation, scaled by weighted standard deviations. Each of them now computes the weighted statistic, with the weights of `ve`:

- `GerberCovariance`: each count of concordant, discordant and neutral co-movements is the sum of the weights of its observations.
- `SmythBrobyCovariance` and `GerberIQCovariance`: each observation multiplies its score by its weight, and adds its weight to each count.
- `LowerTailDependenceCovariance`: the quantile is the weighted lower quantile, and the joint tail weight is divided by the geometric mean of the two tail weights.
- `KendallCovariance`: each pair of observations counts with the product of their weights, in the tie-corrected tau-b.
- `SpearmanCovariance`: the statistic is the weighted Pearson correlation of the weighted mid-ranks.
- `MutualInfoCovariance`: each histogram counts the weight of its observations, and each bin rule reads the weighted sample.

With frequency weights, each statistic is the statistic of the sample that repeats each observation by its weight, with two exceptions. The decay of `GerberIQCovariance` reads the position of an observation, and a repeated sample moves the positions. The lower tail dependence of a repeated sample has ties at the quantile. With equal weights, each statistic is the unweighted one. The lower tail dependence equals the unweighted one for equal weights on data with no tie at the quantile. An estimator with no observation weights gives the same matrix as before, bit for bit.

The effective number of observations of each of these estimators, from `effective_observation_count`, now reads the same weights: the sum of frequency weights, and the Kish count of other weights. The `eoc` field of a prior result, and the uncertainty sets and denoisers that read it, change with it.

A call that gives weights to one of these estimators, directly or through a prior, returns a different matrix. To keep the old matrix, give the weights to the standard deviations alone: compute the correlation with no weights, and scale it with the weighted standard deviations.

A binning algorithm or a bin width rule of a user keeps its unweighted use with no change. A weighted estimate of the mutual information calls a method that takes the observation weights as its last argument, and raises a `MethodError` without it. A rule takes observation weights when it adds that method. The `# Interfaces` sections of `AbstractBins` and `BinWidthBins` state its signature.

## From v0.56.6 to v0.56.7

### [The robust CVaR and CDaR register other model entries](@id migration-next-drcvar-compact-form)

`DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and the two tails of `DistributionallyRobustConditionalValueatRiskRange` now take a compact linear form when no entry of their ambiguity matrix is negative. That is the case when every observation lies in the support of the ball. The model then has `2N + T` variables for the measure in place of `2NT + 3T`, and no infinity-norm cone. On 1000 observations of 100 assets, that is 1200 variables in place of 203000. The optimal value does not change. A sample with an entry outside the support keeps the form of the previous release.

- **The compact form registers other entries.** `model[:u_drcvar_1]`, `model[:v_drcvar_1]`, `model[:s_drcvar_1]`, `model[:tu_drcvar_1]`, `model[:tv_drcvar_1]` and the rows `cu_drcvar_`, `cv_drcvar_`, `cu_drcvar_infnorm_`, `cv_drcvar_infnorm_`, `cu_drcvar_lb_` and `cv_drcvar_lb_` are not in the model, so a read of one of them raises a `KeyError`. The model registers `gu_drcvar_` and `gv_drcvar_`, the dual vectors of the two pieces, `e_drcvar_`, the exceedance of the second piece over the first, and the rows `cgu_drcvar_lb_`, `cgu_drcvar_ub_`, `cgv_drcvar_lb_`, `cgv_drcvar_ub_` and `ce_drcvar_`. The drawdown measure takes the same names with `drcdar`, and the gain tail of a range takes the prefix `gain_`, as before. `lb_*`, `tau_*` and the risk expression `drcvar_risk_` or `drcdar_risk_` keep their names. Read the risk with `model[:drcvar_risk_1]` or `expected_risk`, as before.
- **The weights move at the tolerance of the solver.** An interior-point solver stops at another point of the new programme. On six cases of the test sample at the default tolerances of Clarabel, the largest difference of a weight from the exact optimum of a simplex solve is 2e-8 to 9e-8, against 1e-6 to 3e-5 in the previous release. On a seventh case, with several equal weights, both forms lie within 2e-6 of it.

## From v0.56.7 to v0.57.0

### [Type names are spelled in full words](@id migration-next-explicit-names)

A type name, and the name of a function that builds a preset of a type, such as `ExpWeightedMomentum`, now spells each of its words in full, as the long names of the library already do. The rename changes no field, no keyword and no result. Replace each name in the left column with the name in the middle column.

An acronym that the glossary defines, `MCD`, `EW` or `IC`, keeps an exported alias, in the right column. Code that uses an alias runs unchanged. `MCDCovariance` has no alias of its own name: write `MinimumCovarianceDeterminant`, or its shorter alias `MCDCov`. Every other old name is removed, and a call with it raises an `UndefVarError`.

The names that are the published name of a method keep their form, for example `MMCovariance`, `SCovariance`, `FastMCD`, `DetMCD`, `GerberIQCovariance`, `PCA` and `KFold`.

The table also holds the internal names that a caller reaches as `PortfolioOptimisers.<name>`.

| Before | Now | Alias |
| --- | --- | --- |
| `EWMean` | `ExpWeightedMean` | `EWMean` |
| `EWVolumeRatio` | `ExpWeightedVolumeRatio` | `EWVolumeRatio` |
| `EWVolatility` | `ExpWeightedVolatility` | `EWVolatility` |
| `EWResidualVolatility` | `ExpWeightedResidualVolatility` | `EWResidualVolatility` |
| `EWBeta` | `ExpWeightedBeta` | `EWBeta` |
| `EWMacroSensitivity` | `ExpWeightedMacroSensitivity` | `EWMacroSensitivity` |
| `EWDownsideBeta` | `ExpWeightedDownsideBeta` | `EWDownsideBeta` |
| `EWMeanState` | `ExpWeightedMeanState` | none |
| `EWVolatilityState` | `ExpWeightedVolatilityState` | none |
| `EWBetaState` | `ExpWeightedBetaState` | none |
| `EWMacroSensitivityState` | `ExpWeightedMacroSensitivityState` | none |
| `EWDownsideBetaState` | `ExpWeightedDownsideBetaState` | none |
| `EWMoments` | `ExpWeightedMoments` | none |
| `EWReturnWindow` | `ExpWeightedReturnWindow` | none |
| `EWBetaShrinkage` | `ExpWeightedBetaShrinkage` | none |
| `EWNormalEquations` | `ExpWeightedNormalEquations` | none |
| `MCDCovariance` | `MinimumCovarianceDeterminant` | `MCDCov` |
| `MCDReweighting` | `MinimumCovarianceDeterminantReweighting` | `MCDReweighting` |
| `MCDSmallSampleCorrection` | `MinimumCovarianceDeterminantSmallSampleCorrection` | `MCDSmallSampleCorrection` |
| `MCDSample` | `MinimumCovarianceDeterminantSample` | none |
| `AbstractMCDAlgorithm` | `AbstractMinimumCovarianceDeterminantAlgorithm` | none |
| `MCDShrinkage` | `MinimumCovarianceDeterminantShrinkage` | `MCDShrinkage` |
| `ChordDist` | `ChordDistance` | none |
| `OrthantChordDist` | `OrthantChordDistance` | none |
| `AngularDist` | `AngularDistance` | none |
| `ICSummaryResult` | `InformationCoefficientSummaryResult` | `ICSummaryResult` |
| `ForecastICSummaryResult` | `ForecastInformationCoefficientSummaryResult` | `ForecastICSummaryResult` |
| `ExposureICSummaryResult` | `ExposureInformationCoefficientSummaryResult` | `ExposureICSummaryResult` |
| `QuadRiskExpr` | `QuadraticRiskExpression` | none |
| `SOCRiskExpr` | `SOCRiskExpression` | none |
| `RSOCRiskExpr` | `RSOCRiskExpression` | none |
| `SquaredSOCRiskExpr` | `SquaredSOCRiskExpression` | none |
| `Posdef` | `PositiveDefinite` | none |
| `AbstractPosdefEstimator` | `AbstractPositiveDefiniteEstimator` | none |
| `PosdefRepairError` | `PositiveDefiniteRepairError` | none |
| `MutualInfoCovariance` | `MutualInformationCovariance` | none |
| `VariationInfoDistance` | `VariationOfInformationDistance` | none |
| `StdValue` | `StandardDeviationValue` | none |
| `VarValue` | `VarianceValue` | none |
| `ProdValue` | `ProductValue` | none |
| `MaxValue` | `MaximumValue` | none |
| `MinValue` | `MinimumValue` | none |
| `VecScalar` | `VectorScalar` | none |
| `IneqBrownianDistanceVariance` | `InequalityBrownianDistanceVariance` | none |
| `DofStepWeighting` | `DegreesOfFreedomStepWeighting` | none |
| `SchurComplementParams` | `SchurComplementParameters` | none |
| `ApproxOrderedWeightsArray` | `ApproximateOrderedWeightsArray` | none |
| `HClustAlgorithm` | `HierarchicalClusteringAlgorithm` | none |
| `GerberIQEpsEstimator` | `GerberIQEpsilonEstimator` | none |
| `IdioCalibrationSummaryResult` | `IdiosyncraticCalibrationSummaryResult` | none |
| `ChiSqKUncertaintyAlgorithm` | `ChiSquaredKUncertaintyAlgorithm` | none |
| `AbstractEntropyPoolingOptAlgorithm` | `AbstractEntropyPoolingOptimisationAlgorithm` | none |
| `EvarDualMinimum` | `EntropicValueatRiskDualMinimum` | none |
| `EvarAnchor` | `EntropicValueatRiskAnchor` | none |
| `RlvarShiftMinimum` | `RelativisticValueatRiskShiftMinimum` | none |
| `RlvarPrimalMinimum` | `RelativisticValueatRiskPrimalMinimum` | none |
| `RlvarAnchor` | `RelativisticValueatRiskAnchor` | none |
| `CvarViewSearch` | `ConditionalValueatRiskViewSearch` | none |
| `ScopedConfig` | `ScopedConfiguration` | none |
| `StringDistanceConfig` | `StringDistanceConfiguration` | none |
| `ResidualBlockConfig` | `ResidualBlockConfiguration` | none |
| `AbstractLowOrderPriorEstimator_A` | `AbstractLowOrderPriorEstimator_Asset` | none |
| `AbstractLowOrderPriorEstimator_F` | `AbstractLowOrderPriorEstimator_Factor` | none |
| `AbstractLowOrderPriorEstimator_AF` | `AbstractLowOrderPriorEstimator_AssetFactor` | none |
| `AbstractHighOrderPriorEstimator_F` | `AbstractHighOrderPriorEstimator_Factor` | none |
| `AbstractLowOrderPriorEstimator_A_AF` | `AbstractLowOrderPriorEstimator_Asset_AssetFactor` | none |
| `AbstractLowOrderPriorEstimator_F_AF` | `AbstractLowOrderPriorEstimator_Factor_AssetFactor` | none |
| `AbstractLowOrderPriorEstimator_A_F_AF` | `AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor` | none |
| `AbstractHiLoOrderPriorEstimator_F` | `AbstractHighLowOrderPriorEstimator_Factor` | none |
| `MaxScalariser` | `MaximumScalariser` | none |
| `MinScalariser` | `MinimumScalariser` | none |
| `RollingMax` | `RollingMaximum` | none |
| `MaxRiskMeasureSettings` | `MaximisationRiskMeasureSettings` | none |
| `Num_VecNum_VecScalar` | `Num_VecNum_VectorScalar` | none |
| `Num_ArrNum_VecScalar_DynWeights` | `Num_ArrNum_VectorScalar_DynWeights` | none |
| `EWMomentum` | `ExpWeightedMomentum` | `EWMomentum` |
| `EWShareTurnover` | `ExpWeightedShareTurnover` | `EWShareTurnover` |
| `EWAmihudIlliquidity` | `ExpWeightedAmihudIlliquidity` | `EWAmihudIlliquidity` |
| `EWDownsideVolatility` | `ExpWeightedDownsideVolatility` | `EWDownsideVolatility` |
| `EWResidualDownsideVolatility` | `ExpWeightedResidualDownsideVolatility` | `EWResidualDownsideVolatility` |
| `EWMarketBeta` | `ExpWeightedMarketBeta` | `EWMarketBeta` |
| `UnionAllSOCRiskExpr` | `UnionAllSOCRiskExpression` | none |
| `UnionSOCRiskExpr` | `UnionSOCRiskExpression` | none |
| `UnionRSOCSOCRiskExpr` | `UnionRSOCSOCRiskExpression` | none |

## From v0.57.0 to v0.58.0

### [The robust measures compute their robust value](@id migration-next-robust-expected-risk)

Before, the functor of `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and `DistributionallyRobustConditionalValueatRiskRange` computed the plain CVaR, CDaR or CVaR range of a return series, and ignored `l` and `r`. So `expected_risk` of these measures gave a number that was not the risk that a JuMP optimisation reports for the same weights. A `Frontier` on one of them took the ends of its span from that number. Its first point could be infeasible, and the other points did not lie on the robust frontier.

Now the functor computes the robust value of the definition, the worst case over the Wasserstein ball, from the weights and the scenario matrix: `r(w, X, fees)`. It equals the risk expression of the model at the same weights, and it needs no solver. `expected_risk(r, w, X)`, `expected_risk(r, w, pr)` and every verb that reads `expected_risk` give that value, and a `Frontier` on these measures spans the robust frontier.

The changes that a call can meet:

- `expected_risk` of these measures returns the robust value, a number other than before.
- The measures read the weights, so they have no functor on a return series. A call `r(x)` raises an `ArgumentError` that names `expected_risk`. Call `r(w, X)` or `expected_risk(r, w, X)`. They no longer score a single asset in an asset selection, and they refuse a weight path, as the other measures that read the weights do.
- A `GenericValueatRiskRange` with a distributionally robust tail reads the weights too, and its functor on a return series raises an `ArgumentError`.
- When the scenarios lie farther outside the support than the radius, the ball holds no distribution, and the value is `-Inf`. From v0.60.1 the functor raises a `SingularFitError` there, as the build does, see [The robust tail measures project a sample outside the support of their ball](@ref migration-next-robust-tail-support-projection).
- A constant fee moves the robust value at the rate `1 + l`, so it no longer cancels from a `DistributionallyRobustConditionalValueatRiskRange` whose two tails have different `l_a` and `l_b`. The risk contributions of such a range under a fixed fee change with it.

## From v0.58.0 to v0.59.0

### [The default big-M constant of a ratio reads the bounds of each weight](@id migration-next-ratio-scale-ceiling)

Before, the default big-M constant of a mixed-integer `MaximumRatio` came from a ceiling on the scale `k` that read the returns, the covariance, the rate and the size of the book. It did not read a `Turnover`, the trade bounds of a `BudgetCosts` or small weight bounds. When these held every book at a small excess return, the gate rows cut every book, and the solver reported the model infeasible. A stated `ss` solved the same model.

Now the ceiling also reads the largest excess return that a book of these bounds can earn. When that return is below the estimate, the ceiling rises to match it, and the model solves. With no such bound, the ceiling is the same number as before.

The ceiling is now computed only when a gate reads it: a model with no mixed-integer rows, or with a stated `ss`, does not compute it.

The changes that a call can meet:

- A custom form of `AbstractConcentrationAlgorithm` gets, in its slot `ss`, a big-M constant, `nothing`, or the inputs of the ceiling of a variable `k`. A method of `PortfolioOptimisers.set_concentration_rows!` whose `ss` has the type `Option{<:Number}` has no method for the third value. Leave `ss` untyped, and pass it to `declare_mip_gate!` as it is.
- A model registers `:k_ceil` only when a gate reads the ceiling. A model with no mixed-integer rows, with a stated `ss` or with a constant `k` does not hold it, so a read of `model[:k_ceil]` raises a `KeyError`.

## From v0.59.1 to v0.60.0

### [The robust tail measures take a formulation of their exceedance rows](@id migration-next-robust-tail-formulation)

`DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and `DistributionallyRobustConditionalValueatRiskRange` gain the field `alg`, a `RobustTailFormulation`. Its default, `InlineDifferenceRobustTail()`, builds the same model as before, so a call that does not name the field returns the same result. The positional constructor of each measure breaks, as the table states.

| Before | Now |
| --- | --- |
| Each exceedance row of the compact programme reads the difference of the two dual vectors | The field `alg` holds the form of that difference. `InlineDifferenceRobustTail()`, the default, writes it inside each row, as before. `AuxiliaryDifferenceRobustTail()` adds a free vector of `N` entries that equals the difference, registered as `gd_drcvar_` and `cgd_drcvar_` (`gd_drcdar_` and `cgd_drcdar_` for the drawdown, with the prefix `gain_` on the gain tail of a range), so each row holds fewer terms. Both forms give the same optimal value. The second form solves faster on an interior-point solver such as Clarabel, and slower on a simplex solver such as HiGHS, so pick the form for the solver. The cone form, for an ambiguity matrix with an entry below zero, ignores the field |
| The positional constructor of the robust CVaR and CDaR takes `settings`, `alpha`, `l`, `r` and `w`, and the one of the range takes `settings`, `alpha`, `l_a`, `r_a`, `beta`, `l_b`, `r_b` and `w` | Each takes `alg` after `w`, and each type takes one more type parameter, after the one of `w`. The keyword constructors take `alg` with its default |

A formulation of your own subtypes `RobustTailFormulation` and implements `set_robust_tail_difference!`, which registers its entries in the model and returns the vector that the exceedance rows multiply by the ambiguity matrix.

Before:

```julia
r = DistributionallyRobustConditionalValueatRisk(RiskMeasureSettings(), 0.05, 1.0, 0.02,
                                                 nothing)
```

Now:

```julia
r = DistributionallyRobustConditionalValueatRisk(RiskMeasureSettings(), 0.05, 1.0, 0.02,
                                                 nothing, InlineDifferenceRobustTail())
r = DistributionallyRobustConditionalValueatRisk(; alg = AuxiliaryDifferenceRobustTail())
```

## From v0.60.0 to v0.60.1

### [The robust tail measures project a sample outside the support of their ball](@id migration-next-robust-tail-support-projection)

This change is a bug fix. A sample inside the support of the ball builds the same model, and its functor gives the same value, bit for bit.

Before, `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and `DistributionallyRobustConditionalValueatRiskRange` wrote their cone form on a sample with a scenario outside the support: a return below -100 %, a gain above +100 % on the gain tail of the range, or an uncompounded drawdown of an asset past -100 %. When the radius was below the mean distance of the sample to the support, the model was unbounded below. A solver reported it infeasible in its dual, or returned an objective near `-1e12` at an `ALMOST` status, and the functor returned `-Inf`.

Now the measures project such a sample onto the support, and take the radius less its mean distance to the support. The projection is exact for the 1-norm transport cost of the ball, so the value does not change where it was finite, and the build takes the compact linear form on every sample. A radius below the distance leaves no distribution on the support in the ball, and the build and the functor raise a `SingularFitError` that names the radius, the distance, and the observation and the asset that lie farthest outside the support. The distance is a value of the window, as the observation weights of a risk measure are, so `optimise` over a `ReturnsResult` catches the error, and returns an `OptimisationFailure` whose reason is its message. The fallback chain then runs, and a fold of a walk-forward holds its book.

| Call | Before | Now |
| --- | --- | --- |
| `optimise` with one of these measures, on a sample outside the support, with a radius below its distance to the support | An unbounded model: an `OptimisationFailure`, or a weight vector at an objective near `-1e12` under a solver that accepts an `ALMOST` status | Over a `ReturnsResult`, an `OptimisationFailure` that names the radius and the distance, and the fallback chain runs. With no returns data, as with a prior result in `pe`, a `SingularFitError` |
| `expected_risk` and the functor of one of these measures on such a sample | `-Inf` | `SingularFitError` |
| A model of one of these measures on a sample outside the support, with a radius at or above its distance | The cone form, which registers `s_drcvar_`, `u_drcvar_`, `v_drcvar_`, `tu_drcvar_`, `tv_drcvar_` and their rows | The compact form on the projected sample, which registers the projected matrix `pa_drcvar_` and series `ps_drcvar_`, with the same optimal value. The drawdown takes `drcdar` in place of `drcvar`, and the gain tail of a range the prefix `gain_` |

A read of `model[:u_drcvar_1]` raises a `KeyError`. Read the compact form, such as `model[:gu_drcvar_1]`, or the projected sample, `model[:pa_drcvar_1]` and `model[:ps_drcvar_1]`.

To build on a sample outside the support, give a radius of at least its distance to the support, which the error states, or correct the observation that it names.

## From v0.60.1 to v0.61.0

### [The entropic, relativistic and power norm measures need no solver](@id migration-next-exact-entropic-relativistic-power-norm)

Before, the functors of `EntropicValueatRisk`, `EntropicValueatRiskRange`, `EntropicDrawdownatRisk`, `RelativeEntropicDrawdownatRisk`, `RelativisticValueatRisk`, `RelativisticValueatRiskRange`, `RelativisticDrawdownatRisk`, `RelativeRelativisticDrawdownatRisk`, `PowerNormValueatRisk`, `PowerNormValueatRiskRange`, `PowerNormDrawdownatRisk` and `RelativePowerNormDrawdownatRisk` solved a conic programme with the solver in their field `slv`. A call with no solver raised an `IsNothingError`, a failed solve returned `NaN`, and the value was the point where the solver stopped. At `alpha` near one that point was up to 50 % away from the value of the measure.

Now each functor finds the root of the one-dimensional optimality condition of its measure, with no solver, and returns the expected loss under the worst-case distribution at the root. The value is exact to the rounding of the arithmetic, and a call takes a fraction of a millisecond in place of tens of milliseconds. An optimiser still writes each measure as its conic programme.

The changes that a call can meet:

- The twelve measures have no field `slv`, and their constructors take no keyword `slv`. Remove `slv = ...` from each call. The positional constructor takes `settings` and then the parameters of the measure, as before but without `slv`, and each type has one type parameter less, the one of `slv`.
- `expected_risk`, an asset selector and a hierarchical optimiser evaluate these measures with no solver, and no longer raise an `IsNothingError` for a missing solver.
- `plot_drawdowns`, `plot_histogram` and `plot_portfolio_dashboard` take no keyword `slv`. They always draw the entropic and relativistic lines. Remove `slv = ...` from each call.
- The values of these measures move to the exact values, by as much as the solver missed them. The move is about `1e-5` of the value at the usual levels, and larger at `alpha` near zero or one, where the solver stopped far from the value.

## From v0.61.0 to v0.62.0

### [The test of an exact fit covers the rounding of the scatter](@id migration-next-mcd-exact-fit-test)

The search of `MinimumCovarianceDeterminant` read a scatter as an exact fit when a pivot share of its Cholesky factorisation was at most `p * eps`. The rounding of the scatter of `h` observations is larger than that, so a subset of `h` observations on a hyperplane could pass as a regular subset by chance. The fit then returned a covariance whose least eigenvalue was the rounding. The new field `exact_fit_test` holds the test:

- **`PivotShareTest()`**, the default, reads a share of at most `(h + p) * eps` as zero, which covers the rounding of the formation of the scatter and of its factorisation.
- **`DeviationRankTest()`** reads the QR factorisation of the deviations of the observations. It reads a share as zero only below about the square of that tolerance, so it keeps a regular subset of nearly dependent assets, at about twice the cost of a concentration step.
- **A test of your own** subtypes `PortfolioOptimisers.AbstractExactFitTest`, and adds a method of `PortfolioOptimisers.scatter_factor` and of `PortfolioOptimisers.exact_fit_spectrum`.

The steps of the search, the fit of the subset, the M-step of `BisquareReweighting` and the hyperplanes of `KeepExactFit()` read the test. The S, MM and Tyler estimators read the tolerance of `PivotShareTest()`.

- **A subset of `h` observations on a hyperplane whose share fell between `p * eps` and `(h + p) * eps`** is an exact fit. `DropExactFit()`, the default, now keeps a regular subset in its place, where the fit returned a covariance of rank `p - 1`.
- **The M-step of `BisquareReweighting`**, in `MMCovariance` and after the MCD, reads each weighted scatter at the test, and its factor serves the next step. A fit that `DeviationRankTest()` reads as regular, such as an asset within `8e-8` of another on 400 days, gets the M-step where it raised a `SingularFitError`, when the rounding of the raw covariance keeps its least pivot share. The step saves a Cholesky factorisation at each iteration, so its fits move in the last bits. The largest relative change of a covariance was `3e-13`, on 1000 days of 20 assets, and no outlier flag changed. A share below the rounding of the raw covariance is still lost, and the M-step still raises. With no shrinkage, the raw covariance scales the scatter of the `h` observations, whose rounding is about `sqrt(h) * eps` and at most `(h + p) * eps`. With a shrinkage, it is formed from the factor of the scatter, whose rounding is about `p * eps`.
- **The exact fit of `KeepExactFit()`** reads the residuals from the first observation of its subset, so the rounding of its location no longer shifts them. Under `DeviationRankTest()`, two hyperplanes of exact data far from zero no longer read as one. Its normals and distances can move in the last bits.
- **A start of `FastS`** grows until the I-steps read it as regular, where a draw whose share lay between the two tolerances raised a `SingularFitError`.
- **Every other fit** keeps its value bit for bit. On 650 fits over windows of SP500 returns, ticked returns with zero returns and normal data, of the MCD with each search, reweighting step and rule, and of the S, MM and Tyler estimators, the change of the test moved no result.

#### [A method that is no longer called](@id migration-next-mcd-exact-fit-test-refine)

- **A method of `PortfolioOptimisers.mcd_refine` for a search of your own** takes the test of an exact fit after the rule: `mcd_refine(alg, Z, starts, h, fixed, reg, exact, test)`. The search no longer calls a method of seven arguments. It calls the default method, which keeps every start, and it raises no error. Add the argument, and pass it on to the concentration steps.

#### [Calls that now raise](@id migration-next-mcd-exact-fit-test-raises)

- **The positional constructor of `MinimumCovarianceDeterminant`** takes `exact_fit_test` after `exact_fit`. A call with the ten old arguments raises a `MethodError`. The keyword constructor is unchanged.

### [The fit of a subset of an MCD takes the fraction of its consistency factor](@id migration-next-mcd-fit-consistency-fraction)

The consistency factor of a `MinimumCovarianceDeterminant` reads the number of assets and a fraction of the observations: `h / n` for the raw fit, and the quantile `q` of the reweighting step. An exact fit on `k` hyperplanes has the rank `p - k`, and its distances have `p - k` degrees of freedom. So the exact fit of `KeepExactFit()` now takes the factor at the rank `p - k`, and the fit of a subset takes the fraction to compute it. A fit that is not an exact fit does not change.

#### [Calls that now raise](@id migration-next-mcd-fit-consistency-fraction-raises)

- **`PortfolioOptimisers.mcd_fit(ce, smp, idx, c, rho, ...)`** raises a `MethodError`. The fraction `a` of the factor `c` comes after `c`: `mcd_fit(ce, smp, idx, c, a, rho, exact, raw)`. Pass `h / n` with the factor of the raw fit, and `1` with a factor of one.

#### [A call that now gives another fit](@id migration-next-mcd-fit-consistency-fraction-moves)

- **`PortfolioOptimisers.mcd_fit(ce, smp, idx, c, rho, nothing)`** and **`PortfolioOptimisers.mcd_fit(ce, smp, idx, c, rho, nothing, nothing)`**, with a number `rho` and no rule, do not raise. Each reads `rho` as the fraction `a`, and `nothing` as the intensity, so it fits with no shrinkage. Add the fraction: `mcd_fit(ce, smp, idx, c, a, rho, nothing)` and `mcd_fit(ce, smp, idx, c, a, rho, nothing, nothing)`.

### [The fit of an MCD reads an exact fit as its search does](@id migration-next-mcd-fit-in-search-coordinates)

The search of `MinimumCovarianceDeterminant` reads the standardised data. The fit of the subset read the data in their own units, so the two could disagree on whether a subset lies on a hyperplane. Now the fit reads the subset in the coordinates of the search, and takes its location and its scatter to the units of the data.

- **An asset that is constant on most days** gets the raw fit under `DropExactFit()`, the default, where it got a variance of about `1e-34`. The mean of many equal values can differ from the value in the last bit, and that rounding passed as a variance. The same holds for one variable and for the M-step of `BisquareReweighting`. With `KeepExactFit()`, the fit returns the exact fit with its hyperplane.
- **A `FastMCD` search whose subset was regular in the coordinates of the search and singular in the units of the data** returns a fit, where it raised a `SingularFitError`.
- **Every other fit** moves in the last bits. On SP500 windows, ticked returns and normal data, the subset and the outlier flags of each fit stay the same.

#### [Calls that now raise](@id migration-next-mcd-fit-in-search-coordinates-raises)

- **`MinimumCovarianceDeterminantSample(X, Z, tgt, intensity, centre)`** raises a `MethodError`. The sample has three new fields: `Y`, the data of the fit in the coordinates of the search, `loc`, the origin of these coordinates, and `scl`, the matrix that takes them to the units of the data. Build a sample with `PortfolioOptimisers.mcd_sample`, or pass the eight fields `(X, Z, Y, tgt, intensity, centre, loc, scl)`.

## From v0.62.1 to v0.63.0

### [No returns data is `nothing`](@id migration-next-empty-returns-nothing)

A solve on a precomputed prior holds no returns data. It held a `ReturnsResult()` whose every field is `nothing`, and now it holds `nothing`.

- **The resolved constraint block of a solve on a precomputed prior**, the constraints that the solve resolves against its prior and its rows, holds `rd = nothing`, for example in `res.jr.jor.cbr.rd` of `optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr)))`. Code that read a field of it, as `cbr.rd.X`, read `nothing` there. Test `isnothing(cbr.rd)` instead.
- **`optimise(opt)` of an optimiser whose prior is a result** solves with `nothing` as its returns data. It is the one form of a solve with no returns data.
- **The keyword `rd` of `factor_risk_contribution`, of `plot_factor_risk_contribution` and of the four plots of a factor attribution** defaults to `nothing`, where it defaulted to `ReturnsResult()`. A call that passes either runs.

#### [Calls that now raise](@id migration-next-empty-returns-nothing-raises)

- **`optimise(opt, nothing)` and `optimise(opt, ReturnsResult())`** raise an `IsNothingError` that names `optimise(opt)`. Before this release, `optimise(opt, ReturnsResult())` solved when the prior of `opt` was a result, and a `PreviousWeights` held its weights, while `optimise(opt, nothing)` raised a `MethodError`. A finite allocator, such as `DiscreteAllocation`, gets a text that names `FiniteAllocationInput` instead. Drop the second argument: `optimise(opt)` solves on the prior result, or on the state that `partial_fit!` folded, and `optimise(pw)` holds the weights of a `PreviousWeights`. A `ReturnsResult` that holds some of its fields, such as the factor returns alone, still passes.
- **`prior(pe, nothing)`, and `ucs`, `mu_ucs` and `sigma_ucs` of an estimator with `nothing` as the returns data,** raise an `IsNothingError` that says the fit needs returns data. They raised a `MethodError` before.
- **A `Blend` that runs with no returns data**, as the inner optimiser of a meta head or as a fallback of `optimise(opt)` on a prior result, raises an `IsNothingError` that names the returns matrix. It raised a `MethodError` before. `EqualWeighted`, `RandomWeighted`, `BestConstantRebalancedPortfolio` and `OnlinePortfolioSelection` raise an `IsNothingError` there as before, with a text that names the head.

#### [The refusal of a distance reader counts its columns](@id migration-next-empty-returns-nothing-refusal)

- **`DistanceReaderRefusalError` holds a third field, `N`**, the number of columns of the matrix that the distance reader read. A fit on a precomputed prior reads the width of the mask that drops the refused assets from it, because such a fit holds no returns data. Code that raises the error itself passes `N` as the third argument: `DistanceReaderRefusalError(msg, idx, size(D, 2))`.

## From v0.63.1 to v0.63.2

### [A target equal to the sample mean gives the sample mean](@id migration-next-shrunk-mean-at-a-target-equal-to-the-mean)

Before, `ShrunkExpectedReturns` with `JamesStein` raised a `DomainError` when the target was equal to the sample mean, as at one asset under `GrandMean` or `VolatilityWeighted`, or when every asset had the same mean under `GrandMean`. A constant series whose column means are exact has an exactly zero covariance. At one asset, or when every asset had the same mean, it raised the same `DomainError` under `JamesStein`. It raised a `SingularException` under `BayesStein` and under the `VolatilityWeighted` target. `SteinShrinkage` with `BodnarOkhrinParolya` raised a `DomainError` when the part of the return forecast that the factors span was equal to the factor mean.

Now each of these calls returns the sample mean, or the weight one for `SteinShrinkage`. Every intensity gives the sample mean when the target is equal to it, and the intensity of an exactly zero covariance is zero. `JamesStein` still raises a `DomainError` when the target is equal to the sample mean and its `intensity` lets the intensity grow without a bound: `intensity = nothing` when the trace of the covariance is not twice its largest eigenvalue, and `NonNegativeIntensity` when the trace is more than twice that eigenvalue. The estimate has no limit there. The default `UnitIntervalIntensity` never raises there. A constant series whose column mean rounds, as it can for `0.03`, has a covariance that is not exactly zero, so it raises as before.

`GrandMean` and `VolatilityWeighted` now return the common value when every sample mean is equal, as at one asset or for identical columns. A rounded sum can miss that value by a unit in the last place, so such a sample can move by that unit. There, `intensity = nothing` returned a very large value on some samples in place of its `DomainError`. `BodnarOkhrinParolya` returned a finite value in place of its `DomainError`, with `VolatilityWeighted` at one asset and with `GrandMean` for several equal means. Both now raise.

`SteinShrinkage` with `BodnarOkhrinParolya` raised a `DomainError` when the spanned part was another multiple of the factor mean. It now returns the weight zero there, the limit of the weight from every direction, when the factor covariance has rank two or more. A factor mean that is zero in the metric of the factor covariance gets the same weight zero, where it raised before. A gap that rounded below zero gave the weight one, and now gives zero.

With `BodnarOkhrinParolya`, at a factor covariance of rank one, the spanned part and the factor mean lie on one line through the origin in the metric of the factor covariance, so the rule raises a `DomainError` that asks for rank two or more, and `CrossSectionalFactorPrior` returns the `NaN` estimate with that cause. Before, it returned a value that the rounding of the gap decided. At rank zero, as of a panel of zero returns, every spanned part is zero in the metric of the factor covariance. The rule now raises the same rank cause there, and `CrossSectionalFactorPrior` returns the `NaN` estimate with that cause, where it raised a `DomainError`. At rank one or more, a spanned part of zero still raises.

`SteinShrinkage` with `JamesStein` raised an `ArgumentError` at a factor covariance of rank zero, as of a panel of zero returns, when the spanned part differed from the factor mean. It now keeps the factor mean there, as at every rank of two or less. `ShrunkExpectedReturns` with `BodnarOkhrinParolya`, and the weights of `SteinShrinkage` with `BodnarOkhrinParolya` and of `PrecisionBlend`, returned a `Float64` value for a `Float32` sample with no observation weights. They now return a `Float32` value.

A call that caught the `DomainError` of a one-asset sample to drop the asset now gets the sample mean of that asset.

## From v0.63.2 to v0.64.0

### [The big-M rows of a variable scale wait for the last row](@id migration-next-big-m-rows-after-the-last-row)

Before, the first gate of a mixed-integer `MaximumRatio`, `RiskBudgeting` or `FactorRiskContribution` with no `ss` computed the ceiling of the scale `k`, and so the big-M constant, from the rows that the model held at that point. A row written after it, such as a `LinearConstraint` that holds the bonds above 97 %, did not reach the ceiling. When that row held every book at a small excess return, the gate rows cut every book, and the solver reported the model infeasible. A stated `ss` solved the same model.

Now the model writes each row that reads the big-M constant after its last row, and the ceiling of a ratio in its return form reads the least and the largest excess return of the linear rows. When the least is positive, the ceiling is the scale of the book of the least excess return, which holds for every book. A least excess return that is positive but at or below `rtol` times the largest counts as zero, with a warning, because the ceiling that it gives would be too large for a solver. `rtol` is a new field of `MaximumRatio`. Its default, `nothing`, reads `1e-6` in the element type of the returns of the prior, and it is also the margin of an exact ceiling, in the return and in the risk form. Otherwise the ceiling is at least ten times the scale of the book of the largest excess return, and the solve checks it: when a book that the ceiling cuts can have a lower objective, the risk plus the penalties of the objective, than the solve, the certificate of the ceiling fails.

The certificate reads the book that the result reports, after the action on a gate leak. When no floor bounds a cut book, because the least objective of the relaxation of the rows is not positive, as a reward can make it, or no solver solved that relaxation, the ceiling is unchecked: the solve warns once and writes the reason into `res[:scale_ceiling]`.

The new field `kceil` of `JuMPOptimiser` names the action. `nothing`, the default, keeps the book and warns with the factor by which to raise `ss`. `RefuseScaleCeiling` fails the solve, and `RaiseScaleCeiling` builds and solves the model again with the ceiling times that factor, until the certificate holds or its count `maxiter` runs out. When a solve at a larger ceiling fails, `RaiseScaleCeiling` keeps the book of the solve before it, which meets every row, and warns.

The risk form reads its ceiling from the least risk of the rows, which holds for every book. A risk budget keeps the estimate that it read before. A stated `ss` does not change its value, and a model with no binary does not compute the ceiling. Under a variable `k`, the rows of a stated `ss` wait for the last row too, so the rows register the shared constant in the order of their calls, as before: a gate of a custom constraint or of a later block that states its own `ss` does not set the constant of the gates of the head before it.

`JuMPOptimiser` gains the field `leak`, an action on a gate leak: a binary of a solved model that its gate does not follow. `nothing`, the default, keeps the solve as it is. `PolishGateLeak`, `RefuseGateLeak` and `ResolveGateLeak` fix the binaries and solve again, refuse the solve, or solve it again with solvers of a tighter integrality tolerance. The check reads every binary that the library declares: the gates, the sign bits of the exact decomposition and the binaries of a mixed-integer value at risk or drawdown at risk. It scales the distance of each gate from its rounded binary by the largest coefficient of a row that reads the gate, such as the weight bound, the bound of a trade or the big-M constant. The tolerance `tol` of each action is then the largest term that a row may let leak, in the units of the reported weights, for every kind of gate, and the entry `res[:gate_leak]` holds that term under `:leak`.

The changes that a call can meet:

- **The positional constructor of `MaximumRatio` takes a fourth argument `rtol`**, the relative tolerance of the ceiling of `k`. The order is `MaximumRatio(rf, ohf, kmin, rtol)`. Add `nothing` to a positional call of three arguments. A keyword call does not change.
- **The positional constructor of `JuMPOptimiser` takes `leak` and `kceil` before `cache`.** The order is `JuMPOptimiser(pe, slv, cbe, bgt, fees, ret, sca, sc, so, strict, leak, kceil, cache)`, so a positional call takes thirteen arguments. Put `nothing, nothing` before `cache` in a positional call of eleven arguments. A keyword call does not change.
- A ratio with a binary and no `ss` can give a better book, or a book where it failed before. `model[:k_ceil]` can hold another number.
- **The public verbs `declare_mip_gate!` and `set_concentration_rows!` take `ss::Option{<:Number}`**, where they took `Option{<:Num_SCeil}`, a number, `nothing` or the inputs of the ceiling. A call that passes a `ScaleCeiling` raises a `MethodError`; pass `nothing`, which reads the ceiling of the head. A custom form of `AbstractConcentrationAlgorithm`, and a `CustomJuMPConstraint` that calls `declare_mip_gate!`, get `nothing` in `ss` where they got the inputs of the ceiling.
- **`declare_mip_gate!` takes a last argument `s`**, the largest coefficient of the rows of the caller on the gate, which scales the check of a gate leak. A custom constraint or a custom form of `AbstractConcentrationAlgorithm` that calls it with seven arguments raises a `MethodError`; pass the coefficient of its gated row, for example `u` for the row `y[i] <= u * g[i]`.
- `AssetMIPSpace` and `effective_k` are now public, for the rows of a custom constraint under a variable `k`. `declare_mip_gate!` and `mip_key` were public already.
- **The default `ss` of a gated ratio costs more.** With a binary and no `ss`, a ratio now solves the relaxations of its rows before its gates: two linear programmes for the range of the excess return, and, when that range gives no bound, one or two more programmes for the floor of the certificate. A gated ratio of 7 assets took 130 ms and 9.2 MB in place of 28 ms and 1.8 MB, where `main` reported it infeasible. A stated `ss` skips them, so a backtest of many windows can state one.

## From v0.64.0 to v0.64.1

### [Each block reads its own big-M constant](@id migration-next-big-m-constant-of-each-block)

Before, every block of a model and every gate of a custom constraint shared one big-M constant, under the key `:ss`. The first call that registered it set the constant of every call. A later block of `blocks`, or a `CustomJuMPConstraint` that calls `declare_mip_gate!` with an `AssetMIPSpace` of its own prefix, dropped the `ss` that it stated and read the constant of the head. With `ss = nothing`, every block read a constant sized from the weight bounds of one block alone: the first that registered it, the head when the head has a MIP feature.

Now each call reads the constant of its own prefix. A later block registers it under `blk_i_ss`, and a custom gate under `AssetMIPSpace(:pick_)` under `pick_ss`. Every block bounds the same weights. So with `ss = nothing`, the constant of each block, the head included, reads the largest lower bound and the smallest upper bound of each weight over the blocks. A model of one block and no custom gate builds the same rows as before.

The changes that a call can meet:

- **A stated `ss` of a later block or of a custom gate holds.** Under a variable `k`, as in a `MaximumRatio` or a `RiskBudgeting`, the rows of a gate keep `k` at or below the constant. A small `ss` that was dropped before can now cut the book or make the solve fail. State a larger number, or `nothing`.
- **The default constant of each block reads the bounds of every block.** With bounds of `±0.5` on the head and `±1.0` on a later block, both blocks read `0.5`. Before, the later block read the `0.5` of the head too. With `±1.0` on the head and `±0.5` on the later block, both read `0.5` as well. Before, both read the `1.0` of the head. So the constant of a block, the head included, is smaller when another block has tighter bounds. Under a variable `k`, the constant is the ceiling of `k` times the largest bound, when that bound is above one, so it moves only then. The books that meet the rows do not change. The relaxation is tighter, so a solve that stops at a gap can return another book.
- `model[:ss]` holds the constant of the head, and that of the bits of the weights, which the first block that declares them registers. Read `model[:blk_2_ss]`, for example, for the constant of the rows of the second block.

## From v0.64.4 to v0.65.0

### [Six estimators take a field for a fixed factor](@id migration-next-tunable-thresholds)

Before, a fixed factor set the ceiling of the scale ``k``, the default big-M constant, the ridges of the Mahalanobis regime target and the repair of an exponentially weighted covariance after a holiday. Now a field holds each factor, and its default is the old value, so a keyword call gives the same result as before.

A positional call of these constructors takes one more argument, or three for `MahalanobisTarget`. Pass the defaults in their place:

- `ExpWeightedCovariance(decay, min_obs, centring, holiday, cache)`: pass `nothing` as `holiday`.
- `RegimeAdjustedExpWeightedCovariance` takes `holiday` after `debias` and before `cache`: pass `nothing`.
- `MahalanobisTarget(recursion, indefinite, tries, step)`: pass `ScoreIndefiniteBlock(), 3, 10` after `recursion`.
- `RidgeCholeskySquareRoot(ridge, tries, step)`: pass `10`.
- `MaximumRatio(rf, ohf, kmin, rtol, kest)`: pass `ScaleCeilingEstimate()`.
- `RiskBudgeting(opt, r, rba, wi, kmin, kest, fb)`: pass `RiskBudgetingScaleEstimate()` before `fb`.

The entry `:k_cert` of the JuMP model of a ratio in its return form holds the pair of the floor of the certificate and its margin, the field `rtol` of the `MaximumRatio`, where it held the floor alone. Read the floor as `model[:k_cert][1]`.

## From v0.65.0 to v0.66.0

### [A count rounds by a rounding field](@id migration-next-rounding-mode-of-a-count)

Before, each reader that turned a fraction, a quantile or a real number into a count rounded by a fixed rule. The tails of a `RankRule` rounded to the nearest count, and an exact half rounded up. Every other reader rounded the product or the real number with `round`, which sends an exact half to the even count: a fraction of a set, a quantile of hops, the default delay of the Gerber IQ decay, the default warm-up counts of the exponentially weighted estimators, the power ``N^{p}`` of `PowerSubsetSize` and the bin count of `FreedmanDiaconis`, `Scott` and `HacineGharbiRavier`. A product that lands just below a half, such as `0.575 * 100 = 57.49999999999999`, rounded down.

Now each of these readers takes a `rounding` field, a `RoundingMode`, with the default `RoundNearestTiesUp`, so every count of the library rounds by one rule. The default gives the same counts as before, except at an exact half, which now rounds up: `FractionOf(0.5)` of 5 assets gives 3 and not 2, and `PowerSubsetSize(; p = 0.6609640474436812)` on 4 assets, where `4^p` is `2.5`, gives 3 and not 2. `RoundDown` gives the floor, `RoundUp` the ceiling, and `RoundNearest` sends an exact half to the even count. A fraction of a set rounds exactly in every mode, so the product `0.575 * 100 = 57.49999999999999` does not hide a half.

| Type | What `rounding` rounds |
| --- | --- |
| `ActiveAssetsUncertaintyAlgorithm` | the `FractionOf` of `active`, to a count of assets or of long and short pairs |
| `HopCount` | the quantile of the hop separations of a `FractionOf` budget |
| `MultipleRandomised` | a `FractionOf` in `subset_size` or `window_size` |
| `SubsetResampling` | a `FractionOf` in `subset_size` |
| `PowerSubsetSize` | the power ``N^{p}`` |
| `SampleShapeGerberIQDelay` | the default delay ``T - T/N`` of `ExpGerberIQDecay` |
| `FreedmanDiaconis`, `Scott`, `HacineGharbiRavier` | the bin count of a pair |
| `RankRule` | a `FractionOf` in `best` or `worst` |

`PowerSubsetSize` gains a `rounding` field, a keyword and the second argument of its positional constructor, `PowerSubsetSize(p, rounding)`. A struct that rounds owns its mode, so the `rounding` of `SubsetResampling` or `MultipleRandomised` rounds only its own values and does not reach a `PowerSubsetSize` in `subset_size`. To round the power down, write `SubsetResampling(; subset_size = PowerSubsetSize(; rounding = RoundDown))`. `Knuth` rounds its bin count to the nearest whole number, because its quotient of the range and the width is a whole number up to the last bit.

`ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` take `rounding` as the last argument of the positional constructor and as a keyword, with the default `RoundNearestTiesUp`. It is not a field. `min_obs` and `regime_min_obs` default to `nothing`, and the constructor turns `nothing` into the warm-up: the half-life of the decay, or half of it, rounded by `rounding`. The resolved count is the field, so `ExpWeightedVariance().min_obs` is still `40`. A stated count does not read `rounding`.

The changes that a call can meet:

- **A positional constructor takes one more argument.** `ActiveAssetsUncertaintyAlgorithm(active)` is now `ActiveAssetsUncertaintyAlgorithm(active, rounding)`, `RankRule(best, worst, action)` is now `RankRule(best, worst, action, rounding)`, and `PowerSubsetSize(p)` is now `PowerSubsetSize(p, rounding)`. The positional `MultipleRandomised` and `SubsetResampling` take `rounding` after `seed`. The keyword constructors take `rounding` with its default, so a keyword call does not change. `HopCount(n)` keeps its form, and takes `rounding` as an optional second argument.
- **A custom Gerber IQ estimator is a callable struct, and the three verbs are private.** The three families follow the rule of every slot that takes an estimator or a function: the library calls the instance. `gerber_iq_eps`, `gerber_iq_gamma` and `gerber_iq_scaling` are no longer public, and the library does not dispatch a custom type through them. A v0.64 estimator that added a method of a verb now raises a `MethodError`. The three fallbacks that raised an `ArgumentError` for a subtype with no method are gone too. Before, a method of the verb:

  ```julia
  struct HalfDelay <: GerberIQEpsilonEstimator end
  PortfolioOptimisers.gerber_iq_eps(::HalfDelay, X::AbstractMatrix) = size(X, 1) ÷ 2

  struct TenPeriodRate <: GerberIQGammaEstimator end
  PortfolioOptimisers.gerber_iq_gamma(::TenPeriodRate, X::AbstractMatrix) = log(2) / 10

  struct MaxVolatilityScaler <: GerberIQScalerEstimator end
  function PortfolioOptimisers.gerber_iq_scaling(::MaxVolatilityScaler, sdi::Number, sdj::Number)
      return max(sdi, sdj), max(sdi, sdj)
  end
  ```

  After, a callable struct:

  ```julia
  struct HalfDelay <: GerberIQEpsilonEstimator end
  (::HalfDelay)(X) = size(X, 1) ÷ 2

  struct TenPeriodRate <: GerberIQGammaEstimator end
  (::TenPeriodRate)(X) = log(2) / 10

  struct MaxVolatilityScaler <: GerberIQScalerEstimator end
  (::MaxVolatilityScaler)(sdi, sdj) = (max(sdi, sdj), max(sdi, sdj))
  ```

  A delay estimator owns its mode, as `SampleShapeGerberIQDelay` does.
- **The default delay and rate of `ExpGerberIQDecay` are callable structs, and its fields no longer take `nothing`.** The default `e` is `SampleShapeGerberIQDelay()`, which owns a `rounding` field, and the default `y` is `AssetHalfLifeGerberIQRate()`. They compute what the `nothing` defaults computed: the delay `round(Int, T - T / N, RoundNearestTiesUp)` and the rate `log(2) / N`. A stated number, a function and a callable struct keep working. Before:

  ```julia
  ExpGerberIQDecay(; e = nothing, y = nothing)
  ```

  After, leave the keyword out, or state the rule:

  ```julia
  ExpGerberIQDecay()
  ExpGerberIQDecay(; e = SampleShapeGerberIQDelay(), y = AssetHalfLifeGerberIQRate())
  ```

  `ExpGerberIQDecay(; e = nothing)` raises a `TypeError`. The positional constructor keeps its two arguments, `ExpGerberIQDecay(e, y)`, and the decay has no `rounding` field. To round the default delay down, give the mode to the rule: `ExpGerberIQDecay(; e = SampleShapeGerberIQDelay(; rounding = RoundDown))`.
- **A Gerber IQ decay of your own implements `regenerate_decay`.** Before, a subtype of `GerberIQDecayEstimator` with no method of `regenerate_decay` got an `ExpGerberIQDecay` with the default delay and rate in its place, so the statistic did not call its functor. Now it raises a `MethodError`, as the interface of `GerberIQDecayEstimator` states. A subtype whose parameters are numbers returns itself:

  ```julia
  PortfolioOptimisers.regenerate_decay(decay::MyDecay, ::AbstractMatrix) = decay
  ```

- **A `SubsetSizeEstimator` and a `WindowSizeEstimator` keep the call `(s)(rd)` and `(w)(rd)`.** The `rounding` of the owner does not reach them. A subtype that rounds owns its mode, as `PowerSubsetSize` does.
- **A `BinWidthBins` rule can state its mode.** `calc_num_bins` rounds the quotient of the range and the width by `bin_rounding(bins)`, whose fallback is `RoundNearestTiesUp`. A rule of your own with a `rounding` field adds `bin_rounding(bins::MyWidth) = bins.rounding`. `FreedmanDiaconis()`, `Scott()` and `HacineGharbiRavier()` keep their form, and a positional call takes the mode: `Scott(RoundDown)`.
- **The positional warm-up estimators take `nothing`.** `ExpWeightedVariance(decay, nothing, centring, cache)` takes the default warm-up, where it raised before. A positional call that states the count does not change.
- **A printed estimator shows the field.** The REPL form of each type in the table has one more line, `rounding`. A printed `ExpGerberIQDecay` shows its two rules in place of `nothing`.

## From v0.66.0 to v0.67.0

### [A custom action on a gate leak takes and returns the name of a solver](@id migration-next-gate-leak-action-solver)

Before, the library called `PortfolioOptimisers.take_gate_leak_action!(model, leak, slv, trials, found)`, and the method returned `(retcode, solved)`. Now the library calls `PortfolioOptimisers.take_gate_leak_action!(model, leak, slv, trials, found, solver)`, where `solver` is the `name` of the solver that solved `model`. The method returns `(retcode, solved, solved_by)`, where `solved_by` is the `name` of the solver that solved `solved`. The certificate of the ceiling of ``k`` reads `solved`, and its entry `:scale_ceiling` names `solved_by`. A method with five arguments gets no call, so a solve with a leak raises a `MethodError`.

Add the argument to the method of your action, and return the third value. An action that solves no model again returns `solver`. To solve a model again, call `PortfolioOptimisers.solve_with_any!(model, slv)`. It returns the `name` of the solver that solved, or `nothing`, and the record of each solver that failed. Write the entry `:gate_leak` with `PortfolioOptimisers.gate_leak_entry(found, action, solver, resolver, retrials)`. Both names are now `public`.

```julia
function PortfolioOptimisers.take_gate_leak_action!(model::JuMP.Model, leak::MyAction, slv,
                                                    trials, found::Tuple, solver)
    resolver, retrials = PortfolioOptimisers.solve_with_any!(model, slv)
    trials[:gate_leak] = PortfolioOptimisers.gate_leak_entry(found, :my_action, solver,
                                                             resolver, retrials)
    retcode = isnothing(resolver) ? OptimisationFailure(; res = trials) :
              OptimisationSuccess(; res = trials)
    return retcode, model, resolver
end
```

The entry `:gate_leak` of `res` holds three new keys. `:solver` is the solver of the first solve. `:resolver` is the solver of the polish or of the re-solve, or `nothing`. `:retrials` holds the solvers that failed in that second loop, in the form of the failures of the first loop, or `nothing` under `RefuseGateLeak`. When a re-solve leaks again, the entry names the leak of the second solve, and `:resolver` names its solver. The entry `:scale_ceiling` holds the new key `:solver`, the solver of the model that the certificate read.

### [Absent data and absent errors are `nothing`](@id migration-next-no-data-is-nothing)

**An `AttributionErrorsResult` always holds standard errors.** Before, `AttributionErrorsResult()` built the value with `nothing` in each field, and a realised attribution that was not asked for its standard errors held it. Now `sys` and `factor` have no default and take a number and a vector, and `family` stays optional. `AttributionErrorsResult()` raises an `UndefKeywordError`, and `nothing` in `sys` or `factor` raises an `ArgumentError`, or a `TypeError` through the keywords. A method of `attribution_leverage_errors` for a rule of your own gets and returns a value with errors, as before, so it changes only if it built the empty value. The fields `mu_se` of a `FactorAttributionResult` with no standard errors are `nothing`, as before.

**`nothing` in the slot after the solver of `factory` fits an uncertainty set.** The slot after the solver of `factory(r, pr, slv, x)` of an `UncertaintySetVariance` and of an `ArithmeticReturn` takes a set, or the returns data that the estimator of the set fits on. Before, `nothing` there meant "no set", so an estimator of a set stayed an estimator, and the functor of the measure gave the nominal variance. Now `nothing` is the returns data of a call that holds none, as a `JuMP` head passes it. An estimator that reads the prior result fits on `pr`, and an estimator with a `pe` of its own refuses the call with an `IsNothingError`. A call with no fourth argument, `factory(r, pr, slv)`, keeps the measure as it was, so drop a `nothing` that you passed there to keep the old answer.

When weights follow the `nothing`, as in `factory(tr, pr, slv, nothing, w)` on a `RiskTrackingError`, pass the set of the tracked measure in that slot, `factory(tr, pr, slv, tr.r.ucs, w)`. In the example, the first call keeps the estimator, as `factory(r, pr, slv, nothing)` did before. The second call now fits the set on `pr`.

```julia
r = UncertaintySetVariance(; ucs = DeltaUncertaintySet(; pe = nothing))
factory(r, pr, slv)
factory(r, pr, slv, nothing)
```

## From v0.67.0 to v0.67.1

### [A positive offset moves the dates of a walk forward](@id migration-next-date-walk-forward-offset)

A positive `period_offset` of a [`DateWalkForward`](@ref) or an [`OnlineDateWalkForward`](@ref) did not move the dates by the offset when the `adjuster` was the default `identity`. With a `period` and an offset in weeks or days, the dates were the dates with no offset. With a `period` or an offset in months or years, some dates were a few days away from them. Now each date moves by the offset, as the docstring states, and as a negative offset did before.

```julia
DateWalkForward(2, 1; period = Dates.Day(3), period_offset = Dates.Day(2))
```

For data that hold each day from 2024-01-01 to 2024-01-20, the first dates change:

| Before | Now |
| --- | --- |
| 2024-01-01 | 2024-01-03 |
| 2024-01-04 | 2024-01-06 |
| 2024-01-07 | 2024-01-09 |

The folds of a backtest with a positive offset move. To keep the earlier folds under the default `adjuster`, remove the `period_offset`. This gives the same folds when the `period` and the offset are in weeks or days. Under an `adjuster` that moves each date to the last day of its month, the folds stay with a `period` of `Dates.Month(1)`. Another `adjuster` can gain or lose a date at the start or at the end of the data. The folds can all move when the `period` skips an anchor, as `Dates.Month(3)` does, because the schedule now steps from the first timestamp.

A negative offset in months or years keeps each date that it moves into the data. Before, a schedule that ends near the end of a month could lose its last dates. For example, `Dates.Month(-1)` moves 2024-03-31 to 2024-02-29, and data that end on 2024-02-29 could lose that date.

A positive offset calls the `adjuster` two times: with the schedule from the first timestamp, and with the same schedule after the dates before it. An `adjuster` that maps each date by itself needs no change.

## From v0.67.2 to v0.67.3

### [BodnarOkhrinParolya at a target of zero and at equal means](@id migration-next-bodnar-okhrin-parolya-exact-cases)

Before, `ShrunkExpectedReturns` with `BodnarOkhrinParolya` raised a `DomainError` when the target was exactly zero, as for a `GrandMean` over sample means that sum to zero. It now returns the estimate that minimises the quadratic loss of the estimator there. `SteinShrinkage` with `BodnarOkhrinParolya` raised the same error when the part of the return forecast that the factors span was zero. It now returns the weight that minimises the same loss over `[0, 1]`. So a `CrossSectionalFactorPrior` with that rule and with no `rfe` now fits.

A sample of one asset, and a sample of several assets with equal means, has no estimate under `BodnarOkhrinParolya`, and the docstring stated a `DomainError`. Before, some of those samples returned a value of rounding noise, most often with the `MeanSquaredError` target. Now, the error comes under each of the three targets when the computed means are equal. Take `BayesStein`, or `JamesStein` with its default `intensity`, for such a sample.

The means of several assets can be equal in exact arithmetic and differ in the last digits, because each sum rounds in the type of the data. Before, such a sample raised the error on some draws and returned a value of noise on the others. Now, it returns the exact estimate for the computed means, which is very large. When you need the error there, pass the data in a wider type: `Float64` in place of `Float32`, or `BigFloat` in place of `Float64`.

Before, a sample mean with an entry that is not finite could raise an `ArgumentError` under `GrandMean` and `VolatilityWeighted` when the covariance was finite. Now, `ShrunkExpectedReturns` gives `NaN` at every asset there, as it does for a covariance with such an entry.

Every other estimate of `BodnarOkhrinParolya` moves in the last bits, and is nearer to the exact value.

#### The count of a prior result has the type of its moments

Before, the number of observations of a prior result with no observation weights was an `Int`. It now has the type of the moments: a `Float32` for `Float32` moments, and a `Float64` for `Float64` moments. `effective_observation_count` of a `PriorExpectedReturns` thus gives `60.0` where it gave `60`. A rule that reads the count of a `Float32` prior, such as `RateRadius` or `DualNormRadius`, now computes in `Float32`, and its result moves by less than `1e-7` of its value. A result over a `Float64` prior does not move.

## From v0.67.3 to v0.67.4

### [The bounds of a split hold the weights of its halves](@id migration-next-split-weight-bounds)

**A weight floor no longer moves the rest of the portfolio into one asset.** `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` split a part of the assets into two halves, and they apply the weight bounds at each split. When a floor took the whole weight of a part, a rounding error of the other half grew to a weight of order one. The weight finaliser then put the rest of the portfolio in one asset, and the return code was an `OptimisationSuccess`. With a floor of 0.45 on one of eight assets, one other asset could get the remaining 0.55. The rounding error now stays a rounding error, and the rest goes to the assets by their risks.

A bound that forces a short position had a related defect. When the bounds gave a part a weight of zero or less, the split read its bounds in the wrong order or did not read them. The two halves now hold their bounds there too.

A negative risk had the same defect. The risk of an asset can be negative, for example the conditional value at risk of an asset with a high mean return. When the bounds also permit a short position, a part can then get a negative weight. The split read the bounds of such a part in the wrong order, also when no bound binds.

The weights of these two optimisers move in three cases: a lower bound above zero binds, a bound that forces a short position binds, or a part has a negative weight. Under other bounds that bind, they move by a rounding error. In each other case, they do not change.

### [An asset of zero risk gets a weight](@id migration-next-zero-risk-split)

**A risk of exactly zero gives finite weights.** `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` and `InverseVolatility` divide by the risk of an asset. Before, a risk of zero gave `NaN` weights and an `OptimisationFailure`, so the fallback `fb` replaced the result. `SchurComplementHierarchicalRiskParity` at a `gamma` above zero raised a `SingularException`. Now the weights take the limit of the rule. The assets of zero risk in a group share it equally, and the other assets of the group get zero. Two halves of zero risk get one half each. This share does not depend on how many assets of zero risk each half holds.

The case occurs for a constant asset in `InverseVolatility`, and for an asset that never falls below the target of a `LowOrderMoment`. The default clustering of the hierarchical optimisers drops a constant asset. A `FixedSeriationResult` or a clustering over a `GerberCovariance` keeps it, and the case then occurs there too.

**A whole portfolio can go to one constant asset.** To hold less of it, set the upper bounds `wb`, or remove the asset from the returns data. `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` apply the bounds at each split, so the rest stays in the smallest part of the seriation order that holds the asset, up to the bounds of that part. `InverseVolatility` and `HierarchicalEqualRiskContribution` apply the bounds after the split, when the weight of every other asset can be exactly zero. In this version the default weight finaliser then shares the rest equally between these assets, whatever their risks. A later version corrects it: the finaliser shares the rest by the inverse risks. A window that used the fallback before can now give the weights of the optimiser itself.

## From v0.67.4 to v0.67.5

### [The lines of `plot_histogram` and `plot_drawdowns`](@id migration-next-histogram-figure)

**The tail Gini line of `plot_histogram` reads `alpha`.** Before, the line was the tail Gini at 0.05, whatever `alpha` the call gave, and its label named the `alpha` of the call. The line moves at each other `alpha`.

**`plot_histogram` raises a `DomainError` at an `alpha` of 1e-4 or less with the default `alpha_i`.** The tail Gini integrates the conditional value at risk from the inner level `alpha_i` to `alpha`, and it needs `0 < alpha_i < alpha`. `OrderedWeightsArrayTailGini` refuses the same pair. The figure now takes `alpha_i` and `a_sim`, so give a lower inner level, for example `plot_histogram(w, X; alpha = 1e-4, alpha_i = 1e-6)`.

**More of `plot_histogram` reads `rw`.** The bins, the mean, the standard deviation and the fitted Normal law read the observation weights now. Before, only the mean absolute deviation and the four values at risk did.

**Four more lines of `plot_drawdowns` read `rw`.** The drawdown at risk and its conditional, entropic and relativistic forms (DaR, CDaR, EDaR and RLDaR) read the observation weights now, so these lines move when you give `rw`. Before, only the average drawdown and the Ulcer index did.

**`plot_histogram` raises an `ArgumentError` for a plain `StatsBase.Weights`.** The standard deviation line takes the bias correction of the type of the weights, as `SimpleVariance` does, and this type has none. `StatsBase.eweights` gives this type too. Wrap such weights in a type that has a correction:

```julia
plot_histogram(ret; rw = aweights(collect(eweights(length(ret), 0.05))))
```

A `DynamicAbstractWeights` rule of your own has no vector to wrap. Its `get_observation_weights` method must return `aweights` itself, in place of the `eweights` that the docstring of `DynamicAbstractWeights` shows.

## From v0.67.5 to v0.67.6

### [The raw covariance of an exact fit of the MCD](@id migration-next-exact-fit-raw-factor)

This change affects `MinimumCovarianceDeterminant` with `exact_fit = KeepExactFit()` alone. The default, `DropExactFit()`, keeps its values.

The raw fit of an exact fit reads the `h` observations of its subset. They are a share `h / m` of the `m` observations on the hyperplanes, because no observation off the hyperplanes enters the subset. The consistency factor of the raw covariance now reads `h / m`. Before, it read `h / n`, the share of every observation, and the covariance was too large.

- **The raw covariance**, of a fit with `rw = nothing` or `rw = BisquareReweighting()`, is smaller. The change grows with the number of observations off the hyperplanes. With 4 assets and 100 observations, of which 70 lie on a hyperplane, the covariance falls by 31 %. With 20 assets and 250 observations, of which 230 lie on it, it falls by 2.6 %. The squared distances rise by the inverse factor, so the fit can flag more outliers.
- **The covariance after `MinimumCovarianceDeterminantReweighting`**, the default step, keeps its own factor. It can move, because the raw distances choose the observations that the step keeps.
- **A fit with every observation on the hyperplanes** keeps its values, because `m` is then `n`.

## From v0.67.6 to v0.68.0

### [The HAC lags of the regime-adjusted estimators](@id migration-next-hac-state)

This section applies to `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` with `hac_lags` set. With `hac_lags = nothing`, the default, no result changes.

**The regime multiplier does not read the lags.** Before, the regime statistic divided a return of one period by a variance of many periods. It thus read an autocorrelation as a regime, and the multiplier removed the effect of the lags from the report. On returns with an autocorrelation of 0.3 and five lags, the true ratio of the two variances is 1.653, and the report gave 1.04. It now gives 1.61. The multiplier is the same with and without `hac_lags`.

**Each lagged product is damped.** The weight of a lagged product is now the root of the product of the weights of its two observations. The estimate is thus positive semidefinite where the assets share one history. Before, a variance could be negative on returns with a negative autocorrelation. The estimate moves, most at a short half-life.

#### Names that were removed or renamed

| Before | Write instead |
| --- | --- |
| `hac_floor = nothing` | Remove the keyword. |
| `hac_floor = PerTermHacFloor()` | Remove the keyword. The floor made the variance too large, by 16 % at two lags. |
| `hac_vol_before = VolatilityBeforeUpdate()`, the old default | `hac_vol = VolatilityBeforeUpdate()`. The default is now `hac_vol = OwnVolatility()`. |
| `hac_vol_before = VolatilityAfterUpdate()` | Remove the keyword. `OwnVolatility()` divides each deviation by its own volatility after its update. |
| `AbstractHacVolatilityTiming` | `AbstractHacVolatility` |
| `volatility_before_update(rule)` | `hac_standardised_row(rule, ce, cache, inv_sigma)`, the method that a rule of your own needs. It returns the row that the state stores and the factor of the row and of its lags. |
| `AbstractHacFloor`, `hac_floor!` | Nothing replaces them. |

For example, this call of the last release:

```julia
RegimeAdjustedExpWeightedCovariance(; cor_decay = 2^(-1 / 80), hac_lags = 5,
                                    hac_vol_before = VolatilityBeforeUpdate())
```

is now:

```julia
RegimeAdjustedExpWeightedCovariance(; cor_decay = 2^(-1 / 80), hac_lags = 5,
                                    hac_vol = VolatilityBeforeUpdate())
```

`VolatilityBeforeUpdate()` also takes the damping, so its result moves too. Under `holiday = ScaleHolidayPairs()`, the state with lags scales the pairs of an asset at each of its holidays, with no Cholesky test. The read thus shrinks more covariances.

#### Positional arguments

The positional constructors lose the arguments of the removed fields.

| Before | After |
| --- | --- |
| `RegimeAdjustedExpWeightedVariance(decay, min_obs, hac_lags, hac_floor, regime_method, …)` | `RegimeAdjustedExpWeightedVariance(decay, min_obs, hac_lags, regime_method, …)` |
| `RegimeAdjustedExpWeightedCovariance(decay, cor_decay, min_obs, hac_lags, hac_floor, hac_vol_before, cor_vol, …)` | `RegimeAdjustedExpWeightedCovariance(decay, cor_decay, min_obs, hac_lags, hac_vol, cor_vol, …)` |

The bias tables no longer read lags, so three functions that a centring or a level recursion of your own extends lose the argument `hac_lags`. The factor of the lagged products takes the decay of the damping, `damp`, and the vector `k` of the Bartlett weights in place of a function of the lag:

| Before | After |
| --- | --- |
| `regime_bias_table(method, decay, K, hac_lags, centring, debias)` | `regime_bias_table(method, decay, K, centring, debias)` |
| `mahalanobis_level_bias(method, decay, Ks, n, hac_lags, centring, debias)` | `mahalanobis_level_bias(method, decay, Ks, n, centring, debias)` |
| `mahalanobis_recursion_ratio(recursion, method, decay, Ks, n, hac_lags, start, Ksat)` | `mahalanobis_recursion_ratio(recursion, method, decay, Ks, n, start, Ksat)` |
| `centring_lag_factor(centring, decay, n, dvalid, records, w, diagonal)` | `centring_lag_factor(centring, decay, damp, n, dvalid, records, k, diagonal)` |

#### Saved states

The partial-fit state of the two estimators holds the lagged deviations in a `HacState`, in the field `hac`, in place of the field `ret_buffer`. A state that an earlier release saved does not load. Fit the estimator again.

## From v0.68.0 to v0.68.1

### [The observations on the hyperplanes of an exact fit of the MCD](@id migration-next-exact-fit-observations-on-hyperplane)

This change affects `MinimumCovarianceDeterminant` with `exact_fit = KeepExactFit()` alone, and there an exact fit alone. No call changes. The default, `DropExactFit()`, keeps its values.

An observation on the hyperplanes of the fit has a finite squared distance, and every other one has the distance `Inf`. The bound that decides it now reads the residuals of the fit and the rounding of the observation. Before, it grew with the number of observations.

- **The outlier flags and the distances** move for an observation near the hyperplanes and not on them. With 2000 observations of `Float32`, of which 1500 lie on a hyperplane, the fit read about 80 of the other 500 as on it. They are outliers now. With 2000 observations of `Float64`, only an observation less than about 2e-5 standard deviations from the hyperplanes moves.
- **The raw and the reweighted covariance** move with them, because both read which observations are on the hyperplanes.
- **`Float32` values in a `Float64` array** have a larger rounding than their type states. A few observations on the hyperplanes can then read as outliers. Compute the returns in `Float64` from the start.

## From v0.68.1 to v0.68.2

### [The variance of a constant asset is exactly zero](@id migration-next-constant-column-mean)

The mean of a constant is that constant, but the sum of the observations divided by their count can miss it in the last digit. Before, a constant asset, such as cash at a return of `0.03`, then had a variance of about `1e-35` and not zero, and a covariance of the same order with each asset. An estimator that divides by the variance, or that solves with the covariance matrix, read that noise as risk. Now the mean is the constant, and the variance and the covariances are exactly zero. This holds with observation weights, for a column with gaps, and for an incremental fit. A column that is not constant keeps its mean and its covariances bit for bit.

**These estimates now take the limit of a zero variance.** Before, they returned a value near it or raised a `SingularException`, by the rounding of the sample.

- `BayesStein`, `BodnarOkhrinParolya`, and the `VolatilityWeighted` target. The constant assets hold all of the weight of the target, in equal shares.
- The box and the sampled radius of a `NormalUncertaintySet`. The bounds of a constant asset are zero in the covariance, and it adds nothing to the radius.
- `BayesianBlackLittermanPrior` with a constant factor. The factor keeps its mean, and the views update the other factors.
- `LoGo`. The graph holds the other assets alone, and the row of the constant asset is zero.
- `RadialTailDecay`. The distances are over the other assets. A drawdown series of zeros, which raised a `SingularFitError`, is left out too.
- `GeodesicShrinkageCovariance` at an intensity below one, and at an intensity of one with a `DiagonalTarget` or a `ConstantCorrelationTarget`. The row of the constant asset is exactly zero, and `cor` gives it a `NaN` row, as the other estimators do. Before, its correlations were rounding noise of any size, such as `-0.86`, at every constant and at zero too. A clustering that reads this estimator now leaves the constant asset out.

**These calls now raise on a constant asset, where they returned a value from noise before.** An asset at a constant return of exactly zero already raised.

- A view of a Black-Litterman prior that reads constant assets or constant factors alone, such as `"cash == 0.001"`. The update raises a `SingularException`. Remove the view, because the return of a constant asset is known. A view that also reads another asset gives the same result as before.
- `LoGo` with fewer than nine assets that are not constant raises a `DimensionMismatch`.
- `DualNormRadius` over a universe where every asset is constant. The radius is exactly zero, and the slot that takes it raises a `DomainError`, because a radius must be positive. State a number for the radius there. The sampled radius of an ellipsoidal `NormalUncertaintySet` raises the same error there.

**These numbers move on a constant series.** A standardised third moment is `NaN`, where it was a value such as `-0.99`. `StandardisedValue` divides by `sqrt(eps())`, where it divided by the noise. `HacineGharbiRavier` gives one bin to a pair with a constant. `CorrelationMatch` reads a correlation of zero for a constant window. A factor attribution gives a constant factor a volatility of zero and a correlation of `NaN`.

## From v0.68.2 to v0.68.3

### [The scale of a test portfolio in the covariance forecast evaluation](@id migration-next-forecast-gross-exposure)

`covariance_forecast_evaluation`, `covariance_forecast_step` and `covariance_forecast_portfolio` divide each test portfolio `w` by its gross exposure over the active assets, `sum(abs, w)`. Before, they divided it by its net exposure, `sum(w)`.

- **A long-only portfolio and the default inverse volatility portfolio** keep their values.
- **A long-short portfolio with a positive net exposure** keeps its standardised return. Its portfolio QLIKE moves by `2 * log(net / gross)`. For example, the portfolio `[1.3, -0.3]` moves by `2 * log(1 / 1.6)`, which is `-0.94`. A comparison of two forecasts on one portfolio does not change, because the two losses move by the same number at each step at which the two forecasts have the same active assets. Do not compare the level with one that an earlier version gave.
- **A net short portfolio** has a standardised return with the sign of the portfolio. Before, the sign was the opposite.
- **A dollar-neutral portfolio** has finite values. Before, they were `NaN`, or a loss that a rounding error moved by about 74.

A portfolio that holds no active asset at a step has `NaN` for its two values of the step, as before.

## From v0.68.4 to v0.69.0

### [The algorithm of an `ElasticNet`](@id migration-next-target-regression-lasso)

**`ElasticNet` takes `alg` in place of `iters` and `tol`.** The two keywords are now the fields `max_iters` and `tol` of the algorithm, `CoordinateDescent`. Each default keeps its value, `10_000` and `1e-10`, and each fit keeps its coefficients, but for the fits that the last paragraph names.

| Before | Now |
| --- | --- |
| `ElasticNet(; iters = 1000, tol = 1e-8)` | `ElasticNet(; alg = CoordinateDescent(; max_iters = 1000, tol = 1e-8))` |
| `tgt.iters`, `tgt.tol` | `tgt.alg.max_iters`, `tgt.alg.tol` |

`KernelTrendPatternTracking` keeps its keywords `iters` and `tol`. The positional constructor of `ElasticNet` takes its arguments in the order of its fields, `theta`, `strength`, `alg`, `gap_tol`, `sdiv`, `ve`, `w` and `ic`.

**The fit of an `ElasticNet` warns when it stops before the optimum.** The fit measures its duality gap, an upper bound on the distance between the objective and its minimum. The warning comes when the gap is above `gap_tol` times the sum of squares of the response around its intercept. Before, such a fit gave no message. The check does not change the coefficients. Give the algorithm more sweeps, or raise `gap_tol` when the gap that the warning states is small enough. The default of `1e-8` is for `Float64`. Over `Float32` at `theta = 1`, the rounding of the coefficients leaves a gap above it, and most fits warn at their optimum. Pass `Float64` data there, or a larger `gap_tol`.

**The walk of the return frames sees each time-series regression.** An optimiser warns when one of its readers reads the raw returns, states no source, and stands beside a reader of the returns in excess of the risk-free rate. `reader_frames` now also finds a regression type of your own that subtypes `AbstractTimeSeriesRegressionEstimator`. The optimiser can therefore warn about that regression for the first time. The fit does not change. To state the source of your type, add a method of `returns_source` to it.

**A factor of zeros and a constant factor get a loading of zero.** At `theta = 1`, a column of zeros gave `NaN` in each coefficient. Beside the intercept, a constant column gave a coefficient near `1e12`, and the intercept cancelled it. Both columns have the coefficient zero now, and the others are those of the fit without the column. When the constant is large beside the factors, the sweeps can stop before that, and the fit warns. The same defect gave coefficients of `1e6` to `1e14` in some fits with more columns than observations, and those fits now return the optimum.

## From v0.69.0 to v0.69.1

### [A correlation view on a constant asset](@id migration-next-correlation-view-constant-asset)

The correlation of a constant asset, such as cash, is not defined. A view of `rho_views` that names an asset with no prior variance now raises a `DomainError` that names the asset. The skewness and kurtosis views do the same.

Before, [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) accepted a view such as `(A, CASH) == 0.5` when `CASH` had one constant return that is not zero. The posterior did not have that correlation. Remove the constant asset from the view, and from each group that the view names. A view on two other assets works in a universe with a constant asset.

## From v0.69.3 to v0.69.4

### [The mean of a callable custom value](@id migration-next-custom-callable-mean)

`mean(CustomValueExpectedReturns(; val), X; dims)` returned a `1 × N` matrix at `dims = 1` and an `N × 1` matrix at `dims = 2` when `val` was a number or a vector. When `val` was a callable, it returned the vector of the callable. The moment estimators read such a vector as one centre for each observation. `cov(Covariance(; me), X)` then raised a `DimensionMismatch`, or gave a wrong matrix with no error when there were as many observations as assets.

Before, the three forms gave two shapes. Now each form gives the `1 × N` or the `N × 1` matrix.

**This call changes.** Code that reads the mean of a callable as a vector takes `vec` of it:

```julia
me = CustomValueExpectedReturns(; val = (X; dims = 1, kwargs...) -> fill(0.01, size(X, 3 - dims)))
mu = vec(mean(me, X))
```

Before, `mean(me, X)` alone gave the vector.

**These numbers move.** A covariance, a coskewness, a cokurtosis and a Gerber covariance with a callable centre are now correct with as many observations as assets. With another number of observations they raised, and now they run. A variance raised for each sample, and now it runs. A `ShrunkExpectedReturns` with `BodnarOkhrinParolya` over a callable gave an `N × N` matrix, and now gives the shrunk mean. The priors, the uncertainty sets and the portfolio rules read the mean as a vector, and keep their results. The callable itself still returns a vector.

## From v0.69.4 to v0.69.5

### [A rule for a view across several constants](@id migration-next-constant-view-rule)

The four Black-Litterman priors have a new field. It states the relative variances of the constants, such as two cash assets, in a view that reads more than one of them.

| Prior | New field | Position |
| --- | --- | --- |
| `BlackLittermanPrior`, `BayesianBlackLittermanPrior`, `FactorBlackLittermanPrior` | `constant` | after `views_conf` |
| `AugmentedBlackLittermanPrior` | `a_constant`, `f_constant` | after `f_views_conf` |

A call with keywords needs no change. A call of a positional constructor now needs the new argument. `EqualVarianceConstants()` is the default of the keyword.

```julia
# before
BlackLittermanPrior(pe, mp, views, sets, views_conf, rf, tau, x_src)

# now
BlackLittermanPrior(pe, mp, views, sets, views_conf, EqualVarianceConstants(), rf, tau, x_src)
```

## From v0.69.5 to v0.70.0

### [The observation weights of the ordered weights array measures](@id migration-next-owa-observation-weights)

This section applies to `OrderedWeightsArray`, `OrderedWeightsArrayRange` and their aliases.

#### Renamed fields and keywords

The name `w` now holds the observation weights, as on every other risk measure. The weights of the sorted returns have new names.

| Type | Before | Write instead |
| --- | --- | --- |
| `OrderedWeightsArray` | `w` | `owa` |
| `OrderedWeightsArrayRange` | `w1`, the loss tail, which weighs the smallest returns | `owa_lo` |
| `OrderedWeightsArrayRange` | `w2`, the gain tail, which weighs the largest returns | `owa_hi` |

The gain tail is still held reversed. With no `owa_hi`, the constructor stores the reversal of `owa_lo`. If you give `owa_hi`, give it reversed.

For example, these calls of the last release:

```julia
OrderedWeightsArray(; w = owa_tg)
OrderedWeightsArrayRange(; w1 = owa_cvar, w2 = reverse ∘ owa_wr)
```

are now:

```julia
OrderedWeightsArray(; owa = owa_tg)
OrderedWeightsArrayRange(; owa_lo = owa_cvar, owa_hi = reverse ∘ owa_wr)
```

`OrderedWeightsArray(; w = v)` with a plain vector `v` raises a `TypeError`, because `w` takes a weight type of `StatsBase`.

The positional constructors take the observation weights before the formulation.

| Before | After |
| --- | --- |
| `OrderedWeightsArray(settings, w, alg)` | `OrderedWeightsArray(settings, owa, w, alg)` |
| `OrderedWeightsArrayRange(settings, w1, w2, alg)` | `OrderedWeightsArrayRange(settings, owa_lo, owa_hi, w, alg)` |
| `LinearMoment(method, k)` | `LinearMoment(method, k, fractional_count)`, for example with `NeighbourMeanCount()` |

The keyword constructor of `LinearMoment` needs no change.

#### Results that move

**The measures read the observation weights of the prior.** Before, a prior with observation weights did not change these measures. The risk and the optimal weights now move when the prior has weights that are not all equal. With no weights, no result changes.

**The L-moments read the number of observations that the weights state.** `OWA_LMoment` builds its weights at that number, and not at the number of rows. It is the sum of `FrequencyWeights`, the Kish count of `AnalyticWeights`, and the number of positive entries of `ProbabilityWeights`. Weights that hold fewer than `k` observations raise a `SingularFitError`.

A Kish count is seldom whole. The new field `fractional_count` of `LinearMoment`, also a keyword of `OWA_LMoment`, holds the rule for such a count at `k > 2`:

- `NeighbourMeanCount()`, the default, takes the mean of the two whole neighbours.
- `RoundedCount()` takes the nearest whole number, and an exact half rounds up. It needs one solve of an `OWAJuMP` in place of two, and the risk jumps where the count passes a half.
- `PolynomialCount()` takes the L-moments at the count itself. It serves `expected_risk`. An optimisation raises an `ArgumentError`, because the rule has no linear programme.

**Frequency weights give the repeated sample.** With `FrequencyWeights`, each builder and each function of the number of observations gives the risk of the sample with each observation repeated, also when all counts are equal. A weight vector does not, because it holds one weight for each row. Give the function in place of its vector, for example `owa = T -> owa_l_moment_crm(T; k = 4)` in place of `owa = owa_l_moment_crm(T; k = 4)`. Counts that sum to less than one raise a `SingularFitError`, except for the builders that read no count, such as `owa_cvar`.

**The Gini mean difference and the L-moments need a weight type with a bias correction.** They average over groups of distinct observations, and the type of the weights states what such a group is. `OWA_GMD` and `OWA_LMoment` raise an `ArgumentError` for weights of the plain type `StatsBase.Weights` that are not all equal. `StatsBase.eweights` gives that type. Use `StatsBase.aweights(collect(w))`. Weights that hold fewer than two observations raise a `SingularFitError`. In a solve, the fallback chain then runs.

**A sorting network refuses weights that are not all equal.** `SortingNetworkOrderedWeightsArray` raises an `ArgumentError` when the model is built. Use `ExactOrderedWeightsArray`, or the default `ApproximateOrderedWeightsArray`. To keep the unweighted risk of the last release, give the measure equal weights of its own, for example `w = StatsBase.AnalyticWeights(ones(T))` for a sample of `T` observations.

**The figure of `plot_histogram` reads `rw` in two more lines.** The Gini mean difference and the tail Gini read the weights, and their labels no longer say `unweighted`. An `rw` that holds fewer than two observations, such as analytic weights with one positive entry, raises a `SingularFitError`, because the Gini mean difference has no value there. An `rw` of the plain type `StatsBase.Weights` that is not all equal raises an `ArgumentError`.

## From v0.70.0 to v0.70.1

### [A test of the subspaces of the Tyler shape](@id migration-next-tyler-subspace-share)

The shape of `TylerCovariance` does not exist when a subspace through the centre holds too much of the weight of the observations. A run of equal rows, such as days with no return, puts its observations on one line. With more observations than assets, the fit did not read that. It returned a covariance that was almost singular, at times with no warning.

The new field `share_test` refuses such a window about a fixed centre with a `SingularFitError`, and a prior over it falls back.

- **`LineShareTest()`** reads the lines through the centre, such as a run of equal rows.
- **`SubspaceShareTest()`** reads every subspace, so its answer is exact. It costs more.
- **`nothing`**, the default, keeps the answers and the cost of the version before.

**The positional constructor of `TylerCovariance`** takes `share_test` after `shr`. A call with the seven old arguments raises a `MethodError`. The keyword constructor is unchanged.

## From v0.70.1 to v0.70.2

### [A function of a prior reference in a view](@id migration-next-view-reference-functions)

An entropy pooling view is linear in its terms. A term is an asset, a group, a pair `(A, B)` or a `prior(...)` reference, with a number as its coefficient. A view that puts a pair or a reference inside a function, a power or a product now raises an `ArgumentError` that names the term.

Before, [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) ignored the function and gave no message. The view `A == sqrt(prior(A))` had the same posterior as `A == prior(A)`, and `abs((A, B)) == 0.1` the same as `(A, B) == 0.1`. Every family of views had this defect.

This view raises now, and had the posterior of `A == prior(A)` before:

```julia
EntropyPoolingPrior(; sets, sigma_views = LinearConstraintEstimator(; val = "A == prior(A)^2"))
```

Calculate the value first, and write it in the view:

```julia
v = prior(EmpiricalPrior(), rd).sigma[1, 1]
EntropyPoolingPrior(; sets, sigma_views = LinearConstraintEstimator(; val = "A == $(v^2)"))
```

A linear use needs no change. `0.5*prior(A)`, `prior(A)/2`, `-prior(A)` and `prior(A) + prior(B)` give the same numbers as before.

A later version evaluates a function of prior values, such as `A == prior(A)^2`, so you do not calculate it first. A function that holds a pair or an asset beside a reference still raises.

## From v0.70.2 to v0.70.3

### [The test paths of a `TargetReturnForecast`](@id migration-next-target-forecast-paths)

**`TargetReturnForecast` has a field `paths` after `warmup`, so its positional constructor takes one more argument.** The keyword constructor does not change. The default, `PooledPathCalibration()`, reads each out-of-fold prediction of a sample once. `MeanPathCalibration()` reads the mean of the predictions of a sample once, and its slope is often nearer to the right one for a least squares target.

**`cv = CombinatorialCrossValidation(...)` now gives a calibrated forecast.** Before, it raised an `ArgumentError: invalid index`, or gave `NaN` on a small sample.

**The forecast moves under `cv = MultipleRandomised(...)` with a `window_size`.** The windows can overlap, so a sample can have more than one prediction. Before, the calibration read the prediction of the last split alone. Now it reads each of them. `KFold` and the walk-forward schemes keep their values.

**Under `cv = MultipleRandomised(...)`, with or without a `window_size`, the calibration leaves its warm-up on fewer samples.** It needs two valid samples for each test fold of one path. Before, it needed two for each split. A forecast that was `NaN` on a small sample can now be finite.

## From v0.70.3 to v0.70.4

### [Weights of a shrinkage covariance](@id migration-next-weights-of-a-shrinkage-covariance)

This change is for you when you use an estimator of CovarianceEstimation.jl, or a bare `StatsBase.SimpleCovariance`, with observation weights.

**Weights of every kind work.** `GeneralCovariance(; ce = LinearShrinkage(...), w = eweights(...))` raised an error, because the package takes `FrequencyWeights` alone. Now `LinearShrinkage`, `AnalyticalNonlinearShrinkage` and `WoodburyEstimator` read the weights as the number of equally weighted observations that they are worth, `sum(w)^2 / sum(abs2, w)`. `FrequencyWeights` still state their own count.

**Each slot gives its weights to such an estimator.** Before, `Covariance(; ce = LinearShrinkage(...), w = w)` used `w` for the centre and not for the deviations, with no message. Now both use `w`, so the matrix moves. The same holds for a [`WindowedCovariance`](@ref), and for a bare estimator in any slot that gets weights from a prior, such as the `ce` of a [`PortfolioOptimisersCovariance`](@ref) or of an [`EmpiricalPrior`](@ref) under an [`EntropyPoolingPrior`](@ref). [`factory`](@ref) with weights now returns the estimator in a [`GeneralCovariance`](@ref) that holds them. To keep the deviations of a `Covariance` without weights, put the weights on the centre alone:

```julia
Covariance(; me = SimpleExpectedReturns(; w = w), ce = LinearShrinkage(DiagonalCommonVariance(), :lw))
```

**Four calls with weights now raise an error.** Each one ignored the weights of the deviations before.

| Estimator in a slot that gets weights | What to write |
| --- | --- |
| `BiweightMidcovariance`, which has no weighted form | [`TylerCovariance`](@ref) in place of the `Covariance`, or no weights |
| `WoodburyEstimator` without `σ²`, when the weights are worth fewer than `rank + 1` observations | A longer window, a smaller `rank`, or a value of `σ²` |
| `AnalyticalNonlinearShrinkage`, when the weights are worth fewer than 12 observations, or fewer than `12 + ddof` with at least 12 assets and a fitted centre | A longer window, or weights that are closer to equal |
| An estimator of your own with no method `cov(ce, X, w)` | Add the method, or drop the weights |

**A sample that is too small raises a [`SingularFitError`](@ref), also with no weights.** A prior then gives its `NaN` estimate with a warning, and a covariance forecast evaluation leaves the step without a score.

| Estimator | Smallest sample | Before |
| --- | --- | --- |
| `WoodburyEstimator` without `σ²` | `rank + 2` rows of positive weight, or `rank + 1` with a given `mean` | A common variance of zero, or one that is negative or not finite |
| `AnalyticalNonlinearShrinkage` | 12 observations, or `12 + ddof` with at least 12 assets and a fitted centre, so 13 by default | An `ArgumentError` or a `DomainError`, which stopped the prior and the evaluation |

## From v0.70.4 to v0.71.0

### [A fraction states its rounding mode](@id migration-next-rounding-mode-of-a-fraction)

[`FractionOf`](@ref) has a second field, `rounding`. It is a `RoundingMode`, or `nothing`, the default, for the direction of the field that takes the fraction. So `FractionOf(0.25)` and a plain `0.25` give the same counts as before, and `FractionOf(0.25; rounding = RoundUp)` states a mode.

Before, [`RankRule`](@ref), [`MultipleRandomised`](@ref) and [`SubsetResampling`](@ref) held a `rounding` field for the fractions in their other fields. Now they have no such field, and the keyword raises a `MethodError`. State the mode in the fraction:

| Before | Now |
| --- | --- |
| `RankRule(; best = 0.2, rounding = RoundDown)` | `RankRule(; best = FractionOf(0.2; rounding = RoundDown))` |
| `RankRule(; best = 0.2, worst = 0.1, rounding = RoundDown)` | State the mode in each fraction. The two can now differ. |
| `MultipleRandomised(cv; subset_size = 0.5, window_size = 0.8, rounding = RoundDown)` | State the mode in each fraction. |
| `SubsetResampling(; opt, subset_size = 0.5, rounding = RoundDown)` | `SubsetResampling(; opt, subset_size = FractionOf(0.5; rounding = RoundDown))` |
| `x.rounding` of one of the three | `x.best.rounding`, `x.worst.rounding`, `x.subset_size.rounding` or `x.window_size.rounding`, which is `nothing` for a fraction that states no mode |

The positional constructors take one argument less: `RankRule(best, worst, action)`, and `MultipleRandomised` and `SubsetResampling` with no `rounding` after `seed`. A call that sets no `rounding` needs no change. A `CountOf`, and an estimator or a function that computes a size, never read the field.

[`ActiveAssetsUncertaintyAlgorithm`](@ref) and [`HopCount`](@ref) keep their `rounding` field. A mode that the fraction states wins over the field of `ActiveAssetsUncertaintyAlgorithm`. `HopCount` rounds a quantile of the hop separations and not a fraction of a set, so it reads its own field alone.

The type of a fraction has two parameters, so `FractionOf{Float64}` is no longer a concrete type. A method on `::FractionOf` or `::FractionOf{Float64}` still matches.

#### The odd count of long and short pairs

An odd `CountOf` in `active` of [`ActiveAssetsUncertaintyAlgorithm`](@ref) states a half number of pairs in a long and short set. Before, it always rounded down, and the equal fraction rounded by the `rounding` field. Now both read the field, whose default rounds a half up. With 10 assets, `CountOf(7)` gives 4 pairs and not 3, as `FractionOf(0.7)` does. To keep the old number, state the even count below it, or `rounding = RoundDown`.

## From v0.71.1 to v0.71.2

### [An unknown asset in a prior reference or a pair of a view](@id migration-next-view-unknown-reference)

Under `strict = false`, an entropy pooling view with a `prior(...)` reference, or a pair `(A, B)`, that names an asset outside the universe is now dropped, with a warning. Before, [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) dropped the one term and fitted the rest, which is a view that you did not write. A view with an unknown name in plain text was dropped before, and still is.

**These numbers move**, for a universe that holds `A` and `B` and not `X`:

| View | Before | Now |
| --- | --- | --- |
| `A == prior(X)` | the posterior of `A == 0` | no view |
| `A == prior(B) + prior(X)` | the posterior of `A == prior(B)` | no view |
| `(A, B) == prior(A, X)` | the posterior of `(A, B) == 0` | no view |
| `(A, X) + (A, B) == 0.1` | the posterior of `(A, B) == 0.1` | no view |

When no view of the fit is left, the result is the prior. Read the warning, which names the asset, and correct the name. With `strict = true`, the fit raises an `ArgumentError`, as before.

**These errors go.**

- A pair of groups with an unknown member, such as `(g, h) == 0.1`, raised a `MethodError`. The view is now dropped with a warning, and `strict = true` raises an `ArgumentError` that names the asset.
- A pair of a group and an unknown name, such as `(g, X) == 0.1`, raised an `IsNothingError` with no name in it. The view is now dropped in the same way. A pair of a group and an asset still raises that error.
- A pair of groups that hold no asset raised a `MethodError`. The view is now dropped with a warning, and `strict = true` raises an `IsEmptyError`.
- A view of `prior(...)` references alone, such as `prior(A) == 0.01` or `prior(A, B) == 0.1`, raised an `ArgumentError` under both settings of `strict`. It states constants alone, so it is now dropped with a warning, and `strict = true` raises an `IsZeroError`. A view of this kind that names an unknown asset, or an asset that left the market, follows the rule of every other view.
- A pair with an asset that has no estimate in the prior, such as an asset that left the market, raised an `ArgumentError` with `strict = true`. The view is now dropped, and the fit reports the asset once, as it does for every other view.

**The report changes.** A constraint or a view that holds no name, such as `1 == 0.004`, is reported as a row that holds constants alone. A covariance or correlation view of that kind was dropped with no report. It now gives the warning, or the `IsZeroError` under `strict = true`. A row names each unknown asset once, in a constraint, in a Black-Litterman view and in an entropy pooling view. Before, `X == 1.05*prior(X)` gave two equal warnings. A row that holds both an unknown name and an asset that left the market is now always in the report of the departures.

**These internal functions change.** `PortfolioOptimisers.replace_prior_views` takes no `strict` keyword, and gives a view of references alone back with no term. [`get_linear_constraints`](@ref) reports the unknown name of its result.

## From v0.71.2 to v0.72.0

### [Observation weights in `BrownianDistanceVariance`](@id migration-next-brownian-distance-weights)

This change is for you when you use [`BrownianDistanceVariance`](@ref) with a prior that holds observation weights, put two of these measures in one model, or read its entries of the model.

**The measure reads the observation weights.** It has the new field `w`, and a prior with weights fills it, as on the other risk measures. Before, the measure ignored them. The risk and the optimal weights thus move under a prior whose weights are not all equal, such as an [`EntropyPoolingPrior`](@ref). With no weights, or with weights that are all equal, no number moves.

**The default formulation raises an `ArgumentError` under weights that differ.** A sorting network has no exact form of the weighted risk. Name another formulation in `alg2`:

```julia
BrownianDistanceVariance(; alg2 = ExactOrderedWeightsArray())
```

[`InequalityBrownianDistanceVariance`](@ref), [`NormOneConeBrownianDistanceVariance`](@ref) and [`ExactOrderedWeightsArray`](@ref) are all exact, and the last one solves fastest on many assets. Each one holds a variable for each pair of observations of positive weight, so the model of a long sample is larger: 499 500 variables at 1000 observations. [`expected_risk`](@ref) and the hierarchical optimisers need no change. To keep the unweighted risk of the last release, give the measure equal weights, `w = uweights(T)`.

**Two measures in one model both count.** Before, the second one logged a warning, and its bound and its scale had no effect. Each measure now builds rows of its own, also with no weights, so a second one adds its variables to the model. With the default formulation that is about 54 000 variables at 1000 observations, so state the same measure one time in a model.

**These names change.**

| Before | Now |
| --- | --- |
| `BrownianDistanceVariance(settings, alg1, alg2)` | `BrownianDistanceVariance(settings, w, alg1, alg2)`. The keyword constructor needs no change. |
| `model[:bdvariance_risk]`, `model[:Dt]` and each other entry of the measure | `model[:bdvariance_risk_1]`, `model[:Dt_1]`, with the index of the measure in the vector of risk measures |
| `model[:bdvariance_risk_ub]` | `model[:bdvariance_risk_1_ub]` |

**These internal functions change.** Each `PortfolioOptimisers.set_brownian_distance_*!` function takes the index of the measure after the model. `set_brownian_distance_mean!` and `set_brownian_distance_pairs!` take the observation weights in place of the number of observations. `set_brownian_distance_bounds_expr!` is gone. `set_unindexed_risk_bounds_and_expression!` takes no `bound_expr` and no `ub`, and `set_tracked_risk_bound!` takes no `bound_expr`.

## From v0.72.0 to v0.73.0

### [The correlation of a pair of assets with different histories](@id migration-next-shared-row-correlation)

`ExpWeightedCovariance` and `RegimeAdjustedExpWeightedCovariance` divided the cross product of a pair by the variances of all the observations of each asset. The product itself holds the shared observations alone. After a late listing or a holiday, a change of volatility outside the shared observations moved the correlation, although the true one was the same. The correlation of a pair now reads the variances of the shared observations. The variances of the report do not change.

**These numbers move.** Each covariance and correlation of two assets with different histories moves, and so does a regime multiplier that reads them. A sample in which every asset has the same observations keeps every bit. Write `pair_variance = OwnRowVariance()` for the numbers of the release before:

```julia
ExpWeightedCovariance(; decay = 0.98, pair_variance = OwnRowVariance())
```

**These calls change.**

- **The positional constructors** of the two estimators take `pair_variance` after `holiday`. `ExpWeightedCovariance(decay, min_obs, centring, holiday, cache)` becomes `ExpWeightedCovariance(decay, min_obs, centring, holiday, pair_variance, cache)`. The keyword constructors keep every call.
- **The type parameters** of the two estimators gain one, before the parameter of `cache`. A method that names the parameter of `cache` by its position needs one more `<:Any`.
- **`PortfolioOptimisers.holiday_step!`** takes the squares of the shared observations after the state. A holiday rule of your own must change its method. `V` is `nothing` or a `Ref`. A rule that scales a pair of `S` scales the same pair of `V`, or the correlation of the pair moves. The method of the release before has this signature:

  ```julia
  PortfolioOptimisers.holiday_step!(rule::MyRule, S, stepped, decay)
  ```

  It becomes:

  ```julia
  PortfolioOptimisers.holiday_step!(rule::MyRule, S, V, stepped, decay)
  ```

- **A state and an estimator with different rules.** `cov(ce, state)` reads a state by the rule of `ce`. An estimator with `SharedRowVariance()` refuses a state that one with `OwnRowVariance()` made.
- **A state that you saved** with an earlier release does not load, because the state has one more field.

**These names are new.** `SharedRowVariance`, the default, and `OwnRowVariance` are the two rules of the field `pair_variance`. `AbstractPairVarianceRule` is their root. A rule of your own adds a method to `PortfolioOptimisers.shared_row_squares`, which makes the state of the rule, and one to `PortfolioOptimisers.shared_row_variance`, which reads it.

## From v0.73.1 to v0.73.2

### [A fitted forecast calibrates under every walk-forward](@id migration-next-forecast-short-folds)

This change corrects the calibration of a `TargetReturnForecast` whose `cv` is a cross-validation estimator. The default, `PrequentialCalibration()`, and `cv = nothing` do not change.

**A walk-forward with a small test window.** Before, the calibration needed two valid samples for each fold. An `IndexWalkForward` with a test window of one sample makes one more fold for each sample. The coefficient was thus finite on a short history, up to two times `train_size` samples, and `NaN` on every longer one, and so was the forecast. Now the calibration starts when the samples hold one training window and one test window, and it stays. The same holds for a `HindsightSplit` and a `MultipleRandomised` scheme. The expected returns of a `CrossSectionalFactorPrior` with such a forecast move from `NaN` to finite.

**A scheme that raised on a short sample.** Before, these configurations raised an error while the samples were few. Now the calibration is in its warm-up, and `warmup` states its value, `NaN` by default:

- A `KFold` or a `CombinatorialCrossValidation` whose purge and embargo take a whole fold.
- An `IndexWalkForward` whose training window is longer than the samples, or whose training window and test window together are.
- A `HindsightSplit` whose `start` is after the last sample.
- A `MultipleRandomised` scheme whose window is longer than the samples.

**A purged combinatorial scheme on a short sample.** A `CombinatorialCrossValidation` with more test folds than training folds can purge a training fold from both sides. Before, some training sets were then empty, and the coefficient was finite on predictions of zero. Now the coefficient is `NaN` until each training set holds a sample. For example, `CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 3, purged_size = 1)` moves from finite to `NaN` on 8 to 11 valid samples. From 12 samples on it does not change.

**A walk-forward over dates.** Before, a `DateWalkForward` in `cv` always raised an `IsNothingError`. Now it works when the returns data carries its timestamps `ts`. Its folds are cut between observations, so its sizes count dates and its purge counts observations. A `CrossSectionalFactorPrior` gives the timestamps to the forecast, in the batch fit and in the online step. Each online step then needs `ts`. The batch fit of a prior that wraps a `CrossSectionalFactorPrior` gives them too, also when a `PriorExpectedReturns` in an `EmpiricalPrior` or in an online selection rule holds it.

A gap in the calendar can leave a fold with no training observation. The calibration leaves that fold out and keeps the others. A `MultipleRandomised` scheme over dates draws its windows among those that hold a fold, so the coefficient does not go away on a longer history. The split of a backtest still raises on such a fold or window.

**A windowed expected returns estimator over a prior.** A `WindowedExpectedReturns` that holds a `PriorExpectedReturns` now cuts the exogenous series and the timestamps to its window. Before, it gave the whole exogenous series to the prior.

The online steps of `CrossSectionalFactorPrior`, and of `BlackLittermanPrior` and `HighOrderPriorEstimator` around it, work with such a forecast. In v0.73.2, a prior under `Online` keeps no timestamps, so its call with no data raises an error. A later patch release corrects this.

**The purge.** The default `purged_size` of a scheme is zero. With `horizon > 1`, state a purge, or the training targets hold returns of the test period. The docstring of `TargetReturnForecast` gives the count for each scheme.

**Timestamps out of order.** A `DateWalkForward` now refuses timestamps that are not in increasing order, with an `ArgumentError`. Before, it searched them as if they were sorted, and gave wrong folds or an error that did not name the cause.

**Your own estimators.** A forecast or a prior that needs `rd.ts` states it with a method of `PortfolioOptimisers.reads_timestamps`. A cross-validation scheme that cuts at dates adds a method of `PortfolioOptimisers.splits_by_date`, and one whose split count grows with the rows adds a method of `PortfolioOptimisers.calibrates_out_of_fold`. Estimators with no such method work as before.

Every other coefficient that was finite before keeps every bit.

## From v0.73.2 to v0.73.3

### [The positions of the groups in a covariance or correlation view](@id migration-next-view-group-pair-positions)

This change is for you when a covariance or correlation view of [`EntropyPoolingPrior`](@ref) or [`MeucciEntropyPoolingPrior`](@ref) has two or more pairs of groups, such as `(p, q) == prior(r, s)`, and an asset of a group can leave the investable universe.

**The numbers of such a view can move.** The groups match by position. Before, each pair of groups dropped its departed positions by itself, so a row could read the prior value of another row. Now a position goes from every pair of the view when an asset at that position left in any of them.

**A call that worked can now raise a `DimensionMismatch`.** The groups of one view must have the same number of members. Before, a departure could make groups of different lengths equal, and the fit gave numbers from the wrong rows. With `Z` departed, this view raises now:

```julia
sets = UniverseSets(;
                    dict = Dict("nx" => ["A", "B", "C", "D", "Z"], "p" => ["A", "Z", "C"],
                                "q" => ["B", "A", "D"], "r" => ["A", "B"], "s" => ["C", "D"]))
EntropyPoolingPrior(; sets, cov_views = LinearConstraintEstimator(; val = "(p, q) == prior(r, s)"))
```

Write groups that match position by position. Here `r` and `s` take three members each, one for each member of `p`.

The same error comes from a view that pairs `nx`, or a key that starts with `nx`, with a plain group that holds a departed asset. Such a key holds the investable assets alone. Write its assets as a plain group.

## From v0.73.7 to v0.74.0

### [The correlation of a pair in an available-case covariance](@id migration-next-available-case-shared-rows)

A `Covariance` with a [`CoveragePolicy`](@ref) fits each pair on the observations that both assets share. Before, the correlation of the pair divided that covariance by the variances of all the observations of each asset. After a late listing or a holiday, a change of volatility outside the shared observations moved the correlation, although the true one was the same, and the correlation could exceed one. Now it reads the variances of the shared observations, as [`ExpWeightedCovariance`](@ref) does. The covariance of the pair is that correlation times the two volatilities of the result.

**These numbers move.** Under a policy, each covariance and correlation of two assets with different histories moves, and so does each prior, distance and optimisation that reads them. This holds for the full moment and the semi-moment, with and without observation weights. The variances do not move. A sample in which every asset has the same observations keeps every bit, apart from the next case, and so does every estimator with no policy. Write `pair_variance = OwnRowVariance()` for the earlier numbers:

```julia
Covariance(; cvg = CoveragePolicy(; pair_variance = OwnRowVariance()))
```

**A dynamic weight that reads the values moves more.** A `DynamicAbstractWeights` resolves on the two assets of a pair. When it reads the returns, the weights of the pair differ from those of each asset. The correlation then reads the two variances under the weights of the pair, also in a sample with no gap. The library has no such type, and your own type can be one. A type that reads the number of rows alone keeps every bit there. `OwnRowVariance()` gives the earlier numbers here too.

**These calls change.**

- **The positional constructor** of `CoveragePolicy` takes `pair_variance` as its fourth argument. `CoveragePolicy(min_coverage, alg, peel)` becomes `CoveragePolicy(min_coverage, alg, peel, pair_variance)`. The keyword constructor keeps every call.
- **A state and an estimator with different rules.** `cov(ce, state)` reads a state by the rule of `ce`. An estimator with `SharedRowVariance()` refuses a state that one with `OwnRowVariance()` made. `merge_states` refuses two states of different rules.
- **A state that you saved** with an earlier release does not load, because the coverage counts have one more field.

## From v0.74.1 to v0.75.0

### [`Lasso` follows its exact path](@id migration-next-least-angle-regression)

This change is for you when you fit a [`Lasso`](@ref), when you state an infinite strength, or when you wrote an algorithm or a strength rule for an [`ElasticNet`](@ref). An `ElasticNet` with its default algorithm and a finite strength keeps every bit.

**The default algorithm of `Lasso` is [`LeastAngleRegression`](@ref).** It is exact, so the numbers of a fit move by the error of the coordinate sweeps. When the sweeps reach the optimum, that is rounding: under `1e-14` of the coefficients on data with little or moderate correlation. When the factors are almost collinear, the sweeps can stop before the optimum with a warning. The exact fit is then better, and the coefficients can move a lot. When the lasso has more than one minimiser, as with two equal factors or more factors than observations, the fit can return another one. Of two equal factors, the first one now gets the whole coefficient, and the sweeps can split it over the two. To keep the old algorithm, name it:

```julia
Lasso(; alg = CoordinateDescent())
```

`ElasticNet(; theta = 1)` also keeps the coordinate sweeps.

**An infinite strength raises an error.** `FixedStrength(; gamma = Inf)` now throws a `DomainError` when you make it. Before, an `ElasticNet` with `theta` between zero and one gave coefficients of zero, with a duality gap of `NaN` and a warning. State a large finite value, such as `gamma = 1e300`, to get the same coefficients with no warning. The fit throws the same error when a strength rule of your own returns a strength that is negative or not finite.

**The method that an algorithm adds has a new signature.** `PortfolioOptimisers.elastic_net_solve` now takes one [`PortfolioOptimisers.ElasticNetProblem`](@ref) in place of seven arguments:

| Before | Now |
| --- | --- |
| `elastic_net_solve(alg, P, Q, y, z, r, nrm2, a, ridge, pen)` | `elastic_net_solve(alg, prob, a, ridge)`, where `prob` has the fields `P`, `Q`, `y`, `v`, `pen`, `nrm2`, `z`, `r` and `g` |

## From v0.75.0 to v0.76.0

### [A return series that is constant to round-off](@id migration-next-constant-series-sharpe)

The returns of a cash account can differ in their last digits alone. Before, the standard deviation of such a series was that round-off. Its Sharpe ratio was about `1e16`, and its [`probabilistic_sharpe_ratio`](@ref) was `1`. Now the series has a volatility of zero, as an exactly constant series has.

**These numbers are now `NaN` for such a series.**

- [`probabilistic_sharpe_ratio`](@ref), [`minimum_track_record_length`](@ref) and [`deflated_sharpe_ratio`](@ref).
- The Sharpe ratio, its standard error and the information ratio of [`performance_summary`](@ref). The information ratio reads the difference from the benchmark, with the round-off of the two series.
- The Sharpe ratio and the autocorrelation of a factor in [`factor_model_summary`](@ref), and the information ratios of [`exposure_ic_summary`](@ref) and of a forecast evaluation.
- The t-statistic of such a trial in [`multiple_testing_hurdle`](@ref), when its returns come from prices. The trial is not tested, and it no longer counts in `p0` as a fraction.
- The correlation of a factor, of an asset or of a component with the portfolio in a realised [`factor_attribution`](@ref).

**Some calls now raise an error.**

- A realised [`factor_attribution`](@ref) divides by the volatility of the portfolio, so it raises a `DomainError` for such a net return series, as it does for an exactly constant one.
- [`multiple_testing_hurdle`](@ref) raises an `IsEmptyError` when no trial is left, such as for cash alone.
- [`multiple_testing_hurdle`](@ref) raises a `DomainError` when a [`CountOf`](@ref) in `p0` no longer leaves a false trial. Two strategies and cash under `CountOf(2)` are such a search.

A trial that drops out also changes the number of tested trials, so the hurdle of the other trials moves.

**A rule decides which series is constant.** A [`DoubleBootstrap`](@ref) holds it in its new field `constant`, which [`multiple_testing_hurdle`](@ref) reads. Each of the other functions takes it in the new keyword `constant`, and so do [`forecast_portfolio`](@ref), [`forecast_quantile_spread`](@ref), [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref). The exception is [`exposure_ic_summary`](@ref), which reads coefficients and not returns. It takes the bound of [`mean_test`](@ref).

| Rule | A series is constant when no entry is further from the mean than | Use |
| --- | --- | --- |
| [`PriceRatioRoundOff`](@ref), the default | `eps * (n * max(abs(r)) + 3)` | Every series of returns |
| [`EntryCountRoundOff`](@ref) | `eps * n * (max(abs(r)) + 1)` | A book that multiplies a cash account |

Here `n` is the number of entries, `r` holds the returns and `eps` is the round-off of their number type. A return is a price ratio less one, so its round-off has the size of the ratio. Two rounded prices and one division give the 3. The error of the mean grows with the number of entries. The factor `n * eps` stops at one half, so under the default a very long series with gains and losses keeps its volatility in a short number type. A series of one sign with a small spread can still be constant: in `Float32`, returns of `1e-4` give or take 30 % are so from 4.2 million entries on. Under [`EntryCountRoundOff`](@ref), a series of returns below a third in size is constant from that count on. [`mean_test`](@ref) takes the same limit. In `Float32` it starts at 4.2 million entries, and there a coefficient series that had no t-statistic can now have one.

**A `PerformanceSummaryResult` records the rule, and this is a breaking change.** It has a new field `constant` after `rf`, and `DataFrame(ps)` writes it as metadata of the table. Both constructors of [`PerformanceSummaryResult`](@ref) take the field, so change each call that builds one by hand:

Before, 29 positional arguments:

```julia
PerformanceSummaryResult(names, paths, members, date0, date1, n_periods, ppy, alpha,
                         compound, rf, fields_after_rf...)
```

Now, 30 positional arguments:

```julia
PerformanceSummaryResult(names, paths, members, date0, date1, n_periods, ppy, alpha,
                         compound, rf, PriceRatioRoundOff(), fields_after_rf...)
```

Before:

```julia
PerformanceSummaryResult(; n_periods, ppy, alpha, compound, rf, fields...)
```

Now `constant` is required, as `ppy`, `alpha`, `compound` and `rf` are:

```julia
PerformanceSummaryResult(; n_periods, ppy, alpha, compound, rf, constant = PriceRatioRoundOff(),
                         fields...)
```

**A `DoubleBootstrap` holds the rule too, and this is a breaking change for its positional constructor.** It takes `constant` after `block_size`. The keyword constructor keeps every call, with `PriceRatioRoundOff` as the default:

Before, 9 positional arguments:

```julia
DoubleBootstrap(p0, target, hurdles, n_perturb, n_sim, bootstrap, block_size, rng, seed)
```

Now, 10 positional arguments:

```julia
DoubleBootstrap(p0, target, hurdles, n_perturb, n_sim, bootstrap, block_size,
                PriceRatioRoundOff(), rng, seed)
```

**The figures take the keywords of their tables.** [`plot_forecast_evaluation_summary`](@ref) takes `constant`, `mt`, `align` and `paired`, and passes them to [`forecast_evaluation_summary`](@ref). [`plot_forecast_portfolio_by_holding_period`](@ref), [`plot_forecast_portfolio_decay`](@ref), [`plot_forecast_ic_by_holding_period`](@ref) and [`plot_forecast_ic_decay`](@ref) take `constant` and `mt`. Before, the chart took such a keyword and ignored it. [`plot_performance_summary`](@ref) and [`plot_factor_model_summary`](@ref) take `constant` too.

**The default does not see every hedge.** A position of 11 in one cash account and of -10 in another multiplies the round-off of each account. Its Sharpe ratio is still a ratio of round-off under the default. Give `constant = EntryCountRoundOff()` for such a book:

```julia
performance_summary(r; constant = EntryCountRoundOff())
```

The second rule misses a leveraged hedge over few entries too, near 12 and below. In `Float32` it reaches ordinary series, because its distance grows with the number of entries. The distance is a return of `3e-5` for 252 entries, `3e-4` for 2500 and `1.2e-2` for 98000. Ten years of daily returns of a treasury bill fund then have a volatility of zero. Compute the returns in `Float64` from the prices for this rule. A conversion of `Float32` returns to `Float64` keeps the round-off of `Float32`, and then no rule sees a cash account.

A series with a greater spread keeps its numbers. For a rule of your own, add a subtype of [`AbstractConstantSeriesRule`](@ref) and a method of [`is_round_off_spread`](@ref).

## From v0.76.0 to v0.76.1

### [A schedule of the set of an online selection head](@id migration-next-online-head-scheduled-set)

**The weights of an online walk-forward change when an `OnlinePortfolioSelection` holds a `TimeDependent` schedule in `set` or in `alg`, at any depth.** The leader of a `FollowTheLeader` and the views of the prior of a `ProgrammeAllocationSet` are two such places. Fold `i` now runs over every row that it trains on under entry `i`, from the start allocation. Each fold gives the weights of the batch walk-forward `IndexWalkForward(train, test; expand_train = true)`. Before, the online run and the batch run gave different weights, and the same head as a member of a `Blend` ignored its schedule during the step.

Take two assets. The first doubles at each row, and the second is flat. `BuyAndHold()` starts at `[1/2, 1/2]`, the cap of fold 1 is 0.6, and fold 2 has no cap.

| Run | Fold 1 | Fold 2 |
| --- | --- | --- |
| Batch, before and after | `[0.6, 0.4]` | `[8/9, 1/9]` |
| Online, before | `[0.6, 0.4]` | `[3/4, 1/4]` |
| Online in a `Blend`, before | `[4/5, 1/5]` | `[8/9, 1/9]` |
| Online, after, alone and in a `Blend` | `[0.6, 0.4]` | `[8/9, 1/9]` |

Four things can touch your code:

- **The weights.** A run with no schedule in `set` or in `alg` gives the same weights as before. So does a schedule of `fees` or of `fb`.
- **The time.** A fold whose entry changes runs over all its rows again, as the batch fold does. A fold with the entry of the fold before adds only its new rows.
- **The field `opt` of the Result** is a `ScheduledOnlineEstimator` for such a run. Your head is in its field `est`, so `res.opt.set` becomes `res.opt.est.set`.
- **The method `rows_needed(td::TimeDependent)`** is removed, because a head steps with the entry of the fold and never with a schedule. When you call it, take the entry of the fold and call `rows_needed` on that. The other methods of `rows_needed` stay.

The reading that carries one allocation through the sets in their order is not available in this release.

### [A schedule of priors in an online walk-forward](@id migration-next-online-step-schedule)

**An online walk-forward takes a `TimeDependent` schedule of the prior and of the optimiser itself.** Before, the run threw an `ArgumentError` before the first fold. The same holds for a schedule of the members of a `Blend`, of one member, and of the optimisation step of a `Pipeline` that holds no prior step. At a fold where the entry changes, the loop fits the new entry again from every row that the fold trains on. At every other fold it adds only the new rows. Each fold gives the weights of the batch walk-forward.

**An entry of a schedule can be an `Online`.** `TimeDependent([Online(prior_1), Online(prior_2)])` states a refit prior for each fold, and `TimeDependent(Online(prior))` states one for every fold. Before, the constructor refused both.

**The fallback of an `OnlinePortfolioSelection` takes the same schedules.** Before, `fb = TimeDependent([InverseVolatility(), EqualWeighted()])` raised an error at the first fold whose head failed, and a schedule in the prior of `fb` raised one before the first fold. Now a fold whose head fails gives the weights of the batch walk-forward. The head keeps its rows for such a fallback, and it fits an entry only at a fold that needs it. The head can also be a member of a `Blend`, or of a `Blend` in a `Pipeline`.

Three things can touch your code:

- **A `try` block around such a run** no longer catches an error.
- **The field `opt` of the Result** of such a run is a `ScheduledOnlineEstimator`. Its field `step` holds the estimator of the last fold, and its field `est` holds your configuration. `optimise(res.opt)`, `fit_and_predict(res.opt, rd, nothing, test_idx)`, `partial_fit(res.opt, rows)` and `Resume(res)` take it as it is.
- **A schedule `TimeDependent(Returns(x))` in a run over a part of the assets.** `x` holds one entry for each asset of the full data, as each entry of a vector schedule does, and the run takes the entries of its own assets. Before, the run used the whole of `x` for every subset. Take six assets and `cols = [1, 3, 5]`. The six bounds of `TimeDependent(Returns(wb))` work now, and three bounds that you cut by hand raise a `BoundsError`.

A step that you take by hand, `partial_fit!(opt, rows)`, has no fold to read an entry from. So it still refuses a schedule of the prior and of the optimiser itself. An `OnlinePortfolioSelection` is the exception. Its step by hand takes a schedule in the fallback and reads the `default` of the schedule.

## From v0.76.1 to v0.76.2

### [An observation at the centre of a Tyler fit](@id migration-next-tyler-centre-rows)

An observation at the centre has no direction, so the shape of a `TylerCovariance` does not read it. A day with no return about a centre of zero is such an observation. Three readers of the same fit counted it. They now read the observations away from the centre alone. The fit with the joint location also refuses a window that does not fix one location and one shape. A fit about a fixed centre with no observation at the centre keeps every bit of its result. So does a joint fit over `p + 3` different observations of `p` assets or more, when no observation lies at its location or near it.

**This fit now has an answer.** The largest weight on an observation at the centre no longer refuses the fit:

```julia
w = pweights([10.0; ones(19)])
X = [zeros(1, 5); randn(19, 5)]
cov(TylerCovariance(; w), X; mean = zeros(1, 5))
```

**So does this one, with the joint location.** A joint location can lie on one heavy observation. The default fit refused each sample in which one observation held more than `1/(p + 1)` of the weight. It now gives the fit of the sample that repeats that observation, as the field `w` states for `StatsBase.FrequencyWeights`:

```julia
w = fweights([5; ones(Int, 19)])
cov(TylerCovariance(; w), X)
```

- When the other observations do not hold the heavy one in balance, no such fit exists. The fit then raises a `SingularFitError` after its iterations, in place of the `DomainError` before them. Weights that no location admits still raise the `DomainError`.
- A fixed intensity of `PenalisedShrinkage` follows the same rule. The `DomainError` names two bounds: the smallest one of any location, and the one of a location on no observation.
- `ConditionNumberIntensity` with `PenalisedShrinkage` and unequal weights can give a smaller intensity under `ClimbJointFit()`, the default, and `BisectJointFit()`. Its search started at the bound of a location on no observation. It now starts at the smallest bound of any location, and gives the intensity of the repeated observations. With one observation of weight 10 beside 19 others of five assets, it gave 0.62, and it gives 0. Exponential weights with a large decay can move too.
- One asset with an observation of more than half of the weight has a smaller intensity too. Its covariance does not change.
- Equal observations count as one here too. With a run of equal observations that the others do not hold in balance, the iterations can stop before they converge. The fit gave that last iterate with a warning. It now raises a `SingularFitError` when the weight of the run admits no fit, as the frequency weight does.

**The joint location is on an observation, or it is off it.** The fit reads this from the balance of the other observations, and not from a distance alone.

- When the location is an observation, `mu` equals that observation. The iterations left it a small distance away, up to 0.01 % of the median distance in `Float64` and 1.9 % in `Float32`. The location thus moves by less than that distance, and the covariance with it.
- When the location is only near an observation, the fit keeps the observation. In `Float32`, `TylerCovariance()`, and one with a shrinkage such as `PenalisedShrinkage`, refused some long windows of two or three assets for this reason, such as 18 of 300 windows of 1,000 observations of two assets. It fits them now. On other windows it left the observation out, and the covariance moves toward the one of `Float64`, by up to 2 % on 100 observations of two assets.
- A small `iters` raised a `SingularFitError` on some of these windows, because an observation was near the last location. When the location reached no observation, it now gives the last iterate with the warning of `iters`, as on other windows.
- Two heavy observations can be near each other and not be equal, such as two rows of weight 10 at `1e-6` of the median distance beside 19 others. When no location holds, the iterations go from one row to the other. The fit left both rows out with no message, and its covariance could be near zero. It now raises a `SingularFitError`. Give the two rows the same value to count them as one.
- With one asset and no weights, the location is the median, as before.
- With unequal weights, equal observations that are half of the window or more could stay in the fit when the location was on them. The covariance now is the one of a single observation with their total weight, or the fit raises.

**A window on which one line or plane holds too many days now raises.** With the joint location on it, a line can hold at most `1/p` of the observations of `p` assets, and a plane at most `2/p`. An example is a window of three assets on which one asset alone moves on 40 % of the days:

```julia
X = 0.01 .* randn(60, 3)
X[1:24, 2:3] .= 0
cov(TylerCovariance(), X)
```

- Most such windows have no fit. The fit left out the days near its location, and gave a covariance of the usual size with no message. That covariance solves no equation of the fit. It now raises a `SingularFitError`. In 1,152 windows of three to eight assets, with 0.9 to 1.4 times this limit on a line or a plane, 37 raised before and 374 raise now. A long run finds no fit on any of them.
- `PenalisedShrinkage` follows the same rule. An intensity `rho` raises the limit by the factor `1 / (1 - rho)`. `TraceNormalisedShrinkage` with a positive intensity has no limit.
- The limit is exact for a location on the line. With its location off the line, a window can have a fit above the limit, and the fit returns it.
- The unit of an asset does not change which observations count as near the location.
- The rule reads a window with an observation near the last location. It reads the last shape of iterations that did not converge too, so some windows that gave the warning of `iters` now raise. With a small `iters`, this can also refuse a window that has a fit. The error names the field, and a larger `iters` finds the fit.
- With no observation near the last location, the fit can still give a volatility near zero, in most cases with the warning of `iters`. One asset of two with no return on more than half of the days gives either result.

Use `shr = TylerShrinkage()`, or remove the assets that do not trade.

The scale of the covariance still counts every observation. With no shrinkage and no `ve`, it is the weighted median of all the squared distances, and an observation at the centre has the distance zero. The observations at the centre thus lower the covariance. With about half of the weight at the centre or more, the scale is zero, and the fit raises a `SingularFitError` that names this cause. It also raises when that weight lies on a few observations nearer to the location than the fit resolves, such as two heavy observations `1e-9` apart. It returned a covariance near zero there. Set `ve`, or use a shrinkage, for such a sample.

**A default fit on a short window now raises.** This is the change that you are most likely to meet. `TylerCovariance()` has no shrinkage and the joint location, `me = nothing`. On a window of `p + 1` or `p + 2` observations of `p` assets, it returned a covariance that depended on the start of its iterations. Another start gave a covariance 30 % to 40 % away in a typical case.

- With `p + 1` observations of positive weight, no location and no shape is unique. The fit raises a `DomainError` before it starts, as it did with `p` observations.
- With `p + 2` observations, the fit is unique only when its location lies on one of them. Otherwise it raises a `SingularFitError`. In 200 normal windows, 183 raise. With unequal weights, it can also raise when such a fit exists.
- Equal observations count as one. A long window of `p + 2` different observations thus follows the same rule.
- When the location lies on an observation, the others must fix the shape, as about a fixed centre below. On some short windows, the fit also left out an observation far from its location, and returned a wrong covariance with no message. It now leaves out the observations at the location alone, or raises.

Use `shr = TylerShrinkage()` or a longer window. A fixed centre, such as `me = MedianExpectedReturns()`, fits when more than `p` observations lie away from it.

**A fit about a fixed centre now raises a `SingularFitError` on some windows.** With no shrinkage, the observations away from the centre must number more than the assets `p`, and none of them can hold `1/p` of their weight or more. The fit counted the observations at the centre too, and returned a shape that does not exist or is not unique:

- With exactly `p` observations away from the centre and equal weights, the shape depended on the start of the iterations.
- With one heavy observation away from the centre, the covariance was almost singular.

Use `shr = TylerShrinkage()` or a longer window.

A prior over the estimator gives its `NaN` estimate with a warning, where it gave these numbers. `Covariance(; ce = TylerCovariance(), alg = SemiMoment())` reads the days with a negative return alone, so it raises when `p` days or fewer have one. An `SCovariance` or an `MMCovariance` with `RobustStartS(; ce = TylerCovariance())`, and a `RobustExpectedReturns(; ce = TylerCovariance())`, raise with the fit that they read.

**These numbers move**, on a sample with observations at the centre:

- The intensity of `SphericityIntensity`, `OracleIntensity` and `AsymptoticIntensity` in a `TylerShrinkage`. Their sample size counts the other observations. With no weights or with frequency weights it falls, so the intensity rises. With probability or analytic weights, a heavy observation at the centre made the effective count too small, and the intensity falls.
- The intensity of `SphericityIntensity` in a `MinimumCovarianceDeterminantShrinkage`, for the same reason. About a fixed centre, the count of the subset leaves out its observations at the centre too, so the intensity rises.
- The intensity of `ConditionNumberIntensity` with `PenalisedShrinkage`, whose search starts at the bound.
- The fit of `ConditionNumberIntensity`, the default `joint_fit = ClimbJointFit()` included, with the joint location on some short windows. These are mostly windows of `p + 1` or `p + 2` observations. The rule kept the intensity zero, where the joint fit is not unique.
  - `ClimbJointFit()` now gives a small positive intensity, with its `@info`.
  - `BisectJointFit()` now gives a small positive intensity.
  - `FixPilotCentre()` now gives the fit at the coordinatewise median, with its `@info`.
  - `joint_fit = nothing` now raises a `SingularFitError`. Use one of the three rules.

**These errors change.**

- Weights such as `[10, 1, 1, 1, 1]` on three assets, with a fixed centre, admit a shape only when the heavy observation lies at the centre. When it does not, the fit raises a `SingularFitError` in place of a `DomainError`. The fit raises it after it computes the centre.
- A fixed intensity of zero in a `TylerShrinkage` meets the conditions of a fit with no shrinkage.
- With the joint location on observations, a fixed intensity meets the bound of the other observations. Below it, the fit gave a warning or an almost singular covariance, and it now raises a `SingularFitError`.
- With `PenalisedShrinkage`, a fixed intensity at or below the bound of the observations away from the centre raises a `SingularFitError`. Many observations at the centre raise that bound.
- The `DomainError` of a fixed intensity with unequal weights names two bounds: the smallest one of any fixed centre, and the one with no observation at the centre.

The readers of the estimator treat a `SingularFitError` as a failed fit of the window, where a `DomainError` of the fit stopped the run. A prior gives its `NaN` estimate, as before. An optimisation over a fold records a failed fold and runs its fallback. An asset selection keeps every asset, with a warning.

## From v0.76.2 to v0.76.3

### [The Gerber variance of a constant asset](@id migration-next-gerber-constant-asset)

[`GerberCovariance`](@ref), [`GerberIQCovariance`](@ref) and [`SmythBrobyCovariance`](@ref) now give a constant asset, such as cash, a variance of exactly zero, as [`Covariance`](@ref) does. Before, the variance was `4.9e-32`, the square of `eps`. The correlation from `cor` keeps its values: 1 with the asset itself and 0 with each other asset.

**Some calls now throw or give `NaN` for a constant asset.**

- An [`EntropyPoolingPrior`](@ref) or a [`MeucciEntropyPoolingPrior`](@ref) over one of these estimators throws a `DomainError` for a correlation, a skewness or a kurtosis view that names a constant asset. None of the three is defined there. Before, the prior accepted a correlation view such as `(A, CASH) == 0.3`. Remove the constant asset from the view.
- A correlation view that takes its target from the prior correlation of a constant asset, such as `(A, B) == prior(A, CASH)`, throws an `ArgumentError`. That prior correlation is now `NaN`. Before, it was 0. Write the number in the view: `(A, B) == 0.0`.
- [`distance`](@ref) of the covariance matrix alone gives `NaN` in the row of a constant asset, and a clustering of those distances refuses the asset. Give the estimator and the returns in place of the matrix:

```julia
#! Before, this gave a finite row for a constant asset. Now the row is NaN.
distance(Distance(), cov(GerberCovariance(), X))
#! This gives a finite row, before and now.
distance(Distance(), GerberCovariance(), X)
```

- A [`GeodesicShrinkageCovariance`](@ref) over one of these estimators gives a constant asset a `NaN` row in `cor`, as it does over [`Covariance`](@ref). Before, the row held rounding noise, up to 0.72 in one sample. The covariance of the other assets keeps its values, except with a [`ConstantCorrelationTarget`](@ref), where it moved by less than 1 %.
- A distance reader over that shrinkage refuses the constant asset. A hierarchical optimiser then leaves the asset out with a warning, so all the weights move. With `strict = true` it throws an `IsNonFiniteError`, and [`clusterise`](@ref) throws a `DistanceReaderRefusalError`. To keep the asset, give the reader the Gerber estimator without the shrinkage, or a [`FixedSeriationResult`](@ref).

**Some results move for a sample with a constant asset.** The numbers come from a sample of 250 observations, with 12 assets and one or two constant assets, unless a bullet states another sample.

- A weight can move when an upper bound cuts the weight of the constant asset. The section [An asset of zero risk gets a weight](@ref migration-next-zero-risk-split) gives the rule: at a risk of exactly zero, the other assets can share the rest equally. With an upper bound of 0.3 and one constant asset, [`InverseVolatility`](@ref) gave the other assets from 0.042 to 0.081, and now gives each one 0.058. [`HierarchicalEqualRiskContribution`](@ref), [`HierarchicalRiskParity`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) can move too. With no upper bound that binds, the weights of these four optimisers stay the same to round-off.
- The weights of a JuMP optimiser whose best portfolio has almost no risk can move inside the tolerance of the solver, because many portfolios are then optimal. In a sample with five assets and two constant assets, [`MeanRisk`](@ref) with [`MaximumRatio`](@ref) and no upper bound moved the weights of the two constant assets by up to 0.13. With one constant asset, [`MinimumRisk`](@ref) moved the weight of cash from 0.9914 to 0.9930, and [`RelaxedRiskBudgeting`](@ref) moved it by up to 0.005. [`RiskBudgeting`](@ref) kept its weights.
- A Black-Litterman view that reads several constant assets or factors, such as `CASH1 - CASH2 == 0.001`, now reads the rule of the constants, such as [`VarianceRatioConstants`](@ref). Before, the variances were not zero, so the prior did not read the rule, and the two constants took equal parts of the change. With the ratios 1 and 9, they now take those parts. The default rule, [`EqualVarianceConstants`](@ref), gives the same numbers to round-off, and a view on one constant does too.
- Three steps of [`MatrixProcessing`](@ref) moved the covariance of the other assets when a constant asset joined the sample: [`FixedDenoise`](@ref), [`NonlinearShrinkage`](@ref) and [`LoGo`](@ref). For [`GerberCovariance`](@ref) and [`SmythBrobyCovariance`](@ref) the result is now the result of the sample without the constant asset. The largest move in the sample was 9 %, for [`LoGo`](@ref).
- The radius of a [`NormalKUncertaintyAlgorithm`](@ref) in a [`NormalUncertaintySet`](@ref) gets smaller. The radius for the mean went from 5.32 to 4.77 in the sample. The simulated bounds of a box set for the covariance move too.

**A deviation below `eps` that is not zero also gives a smaller variance.** The returns of a cash account that come from rounded prices are an example. The variance is now the square of the deviation, and not the square of `eps`: `1.1e-32` in place of `4.9e-32` for one such account. It is small and not zero, so a reader that tests for a zero variance does not see the asset. For `Float32` returns the bound is `1.2e-7`, and for `Float16` returns `9.8e-4`. Convert such returns to `Float64`.

## From v0.76.6 to v0.77.0

### [Two instances of a measure that shares its risk expression](@id migration-next-shared-risk-expression)

This change is for you when one vector of risk measures holds two or more [`MaximumDrawdown`](@ref), two or more [`WorstRealisation`](@ref), two or more [`Range`](@ref) or two or more [`NoRisk`](@ref) measures. Every JuMP optimiser that takes a vector of risk measures reads such a vector, and so do the risk ceilings of a [`ProgrammeAllocationSet`](@ref). A vector with one instance of each type keeps its rows and its results. It is also for you when your code reads the key of the bound of one of these measures from the model, because that key changes for one instance too.

**Each instance keeps its bound and its risk term.** Before, the model applied the settings of the first instance only, and it logged a warning for each later one. Now it builds the shared risk expression once, and each instance adds its own `ub`, `scale` and `rke`. The warning is gone.

You can thus write the bound and the objective as two measures:

```julia
bound = MaximumDrawdown(; settings = RiskMeasureSettings(; rke = false, ub = 0.1))
MeanRisk(; r = [bound, MaximumDrawdown(), StandardDeviation()], opt = opt)
```

**One instance can hold both.** `MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.1))` bounds the drawdown and adds it to the risk, so you seldom need a second instance.

**These results move.**

| Vector of measures | Before | Now |
| --- | --- | --- |
| `[bound, MaximumDrawdown()]` | An `ArgumentError`, because the model had no risk | The minimum of the drawdown under the bound |
| `[bound, MaximumDrawdown(), StandardDeviation()]` | The risk was the standard deviation alone | The risk is the drawdown plus the standard deviation |
| `[MaximumDrawdown(), bound]` | The bound was not in the model | The bound holds |
| Two bounds | The first bound held | The smaller bound holds |
| Two instances with `rke = true` | The first instance counted | Each one counts, times its `scale` |
| A [`Frontier`](@ref) or a vector of bounds on a later instance | The sweep was not in the model | [`MeanRisk`](@ref) and `NearOptimalCentering` sweep it. Every other JuMP optimiser throws an `ArgumentError`, as it does for a sweep on the first instance |

A sweep on a later instance changes the shape of the result. `[MaximumDrawdown(), swept]`, where `swept` has `ub = Frontier(; N = 3)`, gave one portfolio and now gives three. Two instances with three points each give nine, one for each pair of bounds. Give the later instance one number for one portfolio.

To keep the risk of the last release, remove the instances that the warning named. The one exception is a `NearOptimalCentering` whose later instance has `rke = true`.

The weights of such a `NearOptimalCentering` move too. Its risk targets already held each instance with `rke = true`, but its model held the first instance alone. The model now holds the same measures as the targets. No vector of measures gives the old weights back, because the old targets and the old model held different measures.

**A [`WorstRealisation`](@ref) in a tail counts too.** A [`WorstRealisation`](@ref) in a tail of a [`GenericValueatRiskRange`](@ref) and a separate one each keep their bound. The separate one also keeps its risk term, so the objective moves when the range comes first and its loss tail has a bound. The bounds in the tails of two ranges both hold too.

**The key of a bound holds the position of its measure.** The position counts from 1 in the vector of risk measures, and a single measure has the position 1. The keys of an indexed measure, such as `model[:cvar_risk_1_ub]`, already had this form. A frontier adds a parameter under the same key with `_var` at its end.

**These names change.**

| Before | Now |
| --- | --- |
| `model[:mdd_risk_ub]` | `model[:mdd_risk_1_ub]`, with the position of the measure |
| `model[:wr_risk_ub]` | `model[:wr_risk_1_ub]` |
| `model[:wr_risk_ub]` of a measure in the loss tail of a range | `model[:wr_risk_loss_1_ub]`, with the side of the tail and the position of the range |
| `model[:wr_risk_gain_ub]` of a measure in the gain tail of a range | `model[:wr_risk_gain_gain_1_ub]`, in the same form |
| `model[:range_risk_ub]` | `model[:range_risk_1_ub]` |
| `model[:nr_risk_ub]` | `model[:nr_risk_1_ub]` |
| `model[:mdd_risk_ub_var]` and the same entry of each other type | `model[:mdd_risk_1_ub_var]`, with the same index |
| `model[:mdd_risk_settings]` and the same entry of each other type | Gone |

A range type of your own can hold a [`NoRisk`](@ref) or a [`Range`](@ref) in a tail. Its bound key takes the side and the position in the same way, such as `model[:nr_risk_loss_1_ub]` and `model[:range_risk_gain_1_ub]`.

The risk expression keeps its name, such as `model[:mdd_risk]`, because the instances share it.

**This internal function is gone.** `PortfolioOptimisers.set_unindexed_risk_bounds_and_expression!` had one job that `PortfolioOptimisers.set_risk_bounds_and_expression!` now does, with the name `:mdd_risk_` and the index of the measure.

## From v0.77.0 to v0.77.1

### [A constant asset adds nothing to the others](@id migration-next-zero-variance-rule)

A constant asset, such as cash at a constant return, has a variance of exactly zero. Its row of the covariance matrix is zero, so the matrix has no inverse. The readers below take the generalised inverse, which leaves the constant asset out. One reader does not do so yet: the evaluation of a covariance forecast, `covariance_forecast_evaluation`, scores no step whose forecast holds a constant asset.

**The chi-squared radius of an uncertainty set gets smaller with a constant asset.** The estimation error of such an asset is zero, so its axis is not a degree of freedom. Before, the radius of `ChiSquaredKUncertaintyAlgorithm` counted it. Cash then made the set of the other assets wider, and the sampled radius of `NormalKUncertaintyAlgorithm` did not do so. Now the radius is the one of the universe without cash. With four assets and cash at `q = 0.05`, the radius of the mean set is 3.08, where it was 3.33. This changes the mean set and the covariance set of:

- an ellipsoid of `NormalUncertaintySet` or `ARCHUncertaintySet`,
- a norm ball of `NormalUncertaintySet`.

**The ambiguity radius of `ConcentrationRadius` and `DimensionalRateRadius` changes with a constant asset.** Both counted the asset as a dimension of the ball, and averaged its dispersion of zero into the scale. Now both read the assets that move, so the radius is the one of the universe without cash. With four assets of one dispersion and cash, the radius of `ConcentrationRadius` at its defaults was 14 % too small. With a stated `scale`, it was 8 % too large. In `DimensionalRateRadius` the exponent goes from 1/5 to 1/4. For a drawdown measure, an asset whose drawdown is always zero counts as constant. A constant loss, such as cash at a negative rate, counts as constant too, also in `DualNormRadius`, which read a dispersion from its drawdown. When every asset is constant, both give a radius of zero. A stated `scale` gave a positive radius there.

A universe with no constant asset keeps its numbers.

**The means of `BayesStein` and `BodnarOkhrinParolya` do not depend on the number of constant assets.** Both read the number of assets, and counted every constant asset. A further constant asset with the same mean then made the shrinkage of the other assets stronger. Now all the constant assets count as one. With 10 assets that move, 60 observations and 10 halted assets, the median weight of `BayesStein` on the target is 0.50, where it was 0.63. The number of observations that `BodnarOkhrinParolya` needs uses the same count. A shorter window then gives an estimate, when the covariance estimator gives a constant asset a variance of zero, as the default does. A universe with one constant asset, or with none, keeps its numbers.

**The `HillTailDecay` and `RadialTailDecay` rules of a drawdown measure leave out a constant loss.** The drawdown of cash at a negative rate falls on a fixed path. The rules read that path as an asset that moves, and the path has no tail. With five assets, 500 days and cash at -0.0003 a day, the tail index at `alpha = 0.05` changed by a factor between 0.40 and 2.13 for `RadialTailDecay`, and between 0.63 and 1.25, with a median near 0.95, for `HillTailDecay`, over 200 samples. Now the deformation parameter is the one of the universe without cash. A universe whose assets are all constant, with a constant loss among them, had an estimate in both rules. Both now raise a `SingularFitError`, and a solve falls back.

**A constant factor has a loading of zero in `DimensionReductionRegression`.** Before, its loading was rounding noise divided by `eps()`, which could be as large as a true loading. The fitted returns were the same, because the factor does not move. The intercept can change with the loading. A pinned choice, `PinnedChoice`, stores a row of zeros for the factor.

**Correction: the weights of `SchurComplementHierarchicalRiskParity` are not a limit.** The section [An asset of zero risk gets a weight](@ref migration-next-zero-risk-split) says that the weights take the limit of the rule. That is not correct for this optimiser at a `gamma` above zero. As the variance of an asset goes to zero, the limit depends on the path of its correlations, so there is no single limit. The rule is the generalised Schur complement, `A - gamma * B * pinv(C) * B'`. At every split, a constant asset adds nothing to the other half. The weights do not change in this release, only the statement does.

**Correction: some estimates at a zero variance are not a limit.** The section [The variance of a constant asset is exactly zero](@ref migration-next-constant-column-mean) says that a list of estimates takes the limit of a zero variance. For the `VolatilityWeighted` target, that is correct for one constant asset. With more than one, the limit depends on the ratio of the variances, and the equal shares are the rule. For `BayesStein` and `BodnarOkhrinParolya`, the limit depends on the path of the correlations when the constant asset has its mean at the target. The value is that of the generalised inverse. No number moves here.

## From v0.77.1 to v0.77.2

### [The weights that a dynamic weight type gives to a measure](@id migration-next-dynamic-measure-weights)

A [`MeanValue`](@ref), a [`MedianValue`](@ref), a [`StandardDeviationValue`](@ref) and a [`VarianceValue`](@ref) refuse fixed weights that are negative or not finite. Before, they did not check the weights of a `DynamicAbstractWeights`. A negative weight then gave a wrong number with no message. The values 0.2, 0.6 and 0.7 under the weights -1, 1 and 1 had a mean of 1.1.

**This call now raises.** A reduction under a dynamic weight type that gives a negative weight raises a `DomainError`, which names the type, the position and the weight. A weight that is not finite raises a `DomainError` too. Few calls meet that part of the rule, because the constructors of StatsBase refuse such weights first, with an `ArgumentError`, unless you state their sum. A [`StandardisedValue`](@ref) raises these errors too, because it reads two such measures. The library has no dynamic weight type, so only your own type can meet the rule. Give a weight of zero to an observation that the measure must not read.

Each other number keeps every bit.

### [The keywords of a covariance wrapper with `dims = 2`](@id migration-next-wrapper-matrix-keywords)

A [`PortfolioOptimisersCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`GraphicalLassoCovariance`](@ref) and an [`ImpliedVolatility`](@ref) pass the keywords of a call to their inner estimator. With `dims = 2` they turned the returns and left most of the keywords as they were. A mask or an `iv` that you gave in the orientation of the returns then raised a `DimensionMismatch`. With as many observations as assets, it gave a wrong number with no message. They now turn these keywords with the returns, in `cov`, `cor`, `var`, `std` and `variance_series`.

**This call now raises.** Before, a call with `dims = 2` worked only when you gave the keyword as `observations × assets`, against the orientation of `X`. That call now raises a `DimensionMismatch`. With as many observations as assets, it gives another number. Give the keyword in the orientation of `X`. For example, `X` and `iv` are both `observations × assets` here. Change this call:

```julia
ce = PortfolioOptimisersCovariance(;
                                   ce = ImpliedVolatility(; ppy = 252,
                                                          alg = ImpliedVolatilityPremium()))
cov(ce, X'; dims = 2, iv = iv, ivpa = 1.2)
```

to this one:

```julia
cov(ce, X'; dims = 2, iv = iv', ivpa = 1.2)
```

The table gives the keywords that change. With `dims = 1`, no call changes.

| Estimator | Keywords |
| --- | --- |
| `PortfolioOptimisersCovariance` | `iv`, `estimation_mask`, and `active_mask` beside an asset panel |
| `GeodesicShrinkageCovariance`, `GraphicalLassoCovariance` | `iv`, `active_mask`, `estimation_mask` |
| `ImpliedVolatility` | `active_mask` with no asset panel, `estimation_mask`. It turned `iv` before |

A `mean` of `1 × assets` keeps its result, and a `mean` of `assets × 1` now works too.

The `variance_series` of an `ImpliedVolatility` over an asset panel now gives the variance at each row, under [`ImpliedVolatilityPremium`](@ref). It still raises a `DomainError` under [`ImpliedVolatilityRegression`](@ref), the default, because its first rows hold too few observations for the regression. A `PortfolioOptimisersCovariance` or a `GeodesicShrinkageCovariance` over an `ImpliedVolatility` still raises an `IsNonFiniteError` at the first row, where the correlations are not finite. So does a `GraphicalLassoCovariance` whose penalty covers the variances.

## From v0.77.2 to v0.77.3

### [The weight levels of a mix of books](@id migration-next-weight-levels-of-a-mix)

An asset of exactly zero risk takes the whole book of an inverse-risk optimiser, and the weight of each other asset is zero. When [`Stacking`](@ref), [`NestedClustered`](@ref), [`SubsetResampling`](@ref) or [`Blend`](@ref) mixes such a book and cuts that asset with an upper bound, the rest now goes to the other assets by their inverse risks. Before, each other asset got an equal share.

**These numbers move.** The weights of the four optimisers move when a member holds an asset of exactly zero risk and the finaliser changes the mix. [`Stacking`](@ref) also moves with no bound, when its `scale` is zero on each member that the outer book holds: the outer weights `[1, 0]` with `scale = [0, 1]` gave a book of zeros, and they now give the second member. So do the weights of [`HierarchicalRiskParity`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) when a slot of a [`JuMPWeightFinaliser`](@ref) cuts such an asset. A book with no weight of exactly zero keeps every bit.

**Four cases have a rule of their own.**

- Each risk of exactly zero counts as the same small number, in each member and under each measure. A mix of members with risks of a different degree, such as `InverseVolatility(sq = false)` and `InverseVolatility(sq = true)`, keeps this convention. The answer can then differ from the one at a very small variance.
- With a negative outer weight, the assets of positive weight share the rest where that is the limit of the loop of [`IterativeWeightFinaliser`](@ref): no lower bound is negative, and no positive lower bound holds an asset under its share. Another mix with a negative outer weight keeps its answer.
- A member that excludes an asset, with an upper bound of zero or a threshold, gives a mix its ratios when its finaliser is [`IterativeWeightFinaliser`](@ref), [`EntropicWeightFinaliser`](@ref), or a [`JuMPWeightFinaliser`](@ref) with a relative deviation, an entropic, a Tsallis or a log-barrier divergence, and no slot. With another finaliser the member keeps its answer, and the mix can give the excluded asset an equal share of the cut weight. State the bound of zero on the outer optimiser too.
- An algorithm of your own that subtypes `SchurComplementAlgorithm` keeps its answer. Add one method of `PortfolioOptimisers.schur_repair_flag`, and a mix then shares by the ratios of its book:

```julia
PortfolioOptimisers.schur_repair_flag(::MyAlgorithm, flag::Bool, ::Number) = flag
```

**A slot of a [`JuMPWeightFinaliser`](@ref) can need a few solves.** The finaliser has one solve when the assets of zero risk can hold the book inside the slot. Otherwise it has up to two solves for each Weight Level above zero, and one more. A penalty under a norm that is not squared can add one solve. A floor above zero on an asset of positive risk beside such a penalty needs more than one solve in each case.

**A cardinality slot can miss the limit.** With an integer variable the sequence of solves is not always the limit when a slot cuts the assets of zero risk. The finaliser then logs a warning. The book respects the bounds and the slots, but another choice of the assets can be the limit. The docstring of [`solve_finaliser_programme!`](@ref PortfolioOptimisers.solve_finaliser_programme!) states the reason and the numbers. An entropic and a Tsallis divergence keep the exact limit. To state the choice, set an upper bound of zero on each asset that must hold nothing. Do not state it as a row of a linear constraint, because the L1 norm then counts the asset as one that can hold a weight.

**A penalty beside a slot has two forms.** They differ only when a slot cuts the assets of zero risk or a floor holds another asset, under a relative deviation and a norm that is not squared. The new field `pen` of [`ErrorWeightFinaliser`](@ref) picks the form:

- [`LimitPenaltyPlacement`](@ref), the default, gives the exact limit of the programme. The penalty comes before the deviation of the assets of zero risk. Its size has no effect, unless a level between has the order of the penalty and shares its stage.
- [`LevelZeroPenaltyPlacement`](@ref) adds the penalty to the deviation of these assets. The weights then move smoothly with the size of the penalty.

To state a place of your own, subtype [`AbstractPenaltyPlacement`](@ref PortfolioOptimisers.AbstractPenaltyPlacement) and add a method of [`penalty_level`](@ref PortfolioOptimisers.penalty_level).

Take a book that holds `[0.7, 0.3]` in two assets of zero risk. Two other assets have inverse risks in the ratio 1 to 2. A slot holds the first two assets at 0.4 together, and the block has an L2 penalty of 0.5. The default gives `[0.2, 0.2, 0.12, 0.48]`, and the second form gives `[0.19384, 0.20616, 0.12, 0.48]`:

```julia
JuMPWeightFinaliser(; slv = slv, l2 = L2Regularisation(; val = 0.5),
                    alg = ErrorWeightFinaliser(; alg = L2Norm(),
                                               pen = LevelZeroPenaltyPlacement()))
```

The default form adds a quadratic row when a custom objective term is quadratic, or when a quadratic L2 penalty stands beside a custom term or an integer variable. A solver that takes no such row then fails, and the warning names the second form.

**A positional call of [`ErrorWeightFinaliser`](@ref) breaks.** It takes `pen` as a third argument, and the old call raises a `MethodError`. A call with keywords needs no change.

**A positional call of the constructor of seven results breaks.** It takes one argument more, and the old call raises a `MethodError`. The results are [`NaiveOptimisationResult`](@ref), [`HierarchicalResult`](@ref), [`SchurComplementHierarchicalRiskParityResult`](@ref), [`NestedClusteredResult`](@ref), [`StackingResult`](@ref), [`SubsetResamplingResult`](@ref) and [`BlendResult`](@ref). The new argument `wl` comes directly after `w`, and `nothing` is the value of a book with no levels. A call with keywords needs no change:

```julia
NaiveOptimisationResult(pr, wb, fees, retcode, w, wl, imsk, fb)
```

**A result that you saved with an earlier release does not load**, because its type now has one field more. Run the optimisation again, or save the weights and not the result.

## From v0.77.4 to v0.78.0

### [The online step of a prior](@id migration-next-online-step-of-a-prior)

Two estimators have a new field. This breaks their positional constructors, as below. Every call of their keyword constructors stays as it is, and each default keeps the numbers of the release before. Seven results can move, and four cases raise a new error, as the paragraphs below state.

Before, `PriorExpectedReturns` took 1 positional argument and `EmpiricalPrior` took 7:

```julia
PriorExpectedReturns(pe)
EmpiricalPrior(ce, me, horizon, fill_limit, max_scenarios, cache, x_src)
```

Now, write the keyword constructor of `PriorExpectedReturns`, and give `EmpiricalPrior` 8 arguments:

```julia
PriorExpectedReturns(; pe = pe)
EmpiricalPrior(ce, me, horizon, fill_limit, max_scenarios, cache, x_src, nothing)
```

- **[`EmpiricalPrior`](@ref)** has a field `mask_record` after `x_src`, so its positional constructor takes one more argument, and the type has one more type parameter at the end. `partial_fit!` now takes an [`AssetPanel`](@ref) whose estimation mask differs from its active mask. Before, it raised an `ArgumentError`. [`RecordEstimationMask`](@ref) stores the estimation mask at each step.
- **[`PriorExpectedReturns`](@ref)** has a field `rule` after `pe`. The default, [`RefitOnRead`](@ref), is the behaviour of the release before. [`FoldOnStep`](@ref) updates the inner prior at each step.

**A head with no prior records the estimation mask.** The online step of [`EqualWeighted`](@ref), [`RandomWeighted`](@ref), [`BestConstantRebalancedPortfolio`](@ref) or a [`Blend`](@ref) can hold a fallback whose prior reads the estimation mask. So can a step of a [`Pipeline`](@ref) that such a head ends. Before, the call with no data gave that prior the active mask in place of the estimation mask, with no message. It now gives the weights of the batch call, so the weights can move when the two masks differ. No setting gives the old weights back.

**A choice of the first fit stays.** A [`CrossSectionalFactorPrior`](@ref) under [`PinnedChoice`](@ref) now keeps the dropped members of its first fit when another prior holds it and fits it again. Examples are `Online(EntropyPoolingPrior(; pe))` and an [`EmpiricalPrior`](@ref) whose expected returns read it. Before, each call with no data chose again, as [`BatchChoice`](@ref) does. Write `choice = BatchChoice()` for the numbers of the release before.

**A seed window that the step cannot keep raises an error.** A prior that folds its observations fits some members again at each call with no data. A [`SeedWindow`](@ref) in such a member read the last rows, as [`RollingWindow`](@ref) does, with no message. The first step now raises an `ArgumentError` that names the field. Write `RollingWindow()` for the numbers of the release before. For a prior in the expected returns, `rule = FoldOnStep()` keeps the window of the first fit.

The same rule holds for a window that an algorithm of a member holds, such as the variance estimator of an [`ImpliedVolatilityRegression`](@ref), which [`Online`](@ref) refuses too. A co-moment beside a prior under `Online(pe; max_history = n)` is such a member too, because the step does not fold it. So is the regression target of a [`TargetReturnForecast`](@ref) in a [`CrossSectionalFactorPrior`](@ref), such as an [`ElasticNet`](@ref) whose variance estimator holds the window. The first step still takes a window in a Descriptor, and `Online` still takes one in the forecaster that an [`OnlinePortfolioSelection`](@ref) folds.

**A step with no observation keeps a seed window.** The first step can hold no observation that a member reads, because each of its observations has a gap in a shared series, such as the benchmark of an [`ExcessSource`](@ref). Before, such a step spent the window of each [`SeedWindow`](@ref), and the next step read all its rows. The window now cuts the first step that holds an observation, so the estimate can move. No setting gives the old numbers back.

**A co-moment with a state raises beside an empty buffer.** [`Online`](@ref) seeds the buffer of a prior before its first step. A [`HighOrderPriorEstimator`](@ref) over such a buffer took a co-moment that already held a state, and folded the new rows onto the rows of that state, with no message. The first step now raises an `ArgumentError`, as it does beside a prior with no buffer. Give the co-moment with its `cache` at `nothing`.

**A high order prior with no data reads the rows as its batch fit does.** This applies to the online step of a [`HighOrderPriorEstimator`](@ref) whose low order prior reads the active mask, such as one with an exponentially weighted mean and covariance, and whose co-moments fold at each step and have no [`CoveragePolicy`](@ref). Over rows in which each asset has a missing return, the call with no data gave finite low order moments and `NaN` co-moments. It now raises an `IsEmptyError`, as the batch fit does. A second case moves too. When the co-moments price no asset and the call does not refuse the rows, it now gives the `NaN` estimate of the batch fit with a warning, so `mu` and `sigma` are `NaN` too. No setting gives the old numbers back.

**A prior over rows that cover no asset gives `NaN`.** This applies to the online step of an [`EmpiricalPrior`](@ref) whose members all read the active mask themselves, such as one with an exponentially weighted mean and covariance. Over rows in which each asset has a missing return, the call with no data raised an `IsEmptyError`. It now gives the `NaN` estimate of the batch fit. A prior with a plain member still raises the error, as its batch fit does. Test `mu` for `NaN` where your code catches the error.

**The masks of a matrix step have the shape of the matrix.** This applies to `partial_fit!(pe, X; dims = 2)` of an [`EmpiricalPrior`](@ref), where `X` is `assets × observations`. Before, the step turned `X` alone, and read `active_mask` and `estimation_mask` as `observations × assets`. It now turns each mask with `X`. A mask in the old shape raises a `DimensionMismatch`. A square mask in the old shape raises no error, and gives other numbers when it is not symmetric. Give each mask in the shape of `X`:

```julia
partial_fit!(pe, X; dims = 2, active_mask = permutedims(amsk))
```

**The co-moments of a capped prior read its window.** This applies to `HighOrderPriorEstimator(; pe = Online(pe; max_history = n))`. The mean, the covariance and the scenarios read the last `n` observations. A co-moment that folds, such as the default [`Coskewness`](@ref) and [`Cokurtosis`](@ref), read every observation since the first step. It now reads the last `n` too, so `sk`, `V` and `kt` move, and each equals the batch fit of the window. Each call with no data then fits both co-moments over the window. A prior with no `max_history` keeps its numbers. No setting gives the old numbers back.

## From v0.78.0 to v0.78.1

### [An asset that is alone in its industry and the inverse variance metric](@id migration-next-leverage-one-weights)

An asset that is alone in a level of a one-hot factor, such as the only member of an industry, has a leverage of one. The fit of a [`CrossSectionalFactorPrior`](@ref) reproduces its return, so its residual is zero and its idiosyncratic variance states nothing about the asset. [`InverseIdiosyncraticVarianceMetric`](@ref) inverted that variance. It now reads the mark that the fit gives the asset.

**An [`OrthogonalUncertaintySet`](@ref) with its default metric now fits.** Before, [`ucs`](@ref), [`mu_ucs`](@ref) and [`sigma_ucs`](@ref) threw a `DomainError` when such an asset was in the universe, and so did [`optimise`](@ref). A variance of zero at any other asset still throws.

**The new field `leverage_one_variance` states the variance that the set reads for such an asset.** The metric, an [`IdiosyncraticVarianceScaling`](@ref) and a [`ResidualInflation`](@ref) all read the value of the rule.

| Rule | Variance of the asset | When the latest loadings hold another asset of the same level |
| --- | --- | --- |
| [`MeanLeverageOneVariance`](@ref), the default | the mean variance of the other assets | the two assets share the penalty of the pair |
| [`ZeroLeverageOneVariance`](@ref) | zero, so its weight is infinite | the other asset pays the penalty alone |

```julia
OrthogonalUncertaintySet(; leverage_one_variance = ZeroLeverageOneVariance())
```

The two rules give the same sets when the latest loadings hold no other asset of the same level, because the asset then has a direction of the factor span of its own. They can differ when another asset of the industry is outside the estimation universe. They can also differ when an asset enters the industry at the latest observation, because the last fit reads earlier exposures. To write a rule of your own, subtype [`AbstractLeverageOneVariance`](@ref) and add a method to [`leverage_one_variance_value`](@ref).

The sets of an asset that lost its last sibling keep their values to round-off, although its variance is positive. They move only when the loadings of the latest observation hold another asset of the same level. The sets then read the mean variance, and not the variance that decayed.

**A positional call of the constructor takes a seventh argument.** The keyword form does not change.

| Before | Now |
| --- | --- |
| `OrthogonalUncertaintySet(q, method, scaling, kappa, metric, mtx_sqrt)` | `OrthogonalUncertaintySet(q, method, scaling, kappa, metric, mtx_sqrt, MeanLeverageOneVariance())` |

The type of the estimator has a seventh parameter, the last one. The order of the first six does not change.

**The diagnostics that this metric weighs now leave the asset out.** Before, the result depended on the history of the asset:

| History of the asset | Its variance | Weight before | Weight now |
| --- | --- | --- | --- |
| Alone from its first observation | zero | `Inf`, so the asset was left out | `NaN`, so the asset is left out |
| Alone after it had a sibling | positive, and it decays | positive, and it grew | `NaN`, so the asset is left out |

The results of the second row move when you pass `weighting = InverseIdiosyncraticVarianceMetric()` to one of these functions:

- [`exposure_correlation`](@ref), [`exposure_stability`](@ref), [`exposure_dispersion`](@ref), [`exposure_coverage`](@ref) and [`factor_model_summary`](@ref),
- [`forecast_ic`](@ref), [`forecast_coverage`](@ref), [`forecast_calibration`](@ref), [`forecast_holding_period`](@ref), [`forecast_decay`](@ref) and the other diagnostics of a forecast that take `weighting`.

In a panel of 40 assets, an asset that was alone for its last 119 observations held 12.4 % of the weight of the last one. The correlation of the two style exposures there was 0.160 and is now 0.139. The dispersion of the first style was 1.043 and is now 1.071.

**An asset with no return at an observation keeps the mark of its last residual.** Its variance there still comes from the residuals before the gap. When the asset was alone in its industry at the last of them, the fit of a return forecast and the idiosyncratic diagnostics now leave it out too, in a batch fit and in an online step. Before, a variance of zero there threw a `DomainError` in the fit of an [`ExpWeightedReturnForecast`](@ref), and a positive one entered the result.

**The factor returns under [`BlendedInverseVarianceWeights`](@ref) move when an asset is alone in its industry.** The second pass read the variance of the asset as it stood. The asset then took a share of the inverse variance part, and this share grew as the variance decayed. The weights of the other assets changed with it. Now the asset takes its capitalisation weight. The other assets share the rest of the total in the ratios that they have in a universe without it. A fit with one pass keeps its results, and so does a fit where no asset is alone in its industry.

The rule starts one observation after the asset lost its last sibling. At the first observation where the asset is alone, its variance last read a true residual, so the blend still reads that variance.

In a cross-section of 40 assets with `lambda = 0.5`, asset 40 was alone in its industry. Only its variance changes over the rows of this table:

| Variance of asset 40 | Return of the first style before | Now |
| --- | --- | --- |
| 0 | 0.000896 | 0.000805 |
| 1e-9 | 0.000896 | 0.000805 |
| 1e-6 | 0.000829 | 0.000805 |
| 1e-4 | 0.000807 | 0.000805 |
| a universe without asset 40 | 0.000805 | 0.000805 |

The industry keeps its return at each `lambda`. This holds too at the first observation of an asset that lists alone in its industry. Before, `lambda = 1` gave the industry no weight there, because the asset had no variance.

When another asset of the industry lists or comes back, the asset keeps its capitalisation weight for one more observation. The two then share the industry, and at `lambda = 0` their weights are the capitalisation weights. A delisting ends the mark when the variance estimator `ve` drops the history of the asset, as the exponentially weighted estimators do. The asset then lists again as a new asset. A [`SimpleVariance`](@ref) or a [`Covariance`](@ref) with `cvg = CoveragePolicy()` keeps the history. The variance after the new listing then comes from the residuals before the delisting, and the asset keeps its mark until its next residual. The asset can have a finite return while it is inactive, such as that of the day of the delisting. No variance reads that return, so it ends no mark.

The mark comes from the leverage check of the regression, so `CrossSectionalLinearRegression(; leverage = false)` keeps the results of before.

**The block of a [`CrossSectionalFactorPrior`](@ref) holds the active mask of its observations on every fit.** The field `amr` of the [`CrossSectionalFactorModel`](@ref) was `nothing` unless you passed `cache_reg = true`. The keyword now adds the history of the return forecast alone. When you build a block yourself and an inactive asset has a finite residual, pass `amr` too. Without it, each asset counts as active.

**A weight policy of your own that needs a second pass takes one more keyword.** The prior now gives the mask of the first pass to `cs_weights_refine` as `h1`. A method that passes its `kwargs...` to [`variance_series`](@ref) must name `h1`:

```julia
function PortfolioOptimisers.cs_weights_refine(alg::MyWeights, W0, eps, ve, mask;
                                               h1 = nothing, kwargs...)
    V = PortfolioOptimisers.variance_series(ve, eps; dims = 1, kwargs...)
    return my_weights(alg, W0, V, mask, h1)
end
```

## From v0.78.1 to v0.78.2

### [An asset exactly at the coverage floor is admitted](@id migration-next-coverage-floor)

A [`CoveragePolicy`](@ref) admits an asset whose share of observations is at least `min_coverage`. Before, the share was a `Float64` for every type of the floor. `6 / 10` is less than `0.6f0`, so a `Float32` floor of `0.6f0` refused an asset with 6 observations of 10. Now the share has the number type of the floor, and the asset is in the universe.

**These results move, for a `min_coverage` that is not a `Float64` and an asset exactly at the floor.** Its mean and its variance were `NaN`, and are now a number. An optimiser left the asset out, and can now give it a weight, so the weights of the other assets can move too. With a `Float32` floor of two decimals, 46 of the 99 floors had this error. A `Float64` floor admits the same assets as before.

An [`EmpiricalPrior`](@ref) also accepts a `fill_limit` equal to `1 - min_coverage`, such as `fill_limit = 0.2` with `min_coverage = 0.8`. Before, rounding refused it with a `DomainError`.

### [A measure of a path with a failed fold is `NaN`](@id migration-next-failed-fold-measures)

A fold that failed to solve has `NaN` returns, and the series of its path keeps them. Before, a moment measure of the path gave `NaN`, and a tail measure such as [`ConditionalValueatRisk`](@ref) gave a finite number. That number was wrong, because it counted the rows of the failed fold as observations. Now every measure of such a path is `NaN`.

**These results move, for a return series with a `NaN`.** A path in which a fold failed is such a series. So is a series of your own with a gap, and a weight path over a matrix with a gap, also at an asset that the path does not hold.

- [`expected_risk`](@ref) of a prediction, for a tail measure, was a finite number and is now `NaN`.
- [`expected_risk`](@ref) of a weight path that holds the `NaN` weights of a failed fold, for a tail measure, moves in the same way.
- [`rolling_window_measure`](@ref) of a series, and [`plot_rolling_measure`](@ref), give `NaN` at each window that holds a `NaN`, such as a row of a failed fold. The other windows keep their values. A population draws a gap only where no member has a return.
- A search over a [`CombinatorialCrossValidation`](@ref) scores a whole path. A candidate with a failed fold had a finite score under a tail measure, and it could win the search. Its score is now `NaN`, so it cannot win. A search in which every candidate has a failed path now raises an error that names the failure, as it did for a moment measure.
- `cvar` and the measures of `measures` in a [`performance_summary`](@ref) are `NaN`, as the other figures of the returns were.

**The figures of a population keep every observation.** [`plot_drawdowns`](@ref), [`plot_histogram`](@ref) and [`plot_rolling_measure`](@ref) of a [`PopulationPredictionResult`](@ref) draw the mean return of the members at each observation. Before, one failed fold of one member removed its observations from the figure of the whole population. Now the mean at an observation is over the members that have a finite return there. So these three figures move for a population in which a fold of a member failed, and for no other population.

To read a measure over the folds that solved, give it their returns:

```julia
x = mpred.mrd.X
r = ConditionalValueatRisk()
r(x[isfinite.(x)])
```

### [The scenarios of a late listing are complete](@id migration-next-residual-fill)

An asset can list inside the window of a [`CrossSectionalFactorPrior`](@ref), or leave and come back. Before, its scenarios in `pr.X` were `NaN` at the observations at which it was not listed, although the prior gave it a mean and a variance. An asset view of an [`EntropyPoolingPrior`](@ref) raised a `DomainError`, a solve with [`ConditionalValueatRisk`](@ref) failed, and `expected_risk` gave `NaN` or a finite wrong number. Now every asset with a finite mean and variance has finite scenarios.

A scenario is the factor part plus a standardised residual at the latest volatility of the asset. The factor part is known before the listing, and the new field `residual_fill` states the residual:

| Rule | The missing standardised residual is |
| --- | --- |
| [`MeanResidualFill`](@ref), the default | the mean of the standardised residuals of the other assets at that observation |
| [`ZeroResidualFill`](@ref) | zero, so the scenario is the factor part alone |

```julia
CrossSectionalFactorPrior(; residual_fill = ZeroResidualFill(), kwargs...)
```

The factor returns can have a gap too. The factor prior can state no moments for a factor and keep the gaps of its returns. Before, such a gap made the scenarios of that observation `NaN` for every asset, also for an asset with a loading of zero on the factor. Now the gap reaches only the assets that load on the factor. An asset with a loading of zero on it has finite scenarios. An asset that loads on it keeps its `NaN` at the gap, and the prior gives it no variance, so it is not investable.

**These results move, for a panel with an asset that lists late or comes back, or with a factor that has a gap and no moments.** On any other panel, no result moves.

- `pr.X` holds a number at each cell that was `NaN` at an investable asset. No cell that was finite changes, and neither do `mu` and the factor block.
- `sigma` does not change, with one exception. The matrix processing `mp` of the prior gets the scenarios, and a [`LoGo`](@ref) under a [`VariationOfInformationDistance`](@ref) reads their values. `sigma` can then differ, or a fit that failed now gives a result.
- With a factor gap, a solve or a risk measure that gave `NaN` or failed because of it now gives a number.
- A risk measure of the scenarios reads the full sample. On a panel of 40 assets, of which two have 61 and 42 such rows out of 249, equal weights moved so:

| Measure | Before | Now |
| --- | --- | --- |
| [`ValueatRisk`](@ref) | 0.009807 | 0.011375 |
| [`ConditionalValueatRisk`](@ref) | 0.011825 | 0.013981 |
| [`ValueatRiskRange`](@ref) | 0.020247 | 0.022332 |
| [`ConditionalValueatRiskRange`](@ref) and [`GenericValueatRiskRange`](@ref) | 0.025087 | 0.028118 |
| [`RiskRatio`](@ref) and [`NonOptimisationRiskRatio`](@ref) | 0.004768 | 0.004033 |

- `risk_contribution` moves for the same measures. Most other measures of the scenarios were `NaN`, and are now a number.
- A solve that failed on such a panel now gives weights. A hierarchical optimiser that clusters on the scenarios of the prior now holds the asset. Before, it left the asset out.

**A positional call of the constructor takes one more argument.** `residual_fill` comes after `l1mask`, so the constructor takes 35 arguments and not 34. The keyword constructor keeps every call.

**The factor co-moments of a [`HighOrderFactorPriorEstimator`](@ref) read no keyword of the assets.** `iv` and `ivpa` describe the assets. Before, a mean of `ske` or `kte` that reads an [`ImpliedVolatility`](@ref) took them for the factors when the sizes agreed. Now such a fit raises an `IsNothingError`, also when you gave the implied volatilities of the factors.

**A value-level verb names a gap in the scenarios of a prior result.** A prior result that you build by hand can still hold a `NaN` at an asset with a finite mean and variance. Before, `expected_risk(r, w, pr)` read it, and gave `NaN` or a finite wrong number. Now the verb sets the gap to zero, as it does for a [`ReturnsResult`](@ref). It names the asset in a warning when the weights hold it, and it raises an `ArgumentError` under `strict = true`. The verbs are [`expected_risk`](@ref), [`risk_contribution`](@ref), [`risk_gradient`](@ref), [`factor_risk_contribution`](@ref), [`expected_return`](@ref), [`expected_ratio`](@ref), [`expected_risk_ret_ratio`](@ref), [`expected_sric`](@ref) and [`expected_risk_ret_sric`](@ref), and the plots that read a prior result. [`plot_efficient_frontier`](@ref) takes `strict` with a vector of results and a [`ReturnsResult`](@ref) too.

## From v0.78.2 to v0.79.0

### [A mean is a row or a column](@id migration-next-mean-shape)

`mean(me, X; dims)` now returns the shape of `Statistics.mean(X; dims)` for each expected returns estimator of the library: `1 × N` at `dims = 1`, and `N × 1` at `dims = 2`. `mean(me)`, which reads a folded estimator with no data, returns the `1 × N` row of `mean(me, X)`.

Before, these calls returned a vector of length `N`:

- `mean(EquilibriumExpectedReturns(), X; dims)`
- `mean(ExpWeightedExpectedReturns(), X; dims)`, with and without a `pnl` argument
- `mean(VarianceExpectedReturns(; ce), X; dims)` and `mean(StandardDeviationExpectedReturns(; ce), X; dims)`, when `ce` is an [`ExpWeightedVariance`](@ref), a [`RegimeAdjustedExpWeightedVariance`](@ref), or a [`WindowedVariance`](@ref) around one of them
- `mean(ExcessExpectedReturns(; me), X; dims)` and `mean(WindowedExpectedReturns(; me), X; dims)` around one of these estimators
- `mean(me)` and `mean(me, state)` of a folded [`ExpWeightedExpectedReturns`](@ref) or [`SimpleExpectedReturns`](@ref), and `mean(me)` of a folded [`WindowedExpectedReturns`](@ref) with a [`SeedWindow`](@ref) around one of them

**These calls change.** Code that reads the mean as a vector takes `vec` of it:

```julia
me = EquilibriumExpectedReturns()
mu = vec(mean(me, X))
```

Before, `mean(me, X)` alone gave the vector.

**An expression of your own can give another shape with no error.** `mean(me, X) .+ v`, with a vector `v` of length `N`, was a vector and is now an `N × N` matrix. `X .- mean(me, X)` threw, or gave a wrong matrix with as many observations as assets, and now subtracts the mean of each asset. An index such as `mean(me, X)[3]` gives the same number as before.

No number moves. The priors, the moment estimators, the uncertainty sets and the portfolio rules read the mean of each asset as before. An expected returns estimator of your own that returns a vector still works in them.

## From v0.79.0 to v0.79.1

### [The gaps and the location of a nested covariance estimator](@id migration-next-covariance-wrapper-gaps)

`CorrelationCovariance`, `GeodesicShrinkageCovariance`, `GraphicalLassoCovariance`, `WindowedCovariance` and `ImpliedVolatility` hold another covariance estimator. That inner estimator now states the location that the forecast is about. In the first four, it also decides what a gap in the returns does. Before, the outer estimator answered some of these questions itself, and its answer was wrong. `ImpliedVolatility` still reduces a panel to the assets with no gap, and it still refuses a gapped matrix.

With an inner estimator of the library and `dims = 1`, a sample with no gap and no mask keeps every bit of its `cov`, `cor`, `var` and `std`. The exception is an `ImpliedVolatility` over constant returns, below. One case with an inner estimator of your own moves too. `var` and `std` of a `WindowedCovariance` over an asset panel now call the `var` of the inner estimator. Before, they took the diagonal of its `cov`. The two differ when your `var` is not that diagonal.

**An `ImpliedVolatility` gives no variance to an asset with no correlation.** An asset with constant returns has no correlation, and no asset has one in a sample of one row. The `cov`, `var` and `std` of such an asset are now `NaN`, with a panel or with none, so a prior does not price it. Before, the matrix held the implied variance on the diagonal of a row of `NaN`. An implied volatility of zero keeps its variance of zero.

**These numbers move**, on an asset panel with gaps or with a mask that excludes a cell:

- `var` and `std` of a `WindowedCovariance`. A gap outside the window no longer removes the asset, so the variance is the diagonal of the `cov` of the same estimator. With a regime-adjusted inner estimator, `var` now reads the estimation mask too.
- Every verb of a `CorrelationCovariance` over a mask-aware or a windowed estimator, and a prior that holds one. The inner estimator now reads the gaps. Before, an asset with one gap was `NaN`.
- `variance_series` of a `GeodesicShrinkageCovariance` or a `CorrelationCovariance` over a windowed estimator. A gap before the window no longer removes the asset.
- `variance_series` of a `WindowedCovariance` over a `BlockDiagonalCovariance` with `links = nothing`, in a call with a matrix `groups` and no asset panel. A row whose window ends with no group is the variance of the inner estimator, as `var` of the same rows is. Before, it was `NaN`. This one needs no gap.
- `variance_series(ce, X, nothing)` of a `WindowedCovariance` or a `WindowedVariance` over an estimator that refuses a gap, such as `Covariance()`, and of a `GraphicalLassoCovariance` over one of them. A gap removes its asset from the windows that hold it, as `var(ce, X, nothing)` does. Before, the call raised an error.
- `cov` and `cor` of a `BlockDiagonalCovariance` over a `GraphicalLassoCovariance` that holds a `WindowedCovariance` or an exponentially weighted estimator. The fit of a pair on its shared rows now reads the window of the whole sample, and no longer the `min_obs` of the inner estimator, as with the other wrappers.
- `CrossSectionalFactorPrior` whose `ce` is a `WindowedCovariance` over a gap-aware estimator. A gap is now a gap. Before, the prior wrote a zero in it.
- `prior` of a returns matrix for a `HighOrderPriorEstimator`, with an `active_mask` and an entropy pooling or an opinion pooling prior that keeps only the last rows as scenarios. The co-moments now read the mask over those rows, as they read a panel. Before, an asset that is inactive only before them was `NaN` in `kt` and `sk`.
- `prior` of a `HighOrderFactorPriorEstimator` with as many factors as assets, an `active_mask`, and a `Coskewness` or a `Cokurtosis` with a `CoveragePolicy`. The co-moments of the factors no longer read the mask of the assets.
- A clustering, a network or a seriation whose `ce` is a `WindowedCovariance` over a gap-aware estimator. An asset with a gap now stays in the graph. Before, a fit dropped it with a warning, and a direct call raised an error.

**The forecast location moves**, with gaps or without. `forecast_location` and `covariance_forecast_evaluation` of these estimators, and of a `GeneralCovariance` over an estimator of the library, now centre the realised returns on the location of the inner estimator, over the observations of its window. Before, most of them centred on the mean of the whole sample. An evaluation over an inner estimator with `PreCentred()` centring moves most, because its location is zero.

**The intercept of a `DimensionReductionRegression` moves** when its `ve` is a `GeodesicShrinkageCovariance`, a `GraphicalLassoCovariance` or a `BlockDiagonalCovariance` over a `Covariance` with a mean estimator of its own. The regression now standardises about that mean.

**These calls now have an answer.** Before, each one raised an error:

- `cov` and `cor` of a `PortfolioOptimisersCovariance` around a `WindowedCovariance` over a gap-aware estimator, on returns with gaps.
- `forecast_location` of a weighted `Covariance` with a `CoveragePolicy`, and an evaluation of it. The location is the weighted mean of each asset over its own valid observations.
- `variance_series` of an estimator that gives a matrix `groups` to a `BlockDiagonalCovariance` with `links = nothing` in its `ce`, its `me` or its `ve`, such as a `Covariance`. A row with no group is `NaN`. The call can have an asset panel or none.
- `cov`, and `variance_series` with a panel or with none, of a `PortfolioOptimisersCovariance`, a `GeodesicShrinkageCovariance` or a `GraphicalLassoCovariance` over an `ImpliedVolatility`, when an asset has constant returns, and at the first row of the series. The assets with no correlation are `NaN`, and the matrix processing takes the others.
- `prior` of a `HighOrderFactorPriorEstimator` with an `active_mask` that excludes a cell. The mask describes the assets, and the co-moments of the factors no longer read it.
- Every moment over an asset panel with a gap and a `mean`, or an `estimation_mask`, that holds each asset. The estimator now gets the values of the assets that it fits.
- `ImpliedVolatility` over an asset panel, around a `BlockDiagonalCovariance`, with the codes `groups` and a gap, or with the name of a field of the panel in `group`.
- A call with `dims = 2` and a keyword of the table below, with the axes of the returns matrix that you pass. When the number of observations is the number of assets, the call raised no error and read the keyword with its axes swapped.

**With `dims = 2`, turn each mask, `iv` and a matrix `groups` as you turn the returns matrix.** The estimators of the table read them as `observations × assets` before, also with `dims = 2`. Such a call now raises a `DimensionMismatch`. When the number of observations is the number of assets, it raises no error and the result is wrong.

| Estimator | Keywords |
| --- | --- |
| `GerberCovariance`, `SmythBrobyCovariance`, `GerberIQCovariance` | `active_mask` and `mean`, for a `ve` or a `me` that reads it |
| `Coskewness`, `Cokurtosis` | `mean` |
| `TylerCovariance`, `SCovariance`, `MMCovariance`, `MinimumCovarianceDeterminant` | `active_mask`, `estimation_mask`, `iv` and a matrix `groups`, for a `me` or a `ve` that reads it |
| `prior` of a returns matrix, for `EmpiricalPrior`, the high order, Black-Litterman, entropy pooling and opinion pooling priors | `active_mask`, `estimation_mask`, `iv`, a matrix `groups`, and `E` for a prior that they hold |
| `prior` of a returns matrix, for `CrossSectionalFactorPrior` | `iv` |

So change the call from this form:

```julia
prior(EmpiricalPrior(; ce), transpose(X); dims = 2, active_mask = A)
```

to this one:

```julia
prior(EmpiricalPrior(; ce), transpose(X); dims = 2, active_mask = transpose(A))
```

A `mean` of `1 × assets` with `dims = 2` keeps its result.

**These calls now raise an error.** Before, each one gave a result:

- A windowed estimator, and `variance_series` of any estimator that refits each row, with a mask, `iv` or a matrix `groups` that has more or fewer observations than the returns. The error is a `DimensionMismatch`. Before, a longer keyword was cut to the first rows with no message, and these can be the wrong ones. Pass the rows of the keyword that belong to the returns. A windowed estimator, and each row of its `variance_series`, refuse an asset panel with another number of observations than the returns in the same way.
- `prior` of a `HighOrderPriorEstimator` over a prior that keeps only the last rows as scenarios, with a mask, `iv`, a matrix `groups` or an asset panel that has more or fewer observations than the returns. The error is a `DimensionMismatch`.
- `prior` of an `OpinionPoolingPrior` whose `pe1` drops scenarios, with a windowed `ce` or `me` in another prior of the pool, and a mask or an asset panel. The error is a `DimensionMismatch`. Before, the window read the wrong rows of the mask.
- A `Covariance` over a `GeodesicShrinkageCovariance`, a `GraphicalLassoCovariance`, a `CorrelationCovariance` or a `BlockDiagonalCovariance` that holds a robust estimator refuses a sample with too few observations for the centre of its `me`, with a `DomainError`. A `Covariance` over the robust estimator itself already refused it.
- `ExpWeightedVolatility` and `ExpWeightedResidualVolatility`, and their downside forms, refuse a `ce` that is a `CorrelationCovariance` or holds one, with an `ArgumentError`. Each variance of a correlation matrix is one, so the Descriptor was constant. Pass the estimator inside the `CorrelationCovariance`.

## From v0.79.1 to v0.79.2

### [A seed window in an online selection head](@id migration-next-seed-window-in-an-online-selection-head)

An [`OnlinePortfolioSelection`](@ref) fits some of its estimators again over its rows at each step. A [`SeedWindow`](@ref) keeps the window of the first fit, and a new fit has no first fit to remember. Before, such a window rolled with each row, as a [`RollingWindow`](@ref) does, with no message. Now, the constructor raises an `ArgumentError` that names the field.

This call rolled the window before, and now raises an `ArgumentError` that names `me.pe.me.rule`:

```julia
mean_of(rule) = WindowedExpectedReturns(; me = ExpWeightedExpectedReturns(), window = 60,
                                        rule = rule)
ForecastReversion(; me = PriorExpectedReturns(; pe = EmpiricalPrior(; me = mean_of(SeedWindow()))))
```

This one gives the same numbers as before:

```julia
ForecastReversion(; me = PriorExpectedReturns(; pe = EmpiricalPrior(; me = mean_of(RollingWindow()))))
```

Write `RollingWindow()`, or leave out `rule`, for the numbers of the release before. The check applies to these estimators, at any depth:

- the forecaster of [`ForecastReversion`](@ref), [`ForecastTracking`](@ref), [`KernelTrendTracking`](@ref), [`TransactionCostOptimisation`](@ref), [`ShortTermSparsePortfolio`](@ref) or [`ForecastGradient`](@ref), when it does not fold;
- the measures and the prior of a [`RiskLoss`](@ref);
- the prior, the constraints, the risk ceilings and the return floor of a [`ProgrammeAllocationSet`](@ref);
- the optimiser of a [`FollowTheLeader`](@ref), and each member of its fallback chain.

The check also refuses a window in a Descriptor or in the regression `cre` of a [`CrossSectionalFactorPrior`](@ref) in one of these estimators, as [`Online`](@ref) does. That window belongs to one observation, and `RollingWindow()` gives the same numbers there too.

A forecaster that folds, such as `mean_of(SeedWindow())` itself, keeps the window of its first fit, and its numbers do not move.

A [`TimeDependent`](@ref) schedule in one of these estimators is checked too. The constructor checks each value that the schedule states, and the fold checks the value of a function. [`Online`](@ref) now also finds a seed window in a schedule that is a constant function, such as `TimeDependent(Returns(pe))`.

## From v0.79.3 to v0.80.0

### [A group of a UniverseSets does not have the name of an asset](@id migration-next-group-name-of-an-asset)

[`UniverseSets`](@ref) now throws an `ArgumentError` when a key of `dict` is also a name on an axis: the assets, the time-series factors, the cross-sectional factors or the non-investable names. Before, such a name meant the asset in a weight bound, and the members of the group in a linear constraint or a view, with no message.

```julia
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A" => ["B", "C"]))
```

With these sets, the weight bound `"A" => 0.3` capped `A`, and the linear constraint `"A <= 0.3"` capped `B + C`. Give the group another name, and write that name where you mean the group:

```julia
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A_group" => ["B", "C"]))
LinearConstraintEstimator(; val = "A_group <= 0.3")
LinearConstraintEstimator(; val = "A <= 0.3")
```

The first constraint caps `B + C`, and the second one now caps `A`.

A group that holds only the asset of its own name, `"A" => ["A"]`, stays valid.

The values of the seven key fields are reserved, also when `dict` does not hold them: `xkey`, `uxkey`, `tfkey`, `utfkey`, `cfkey`, `ucfkey` and `nikey`. No asset, factor or label of a partition is equal to one of them. With the default keys, this call now throws, because `"ni"` is the value of `nikey`:

```julia
UniverseSets(; dict = Dict("nx" => ["ni", "B"]))
```

Pass another key. The name `"ni"` is then valid, and `"non_investable"` is reserved:

```julia
UniverseSets(; nikey = "non_investable", dict = Dict("nx" => ["ni", "B"]))
```

Each entry of `dict` that starts with the old key takes the new key too. With an asset `"nx"`, both the asset universe and its partition move:

```julia
UniverseSets(; xkey = "assets", dict = Dict("assets" => ["nx", "B"], "assets_sector" => ["Tech", "Energy"]))
```

Under the old key `"nx_sector"`, the partition is a plain group, and a view does not cut it. A name that only starts with a key, such as `"nxt"`, is valid. A constraint step of a [`Pipeline`](@ref) that builds its own sets picks keys that no asset, factor or node of the returns has, so it needs no change.

A key that starts with `uxkey`, `utfkey` or `ucfkey` must list each entry of its partition once. Before, any list was valid, and a view wrote the asset group again from its partition, so a constraint on it changed its meaning. The order is free:

```julia
sectors = ["Tech", "Energy", "Tech"]
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "nx_sector" => sectors, "ux_sector" => ["Energy", "Tech"]))
```

A result can move when the list is not in the order of `unique(sectors)`, as here. A sub-group limit with `key = "ux_sector"` acted on the wrong sector. These thresholds give `Energy` at least 0.2 and `Tech` at least 0.1 when the sector is held, and before they gave `Tech` 0.2 and `Energy` 0.1:

```julia
sglt = ThresholdEstimator(; val = ["Energy" => 0.2, "Tech" => 0.1], key = "ux_sector")
sgmtx = AssetSetsMatrixEstimator(; val = "nx_sector")
```

[`asset_sets_matrix`](@ref) gives its rows in the order of the list, so the first row is now `Energy`. A view keeps the order of the list too, and leaves out a sector that has no asset. Before, a view put the sectors in the order of their first use, so a list in the order of `unique` can also have another order in a fold or a cluster. Its limits act on the same sectors as before, and the solver can move a weight in the last digits. If you give a sub-group limit as a plain vector of numbers, or read the rows of the matrix by position, write the numbers in the order of the list.

The field `on` of an [`AssetSetsMatrixEstimator`](@ref) now keeps a row for each entry of the list, when the sets hold one. Before, it dropped the row of a sector with none of the named assets, so a threshold with `key = "ux_sector"` could act on the wrong sector. The row of such a sector is now zero, and its number limits nothing. If you wrote the numbers for the rows that remained, write one number for each entry of the list. A concentration limit needs no change.

A sub-group threshold in `slt`, `sst`, `sglt` or `sgst` keeps its numbers when an asset leaves the universe, because it has one number for each sub-group. Before, the fit raised a `BoundsError`. A vector of numbers that does not have one for each sub-group now raises a `DimensionMismatch`, where some long-only models read the first numbers and ignored the rest. A cluster of a [`NestedClustered`](@ref), or another view, can leave out a whole sector. The list loses that sector there and a plain vector keeps its number, so the vector raises a `DimensionMismatch`. Before, the number of one sector could act on another. Write the names, as in `["Energy" => 0.2, "Tech" => 0.1]`.

The outer optimiser of a [`NestedClustered`](@ref) sees one synthetic asset for each cluster, with the names `"_1"`, `"_2"` and so on. The fit writes these names into the sets of the outer optimiser. A group with such a name, unless it is `"_1" => ["_1"]`, raises an `ArgumentError` there. Give the group another name. The outer sets also raise when they hold the group of all assets, `"ux" => names`, because it does not list the synthetic assets. This happens when the inner and the outer optimiser share one `UniverseSets` with that group. Give the outer optimiser sets with no `"ux"` entry. Both errors come from `optimise`, after the clustering and before the first inner solve.

[`cross_sectional_factor_sets`](@ref) follows the same rule, because it writes one group for each family of factors. Rename a family that has the name of an asset, or a group that has the name of a factor.

## From v0.80.1 to v0.81.0

### [A variance is a row or a column](@id migration-next-variance-shape)

`var(ve, X; dims)` and `std(ve, X; dims)` now return the shape of `Statistics.var(X; dims)` for each variance estimator and each covariance estimator of the library: `1 × N` at `dims = 1`, and `N × 1` at `dims = 2`. `var(ve)` and `std(ve)`, which read a folded estimator with no data, return the `1 × N` row of `var(ve, X)`.

Before, these calls returned a vector of length `N`:

- `var(ve, X; dims)` and `std(ve, X; dims)`, with and without a `pnl` argument, when `ve` is an [`ExpWeightedVariance`](@ref), a [`RegimeAdjustedExpWeightedVariance`](@ref), or a [`WindowedVariance`](@ref) around one of them
- `var(ve)`, `std(ve)`, `var(ve, state)` and `std(ve, state)` of a folded [`SimpleVariance`](@ref), `ExpWeightedVariance` or `RegimeAdjustedExpWeightedVariance`, and `var(ve)` and `std(ve)` of a folded `WindowedVariance` with a [`SeedWindow`](@ref)
- `var(ve)` and `std(ve)` of a `WindowedVariance` with a [`RollingWindow`](@ref) in an [`Online`](@ref) wrapper, around an `ExpWeightedVariance` or a `RegimeAdjustedExpWeightedVariance`
- `var(ce)` and `std(ce)` of a folded covariance estimator, such as [`Covariance`](@ref), and of one in an `Online` wrapper
- `warmup_variance(ve)` of each estimator whose `var(ve)` changes, which includes a folded covariance estimator and a folded `WindowedVariance` with a `SeedWindow`

**These calls change.** Code that reads the variance as a vector takes `vec` of it:

```julia
ve = ExpWeightedVariance()
s2 = vec(var(ve, X))
```

Before, `var(ve, X)` alone gave the vector.

**An expression of your own can give another shape with no error.** `var(ve, X) .* w`, with a vector `w` of length `N`, was a vector and is now an `N × N` matrix. `X ./ std(ve, X)` threw, or gave a wrong matrix with as many observations as assets, and now divides each asset by its own deviation. An index such as `var(ve, X)[3]` gives the same number as before.

**A call that threw now works.** An [`ImpliedVolatilityRegression`](@ref) takes an `ExpWeightedVariance` or a `RegimeAdjustedExpWeightedVariance` in `ve`, when its `min_obs` is not more than the window `ws`. Before, `cov(ImpliedVolatility(; ppy, alg = ImpliedVolatilityRegression(; ve)), X; iv)` raised a `DimensionMismatch`.

No number moves. The priors, the covariance estimators, the regressions and the variance series read the variance of each asset as before. A variance estimator of your own that returns a vector still works in them.

## From v0.81.0 to v0.81.1

### [The variance of an asset that was alone in its industry](@id migration-next-lone-asset-variance)

A cross-sectional regression reproduces the return of an asset that is the only member of its industry, so the residual of that asset is zero. The second pass of [`BlendedInverseVarianceWeights`](@ref) read those zeros as observations of the variance. When a second asset joined the industry, the variance of the first one was far too small, and its weight was far too large. The second pass now reads each such residual as a gap.

The same change states how the second pass weighs an asset that has no variance yet, such as a new listing. The new field `inverse_variance_fill` holds the rule, and the default moves the weights of new listings.

**Weights and factor returns that move.** They move in a [`CrossSectionalFactorPrior`](@ref) with [`BlendedInverseVarianceWeights`](@ref) and a `lambda` above zero, in two cases:

- An asset was alone in a level of a factor at one observation or more. This holds under each rule.
- An asset has no variance estimate at an observation where other assets have one. Each new listing is such an asset until the variance estimator `ve` has enough of its residuals. This holds under the default rule.

| `inverse_variance_fill` | Weight of an asset with no variance |
| --- | --- |
| [`CapitalisationInverseVarianceFill`](@ref), the default | Its whole capitalisation weight, at each `lambda` |
| [`ZeroInverseVarianceFill`](@ref) | The share `1 - lambda` of its capitalisation weight, as before for a new listing |

The rule reads no history. A new listing, an asset that lists again after a delisting, and an asset that was alone get the same answer. Take two assets of equal capitalisation that are the only members of an industry, have no variance, and return 2 % and -1 %. The return of the industry is 0.5 % at each `lambda` under the default. Under [`ZeroInverseVarianceFill`](@ref) the industry has no weight at `lambda = 1`, so it has no return there.

The weights of an asset with a capitalisation share of 2.66 %, which was alone from the first observation. The default `ve` gives it a variance after 40 true residuals:

| `lambda` | Observations after a sibling joins | Weight before | Weight now | Weight with `ZeroInverseVarianceFill()` |
| --- | --- | --- | --- | --- |
| 0.5 | 1 | 14.09 % | 2.66 % | 1.33 % |
| 0.5 | 20 | 5.83 % | 2.66 % | 1.33 % |
| 0.5 | 40 | 4.09 % | 2.80 % | 2.80 % |
| 1 | 1 | 25.51 % | 2.66 % | 0 % |

The weight has a step at the observation where the variance arrives. The same asset, and an asset of the same share that is a new listing beside other members of its industry:

| Asset | `lambda` | Step under the default | Step under [`ZeroInverseVarianceFill`](@ref) |
| --- | --- | --- | --- |
| Alone until a sibling joins | 0.5 | 2.66 % to 2.80 % | 1.33 % to 2.80 % |
| Alone until a sibling joins | 1 | 2.66 % to 2.95 % | 0 % to 2.95 % |
| New listing | 0.5 | 2.66 % to 2.28 % | 1.33 % to 2.28 % |
| New listing | 1 | 2.66 % to 1.89 % | 0 % to 1.89 % |

The step is proportional to `lambda`. It is zero under the default when the share of the asset in the inverse variances is its share of the capitalisation.

**How to get the old numbers back.** State the rule:

```julia
BlendedInverseVarianceWeights(; lambda = 0.5,
                              inverse_variance_fill = ZeroInverseVarianceFill())
```

This gives the old weights and factor returns of a model in which no asset was alone in a level. No setting brings back the weights that came from the zeros of an asset that was alone.

[`MarketCapWeights`](@ref), the default, has one pass, so its weights and factor returns do not move.

**A window of indices.** A [`WindowedVariance`](@ref) with a vector of indices as its window can read only observations at which the asset was alone. With an inner estimator that reads a gap, such as `SimpleVariance(; cvg = CoveragePolicy())`, the asset then has no variance, and takes its weight from the rule. The blend gave it a weight that no residual supported. [`forecast_idiosyncratic_variances`](@ref) and the idiosyncratic diagnostics leave out the zero variance of such an asset, where they raised a `DomainError`. A factor model does not hold its variance estimator, so these functions cannot find the cause of a zero. An exact zero that comes from bad data, at an asset that was alone before, is also left out and raises no error. A zero at an asset that was never alone still raises.

**A variance estimator that reads no gap now raises.** A plain [`SimpleVariance`](@ref) as `ve`, with [`BlendedInverseVarianceWeights`](@ref) and an asset that is alone in a level, raises an [`IsNonFiniteError`](@ref) that names the asset and the observation. The same holds for each estimator for which [`reads_active_mask`](@ref) answers `false`, such as [`Covariance`](@ref) or a [`WindowedVariance`](@ref) around a plain one. An estimator of your own that reads a gap adds a method of [`reads_active_mask`](@ref) that returns `true`. A fit on a part of the assets can leave an asset alone, so a model that fits on every asset can raise there. Give the estimator a coverage policy, for example in place of `ve = SimpleVariance()`:

```julia
CrossSectionalFactorPrior(; factors, wa = BlendedInverseVarianceWeights(; lambda = 0.5),
                          ve = SimpleVariance(; cvg = CoveragePolicy()))
```

**A new field for the variance that the prior reports.** `variance_l1mask` states how the idiosyncratic variance history of the prior reads the residual of such an asset:

| `variance_l1mask` | While the asset is alone | After a sibling joins |
| --- | --- | --- |
| [`UnmaskedLeverageOne`](@ref), the default and the old answer | The variance falls to zero, because the variance of its industry holds the whole risk | The idiosyncratic variance is too small until `ve` forgets the zeros. The variance of the industry holds the rest while the factor prior remembers the same observations |
| [`MaskedLeverageOne`](@ref) | The variance keeps the last value that true residuals gave. An asset that never had one is not investable | The variance rests on true residuals alone |

**Positional constructors.** [`CrossSectionalFactorPrior`](@ref) takes `variance_l1mask` directly after `l1mask`, and [`CrossSectionalFactorModel`](@ref) takes it as its last argument. [`BlendedInverseVarianceWeights`](@ref) takes `inverse_variance_fill` as its last argument. A keyword call does not change. A carry state that you saved with an earlier version does not load, so fit the prior again.

## From v0.81.1 to v0.81.2

### [The edges of a search, a price series and a split](@id migration-next-search-and-split-edges)

Each part of this page corrects a result that was wrong, or refuses an input that gave a wrong result with no message. A search with finite scores, series with one row for each timestamp, sizes in `Int` and a default `max_comb` keep their results.

**An infinite score of a search is a true value.** A ratio of return to risk is `Inf` in a fold with a gain and a risk of exactly zero, for example a [`MaximumDrawdown`](@ref) over a fold in which the portfolio only rises. A search left such a candidate out, as if its fold had failed, so the best candidate lost. Only `NaN` marks a failed fold now:

- A grid search or a randomised search ranks a candidate with an infinite score. `Inf` comes first and `-Inf` comes last.
- [`sort_by_measure`](@ref) ranks a path or a portfolio with an infinite measure too. Before, it put each measure that is not finite at the end.
- The search calls your own scorer that returns values with each column that holds no `NaN`, so the matrix can hold an infinite score. A mean over `Inf` and `-Inf` is `NaN`, and the search leaves that candidate out.
- A scorer that returns the index of a winner receives the same columns without those that hold both `Inf` and `-Inf`, so its mean of each column has a value. The search takes the index as it is. `argmax` ranks a `NaN` first, so return values when your scorer can give a `NaN` for one infinite score, as a standard deviation does.
- When a column holds both signs, the search calls a function that returns values two times: without these columns, to learn the form of the return, and then with them. The search uses the second result. A subtype with a method of `candidate_scores` gets one call.

These calls now raise an error:

- A search in which each candidate that finished has the value `NaN`, or holds both `Inf` and `-Inf` under a scorer that returns an index.
- A blend that weights its candidates with [`ProportionalScoreWeight`](@ref) or [`ExponentialScoreWeight`](@ref), when a candidate that it keeps has an infinite score. An infinite score has no share. Use [`LinearRankWeight`](@ref), [`InverseRankWeight`](@ref) or the default `scale = nothing`, or leave the candidate out of `ranks`.
- [`PricesResult`](@ref) and [`price_ingestion`](@ref) with a repeated timestamp in `F`, `B`, `E` or `iv`. Before, the join kept the first of the two rows and dropped the other with no message.
- [`brinson_attribution`](@ref) with a repeated timestamp in the prices. Before, the start of the window read the first of the two rows and the end read the last.
- [`price_ingestion`](@ref) with a repeated timestamp in `X` and a `collapse_args`. The check now runs before the collapse, which put the two rows into one period.
- [`KFold`](@ref) and [`CombinatorialCrossValidation`](@ref) with a purge and an embargo whose sum is not smaller than the smallest fold, when a size has a narrow or an unsigned type. The same size in `Int` raised this error before.
- [`DateWalkForward`](@ref) with a purge in such a type that leaves a fold no training row. The same purge in `Int` raised this error before.
- [`MultipleRandomised`](@ref) and [`SubsetResampling`](@ref) with a count below the least one in an unsigned type, such as `n_subsets = UInt64(1)`. Before, the subtraction wrapped and the check passed.

Keep one row for each timestamp before you build the prices. The message names the series and the first timestamp that repeats:

```julia
F = F[unique(i -> timestamp(F)[i], eachindex(timestamp(F)))]
```

**A fold size in a narrow or an unsigned type gives the folds of the same size in `Int`.** The schemes added and subtracted their sizes in the type that you gave, so a sum above its largest value wrapped. `KFold(; n = Int8(3), purged_size = Int8(70), embargo_size = Int8(70))` accepted a gap of 140 rows over folds of 84 rows, and [`IndexWalkForward`](@ref) with such a size raised a `BoundsError`. Each scheme still holds the size in your type. `n_splits` of a [`HindsightSplit`](@ref) whose `start` is more than one row after the last row is now zero. It was a negative number.

**The subsets of one draw are always distinct.** Above `max_comb` possible subsets, [`SubsetResampling`](@ref) drew each subset alone, and two of them could be equal. It draws a repeated subset again now, and it gives no warning. A `seed` gives the same subsets as before while no subset repeats, and other subsets from the first repeat on. With the default `max_comb` a repeat is very unlikely. `max_comb` can be a `BigInt` above `typemax(Int)`, which raised an `InexactError` before.

## From v0.81.2 to v0.82.0

### [One slot for the idiosyncratic correlations](@id migration-next-idiosyncratic-covariance-slot)

[`CrossSectionalFactorPrior`](@ref) no longer has the fields `t` and `pdm`. Its field `ce` states the whole rule of the correlations between idiosyncratic returns, and its default is `nothing`.

| Before | Now |
| --- | --- |
| `CrossSectionalFactorPrior(; factors)` | The same call, with the same result |
| `CrossSectionalFactorPrior(; factors, ce)`, with no `t` | `CrossSectionalFactorPrior(; factors)`, with `ce = nothing`: the prior did not read `ce` |
| `CrossSectionalFactorPrior(; factors, t = 0.0)` | `CrossSectionalFactorPrior(; factors)`, with `ce = nothing`: the diagonal |
| `CrossSectionalFactorPrior(; factors, pdm)`, with no `t` | `CrossSectionalFactorPrior(; factors)`: with no `t` the block was diagonal, and `pdm` had nothing to repair |
| `CrossSectionalFactorPrior(; factors, t = 0.5)` | `CrossSectionalFactorPrior(; factors, ce = ThresholdedCovariance(; ce = ExpWeightedCovariance(; centring = PreCentred()), t = 0.5))` |
| `CrossSectionalFactorPrior(; factors, ce, t = 0.5, pdm)` | `CrossSectionalFactorPrior(; factors, ce = ThresholdedCovariance(; ce, t = 0.5, pdm))` |

**A `ce` with no threshold changes meaning.** Before, the prior read `ce` only when `t` was above zero. Now a covariance estimator in `ce` gives the prior a full idiosyncratic covariance. Remove `ce` when you want the diagonal.

**Zero changes meaning.** The old `t = 0` gave the diagonal, which is now `ce = nothing`. The threshold of a [`ThresholdedCovariance`](@ref) also has the default `0.0`, and there it keeps every correlation. So a grid such as `t = [0, 0.2, 0.5]` moved to `ce.t` gives a full matrix at zero with no message.

**Moved paths.** `pe.t` is now `pe.ce.t`, and `pe.pdm` is now `pe.ce.pdm`, also in the keys of a tuning grid. Both paths need a [`ThresholdedCovariance`](@ref) in `ce`. With a threshold, the old `pe.ce` is now `pe.ce.ce`. A grid that keeps the key `pe.ce` replaces the whole [`ThresholdedCovariance`](@ref), so each candidate gives a full matrix with no threshold and no repair, and with no message.

**Calls by position, and saved states.** The positional constructor loses the argument `pdm` after `ce` and the argument `t` after `srep`. The type loses the two parameters of these fields. A state of the prior that an earlier release saved does not load.

**New choices.** [`ThresholdedCovariance`](@ref) is a covariance estimator, so you can also use it outside the prior. [`BlockDiagonalCovariance`](@ref) in `ce` keeps the correlations inside blocks, such as the share classes of one issuer:

```julia
ce = BlockDiagonalCovariance(; group = "issuer", links = nothing, weak = nothing)
CrossSectionalFactorPrior(; factors, ce)
```

Any other covariance estimator gives its correlations with no repair. When that block has no square root, the prior warns and gives the `NaN` estimate. `ThresholdedCovariance(; ce)` keeps the correlations and repairs the block.

**Results that move.** With an estimator in `ce`, the correlation now reads the idiosyncratic returns in the warm-up of the idiosyncratic variance. Before, it left them out, because the prior publishes no variance there. This applies to an exponentially weighted variance estimator with `centring = PreCentred()` in `ve`, which the default is. Any other `ve` still leaves them out. The numbers move for a sample in which an asset is in its warm-up, which includes the first rows of each sample. With `min_obs = 1` in `ve` they equal the numbers before, up to rounding. The variances, the expected returns and the scenarios do not move. The default prior does not move.

**The refusal of a part that does not fold.** [`FoldOnly`](@ref) refuses a `ce` that does not fold, and its message names `ce`, not `t`. A [`BlockDiagonalCovariance`](@ref) does not fold.

## From v0.82.0 to v0.82.1

### [The direction of a value at risk view](@id migration-next-var-view-direction)

A [`ValueatRiskView`](@ref) now reads its direction from the coefficient of the asset. The view `0 >= A` states that the value at risk of `A` is at most zero. Before, it read the direction from the sign of the target, and a target of zero has no sign. So an upper bound of zero was a lower bound, and it usually had no effect. This reaches [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref).

```julia
views = LinearConstraintEstimator(; val = "0 >= A")
var_views = ValueatRiskView(; views = views, alpha = 0.05)
prior(EntropyPoolingPrior(; sets, var_views), rd)
```

**A call that now raises.** No probabilities on the sample can meet `0 >= A` when each return of `A` is a loss, at each observation of positive prior probability. The prior now raises a `DomainError`. Before, it returned a result, and the view had no effect. Remove the view to get that result again, or state a bound that the sample can meet. The same is true for `-A >= 0`, and for `prior(B) >= A` when the prior value at risk of `B` is zero.

**Posteriors that move.**

- An upper bound of zero is now an upper bound. In the example above, the posterior puts a mass of at most `alpha` on the losses of `A`, to the tolerance of the solve.
- An upper bound now counts only the losses above the target. Before, it also counted a loss that is equal to the target. So the posterior can move when the target is exactly a loss of the asset. For example, `prior(A) >= A` now keeps the prior.

## From v0.82.2 to v0.82.3

### [An absent lower bound under an entropic geometry](@id migration-next-absent-lower-bound)

A geometry whose potential is undefined below zero now reads an absent lower bound as zero. These geometries are [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref). They give no negative weight, so the zero removes no answer. An absent bound is a lower bound of `nothing` or `-Inf`.

**Weights that move.** An optimiser resolves `lb = nothing`, or `wb = nothing`, to one `-Inf` for each asset. [`EntropicWeightFinaliser`](@ref) read that as a negative bound, and gave the Euclidean projection. It now gives the entropic projection, which keeps the ratios of the free weights, as its docstring states. With the weights `[0.9, 0.09, 0.01]` and an upper bound of `0.5`:

| Lower bound | Before | Now |
| --- | --- | --- |
| `nothing` in an optimiser | `[0.5, 0.29, 0.21]` | `[0.5, 0.45, 0.05]` |
| `0` | `[0.5, 0.45, 0.05]` | `[0.5, 0.45, 0.05]` |

To keep the old weights, use [`EuclideanWeightFinaliser`](@ref).

**Calls that no longer fail.** A [`JuMPWeightFinaliser`](@ref) and an [`OnlinePortfolioSelection`](@ref) with one of these geometries raised a `DomainError` under an absent lower bound. They now give the answer of a lower bound of zero.

**Calls that still fail.** A negative lower bound that you state raises the `DomainError`. An asset with an absent lower bound and a negative upper bound raises it too. An [`OnlinePortfolioSelection`](@ref) with bounds that are values now raises it at its construction, and not at the first step.

### [A negative idiosyncratic variance in a realised attribution](@id migration-next-negative-idiosyncratic-variance)

`factor_attribution` with `se = true` reads the idiosyncratic variance history `vs` of the factor model. A variance is not negative, but the call took a negative entry and summed it into the standard errors. A sum below zero became a standard error of zero.

**This call now throws.** A negative variance that a standard error reads gives a `DomainError`, which names the observation of the return series and the asset. A standard error reads the variance of an asset that the regression of the observation holds with a positive weight. The observation counts from the start of the return series, so it is the row of `vs` when the two start together. Correct the entry, or write `NaN` where the variance is unknown. This line does so for asset 3 at observation 7:

```julia
vs[7, 3] = NaN
```

For a method on an optimisation result, the message gives the position of the asset in `res.w`, or its entry of the keyword `nx`. The prior that the result holds keeps the investable assets alone, so its `vs` can hold that asset in an earlier column.

An unknown variance makes the standard errors `NaN` under the default rule. `unknown = ZeroUnknown()` reads it as zero.

A negative entry that no standard error reads, and a call without `se = true`, give the result of before.

## From v0.82.3 to v0.82.4

### [A test portfolio of a covariance forecast has finite weights](@id migration-next-finite-test-portfolio)

[`covariance_forecast_evaluation`](@ref), [`covariance_forecast_step`](@ref) and [`covariance_forecast_portfolio`](@ref) now throw an `IsNonFiniteError` when a test portfolio in `w` holds a `NaN` or an infinite entry. The error names the portfolio, `w` or `w[k]`, and its first bad asset. Before, `w = [1.0, NaN]` gave a number at each step where the second asset was not active, and `NaN` at each other step, with no message.

Write a weight of zero for an asset that the portfolio does not hold, for example `w = [1.0, 0.0]`.

### [The annual figures of a forecast evaluation](@id migration-next-forecast-evaluation-window)

A forecast evaluation at `horizon = h` scores its books on the mean return of a window of `h` observations. [`forecast_portfolio`](@ref) read that mean as the return of one observation, so its annualised volatility was too small by the square root of `h`, and its Sharpe ratio was too large by the same factor. It now reads the window. No call changes, and an evaluation at `horizon = 1` keeps every bit.

With `ppy = 252` and `horizon = 5`, a Sharpe ratio of `11.4` becomes `5.1`. Correct a ratio that you stored by dividing it by `sqrt(horizon)`, and check each threshold that you set on one.

These numbers move at a horizon above one, written `h`.

| Figure | Change |
| --- | --- |
| `ann_volatility` of the books, `ann_vol` of the spreads | larger by `sqrt(h)` |
| `sharpe` and `sortino` of the books, `ann_ir` of the spreads | smaller by `sqrt(h)` |
| `cvar` of the books | larger by `h`: it is the tail return of one window |
| `max_drawdown` of the books | larger by the smaller of `h` and `step`, so overlapping windows count no return twice |
| `calmar` of the books | smaller by the same number |
| `sharpe_stderr` of the books | smaller by `sqrt(h)` when no windows overlap. With `step < h` it reads the number of independent windows, so it falls less, keeps its value, or rises in a short sample |
| `ppy` of `forecast_portfolio(fe).summary` | `ppy / h`, the number of windows in a year. `fe.ppy` does not change |

The annualised return, the hit rate, the turnover, the information coefficients and the calibration do not move.

The same figures move in [`forecast_quantile_spread`](@ref), [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref), and in the figures that draw them. In a table of holding periods, each row reads its own window. Before, the Sharpe ratio grew with the depth of the row, also for a book whose returns are independent.

[`plot_forecast_cumulative_returns`](@ref) and [`plot_forecast_quantile_returns`](@ref) draw the returns of the windows. Before, they added one observation for each window, so a path at `step = horizon` was too low by the factor `h`.

#### Two evaluations with equal targets

`forecast_evaluation_summary` refused two evaluations whose forward targets are equal but hold two copies of a covariance estimator with observation weights. It named `target` as the difference. It now compares the estimators by value, and it gives the summary.

Two targets whose weights have different types stay two questions. An example is `AnalyticWeights` and `FrequencyWeights` with the same entries.

### [The forecast location of a robust estimator](@id migration-next-forecast-location-robust)

Read this section if you use [`covariance_forecast_evaluation`](@ref) with one of these estimators, alone, in a wrapper or as the `ce` of an [`EmpiricalPrior`](@ref):

- a robust estimator: [`MinimumCovarianceDeterminant`](@ref), [`TylerCovariance`](@ref), [`SCovariance`](@ref) or [`MMCovariance`](@ref);
- an estimator that takes its variances from a `ve` field, such as [`GerberCovariance`](@ref) or [`KendallCovariance`](@ref), when that `ve` does not centre on the sample mean.

An evaluation of a [`FactorPrior`](@ref) or a [`HighOrderFactorPriorEstimator`](@ref) also moves when a window has a gap in a factor return. The section [*A gap in a factor return*](@ref migration-next-forecast-location-robust-factor-gap) below states it.

An online evaluation of a bare [`EmpiricalPrior`](@ref), or of a [`HighOrderPriorEstimator`](@ref) over one, also moves while its `me` is in its warm-up, such as an [`ExpWeightedExpectedReturns`](@ref) with fewer observations than its `min_obs`. The prior prices no asset there, so the step has no score. The batch evaluation already gave no score. Before, the online evaluation scored the covariance alone.

Each other evaluation keeps its values, up to rounding.

#### Scores that move

The evaluation centres the test rows on the location that the forecast is about. For these estimators it used the sample mean of the window. Outliers move the sample mean, and the robust scatter does not read it, so the score blamed a right matrix for a wrong centre.

The evaluation now reads the location of the fit. For a `ve`, it reads the centre of the `ve`, which is zero under [`PreCentred`](@ref).

This window has 400 rows, and 5 % of them are outliers at +0.30. The next 20 rows have no outlier.

```julia
ce = MinimumCovarianceDeterminant()
res = covariance_forecast_evaluation(ce, rd, IndexWalkForward(400, 20))
```

| Diagnostic of the step | Before | Now |
| --- | --- | --- |
| `mahalanobis_ratio` | 3.163 | 0.945 |
| `standardised_return` | -11.50 | -0.15 |
| `qlike` | -365.5 | -498.6 |

A right forecast has a ratio near 1. A comparison of a robust estimator with another one can change its order, so run it again.

#### [A gap in a factor return](@id migration-next-forecast-location-robust-factor-gap)

A prior that reads factor returns drops each observation with a missing factor return. The evaluation did not drop it when it read the location. So a gap in one factor gave a location of `NaN`, and the step had no score. A gap in each factor at one observation raised an `IsEmptyError`.

The location now reads the observations that the prior kept, so each such step has a score. A [`HighOrderPriorEstimator`](@ref) over a [`FactorPrior`](@ref) moves in the same way. A summary over these steps reads more steps than before. The online schemes already dropped the observation, so their values do not move.

#### An estimator of your own

Two names are public now, so that an estimator of your own can state its location: `PortfolioOptimisers.forecast_location` and `PortfolioOptimisers.robust_fit_keywords`. Their docstrings state the full contract.

An estimator that states no location keeps the sample mean, and it needs no change. If it centres on another vector, add a method that returns that vector:

```julia
function PortfolioOptimisers.forecast_location(ce::MyCovariance, X::PortfolioOptimisers.MatNum;
                                               dims::Int = 1, kwargs...)
    return my_centre(ce, X, dims)
end
```

A wrapper around another estimator adds two methods. The second one makes the matrix and the location of a robust estimator share one fit:

```julia
function PortfolioOptimisers.forecast_location(ce::MyWrapper, X::PortfolioOptimisers.MatNum;
                                               kwargs...)
    return PortfolioOptimisers.forecast_location(ce.ce, X; kwargs...)
end
function PortfolioOptimisers.robust_fit_keywords(ce::MyWrapper)
    return PortfolioOptimisers.robust_fit_keywords(ce.ce)
end
```

The `cov` of the wrapper must pass its `kwargs...` to the estimator that it holds.

## From v0.82.4 to v0.82.5

### [A step that throws keeps the old estimator](@id migration-next-failed-step-keeps-state)

A `partial_fit!` of a prior, an optimiser, a [`Pipeline`](@ref) or a [`Blend`](@ref) that throws now leaves the estimator that it started from as it was. Before, the parts of the step that ran before the error stayed in the old estimator. Its next read then gave wrong numbers with no message. No call of a library estimator changes its form, and a stream with no error keeps its numbers.

**An estimator from two steps ago now throws.** The estimator that a step starts from stays right until the next step. The next step writes over its arrays. In a stream, a second `partial_fit!` from one estimator writes over the arrays of the result of the first. The prior in such an estimator throws an `ArgumentError` when you read it with no data, step it, copy it or [`Resume`](@ref) a Result that holds it. Before, a read of an old estimator gave wrong numbers with no message. To keep an estimator for longer, step with [`partial_fit`](@ref).

**Two steps from one estimator keep their own rows.** When two `partial_fit!` calls started from one estimator, the rows of the second replaced those of the first in both results. An [`Online`](@ref) prior and the scenarios of an [`EmpiricalPrior`](@ref) then gave wrong numbers with no message. Each result now has the rows of its own step.

**A Result stays resumable for one hand step.** After one `partial_fit!(res.opt, rows)`, `Resume(res)` still continues the run. After the second step it throws. Before, it threw after the first one. `partial_fit(res.opt, rows)` leaves the Result resumable, as before.

A prior that takes steps now keeps the arrays of its members twice. For a covariance of 500 assets the second accumulator is 2 MB of `Float64`.

**A moment estimator of your own needs a copy and a keyword constructor.** A prior now gives such a member a copy of its state to update at each step. The state, a subtype of [`AbstractPartialFitState`](@ref), needs a `Base.copy` method that shares no array with the original. The estimator needs a keyword constructor that takes every field. The interface asked for both before, because [`partial_fit`](@ref) uses them, but `partial_fit!` did not call them. Without them, the step of the prior now throws a `MethodError`.

**An online selection rule of your own needs the copy too.** When the state of the rule is a subtype of [`AbstractPartialFitState`](@ref), an [`OnlinePortfolioSelection`](@ref) now copies it before each block of rows. This applies to `partial_fit!` and to `optimise(opt, rd)`. Without a `Base.copy` method for the state, both throw a `MethodError`.

**A prior or an optimiser of your own makes its own step safe.** The docstring of [`partial_fit!`](@ref) gives the rule and the simplest form. It also lists the cases that can still leave wrong numbers.

## From v0.82.5 to v0.83.0

### [Two ordered weights array measures share one network](@id migration-next-shared-sorting-network)

This change is for you when you wrote a pair formulation of your own for [`BrownianDistanceVariance`](@ref), call the internal functions below, or delete rows of a model by name. A call of an optimiser needs no change, and the optimum is the same.

**A second measure no longer builds rows of its own.** Before, each [`OrderedWeightsArray`](@ref), [`OrderedWeightsArrayRange`](@ref) and [`BrownianDistanceVariance`](@ref) of a model built its own sorting network, so a second one doubled the model. Now they share one network when their `alg` or `alg2` is the same [`SortingNetworkOrderedWeightsArray`](@ref). A second `BrownianDistanceVariance` then adds two variables. Measures with the same pair formulation share the distances of the pairs in the same way, when their observation weights are positive on the same observations.

**Two names can hold the same rows.** `model[:sowa_z_1]` and `model[:sowa_z_2]` were two vectors of variables. Now they can be one vector under two names. Each name still reads the right value. When you delete or change a row of one measure, the row of the other measure changes too.

**A pair formulation of your own takes the keyword `term`.** It holds the settings of the term that an objective reads, and a method without it raises a `MethodError`. `PortfolioOptimisers.set_brownian_distance_pairs!` now takes the function that adds your rows as its first argument, and the formulation after the index. It returns the rows and the expression of the mean distance.

Before:

```julia
function PortfolioOptimisers.set_brownian_distance_mean!(model::JuMP.Model, i, ::MyPairs, X,
                                                         net_X, w; prefix = Symbol(""))
    d, delta, md = PortfolioOptimisers.set_brownian_distance_pairs!(model, i, net_X, w;
                                                                    prefix = prefix)
    rows = @constraint(model, [p = 1:length(d)], [d[p], delta[p]] in SecondOrderCone())
    PortfolioOptimisers.state_set!(model, prefix, :my_rows_, i, rows)
    return md
end
```

Now:

```julia
function PortfolioOptimisers.set_brownian_distance_mean!(model::JuMP.Model, i, alg::MyPairs, X,
                                                         net_X, w; term, prefix = Symbol(""))
    rows, md = PortfolioOptimisers.set_brownian_distance_pairs!(model, i, alg, net_X, w;
                                                                term = term,
                                                                prefix = prefix) do d, delta
        return @constraint(model, [p = 1:length(d)], [d[p], delta[p]] in SecondOrderCone())
    end
    PortfolioOptimisers.state_set!(model, prefix, :my_rows_, i, rows)
    return md
end
```

The function of the `do` block runs one time for all the measures that share the distances, so register the rows after it, under the index of the measure.

**These internal functions change too.**

| Before | Now |
| --- | --- |
| `set_sorting_network_owa!(model, alg, X, owa_w; prefix)`, which returns the parts of the network | `set_sorting_network_owa!(model, i, alg, X, owa_w, keys; term, prefix)`, which registers the parts under `keys` and returns the risk |
| `set_owa_pairs!(model, i, x, q, p, keys; prefix)` | `set_owa_pairs!(model, i, x, idx, q, p, keys; term, prefix)`, where `idx` holds the observations of positive weight |
| `set_exact_owa!(model, i, owa, owa_w, w, keys; prefix)` | `set_exact_owa!(model, i, owa, owa_w, w, keys; term, prefix)` |

**A measure of your own that subtracts the risk of an inner measure** tells the builder of the inner measure so. Give it `term = RiskMeasureSettings(; scale = -1)`. The inner measure then keeps rows of its own, and it cannot move the risk of the other measures.

## From v0.83.0 to v0.83.1

### [The robust CVaR and CDaR at level one register fewer model entries](@id migration-next-robust-tail-level-one)

[`DistributionallyRobustConditionalValueatRisk`](@ref), [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) and the two tails of [`DistributionallyRobustConditionalValueatRiskRange`](@ref) now write an exact linear form at `alpha = 1`. Their loss is linear at that level, so the model needs `N + 1` variables for the measure in place of `2N + T + 2`. The optimal value does not change. Every other level keeps the form of the previous release.

- **The entries of the tail do not exist at `alpha = 1`.** `model[:tau_drcvar_1]`, `model[:gv_drcvar_1]`, `model[:e_drcvar_1]`, and the rows `cgv_drcvar_lb_`, `cgv_drcvar_ub_` and `ce_drcvar_` are not in the model. With [`AuxiliaryDifferenceRobustTail`](@ref), `gd_drcvar_` and `cgd_drcvar_` are not in it either. A read of one of them raises a `KeyError`. The drawdown measure has the same names with `drcdar`, and the gain tail of a range has the prefix `gain_`.
- **The entries of the mean loss stay.** `gu_`, `lb_`, the rows `cgu_drcvar_lb_` and `cgu_drcvar_ub_`, and the risk expression `drcvar_risk_` or `drcdar_risk_` keep their names. With a radius of zero, `gu_` and `lb_` were not in the model before, and they are not in it now. Read the risk with `model[:drcvar_risk_1]` or `expected_risk`, as before.
- **The weights move at the tolerance of the solver.** A solver stops at another point of the new programme when several portfolios share the optimal value.

## From v0.83.1 to v0.84.0

### [The bisquare step of the MCD on two assets that are almost equal](@id migration-next-mcd-raw-factor)

`MinimumCovarianceDeterminant` with `rw = BisquareReweighting()` factorised the raw covariance in the units of the data. The rounding of that matrix hides a small difference between two assets. With `exact_fit_test = DeviationRankTest()`, two assets with a relative difference of about `1e-8` raised a `SingularFitError`, or gave wrong distances with no error. The step now starts from the factor of the raw fit, and reads the data in the coordinates of the search.

**These calls change.**

- **`PortfolioOptimisers.mcd_fit`** returns `(fit, C)`. `C` is the Cholesky factorisation of the scatter in the coordinates of `smp.Y`, or `nothing` at an exact fit. Write `first(mcd_fit(...))` for the fit alone.
- **`PortfolioOptimisers.mcd_reweight`** takes `C` as its fifth argument. A reweighting step of your own needs it in its method: `mcd_reweight(rw::MyStep, ce, smp, raw)` becomes `mcd_reweight(rw::MyStep, ce, smp, raw, C)`.

**These numbers move.** The bisquare step stops at a relative change of `sqrt(eps)`, which it now measures in the coordinates of the search. Its results can move by about that size on other data. For `Float32` data, the location and the covariance of the step are now `Float32`, as those of each other step are. They were `Float64`. `MMCovariance` and each other reweighting step keep their values.

## From v0.84.0 to v0.85.0

A name now says what it holds. A field that holds an algorithm takes the name of the role of that algorithm, such as `deviation`, `norm` or `rule`, and no longer the name `alg`. One quantity has one name in the whole library, and the name of each abstract type starts with `Abstract`. Some choices that a `Bool` or a number stated are now types.

Most of the changes are names alone, and they move no result. The changes are these, and the first two sections are enough for most code.

 1. [Fields and their keywords](@ref migration-next-names-fields). Each field is also the keyword of the constructor of its type.
 2. [Types and functions](@ref migration-next-names-types).
 3. [Keywords of functions](@ref migration-next-names-keywords).
 4. [Symbols, columns and keys](@ref migration-next-names-symbols).
 5. [Switches that are now types](@ref migration-next-names-switches): the off-factor weights, the repair of a Schur complement, the degree centrality and the default grid of strengths.
 6. [A threshold rule includes its bounds](@ref migration-next-names-threshold).
 7. [One coefficient of determination](@ref migration-next-names-r2).
 8. [Defaults that are now rules](@ref migration-next-names-rules): a slot that held `nothing` for a formula shows the formula.
 9. [Uses that change with no error](@ref migration-next-names-silent): a search over a decay, a preference, a printing setting and a file of an earlier release.
 10. [If you extend the library](@ref migration-next-names-extending).

There is no alias for an old name. An old name of a type or of a function raises an `UndefVarError`, an old keyword raises a `MethodError` that names the keyword, and a read of an old field raises an error that names the field.

### [Fields and their keywords](@id migration-next-names-fields)

The tables name each type by its name in v0.85.0. Replace the name in the column *Before* where you read the field of an instance and where you pass the keyword to the constructor:

```julia
#! v0.84.0
MeanRisk(; r = Variance(; alg = SOCRiskExpression()), wi = w0, opt = opt)
#! v0.85.0
MeanRisk(; r = Variance(; formulation = SOCRiskExpression()), w_ini = w0, opt = opt)
```

**The fields `alg`.** A field keeps the name `alg` where its values compute the same quantity by another procedure: `PositiveDefinite`, `MinimumCovarianceDeterminant`, `SCovariance`, `ElasticNet`, `GraphicalLassoCovariance`, `OptimEntropyPooling`, `JuMPEntropyPooling`, `WildBootstrapMeanTest` and `ShortTermSparsePortfolio`. It also stays on `ClustersEstimator` and `NetworkClustersEstimator`, where it is the clustering algorithm. Every other field `alg` has a new name.

| Type | Before | Now |
| --- | --- | --- |
| `AggregateDistances`, `AggregateFeatures`, `FeatureFallback` | `alg` | `agg` |
| `WeightsToShares` | `alg` | `allocator` |
| `BlendDistance` | `alg` | `blend` |
| `FeatureDistance` | `alg` | `collapse` |
| `NearOptimalCentring` | `alg` | `constraints` |
| `MatrixProcessing` | `alg` | `custom` |
| `CoveragePolicy` | `alg` | `delist` |
| `Cokurtosis`, `Coskewness`, `Covariance`, `EvenMoment`, `ExpWeightedResidualVolatility`, `ExpWeightedVolatility`, `FourthMoment` | `alg` | `deviation` |
| `SecondMoment` | `alg1` | `deviation` |
| `StepwiseRegression` | `alg` | `direction` |
| `CategoricalPanelInput`, `NumericPanelInput`, `TensorPanelInput` | `alg` | `fill` |
| `NonlinearShrinkage`, `TylerShrinkage` | `alg` | `form` |
| `AssetRiskBudgeting`, `ConcentrationLimit`, `ConcentrationLimitEstimator`, `ConditionalValueatRiskView`, `DistributionallyRobustConditionalDrawdownatRisk`, `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalValueatRiskRange`, `EntropicValueatRiskView`, `Kurtosis`, `L2Regularisation`, `MaximumEntropy`, `MinimumSquaredDistance`, `MinimumSumSquares`, `NegativeSkewness`, `OrderedWeightsArray`, `OrderedWeightsArrayRange`, `RelativisticValueatRiskView`, `ValueatRisk`, `ValueatRiskRange`, `Variance` | `alg` | `formulation` |
| `BrownianDistanceVariance` | `alg1` | `formulation` |
| `SecondMoment` | `alg2` | `formulation` |
| `SchurComplementParameters` | `alg` | `gamma_rule` |
| `PricesToReturns` | `gap_return_alg` | `gap_return` |
| `NetworkEstimator` | `alg` | `graph` |
| `MixedIntegerRiskBudgeting` | `alg` | `held_side` |
| `OptimalNumberClusters` | `alg` | `k` |
| `BrownianDistanceVariance` | `alg2` | `mean_distance` |
| `SecondOrderDifference`, `SilhouetteScore` | `alg` | `measure` |
| `HighOrderMoment`, `LowOrderMoment` | `alg` | `moment` |
| `Denoise` | `alg` | `noise` |
| `ErrorWeightFinaliser`, `TrackingError`, `TrackingRiskMeasure` | `alg` | `norm` |
| `JuMPWeightFinaliser`, `OWAJuMP` | `alg` | `obj` |
| `MissingDataFilter` | `alg` | `pass` |
| `OpinionPoolingPrior` | `alg` | `pool` |
| `ImpliedVolatility` | `alg` | `predictor` |
| `PhylogenyPanel` | `alg` | `proximity` |
| `UncertaintySetVariance`, `Variance` | `ratio_alg` | `ratio_formulation` |
| `RelaxedRiskBudgeting` | `alg` | `relaxation` |
| `FollowTheLeadingHistory`, `OnlinePortfolioSelection`, `RedundancySelector` | `alg` | `rule` |
| `ARCHUncertaintySet`, `CharacteristicUncertaintySet`, `NormalUncertaintySet` | `alg` | `shape` |
| `ShrunkExpectedReturns`, `SteinShrinkage` | `alg` | `shr` |
| `CrossSectionalLinearRegression`, `CrossSectionalTargetRegression` | `alg` | `solve` |
| `EntropyPoolingPrior`, `MeucciEntropyPoolingPrior` | `alg` | `stages` |
| `GerberCovariance`, `GerberIQCovariance`, `MeanFoldScore`, `MedianFoldScore`, `PriceLevelExpectedReturns`, `SmythBrobyCovariance`, `WorstFoldScore` | `alg` | `stat` |
| `RiskTrackingError`, `RiskTrackingRiskMeasure` | `alg` | `tracking` |
| `Distance`, `DistanceDistance` | `alg` | `transform` |
| `ExpertMixture` | `alg` | `weighting` |

**The fields `flag`, `kind`, `method` and `metric`.** Two more switches, of the off-factor weights and of the degree centrality, take a value of another type. See [Switches that are now types](@ref migration-next-names-switches).

| Type | Before | Now |
| --- | --- | --- |
| `MeanReturn` | `flag` | `log_returns` |
| `OrthogonalUncertaintySet` | `method` | `mu_radius` |
| `MedianAbsoluteDeviation` | `flag` | `normalise` |
| `EllipsoidalUncertaintySetAlgorithm`, `L1UncertaintySetAlgorithm`, `NormBallUncertaintySetAlgorithm` | `method` | `radius` |
| `GerberIQCovariance` | `kind` | `template` |
| `LinearMoment` | `method` | `weighting` |
| `OrthogonalUncertaintySet` | `metric` | `weighting` |

**Bounds and intervals** take the suffixes `lb` and `ub`.

| Type | Before | Now |
| --- | --- | --- |
| `CovarianceForecastSummaryResult` | `diagonal_band_lo` | `diagonal_band_lb` |
| `CovarianceForecastSummaryResult` | `diagonal_band_hi` | `diagonal_band_ub` |
| `ThresholdRule` | `lo` | `lb` |
| `CrossSectionalWinsoriser` | `low` | `lb` |
| `RelativisticValueatRiskViewBracket` | `log_zlo` | `log_z_lb` |
| `RelativisticValueatRiskViewBracket` | `log_zhi` | `log_z_ub` |
| `CovarianceForecastSummaryResult` | `mahalanobis_band_lo` | `mahalanobis_band_lb` |
| `CovarianceForecastSummaryResult` | `mahalanobis_band_hi` | `mahalanobis_band_ub` |
| `CovarianceForecastComparisonResult`, `ExposureInformationCoefficientSummaryResult`, `InformationCoefficientSummaryResult`, `LogWealthRegretResult`, `MeanTestResult` | `mean_ci_lower` | `mean_ci_lb` |
| `CovarianceForecastComparisonResult`, `ExposureInformationCoefficientSummaryResult`, `InformationCoefficientSummaryResult`, `LogWealthRegretResult`, `MeanTestResult` | `mean_ci_upper` | `mean_ci_ub` |
| `ForecastSummaryResult`, `ForecastWindowResult` | `pearson_mean_ci_lower` | `pearson_mean_ci_lb` |
| `ForecastSummaryResult`, `ForecastWindowResult` | `pearson_mean_ci_upper` | `pearson_mean_ci_ub` |
| `RegimeAdjustedExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance` | `regime_lohi_mult` | `regime_mult_bounds` |
| `ForecastSummaryResult`, `ForecastWindowResult` | `spearman_mean_ci_lower` | `spearman_mean_ci_lb` |
| `ForecastSummaryResult`, `ForecastWindowResult` | `spearman_mean_ci_upper` | `spearman_mean_ci_ub` |
| `ThresholdRule` | `hi` | `ub` |
| `CrossSectionalWinsoriser` | `high` | `ub` |
| `EntropicValueatRiskView` | `zlo_frac` | `z_lb_frac` |

**Limits** take the prefixes `min_` and `max_`.

| Type | Before | Now |
| --- | --- | --- |
| `PathLength` | `dmax` | `max_d` |
| `SelfConfidentRate` | `eta_max` | `max_eta` |
| `ClippedNearestCorrelation`, `IterativeWeightFinaliser`, `MonotonicSchurComplement` | `iter` | `max_iters` |
| `AlternatingDirectionMethod`, `BestConstantRebalancedPortfolio`, `BisquareReweighting`, `GridTailView`, `MinimumCovarianceDeterminant`, `SCovariance`, `SequentialTailView`, `SpatialMedian`, `TylerCounts`, `TylerCovariance` | `iters` | `max_iters` |
| `RaiseScaleCeiling` | `maxiter` | `max_iters` |
| `JointRows` | `maxrows` | `max_obs` |
| `HintResidualRate` | `rmax` | `max_r` |
| `SCovariance` | `scale_iters` | `max_scale_iters` |
| `GridTailView` | `tilt_iters` | `max_tilt_iters` |
| `CrossSectionalFactorPrior` | `minra` | `min_assets` |
| `CrossSectionalFactorPrior` | `mincore` | `min_core` |
| `BlockDiagonalCovariance` | `weak` | `min_group_cor` |
| `HillTailDecay`, `MaximumRatio`, `RadialTailDecay`, `RiskBudgeting` | `kmin` | `min_k` |
| `PairwiseCompletion` | `minobs` | `min_obs` |

**The other fields.**

| Type | Before | Now |
| --- | --- | --- |
| `ARCHUncertaintySet`, `NormalUncertaintySet`, `OrthogonalUncertaintySet`, `OverlapMeanTest`, `ResidualInflation`, `WildBootstrapMeanTest` | `q` | `alpha` |
| `PValue` | `t` | `alpha` |
| `ForecastQuantileSpreadResult` | `ann_mean` | `ann_return` |
| `ForecastQuantileSpreadResult` | `ann_vol` | `ann_volatility` |
| `ReturnsTracking` | `w` | `B` |
| `DrawdownatRisk`, `MIPValueatRisk` | `b` | `big_m` |
| `ConstraintBlock`, `ResolvedConstraintBlock` | `ss` | `big_m` |
| `SecondOrderDifference` | `centre` | `central` |
| `BoxUncertaintySet`, `CompactCovarianceUncertaintySet`, `EllipsoidalUncertaintySet`, `NormBallUncertaintySet` | `val` | `centre` |
| `ClusterMatch` | `clusterer` | `cle` |
| `OpinionPoolingPrior` | `pe1` | `data_pe` |
| `NonOptimisationRiskRatio`, `RiskRatio` | `r2` | `den` |
| `NonOptimisationRiskRatio` | `sca2` | `den_sca` |
| `DimensionReductionRegression` | `drtgt` | `dr_target` |
| `PerformanceSummaryResult` | `excess_ret` | `excess_return` |
| `HindsightSplit` | `prefix` | `expand_train` |
| `HighOrderPrior`, `LowOrderPrior` | `fpr` | `f_pr` |
| `CrossSectionalFactorModel` | `rf` | `forecast` |
| `LogRegimeAdjusted` | `y` | `gamma_scale` |
| `LogRegimeAdjusted` | `x` | `gamma_shape` |
| `GridSearchCrossValidation`, `RandomisedSearchCrossValidation`, `WeightMassScorer` | `p` | `grid` |
| `AssetSetsMatrixEstimator` | `val` | `group` |
| `SharedRowSample` | `grp` | `groups` |
| `ForecastEvaluationResult`, `ForecastWindowResult` | `dates` | `idx` |
| `ElasticNet` | `ic` | `intercept_col` |
| `FirstMomentRegimeAdjusted` | `x` | `kappa` |
| `SharedRowSample` | `kw` | `kwargs` |
| `CrossSectionalFactorPrior` | `l1mask` | `leverage_one_mask` |
| `PanelFieldRatio` | `pos` | `mask_gt0` |
| `NearOptimalCentring` | `w_max` | `max_return_w` |
| `NearOptimalCentring` | `w_max_ini` | `max_return_w_ini` |
| `NearOptimalCentringResult` | `w_max_retcode` | `max_return_w_retcode` |
| `NearOptimalCentring` | `w_min` | `min_risk_w` |
| `NearOptimalCentring` | `w_min_ini` | `min_risk_w_ini` |
| `NearOptimalCentringResult` | `w_min_retcode` | `min_risk_w_retcode` |
| `KFold`, `TimeDependentContext` | `n` | `n_folds` |
| `OptimEntropyPooling` | `err` | `norm` |
| `NonOptimisationRiskRatio`, `RiskRatio` | `r1` | `num` |
| `NonOptimisationRiskRatio` | `sca1` | `num_sca` |
| `NearOptimalCentring` | `w_opt` | `opt_w` |
| `NearOptimalCentring` | `w_opt_ini` | `opt_w_ini` |
| `NearOptimalCentringResult` | `w_opt_retcode` | `opt_w_retcode` |
| `RobustCovarianceResult` | `outlier` | `outliers` |
| `PowerNormValueatRiskRange` | `pa` | `p_a` |
| `PowerNormValueatRiskRange` | `pb` | `p_b` |
| `OpinionPoolingPrior` | `pe2` | `pe` |
| `OpinionPoolingPrior`, `RegularisedPenalisedRelaxedRiskBudgeting`, `SemiDefinitePhylogeny`, `SemiDefinitePhylogenyEstimator` | `p` | `pen` |
| `ElasticNetProblem` | `pen` | `penalised` |
| `ErrorWeightFinaliser` | `pen` | `placement` |
| `ConcentrationMargins` | `x` | `position` |
| `ARCHUncertaintySet`, `NormalKUncertaintyAlgorithm`, `NormalUncertaintySet` | `kwargs` | `q_kwargs` |
| `ExpectedReturnRiskRatio`, `MeanReturnRiskRatio` | `rk` | `r` |
| `GridSearchCrossValidation`, `RandomisedSearchCrossValidation` | `kwargs` | `r_kwargs` |
| `SignedL1UncertaintySetAlgorithm` | `mm` | `radius_neg` |
| `SignedL1UncertaintySetAlgorithm` | `mp` | `radius_pos` |
| `SubsetResamplingResult` | `ress` | `res` |
| `ExpectedReturn`, `ExpectedReturnRiskRatio`, `MeanReturnRiskRatio` | `rt` | `ret` |
| `JuMPEntropyPooling` | `sc1` | `sc` |
| `CrossSectionalGaussianRank` | `scale` | `scaled` |
| `GerberIQCovariance` | `sc` | `scaler` |
| `BlendDistance`, `GraphicalLassoCovariance` | `scale` | `scaler` |
| `ForecastQuantileSpreadResult` | `ann_ir` | `sharpe` |
| `JuMPEntropyPooling`, `OptimEntropyPooling` | `sc2` | `slack_pen` |
| `ConcentrationLimit`, `ConcentrationLimitEstimator` | `set` | `smtx` |
| `OptimEntropyPooling` | `sc1` | `so` |
| `PriorExpectedReturns` | `rule` | `step_rule` |
| `ImpliedVolatilityRegression` | `re` | `target` |
| `DimensionReductionRegression` | `retgt` | `target` |
| `BayesStein`, `BodnarOkhrinParolya`, `CrossSectionalTargetRegression`, `GeodesicShrinkageCovariance`, `JamesStein`, `KernelTrendPattern`, `MinimumCovarianceDeterminantSample`, `MinimumCovarianceDeterminantShrinkage`, `StepwiseRegression`, `TargetRegression`, `TargetReturnForecast`, `TylerShrinkage` | `tgt` | `target` |
| `PriceJump` | `timestamp` | `ts` |
| `PerformanceSummaryResult` | `date0` | `ts_first` |
| `PerformanceSummaryResult` | `date1` | `ts_last` |
| `PriceGapFillResult` | `te` | `ts_last` |
| `PriceGapFillResult` | `v` | `vals` |
| `CrossSectionalFactorModel`, `CrossSectionalFactorPrior` | `variance_l1mask` | `variance_leverage_one_mask` |
| `FactorRiskContribution`, `MeanRisk`, `RelaxedRiskBudgeting`, `RiskBudgeting` | `wi` | `w_ini` |
| `ForecastCalibrationSlope` | `wu` | `warmup` |
| `LastRows` | `W` | `window` |
| `ImpliedVolatilityRegression` | `ws` | `window` |

### [Types and functions](@id migration-next-names-types)

**Abstract types.** Subtype and annotate with the new name. The members keep their names.

| Before | Now |
| --- | --- |
| `ARCHBootstrapSet` | `AbstractARCHBootstrapSet` |
| `BaseGerberCovariance` | `AbstractBaseGerberCovariance` |
| `BaseGerberIQCovariance` | `AbstractBaseGerberIQCovariance` |
| `BaseHierarchicalOptimisationResult` | `AbstractBaseHierarchicalOptimisationResult` |
| `BaseOptimisationEstimator` | `AbstractBaseOptimisationEstimator` |
| `BaseSmythBrobyCovariance` | `AbstractBaseSmythBrobyCovariance` |
| `BinWidthBins` | `AbstractBinWidthBins` |
| `BootstrapUncertaintySetEstimator` | `AbstractBootstrapUncertaintySetEstimator` |
| `CokurtosisEstimator` | `AbstractCokurtosisEstimator` |
| `CoskewnessEstimator` | `AbstractCoskewnessEstimator` |
| `CrossValidationEstimator` | `AbstractCrossValidationEstimator` |
| `CrossValidationSearchScorer` | `AbstractCrossValidationSearchScorer` |
| `CustomExpectedReturnsValueAlgorithm` | `AbstractCustomExpectedReturnsValueAlgorithm` |
| `CustomJuMPConstraint` | `AbstractCustomJuMPConstraint` |
| `CustomJuMPObjective` | `AbstractCustomJuMPObjective` |
| `DateAdjusterEstimator` | `AbstractDateAdjusterEstimator` |
| `DynamicAbstractWeights` | `AbstractDynamicWeights` |
| `FiniteAllocationOptimisationEstimator` | `AbstractFiniteAllocationOptimisationEstimator` |
| `FrontierBoundEstimator` | `AbstractFrontierBoundEstimator` |
| `GateLeakAction` | `AbstractGateLeakAction` |
| `GerberCovarianceAlgorithm` | `AbstractGerberCovarianceAlgorithm` |
| `GerberIQCovarianceAlgorithm` | `AbstractGerberIQCovarianceAlgorithm` |
| `GerberIQDecayEstimator` | `AbstractGerberIQDecayEstimator` |
| `GerberIQEpsilonEstimator` | `AbstractGerberIQEpsilonEstimator` |
| `GerberIQGammaEstimator` | `AbstractGerberIQGammaEstimator` |
| `GerberIQScalerEstimator` | `AbstractGerberIQScalerEstimator` |
| `HeldSideFormulation` | `AbstractHeldSideFormulation` |
| `HierarchicalOptimisationResult` | `AbstractHierarchicalOptimisationResult` |
| `HierarchicalRiskMeasure` | `AbstractHierarchicalRiskMeasure` |
| `ImpliedVolatilityAlgorithm` | `AbstractImpliedVolatilityAlgorithm` |
| `JuMPWeightFinaliserFormulation` | `AbstractJuMPWeightFinaliserFormulation` |
| `LastObservation` | `AbstractLastObservation` |
| `NonFiniteAllocationOptimisationEstimator` | `AbstractNonFiniteAllocationOptimisationEstimator` |
| `NonFiniteAllocationOptimisationResult` | `AbstractNonFiniteAllocationOptimisationResult` |
| `NonJuMPOptimisationResult` | `AbstractNonJuMPOptimisationResult` |
| `NormError` | `AbstractNormError` |
| `NumberSubsetsEstimator` | `AbstractNumberSubsetsEstimator` |
| `OpinionPoolingAlgorithm` | `AbstractOpinionPoolingAlgorithm` |
| `OptimisationAlgorithm` | `AbstractOptimisationAlgorithm` |
| `OptimisationEstimator` | `AbstractPortfolioOptimiser` |
| `OptimisationModelResult` | `AbstractOptimisationModelResult` |
| `OptimisationResult` | `AbstractOptimisationResult` |
| `OptimisationReturnCode` | `AbstractOptimisationReturnCode` |
| `RangeRiskMeasure` | `AbstractRangeRiskMeasure` |
| `RatioFormulation` | `AbstractRatioFormulation` |
| `RegimeAdjustedMethod` | `AbstractRegimeAdjustedMethod` |
| `RegimeAdjustedTarget` | `AbstractRegimeAdjustedTarget` |
| `RiskMeasure` | `AbstractRiskMeasure` |
| `RobustTailFormulation` | `AbstractRobustTailFormulation` |
| `Scalariser` | `AbstractScalariser` |
| `ScaleCeilingAction` | `AbstractScaleCeilingAction` |
| `SchurComplementAlgorithm` | `AbstractSchurComplementAlgorithm` |
| `SubPortfolioUniverse` | `AbstractSubPortfolioUniverse` |
| `SubsetSizeEstimator` | `AbstractSubsetSizeEstimator` |
| `TimeDependentCallable` | `AbstractTimeDependentCallable` |
| `TimeDependentConstraintCallable` | `AbstractTimeDependentConstraintCallable` |
| `TimeDependentOptimiserCallable` | `AbstractTimeDependentOptimiserCallable` |
| `VectorAbstractEstimatorValueAlgorithm` | `AbstractVectorEstimatorValueAlgorithm` |
| `VectorToScalarMeasure` | `AbstractVectorToScalarMeasure` |
| `WeightDeviation` | `AbstractWeightDeviation` |
| `WeightFinaliser` | `AbstractWeightFinaliser` |
| `WindowSizeEstimator` | `AbstractWindowSizeEstimator` |

**Other types.** `FullDeviation()` and `DownsideDeviation()` select the deviations that a moment reads. `DownsideDeviation` is not the number that is also named the downside deviation. The spelling is *centring* and *warmup* in every name.

| Before | Now |
| --- | --- |
| `AbstractForecastScaleWarmUpAlgorithm` | `AbstractForecastScaleWarmupAlgorithm` |
| `AbstractPenaltyScale` | `AbstractPenaltyScaler` |
| `ConstrainedNearOptimalCentering` | `ConstrainedNearOptimalCentring` |
| `CorrelationScale` | `CorrelationScaler` |
| `FullMoment` | `FullDeviation` |
| `MeanCentering` | `MeanCentring` |
| `MedianCentering` | `MedianCentring` |
| `NearOptimalCentering` | `NearOptimalCentring` |
| `NearOptimalCenteringResult` | `NearOptimalCentringResult` |
| `OwnObservationCount` | `OwnRowCount` |
| `PlugInWarmUp` | `PlugInWarmup` |
| `PositivePartWarmUp` | `PositivePartWarmup` |
| `RefuseIndefiniteWarmUp` | `RefuseIndefiniteWarmup` |
| `SemiMoment` | `DownsideDeviation` |
| `SharedObservationCount` | `SharedRowCount` |
| `ThresholdWarmUp` | `ThresholdWarmup` |
| `UnconstrainedNearOptimalCentering` | `UnconstrainedNearOptimalCentring` |
| `nothing` | `EstimatorStrengthGrid()` |

**Functions.** `cs_` is written `cross_sectional_`.

| Before | Now |
| --- | --- |
| `_optimise` | `optimise_once` |
| `covariance_forecast_compare` | `covariance_forecast_comparison` |
| `cross_sectional_r2` | `cross_sectional_regression_r2` |
| `cs_diagnostic_exposures` | `cross_sectional_diagnostic_exposures` |
| `cs_diagnostic_factor_names` | `cross_sectional_diagnostic_factor_names` |
| `cs_diagnostic_weights` | `cross_sectional_diagnostic_weights` |
| `cs_gram` | `cross_sectional_gram` |
| `cs_regression_adjusted_r2` | `cross_sectional_regression_adjusted_r2` |
| `cs_regression_aic` | `cross_sectional_regression_aic` |
| `cs_regression_bic` | `cross_sectional_regression_bic` |
| `cs_regression_r2` | `cross_sectional_regression_r2` |
| `cs_regression_t_stat_exceedance_rate` | `cross_sectional_regression_t_stat_exceedance_rate` |
| `cs_regression_t_stats` | `cross_sectional_regression_t_stats` |
| `cs_weights_initial` | `cross_sectional_weights_initial` |
| `cs_weights_refine` | `cross_sectional_weights_refine` |
| `forecast_scale_warm_up` | `forecast_scale_warmup` |
| `mean_cross_sectional_r2` | `mean_cross_sectional_regression_r2` |
| `owa_cvarrg` | `owa_cvar_rg` |
| `owa_tgrg` | `owa_tg_rg` |
| `owa_wcvarrg` | `owa_wcvar_rg` |
| `plot_cs_regression_adjusted_r2` | `plot_cross_sectional_regression_adjusted_r2` |
| `plot_cs_regression_aic` | `plot_cross_sectional_regression_aic` |
| `plot_cs_regression_bic` | `plot_cross_sectional_regression_bic` |
| `plot_cs_regression_r2` | `plot_cross_sectional_regression_r2` |
| `plot_cs_regression_t_stat_exceedance_rate` | `plot_cross_sectional_regression_t_stat_exceedance_rate` |
| `plot_cs_regression_t_stats` | `plot_cross_sectional_regression_t_stats` |
| `vec_to_real_measure` | `vector_to_scalar_measure` |

`cross_sectional_r2` is now a method of `cross_sectional_regression_r2`. See [One coefficient of determination](@ref migration-next-names-r2).

### [Keywords of functions](@id migration-next-names-keywords)

| Function | Before | Now |
| --- | --- | --- |
| `SCM`, `SLM`, `OWA_CVaR`, `OWA_CVaR_RG`, `OWA_GMD`, `OWA_LMoment`, `OWA_RG`, `OWA_TG`, `OWA_TG_RG`, `OWA_WR` | `alg` | `formulation` |
| `OWA_LMoment` | `method` | `weighting` |
| `panel_input` | `alg` | `fill` |
| `plot_rolling_drawdowns`, `plot_rolling_measure`, `plot_forecast_rolling_ic` | `rolling` | `window` |
| `optimal_number_folds` | `maxval` | `max_val` |
| `deflated_sharpe_ratio` | `ntrials` | `n_trials` |
| `plot_eigenspectrum` | `N_obs` | `n_obs` |
| `forecast_factor_correlation`, `plot_forecast_factor_correlation` | `dates` | `idx` |
| `forecast_decay`, `forecast_holding_period`, `plot_forecast_ic_by_holding_period`, `plot_forecast_ic_decay`, `plot_forecast_portfolio_by_holding_period`, `plot_forecast_portfolio_decay` | `n` | `n_periods` |
| `forecast_portfolio`, `plot_forecast_cumulative_returns` | `kind` | `book` |
| `plot_forecast_cumulative_returns` | `kinds` | `books` |
| `Ader`, `Sword` | `eta_min` | `min_eta` |
| `linear_constraints` | `bl_flag` | `group_mean` |
| `drawdowns` | `cX` | `cumulative` |
| Every function that takes it | `active_mask` | `amsk` |
| Every function that takes it | `estimation_mask` | `emsk` |
| `ProcessedCovariance` | `alg` | `custom` |
| `UniversalPortfolio` | `alg` | `weighting` |
| `RobustMedianReversion`, `KernelTrendPatternTracking` | `iters` | `max_iters` |
| `JuMPOptimiser` | `ss` | `big_m` |

### [Symbols, columns and keys](@id migration-next-names-symbols)

These names are values, so an old one does not always raise. Look for each of them in code that reads a table or a model.

| Where | Before | Now |
| --- | --- | --- |
| `MatrixProcessing(; order)` | `:alg` | `:custom` |
| The columns of `performance_summary_columns` and of its table | `date0`, `date1`, `excess_ret` | `ts_first`, `ts_last`, `excess_return` |
| The metadata of `DataFrame(::ForecastWindowResult)` | `"dates"` | `"idx"` |
| The keys of a JuMP model, the big-M constant | `:ss`, `:blk_<n>_ss` | `:big_m`, `:blk_<n>_big_m` |
| The columns of `describe(::AssetPanel)`, which hold shares and not counts | `missing`, `active_missing` | `missing_rate`, `active_missing_rate` |
| The first column of `brinson_attribution` | `index` | `effect` |
| The return codes of `NearOptimalCentring`, `res.retcode.res` | `w_min`, `w_opt`, `w_max`, `noc_opt` | `min_risk_w_retcode`, `opt_w_retcode`, `max_return_w_retcode`, `noc_retcode` |

### [Switches that are now types](@id migration-next-names-switches)

**The off-factor weights.** [`FactorRiskContribution`](@ref) and [`FactorRiskBudgeting`](@ref) take one field `off_factor` in place of `flag` and `hedge`. The two switches could state a hedge of weights that the model did not have. The defaults keep their model: `nothing` for `FactorRiskContribution`, and `FreeOffFactor()` for `FactorRiskBudgeting`.

```julia
#! v0.84.0
FactorRiskContribution(; opt = opt, flag = true)
FactorRiskBudgeting(; flag = false)
FactorRiskBudgeting(; flag = true, hedge = true)
#! v0.85.0
FactorRiskContribution(; opt = opt, off_factor = FreeOffFactor())
FactorRiskBudgeting(; off_factor = nothing)
FactorRiskBudgeting(; off_factor = HedgedOffFactor())
```

`PortfolioOptimisers.set_factor_risk_contribution_constraints!` takes the rule at the place of the `Bool`.

**The repair of a Schur complement.** [`SchurComplementParameters`](@ref) has no field `flag`. `pdm = nothing` now means no repair, so an augmented block that is not positive definite abandons the allocation, as `flag = false` did.

```julia
#! v0.84.0
SchurComplementParameters(; flag = false)
#! v0.85.0
SchurComplementParameters(; pdm = nothing)
```

`flag = true` with `pdm = nothing` skipped the repair and also the check of the block. That state is gone, and the same call with no `flag` now abandons the allocation at such a block.

**The degree centrality.** [`DegreeCentrality`](@ref) takes the direction of the edges that it counts, and no longer a number.

```julia
#! v0.84.0
DegreeCentrality(; kind = 0)
DegreeCentrality(; kind = 1)
DegreeCentrality(; kind = 2)
#! v0.85.0
DegreeCentrality(; dir = AnyEdges())
DegreeCentrality(; dir = InEdges())
DegreeCentrality(; dir = OutEdges())
```

`BothEdges()` asks for two degrees, so the constructor refuses it with a `MethodError`.

**The default grid of strengths.** The default of the field `grid` of [`CrossValidatedStrength`](@ref) is [`EstimatorStrengthGrid`](@ref)`()` in place of `nothing`. It takes the grid of the estimator that holds the rule, so the strengths that a [`GraphicalLassoCovariance`](@ref) tries do not move. An estimator with no grid of its own raises an `ArgumentError` that names it.

```julia
#! v0.84.0
CrossValidatedStrength(; grid = nothing)
#! v0.85.0
CrossValidatedStrength(; grid = EstimatorStrengthGrid())
```

### [A threshold rule includes its bounds](@id migration-next-names-threshold)

[`ThresholdRule`](@ref) keeps a score that is equal to a bound. In v0.84.0 it dropped it. Its fields are `lb` and `ub` in place of `lo` and `hi`, and two equal bounds are valid.

```julia
#! v0.84.0
ThresholdRule(; lo = 0.02, hi = 0.4)
#! v0.85.0
ThresholdRule(; lb = 0.02, ub = 0.4)
```

Few scores of real data are equal to a bound, so most selections do not move. A rule that used the open end on purpose does. The one common case is a lower bound of zero on a variance, which dropped a constant asset. Write one of these in its place:

```julia
ScoreSelector(; score = SCM(), rule = ThresholdRule(; lb = nextfloat(0.0)))
ZeroVarianceFilter(; tol = 0)
```

`ZeroVarianceFilter` stays strict: it keeps the assets whose variance is above `tol`, as before. `ZeroVarianceFilter(; tol).rule.lb` is the smallest float above `tol`.

### [One coefficient of determination](@id migration-next-names-r2)

`cross_sectional_r2(csr, Z, X, W)` is now a method of `cross_sectional_regression_r2`, and `mean_cross_sectional_r2` is `mean_cross_sectional_regression_r2`.

```julia
#! v0.84.0
cross_sectional_r2(csr, Z, X, W)
#! v0.85.0
cross_sectional_regression_r2(csr, Z, X, W)
```

One result changes. On an observation where every asset has the same return and the weights differ, `cross_sectional_regression_r2(csfm)` divided two rounding residues and could return a number as large as `-8e31`. It now returns `NaN`, because the ratio is not defined there. The two methods read a gap by their own rules, as before: a pair with a positive weight and a gap raises on a fitted model, and the method on bare histories leaves the pair out.

### [Defaults that are now rules](@id migration-next-names-rules)

Some fields held `nothing`, and the library then computed the value from other values. The default of such a field is now the rule itself, a small struct that you can read, change and call. No default gives another number. If you leave the field out, change nothing. If you pass `nothing`, take it out or write the rule, because `nothing` there now raises a `TypeError`.

| Field, by its name in v0.85.0 | Before | Now |
| --- | --- | --- |
| `min_obs` of `ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance`, `RegimeAdjustedExpWeightedCovariance` | `nothing` | `HalfLifeWarmup()` |
| `regime_min_obs` of the two regime-adjusted estimators | `nothing` | `HalfLifeWarmup(; factor = 1 / 2)` |
| `max_k` of `OptimalNumberClusters` | `nothing` | `SquareRootClusterCeiling()` |
| `scaler` of `GerberIQCovariance` | `nothing` | `PairMeanGerberIQScaler()` |
| `sc` of `OWAJuMP` | `nothing` | `1.0` |
| `so` of `OWAJuMP` | `nothing` | `OWAObjectiveScale()` |
| `owa_hi` of `OrderedWeightsArrayRange` | `nothing` | `ReversedOWAWeights()` |
| `min_k` of `MaximumRatio` and `RiskBudgeting` | `nothing` | `ScaleFloorEstimate()` |
| `big_m` of `ConstraintBlock` and `JuMPOptimiser` | `nothing` | `BoundBigM()` |
| `pws` of the walk-forwards | `nothing` | `DriftDependentWeights()` |
| `bib` of `PanelFieldScorer` | `nothing` | `bigger_is_better` |
| `w0` of `VarianceFraction` | `nothing` | `EqualReferenceWeights()` |
| `nodes` of `QuadratureSumDraws` | `nothing` | `ToleranceNodeCount()` |
| `S` of `PrecomputedDistance` | `nothing` | `ComplementSimilarity()` |

A number, a vector or a function in one of these fields works as before.

**The keyword `rounding` of the five exponentially weighted estimators, and the last positional argument of their constructors, are gone.** The mode is a field of the rule. **The field `tol` of `QuadratureSumDraws`** is a field of its rule too.

```julia
#! v0.84.0
ExpWeightedCovariance(; decay = 0.97, rounding = RoundUp)
QuadratureSumDraws(; tol = 1e-10)
#! v0.85.0
ExpWeightedCovariance(; decay = 0.97, min_obs = HalfLifeWarmup(; rounding = RoundUp))
QuadratureSumDraws(; nodes = ToleranceNodeCount(; tol = 1e-10))
```

**The fields `min_obs` and `regime_min_obs` hold the rule and not the count.** Call the rule to read the count. `RegimeAdjustedExpWeightedCovariance` with a `cor_decay` calls its rule with both decays.

```julia
#! v0.84.0
est.min_obs
#! v0.85.0
est.min_obs isa Integer ? est.min_obs : est.min_obs(est.decay)
```

**A stated `min_k` must be finite.** `min_k = Inf` passed the constructor before, and no scale then met the model. It raises a `DomainError`.

### [Uses that change with no error](@id migration-next-names-silent)

- **A decay that changes after the construction moves the warm-up.** The five exponentially weighted estimators stored the default count when you built them, so a search over `"decay"`, or an `Accessors.set` of the decay, kept the count of the first decay. The field now holds the rule, so each candidate takes the warm-up of its own decay. An asset with a history between the two counts then has a moment where it had `NaN`, or the reverse, and a search can select another candidate. `min_obs` and `regime_min_obs` follow `decay`, and `min_obs` of `RegimeAdjustedExpWeightedCovariance` follows `cor_decay` too. `regime_decay` is a number that the constructor computes, so it does not follow.

  ```julia
  ce = ExpWeightedCovariance()
  ce8 = Accessors.@set ce.decay = exp2(-1 / 8)
  #! v0.84.0
  ce8.min_obs
  #! v0.85.0
  ce8.min_obs(ce8.decay)
  ```

  The default half-life is 40 observations, and the new one is 8. The first read gives 40, and the second one gives 8. To keep the count of v0.84.0 under each decay, state it: `ExpWeightedCovariance(; min_obs = 40)`.

- **`set_show_nothing_fields!(name, x)`**, `with_show_nothing_fields` and the preference `show_nothing_fields_by_type` take the name of a type as a `Symbol` or a string. An old type name there does nothing, with no message. Write the new name.
- **A file with a serialised Result or state** holds the old names. Read it with the version that wrote it, or fit it again and write it again.
- **A `Dict` or a named tuple of keywords** that your code builds keeps the old name until the call, and the call then raises.

### [If you extend the library](@id migration-next-names-extending)

- A subtype takes its supertype from the table of the abstract types, for example `struct MyRisk <: AbstractHierarchicalRiskMeasure`.
- `PortfolioOptimisers._optimise`, the method that an optimiser of your own adds, is `PortfolioOptimisers.optimise_once`.
- `SchurComplementParameters` has four type parameters and not five. A method on `SchurComplementParameters{<:Any, <:Any, <:Any, <:MyAlgorithm, <:Any}` drops the last one. `schur_repair_flag(alg, flag, gamma)` keeps its name, and its second argument states whether the bundle has a repair.
- A rule for the off-factor weights subtypes `AbstractOffFactorAlgorithm` and adds a method of `set_off_factor_constraints!`.
- A slot of a source, `pws`, is resolved with `PortfolioOptimisers.resolve_previous_weights_source`, which takes `DriftDependentWeights()` in place of `nothing`.
- These internal functions are gone, because the slot holds the rule: `PortfolioOptimisers.gerber_iq_scaling`, `gerber_iq_eps`, `gerber_iq_gamma`, `owa_constraint_scale` and `owa_objective_scale`. The method of `get_mip_ss` on `nothing` is gone too.
- A grid of strengths subtypes `AbstractStrengthGrid`, and an estimator with a default grid adds a method of `resolve_strength_grid`.

The names below are internal. They are here for code that reaches them as `PortfolioOptimisers.<name>`.

| Before | Now |
| --- | --- |
| `AbstractMomentAlgorithm` | `AbstractDeviationForm` |
| `BaseClusteringOptimisationEstimator` | `AbstractBaseClusteringOptimisationEstimator` |
| `BaseJuMPOptimisationEstimator` | `AbstractBaseJuMPOptimisationEstimator` |
| `BaseJuMPOptimisationResult` | `AbstractBaseJuMPOptimisationResult` |
| `BaseStackingOptimisationEstimator` | `AbstractBaseStackingOptimisationEstimator` |
| `BaseSubsetResamplingOptimisationEstimator` | `AbstractBaseSubsetResamplingOptimisationEstimator` |
| `BrownianDistanceVarianceFormulation` | `AbstractBrownianDistanceVarianceFormulation` |
| `BudgetConstraintEstimator` | `AbstractBudgetConstraintEstimator` |
| `BudgetCostEstimator` | `AbstractBudgetCostEstimator` |
| `BudgetEstimator` | `AbstractBudgetEstimator` |
| `ClusteringOptimisationEstimator` | `AbstractClusteringOptimisationEstimator` |
| `CrossValidationResult` | `AbstractCrossValidationResult` |
| `DBHTRootMethod` | `AbstractDBHTRootMethod` |
| `DimensionReductionTarget` | `AbstractDimensionReductionTarget` |
| `EntropyFormulation` | `AbstractEntropyFormulation` |
| `FiniteAllocationOptimisationResult` | `AbstractFiniteAllocationOptimisationResult` |
| `HierarchicalScalariser` | `AbstractHierarchicalScalariser` |
| `HighOrderMomentMeasureAlgorithm` | `AbstractHighOrderMomentMeasureAlgorithm` |
| `HopCountAlgorithm` | `AbstractHopCountAlgorithm` |
| `InverseMatrixSparsificationAlgorithm` | `AbstractInverseMatrixSparsificationAlgorithm` |
| `JuMPConstraintEstimator` | `AbstractJuMPConstraintEstimator` |
| `JuMPOptimisationEstimator` | `AbstractJuMPOptimisationEstimator` |
| `JuMPReturnsEstimator` | `AbstractJuMPReturnsEstimator` |
| `JuMPRiskMeasureSettings` | `AbstractJuMPRiskMeasureSettings` |
| `LowOrderMomentMeasureAlgorithm` | `AbstractLowOrderMomentMeasureAlgorithm` |
| `MedianCenteringFunction` | `AbstractMedianCentringFunction` |
| `MomentMeasureAlgorithm` | `AbstractMomentMeasureAlgorithm` |
| `NaiveOptimisationEstimator` | `AbstractNaiveOptimisationEstimator` |
| `NearOptimalCenteringAlgorithm` | `AbstractNearOptimalCentringAlgorithm` |
| `NonHierarchicalScalariser` | `AbstractNonHierarchicalScalariser` |
| `NonOptimisationCrossValidationEstimator` | `AbstractNonOptimisationCrossValidationEstimator` |
| `NonOptimisationCrossValidationResult` | `AbstractNonOptimisationCrossValidationResult` |
| `NonOptimisationRiskMeasure` | `AbstractNonOptimisationRiskMeasure` |
| `NonOptimisationSequentialCrossValidationEstimator` | `AbstractNonOptimisationSequentialCrossValidationEstimator` |
| `NonOptimisationSequentialCrossValidationResult` | `AbstractNonOptimisationSequentialCrossValidationResult` |
| `NonRiskJuMPOptimisationResult` | `AbstractNonRiskJuMPOptimisationResult` |
| `NonSequentialCrossValidationEstimator` | `AbstractNonSequentialCrossValidationEstimator` |
| `NonSequentialCrossValidationResult` | `AbstractNonSequentialCrossValidationResult` |
| `ObjectiveFunction` | `AbstractObjectiveFunction` |
| `OptimisationCrossValidationEstimator` | `AbstractOptimisationCrossValidationEstimator` |
| `OptimisationCrossValidationResult` | `AbstractOptimisationCrossValidationResult` |
| `OptimisationRiskMeasure` | `AbstractOptimisationRiskMeasure` |
| `OrderedWeightsArrayFormulation` | `AbstractOrderedWeightsArrayFormulation` |
| `PathLengthAlgorithm` | `AbstractPathLengthAlgorithm` |
| `PortfolioOptimisersError` | `AbstractPortfolioOptimisersError` |
| `PredictionScorer` | `AbstractPredictionScorer` |
| `RankCovarianceEstimator` | `AbstractRankCovarianceEstimator` |
| `RelaxedRiskBudgetingAlgorithm` | `AbstractRelaxedRiskBudgetingAlgorithm` |
| `RiskBudgetingAlgorithm` | `AbstractRiskBudgetingAlgorithm` |
| `RiskBudgetingFormulation` | `AbstractRiskBudgetingFormulation` |
| `RiskInputKind` | `AbstractRiskInputKind` |
| `RiskJuMPOptimisationEstimator` | `AbstractRiskJuMPOptimisationEstimator` |
| `RiskJuMPOptimisationResult` | `AbstractRiskJuMPOptimisationResult` |
| `SecondMomentFormulation` | `AbstractSecondMomentFormulation` |
| `SequentialCrossValidationEstimator` | `AbstractSequentialCrossValidationEstimator` |
| `SequentialCrossValidationResult` | `AbstractSequentialCrossValidationResult` |
| `SmythBrobyCovarianceAlgorithm` | `AbstractSmythBrobyCovarianceAlgorithm` |
| `SquaredOrderedWeightsArrayAlgorithm` | `AbstractSquaredOrderedWeightsArrayAlgorithm` |
| `ValueatRiskFormulation` | `AbstractValueatRiskFormulation` |
| `VariableTracking` | `AbstractVariableTracking` |
| `VarianceFormulation` | `AbstractVarianceFormulation` |
| `WalkForwardEstimator` | `AbstractWalkForwardEstimator` |
| `assemble_near_optimal_centering_model` | `assemble_near_optimal_centring_model` |
| `assert_cs_block_rows` | `assert_cross_sectional_block_rows` |
| `assert_cs_history_obs` | `assert_cross_sectional_history_obs` |
| `assert_cs_regression_assets` | `assert_cross_sectional_regression_assets` |
| `cs_assert_gram` | `cross_sectional_assert_gram` |
| `cs_correlation_enters` | `cross_sectional_correlation_enters` |
| `cs_design_labels` | `cross_sectional_design_labels` |
| `cs_design_result` | `cross_sectional_design_result` |
| `cs_design_slice` | `cross_sectional_design_slice` |
| `cs_diagnostic_block` | `cross_sectional_diagnostic_block` |
| `cs_diagnostic_mask_weights` | `cross_sectional_diagnostic_mask_weights` |
| `cs_diagnostic_series` | `cross_sectional_diagnostic_series` |
| `cs_dropped_change` | `cross_sectional_dropped_change` |
| `cs_dropped_design` | `cross_sectional_dropped_design` |
| `cs_estimation_mask_weights` | `cross_sectional_estimation_mask_weights` |
| `cs_estimation_weights_only` | `cross_sectional_estimation_weights_only` |
| `cs_exposure_weights` | `cross_sectional_exposure_weights` |
| `cs_gram_eltype` | `cross_sectional_gram_eltype` |
| `cs_gram_from_weights` | `cross_sectional_gram_from_weights` |
| `cs_gram_inverse_diagonal` | `cross_sectional_gram_inverse_diagonal` |
| `cs_gram_slice` | `cross_sectional_gram_slice` |
| `cs_history_assets` | `cross_sectional_history_assets` |
| `cs_inverse_diagonal` | `cross_sectional_inverse_diagonal` |
| `cs_lagged_rows` | `cross_sectional_lagged_rows` |
| `cs_masked_condition_number` | `cross_sectional_masked_condition_number` |
| `cs_masked_vif` | `cross_sectional_masked_vif` |
| `cs_ranks` | `cross_sectional_ranks` |
| `cs_regression_data` | `cross_sectional_regression_data` |
| `cs_regression_design` | `cross_sectional_regression_design` |
| `cs_regression_lag` | `cross_sectional_regression_lag` |
| `cs_regression_score_parts` | `cross_sectional_regression_score_parts` |
| `cs_row_is_finite` | `cross_sectional_row_is_finite` |
| `cs_score_observation` | `cross_sectional_score_observation` |
| `cs_score_regressors` | `cross_sectional_score_regressors` |
| `cs_slice_inverse_diagonal` | `cross_sectional_slice_inverse_diagonal` |
| `cs_spearman_correlation` | `cross_sectional_spearman_correlation` |
| `cs_systematic_return` | `cross_sectional_systematic_return` |
| `cs_t_stat_row` | `cross_sectional_t_stat_row` |
| `cs_ties` | `cross_sectional_ties` |
| `cs_weighted_correlation` | `cross_sectional_weighted_correlation` |
| `cs_weighted_rss` | `cross_sectional_weighted_rss` |
| `cs_weighted_score_sums` | `cross_sectional_weighted_score_sums` |
| `cs_weights_blend` | `cross_sectional_weights_blend` |
| `cs_write_inverse_diagonal` | `cross_sectional_write_inverse_diagonal` |
| `near_optimal_centering_risks` | `near_optimal_centring_risks` |
| `near_optimal_centering_setup` | `near_optimal_centring_setup` |
| `near_optimal_centering_td_defaults` | `near_optimal_centring_td_defaults` |
| `set_near_optimal_centering_constraints` | `set_near_optimal_centring_constraints` |
| `solve_near_optimal_centering` | `solve_near_optimal_centring` |

## From v0.85.0 to v0.85.1

### [The regime decay follows the decay](@id migration-next-regime-decay-follows-decay)

The default `regime_decay` of [`RegimeAdjustedExpWeightedVariance`](@ref) and [`RegimeAdjustedExpWeightedCovariance`](@ref) is now the rule [`ScaledHalfLifeDecay`](@ref)`()`. It gives the regime state one half of the half-life of `decay`. Before, the constructor computed that number one time and stored it.

An estimator whose `decay` does not change after the construction gives the same numbers as before. A `regime_decay` that you state as a number also works as before.

**Numbers that move with no error.** A search over `"decay"`, or an `Accessors.set` of it, kept the `regime_decay` of the first decay. Each candidate now takes the regime decay of its own `decay`. The regime multiplier moves with it, so the moment moves, and a search can select another candidate. The defaults of `min_obs` and `regime_min_obs` follow `decay` in the same way.

```julia
ce = RegimeAdjustedExpWeightedCovariance()
ce8 = Accessors.@set ce.decay = exp2(-1 / 8)
```

The half-life of the regime state of `ce8` was 20 observations, one half of the default 40. It is now 4. To keep the old number under each decay, state it:

```julia
RegimeAdjustedExpWeightedCovariance(; regime_decay = exp2(-1 / 20))
```

**The field holds the rule and not the number.** Call the rule to read the number:

```julia
ce.regime_decay isa Number ? ce.regime_decay : ce.regime_decay(ce.decay)
```

## From v0.85.2 to v0.85.3

### [A mix keeps an asset out when a member excludes it](@id migration-next-mix-excludes-an-asset)

A member of a [`Stacking`](@ref) or a [`Blend`](@ref) can hold an asset with a risk of exactly zero. Its book is then one weight and zeros, and the member keeps the ratios of the zeros for the mix. A member with an upper bound of zero or a threshold on another asset lost these ratios under some finalisers. The mix then read all zeros alike, and gave a weight to the asset that the member excludes.

**Weights that move.** The mix now gives that asset no weight under these finalisers of the member:

- [`EuclideanWeightFinaliser`](@ref), and [`EntropicWeightFinaliser`](@ref) under a negative lower bound.
- [`ThresholdWeightFinaliser`](@ref), with each rule of the library in `wr`, or `nothing`.
- [`JuMPWeightFinaliser`](@ref) with no slot, and with a [`EuclideanProjection`](@ref) or an [`AbsoluteWeightDeviation`](@ref).

One member with the variances `[1, 3, 0]`, `sq = true` and an upper bound of zero on the first asset, in a mix that caps the third asset at `0.2`:

| Before | Now |
| --- | --- |
| `[0.4, 0.4, 0.2]` | `[0, 0.8, 0.2]` |

**Mixes that do not change.** These members give the weights of the last release:

- A [`JuMPWeightFinaliser`](@ref) with a slot or with a [`GramProjection`](@ref).
- A [`ThresholdWeightFinaliser`](@ref) whose rule is a function or a rule of your own.
- A Euclidean projection of a book with two weights or more, when one of them is on its bound. The same holds for a threshold finaliser with an [`AssetRedistribution`](@ref), or with an [`EvenRedistribution`](@ref) of `rtol = 0`.

Set an upper bound of zero on the mix to keep the asset out there.

### [The weight of a departed asset of zero risk](@id migration-next-redistribution-reads-levels)

A book with an asset of exactly zero risk can hold that asset alone. When the asset had no price, or was outside the universe of a [`Blend`](@ref), the redistribution rule found no other held asset, and the whole weight stayed as cash. A [`ProportionalRedistribution`](@ref) and an [`EvenRedistribution`](@ref) now read the ratios of the other assets from the levels of the book.

**Weights that move.** With the volatilities `[1, 2, 0]` and no price for the third asset:

| Rule | Before | Now |
| --- | --- | --- |
| [`ProportionalRedistribution`](@ref) | `[0, 0, 0]` and cash | `[2/3, 1/3, 0]` |
| [`EvenRedistribution`](@ref) | `[0, 0, 0]` and cash | `[1/2, 1/2, 0]` |

An [`EvenRedistribution`](@ref) with `rtol = 0` reads each weight as held. It now gives a part to each asset that has a ratio in the levels, also when another asset of the side holds a weight.

A mix of such books reads the ratios after the move too: a [`Blend`](@ref) keeps the ratios of the small weights that the rule leaves behind.

To keep the cash, state `wr = nothing`. A [`FiniteAllocationInput`](@ref) with a stated `w` also keeps it, because stated weights have no levels.

**A new field.** [`FiniteAllocationInput`](@ref) has a last field `wl`. The constructor that takes a result fills it. A keyword call does not change. A call of the constructor with positional arguments takes one more argument at the end, and `nothing` gives the old answer.

## From v0.85.4 to v0.85.5

### [An opinion pool reads one set of observations](@id migration-next-opinion-pool-rows)

The `data_pe` of an [`OpinionPoolingPrior`](@ref) can keep fewer observations than the returns hold. A limit of `max_scenarios` does so, and a [`CrossSectionalFactorPrior`](@ref) does so too. The opinions and `pe` now read the factor returns, the [`AssetPanel`](@ref) and the keywords on the same observations. Before, they read the shorter returns with the whole factor returns, panel and keywords.

```julia
pool = OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = FactorPrior())],
                           data_pe = EmpiricalPrior(; max_scenarios = 40))
prior(pool, X, F)
```

**Calls that failed now give an answer.** With 60 rows in `X` and `F`, the call above raised a `DimensionMismatch`. So did an opinion or a `pe` that reads a mask or the implied volatilities.

**Numbers that move with no error.** A plain moment estimator read the coverage of the panel over all the observations. It gave `NaN` for an asset that is inactive only before the observations that `data_pe` keeps. That asset now has an answer.

A pool with no `data_pe`, or with one that keeps every observation, gives the same numbers as before.

### [An opinion pool reads the weights of its `data_pe`](@id migration-next-opinion-pool-weights)

The `data_pe` of an [`OpinionPoolingPrior`](@ref) can reweight its scenarios, as an [`EntropyPoolingPrior`](@ref) does. The pool now reads those weights. Before, it read the returns of `data_pe` alone, so the views of `data_pe` had no effect and no message said so.

**Numbers that move with no error.** They move only for a pool whose `data_pe` answers weights:

- An opinion that states no `w` starts from the weights of `data_pe`. Before, it started from equal weights.
- An opinion that states a `w` starts from that `w`, as before.
- An opinion can wrap a pool. Each opinion and the remainder of that inner pool follow the same rules, so the nested pool gives the answer of the same opinions in one pool.
- The remainder, the probability `1 - sum(w)` that no opinion takes, has the weights of `data_pe`. Before, it had equal weights.

```julia
first_views = EntropyPoolingPrior(; sets = sets, mu_views = a_view)
opinion = EntropyPoolingPrior(; sets = sets, mu_views = b_view)
prior(OpinionPoolingPrior(; pes = [opinion], data_pe = first_views), X)
```

The pool above now gives the answer of `EntropyPoolingPrior(; pe = first_views, sets = sets, mu_views = b_view)`. To get the old numbers, remove `data_pe`.

**The `w` of an entropy pooling prior around a pool reaches the remainder.** The remainder of the inner pool had equal weights there too. It now has the `w` of the outer prior.

A pool with no `data_pe`, or with one that answers no weights, gives the same numbers as before when no outer prior states a `w`.

### [A mask keyword of `nothing` keeps the mask of the panel](@id migration-next-panel-mask-keywords)

The keywords `amsk = nothing` and `emsk = nothing` now state no mask in each moment estimator. The estimator then reads the mask of the [`AssetPanel`](@ref) of the call.

**Numbers that move with no error.** A mask-aware estimator read `amsk = nothing` as a request for no mask, and it ignored the mask of the panel. A plain estimator read the mask of the panel. The mask-aware estimators are the exponentially weighted ones, the regime-adjusted ones and each estimator with a [`CoveragePolicy`](@ref).

```julia
cov(ExpWeightedCovariance(), X, pnl; amsk = nothing)
cov(Covariance(), X, pnl; amsk = nothing)
```

Both calls now read `pnl.amsk`. Before, only the second one did.

A call that states no mask keyword, or states a matrix, gives the same numbers as before. To fit with no mask, pass no panel:

```julia
cov(ExpWeightedCovariance(), X)
```

## From v0.85.5 to v0.85.6

### [The contributions of a robust tail measure at equal weights](@id migration-next-robust-tail-contributions)

[`risk_contribution`](@ref) and [`risk_gradient`](@ref) of a distributionally robust tail measure move where two weights are equal, or nearer to each other than the step `delta`. An equally weighted portfolio is the common case. This reaches [`DistributionallyRobustConditionalValueatRisk`](@ref), [`DistributionallyRobustConditionalDrawdownatRisk`](@ref), [`DistributionallyRobustConditionalValueatRiskRange`](@ref), and each measure that holds one of them.

**Numbers that move with no error.** The worst case of the measure spends its radius on the largest weights first, so the measure has a kink where two weights are equal. The finite difference went across the kink, and the contributions did not sum to the risk. They now do.

```julia
X = [0.02 -0.03 0.01; -0.05 0.04 0; 0.03 0.02 -0.02; -0.01 -0.04 0.03]
r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.05, l = 1, r = 0.02)
sum(risk_contribution(r, fill(1 / 3, 3), X))
```

| `alpha` | Risk | Sum of the contributions before | Sum now |
| --- | --- | --- | --- |
| 0.05 | 0.1467 | 0.2167 | 0.1467 |
| 0.5 | 0.0250 | 0.0350 | 0.0250 |
| 1 | 0.0133 | 0.0200 | 0.0133 |
| 0 | 1.0067 | 1.0100 | 1.0067 |

Assets of equal weight now share the radius in proportion to their mean gross returns. The risk itself and the weights of an optimisation do not move. A portfolio at which the measure has a gradient keeps its contributions, to the rounding of the finite difference.

## From v0.85.6 to v0.85.7

### [Upper bounds that hold the budget up to rounding](@id migration-next-caps-that-hold-the-budget)

Six upper bounds of `1 / 6` sum to `0.9999999999999999`. The weight finalisers now read such a sum as equal to a budget of one.

**Numbers that move with no error.** An [`IterativeWeightFinaliser`](@ref), the default finaliser, keeps the ratios of the weights, so a weight of zero stays zero. When the upper bounds of the other weights were the whole budget, the rounding made it return the Euclidean projection, which gave a part of the budget to the zero.

```julia
wb = WeightBounds(; lb = 0.0, ub = [fill(1 / 6, 6); 1.0])
w = [0.05, 0.15, 0.2, 0.2, 0.2, 0.2, 0.0]
PortfolioOptimisers.opt_weight_bounds(IterativeWeightFinaliser(), wb, w)
```

The last weight is now `0`, and it was `0.0583`. An [`EntropicWeightFinaliser`](@ref) already gave `0`.

A mix of books moves too, when a member has such upper bounds and assets with a risk of exactly zero. The mix now reads the inverse risks of the zeros of that member. In the test of this change, two zeros with the inverse risks 1 and 3 share a rest of `0.4` as `0.1` and `0.3`. Each of them had `0.2`.

Upper bounds that leave room, or that do not reach the budget, give the same numbers as before.

### [A name under a `key` is an entry of that list first](@id migration-next-names-under-a-key)

The `key` of a [`LinearConstraintEstimator`](@ref) names the list that the names of a row resolve against. An entry of that list now wins over a group of the same name. A [`ThresholdEstimator`](@ref) already read its names so, and a Black-Litterman view with a `key` now does so too. A constraint on a [`DependencySpace`](@ref) that states a `key` follows the same rule.

```julia
sets = UniverseSets(;
                    dict = Dict("nx" => ["AAPL", "MSFT", "JPM"],
                                "nx_sector" => ["Tech", "Tech", "Fin"],
                                "Tech" => ["AAPL", "MSFT"]))
linear_constraints(LinearConstraintEstimator(; val = "Tech <= 0.3", key = "nx_sector"), sets)
```

The row is `[1 1 0]`, the assets of the sector `Tech`. Before, `Tech` became the names `AAPL + MSFT`, which are not in the list `nx_sector`. The row was dropped with a warning, or the call raised an `ArgumentError` under `strict = true`.

The same holds for a row over the sectors themselves, which `key = "ux_sector"` states. With `"ux_sector" => ["Tech", "Fin"]` in `dict`, the constraint `"Tech + Fin <= 1"` of `sgcarde` allows one held sector.

**Numbers that move with no error.** When the group holds entries of the list, the row named those entries. With `"Tech" => ["Fin"]`, the call above limited the assets of `Fin`, and it now limits those of `Tech`. To limit the members of such a group, give the group a name that is not in the list.

A row with no `key` gives the same numbers as before.

### [An equality view on a value at risk](@id migration-next-var-view-equality)

A [`ValueatRiskView`](@ref) with `==` now states its two bounds when an observation of the asset is exactly at the target. The mass of the losses above the target is at most `alpha`, and the mass of the losses at or above it is at least `alpha`. Before, the second mass was exactly `alpha`, which a value at risk does not need. This reaches [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref).

**Numbers that move with no error.** A reference to the prior is always the loss of one observation. The view below asks for the value that the prior has, and it now keeps the prior.

```julia
views = LinearConstraintEstimator(; val = "A == prior(A)")
var_views = ValueatRiskView(; views = views, alpha = 0.05)
prior(EntropyPoolingPrior(; sets, var_views), rd)
```

The posterior moved before. With 250 continuous returns the change was small, 249.99 effective scenarios. With returns on a grid of 1 %, the same view gave 206 effective scenarios, and it moved the value at risk from 1 % to zero.

A view whose target is between two observed losses gives the same numbers as before, and so does each view with `>=`.

## From v0.85.7 to v0.86.0

### [The rank, the benchmark and the forecast split of a cross-sectional fit](@id migration-next-cross-sectional-fit)

**A cross-sectional solve algorithm of your own reads a `ScaledDesignQR`.** The regression calls `cross_sectional_solve(alg, A, y, t, F, ws)`. Before, `F` was the column-pivoted `QR` of the weighted design `A`. Now `F` is a `ScaledDesignQR`, which is public. Its field `norms` holds the norm of each column of `A`, and its field `qr` holds the column-pivoted `QR` of `A` with each column divided by its norm. So the rank does not depend on the unit of a factor. A method that solved with `F \ y` solves with `(F.qr \ y) ./ F.norms`, at full rank. A method that ignores `F` does not change. The same holds for the field `F` of the observation that `cross_sectional_target_solve` reads.

**`cross_sectional_rank` takes the factorisation in the keyword `F`.** Before, it took the triangular factor in the keyword `R`. Write `cross_sectional_rank(A; F = F)` with the `F` of the solve, or `cross_sectional_rank(A)`. The tolerance now reads the larger dimension of the design, so a dependent factor in a large cross-section is no longer read as an independent one. An observation where that happened had factor returns of a size without meaning, and it now has the answer of its solve algorithm. Under `intercept = true`, a factor with the same exposure at every eligible asset is a multiple of the intercept, and the rank test now reads it as a dependent one at every observation.

**`MinimumNormSolve` is gone.** Write `PseudoInverseFallback()`, or leave out `solve`, because `PseudoInverseFallback()` is its default. With one rank for each observation the two gave the same factor returns to rounding, and `MinimumNormSolve` took about four times as long. On a design that is almost dependent, `MinimumNormSolve` could drop a direction by a cutoff of its own. The rank test decides now.

**The factor prior reads the return of a dropped factor.** `DependentColumnDrop` gives a factor that is a combination of other factors a return of zero. Before, the default `ufmask = MaskedUnfittedReturn()` read that zero as a gap. The covariance of the assets then depended on the factor that the fit dropped, and a plain `pe`, such as `EmpiricalPrior()`, stated no moment for it. Now the zero is an observation. With a constant exposure beside every level of a category, a sample or an exponentially weighted covariance of the assets equals the one of the default solve. The field `uf` of a `CrossSectionalRegression` marks no dropped factor, and `dc` marks it as before. A factor with no data, such as an industry after its last asset delists, stays a gap. The moments of a prior with `DependentColumnDrop` move, and those of a prior with another solve algorithm do not.

**A regime-adjusted covariance can have another multiplier under `DependentColumnDrop`.** Under the default `regime_target = PortfolioTarget()`, the multiplier depends on the basis of the factor returns, and thus on the dropped factor. Write `regime_target = MahalanobisTarget()` in the covariance of `pe` for a multiplier that does not depend on it. It is one number when the fit drops the same factor at every observation, and the dropped member of a constrained family does not change it either. When the dropped factor changes with time, the multiplier can still differ.

**`DependentColumnDrop` drops the later of two factors that tie.** Before, rounding chose one of them at each observation. It also drops a factor that almost depends on the kept ones, when another factor can take its place. Before, a large unit kept that factor.

**A holiday does not change a benchmark weight.** Before, a `CrossSectionalFactorPrior` gave a benchmark weight of zero to an asset with a missing return. Now an active asset with a missing return keeps the membership of its last row with a return. When every asset of an industry or a country had a holiday, the fit raised, or the factor returns of the next day were wrong. Now the next day has the factor returns of a panel with no gap. An exposure that reads the benchmark weights also moves, by a small amount, on a row with a missing return. To exclude an asset from the benchmark on its holiday, set the estimation mask to `false` at its last row with a return.

**The split of a return forecast follows `unseen`.** Before, when no asset of an industry had a forecast, the factor mean, the resolved `lambda` and the expected returns depended on the member that the family drops. Now the split applies the rule `unseen` of the prior, as the factor regression does. Under the default `ZeroUnseenMember` that industry gets a coefficient of zero. Write `unseen = SolvedUnseenMember()` for the answer of before.

## From v0.86.0 to v0.86.1

### [The book and the dates of a forecast evaluation](@id migration-next-forecast-evaluation-dates)

**A missing target moves no weight.** [`forecast_portfolio`](@ref) builds the book of a date from each asset with a finite forecast. Before, the book also needed a finite target. The target is the return after the date, so an asset left the book because a future return was missing, for example before a delisting. The other weights grew, and the turnover held two trades that no forecast asked for. No call changes. These figures move when an asset has a forecast and no target at an evaluation date:

| Figure | Now |
| --- | --- |
| `w` and `turnover` of [`forecast_portfolio`](@ref) | No weight depends on the targets. A forecast that never changes makes no trade. The turnover stays `NaN` at a date with no return. |
| `ret` of [`forecast_portfolio`](@ref) | A held asset with no target adds zero, as a held asset with a missing return does in the net returns of a portfolio. |
| `spread` of [`forecast_quantile_spread`](@ref) | The forecasts alone choose the two tails. Each mean reads the targets that exist. A tail with no target gives `NaN`. |
| A date with forecasts and no target | It gets the book of its forecasts. Before, it kept the book of the date before it. Its return stays `NaN`. |

The book columns of [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref) move in the same way, and so do the figures that draw them. `min_count` still counts the assets with a forecast and a target. The information coefficients, the coverage and the calibration do not move. On 1000 dates and 50 assets with 2 % of the returns missing at random, the mean turnover of the `:rank` book was 0.696, and it is now 0.614, the value with no missing return.

**A missing target at the start moves no evaluation date.** The dates of [`forecast_evaluation`](@ref) start at the first observation with a finite forecast. Before, they started at the first observation with a forecast and a target. With `step > 1`, one missing row of targets at the start then moved each date. Now the first date stays, and its statistics are `NaN`, as they are at an inner date with no target. The end is the last observation that the evaluation can score, as before.

- Only an evaluation whose first forecast has no target for any asset moves. With `step = 1` it gains only the dates at the start that have no target.
- Such a date has a coverage of zero, so it lowers `mean_coverage`, and `n_silenced` counts it. `mean_coverage_scored` leaves it out.
- [`forecast_evaluation`](@ref) raises an [`IsEmptyError`](@ref) when no date has an asset with a forecast and a target. That can occur with `step > 1`, when each pair is between two dates. Write a smaller `step`, or drop the first rows of the two matrices, for the dates of before.

## From v0.86.1 to v0.87.0

### [The conditional value at risk views hold at every scale](@id migration-next-cvar-view-search)

[`MeucciEntropyPoolingPrior`](@ref) searches for the value at risk of each view on a conditional value at risk. The search now works in units of the worst loss of each asset, and it is a [`ConditionalValueatRiskNewtonEntropyPooling`](@ref) by default. Before, the stopping rule was an absolute number in the unit of the returns. A set of two views on the returns of a bond, a thousand times smaller than those of a stock, could miss a target by 10 % with no error.

#### Numbers that move with no error

- **Two or more views** now hold within about `1e-7` of the worst loss of the asset, and most missed by `1e-5` before. When a view lowers the conditional value at risk, more than one posterior can meet it. The search now compares them, so the posterior can have a smaller divergence than before. In a staged fit it also counts the penalty of the fixed rows.
- **One view** moves by about the same small amount. It moves by more when the old search returned a posterior that was not the nearest one to the prior.
- **Each other view of either entropy pooling prior** can move. Each row now has a norm of its own. Before, one norm divided the rows of a call, and a variance view on a bond beside one on a stock could miss by 24 %.
- **An inequality view that the other views hold at equality** now holds within about `1e-8`. One example is `"A + B >= 0.0033"` beside `"A == 0.0012"` and `"B == 0.0021"`, and another is `"A >= 0.01"` beside `"A <= 0.01"`. Before, an [`OptimEntropyPooling`](@ref) could miss such views with no error, and a solve could take more than a second.
- **A staged fit with views on more than two kinds of moment** moves by more. A later stage holds the moments of the earlier stages with a penalty of weight `slack_pen`, and that weight now applies to each row over its own norm. On 12 simulated panels with mean, variance and correlation views and the default `OptimEntropyPooling`, the variance views missed their targets by 1 % to 7 % before, and by at most 0.03 % now. The weights moved by at most 5 % in total. When the fixed moments and the views cannot all hold, the penalty shares the miss between the rows in another way than before.

The old searches stay. For one view and for more views, they are:

```julia
using PortfolioOptimisers: Optim

MeucciEntropyPoolingPrior(; sets, cvar_views,
                          ds_opt = ConditionalValueatRiskEntropyPooling(),
                          dm_opt = OptimEntropyPooling(;
                                                       args = (Optim.Fminbox(),
                                                               Optim.Options(;
                                                                             outer_x_abstol = 1e-4,
                                                                             x_abstol = 1e-4))))
```

The rule of `on_infeasible` reads their posterior too. On 134 random sets of two or three views, this `dm_opt` missed a target by more than the default `tol` in 20, by up to 1.2 % of the worst loss. Such a set now raises.

#### Calls that now raise

- **Views that the search does not meet together** raise an `ErrorException`, also when the search itself ends with success. Before, the estimator returned a posterior that missed them. To get the posterior at the largest share of the way to the targets, with a warning, set the new field `on_infeasible`:

  ```julia
  MeucciEntropyPoolingPrior(; sets, cvar_views, on_infeasible = TargetLineFallback())
  ```

  To accept a larger miss, for example with a loose `opt`, give the rule a tolerance, as a fraction of the worst loss: `InfeasibleViewRefusal(; tol = 1e-3)`.
- **A view set of any family that no posterior meets** raises an `ErrorException` under an [`OptimEntropyPooling`](@ref) when a value of the dual proves it. Before, the solve ran on, and it could return a posterior with almost all of its mass on a few observations. This includes views that state one fact two times with rounded numbers of the caller, such as `"A == 0.0123"`, `"B == 0.0211"` and `"A + B == 0.0335"`. Remove the view that the others already give, or give the exact sum. The rounding of `Float32` returns alone does not raise.

#### The fields that limit the search

Every count of the new search is a field of [`ConditionalValueatRiskNewtonEntropyPooling`](@ref): `max_iters`, `start_iters` and `starts` for the solves and the starts, `max_halvings` for a step that goes away from the views, and `neighbours` for the losses that the search tries beside a solution. The stopping rule of each inner solve stays in the `args` of `opt`.

#### The unit of `dm_opt`

The variable of the search of an [`OptimEntropyPooling`](@ref) in `dm_opt` is now the value at risk over the worst loss of the asset. So an absolute tolerance of its `Optim.Options`, such as `x_abstol`, is a fraction of that loss. To keep the old meaning, divide the tolerance by the worst loss. A tolerance of the `ds_opt` search has the same unit.

#### The order of the fields

`MeucciEntropyPoolingPrior` has the new field `on_infeasible` between `opt` and `diagnose`. A call with keywords does not change. A call with positional arguments needs the new argument.

## From v0.87.0 to v0.88.0

### [The horizon of a factor prior](@id migration-next-factor-prior-horizon)

**The moments of a factor prior with a horizon move.** `EmpiricalPrior(; horizon = h)` gives moments over `h` periods. Inside a factor prior it gave the factor moments over `h` periods, and the intercept and the residual variance stayed over one period. The variance of an asset was too small, by a factor of about three over a month and over a year in a model where the residual holds two thirds of the variance. Now `FactorPrior`, `FactorBlackLittermanPrior`, `BayesianBlackLittermanPrior`, `AugmentedBlackLittermanPrior` and `CrossSectionalFactorPrior` lift the factor moments over one period, and compound the asset moments to `h` periods. The answer is exact when the periods are independent. A prior with no horizon does not move.

**The new field `horizon_lift` states the rule.** The default is `CompoundedHorizonLift()`. Write `horizon_lift = ScaledHorizonLift()` to multiply the intercept and the residual block by the horizon instead, which is the first-order form. It is close for a short horizon, and its error grows with the horizon. A call of a factor prior constructor by position needs the new argument. In each type it stands before `ex` or `cache`.

**A `LowOrderPrior` states its horizon.** The new last field `horizon` holds the number of periods that `mu` and `sigma` describe, or `nothing` for one period of the data. The scenarios `X` and the loadings block `rr` always describe one period. So `mu == rr.M * f_pr.mu + rr.b` holds only when `horizon` is `nothing`. A `LowOrderPrior` that you build with a factor prior result `f_pr` needs the `horizon` of `f_pr`, and refuses another one. A prior result type of your own, a subtype of `AbstractPriorResult`, needs a property `horizon` too. The moment measures, the uncertainty sets, the entropy pooling views and `factor_attribution` read it. Give it `nothing` when the moments describe one period.

**An `AugmentedBlackLittermanPrior` refuses two horizons.** Its two priors `a_pe` and `f_pe` share one joint covariance, so both need the same `horizon`, or none.

**The uncertainty sets of the mean follow the horizon.** An error of the mean over `h` periods is about `h` times the error over one period. The mean set of a `NormalUncertaintySet` grew with the square root of `h`, and is now wider. The draws of an `ARCHUncertaintySet` described one period around a centre over `h` periods, and now each draw is compounded. An `OrthogonalUncertaintySet` reads the residual block over the horizon. A set over a prior with no horizon does not move.

**Entropy pooling and the calibration rules read one period.** The scenarios of a prior with a horizon describe one period. A `prior(...)` reference of an entropy pooling view, and each moment that a stage holds, now read the one-period image of the moments. Before, they read the moments over the horizon, so the solve raised, or moved the posterior by a large factor. A number in a view keeps its meaning. `RadialTailDecay` and the radius rules of a robust measure read the same image.

**The target of a moment measure describes one period.** A `LowOrderMoment`, a `HighOrderMoment` and a `ThirdCentralMoment` with no `mu` take the mean of the prior as the target of the scenarios. Over a prior with a horizon, they now take its one-period image. Before, a mean over 252 periods stood beside returns of one period, so almost every return was below the target. A prior estimator in the `mu` of one of these measures, or of a `MedianAbsoluteDeviation`, gives its mean over one period too. The `mu` of a `DistributionValueatRisk` keeps the horizon, because its `sigma` has the same horizon.

**A moment measure refuses a mean that has no image over one period.** A prior result with a `horizon` can hold a mean at or below -1, such as one that a view gives. A moment measure with no `mu` then raises a `SingularFitError`. Before, it gave a number. State the `mu` of the measure, or give a prior result whose means are above -1. A solve that meets the error runs its fallback chain.

**A horizon that has no value gives the `NaN` estimate.** Over a very long horizon a moment can be larger than the largest number of its type. `EmpiricalPrior` gave `Inf` with no message, and now it warns and prices no asset, so a solve runs its fallback chain. A view that moves a mean over the horizon to a loss of the whole investment does the same in a `FactorPrior`. A `BayesianBlackLittermanPrior` and an `AugmentedBlackLittermanPrior` raise a `SingularFitError` in this case, and a solve over them runs its fallback chain too.

**A factor attribution of a prior with a horizon describes one period.** Compounding is not additive, so the parts of a variance over `h` periods have no sum. `factor_attribution(w, pr)` takes the moments of `pr` to one period, and `ppy` scales the answer as before. The share of the residual no longer goes to zero with the horizon.

## From v0.88.0 to v0.88.1

### [The purge of a combinatorial cross-validation](@id migration-next-combinatorial-purge)

**A purge that empties a training set now raises.** A training fold between two test folds loses the purge on both sides. With more test folds than training folds, a split can hold only such folds. Before, `split` checked the purge of one side alone. With 252 rows, the call below gave 21 of 45 splits an empty training set.

```julia
cv = CombinatorialCrossValidation(; n_folds = 10, n_test_folds = 8, purged_size = 10,
                                  embargo_size = 5)
split(cv, rd)
```

Now `split` raises a `DomainError` that names the two sizes. When `n_test_folds` is more than half of `n_folds`, keep `2 * purged_size + embargo_size` below `div(T, n_folds)`. Give a smaller purge, fewer folds, or fewer test folds. A scheme with no empty training set does not change.

**`optimal_number_folds` can return another pair.** Before, it could return as many test folds as folds, or one fold more than the rows. The constructor or `split` refuses such a pair. Now each answer is a pair that `split` accepts, and every other answer stays the same. The new keywords `purged_size` and `embargo_size` state the purge of the scheme. The training size that the search compares with the target is then the size after the purge.

## From v0.88.4 to v0.88.5

### [The regime target of the default factor covariance](@id migration-next-factor-prior-regime-target)

**The default fit of a `CrossSectionalFactorPrior` moves.** The covariance of its default factor prior now takes `regime_target = MahalanobisTarget()`. It took `PortfolioTarget()`, the default of `RegimeAdjustedExpWeightedCovariance`, which stays as it is. The regime multiplier scales the whole factor covariance, so `f_pr.sigma`, the systematic part of `sigma`, and a `lambda` or a `c` that reads the factor moments all move. The expected factor returns do not move. A prior whose `pe` you state does not move either.

To keep the old numbers, state the old target:

```julia
CrossSectionalFactorPrior(; factors = factors,
                          pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                                              ce = RegimeAdjustedExpWeightedCovariance(;
                                                                                       centring = PreCentred(),
                                                                                       regime_target = PortfolioTarget())))
```

**Why the target changed.** `PortfolioTarget()` reads one portfolio of the factors, and that portfolio depends on the member that a constrained family of factors drops. So the multiplier depended on the dropped member, and `lambda` did too. The Mahalanobis distance reads every direction of the factor returns and does not depend on the basis. Where the weights of the family condition are constant, `lambda` is now the same for each dropped member. Where the weights move, each dropped member gives its own factor series, and a small difference stays: in one example the range of `lambda` fell from 0.143 to 0.004. On independent normal returns with no change of regime, both multipliers have a mean of one, and the spread of the Mahalanobis multiplier is 2 to 6 times smaller at 5 to 50 factors.

**One factor does not move.** `MahalanobisTarget()` now scores one asset, where it needed two. Over one asset it gives the multiplier of `PortfolioTarget()`, so a prior with one factor keeps its numbers. A `RegimeAdjustedExpWeightedCovariance` with `regime_target = MahalanobisTarget()` moves where a row has one asset to score: that row took no regime update before.

**A fit from the start costs more.** The bias factors of `MahalanobisTarget()` are computed once for each count of factors that a fit meets. That takes about 0.25 s at 5 factors, 0.5 s at 10, 1 s at 20 and 2.3 s at 50, for each batch fit. An online step reads the bias factors that the state holds, and pays nothing.

## From v0.88.6 to v0.89.0

### [The period of a Black-Litterman view](@id migration-next-views-over-one-period)

**A Black-Litterman view now describes one period of the data.** This changes a prior whose [`EmpiricalPrior`](@ref) has a `horizon`. A prior with no horizon gives the same result as before, to the last bit.

Before, each view met the prior moments over the horizon. So a view of a daily return changed its meaning when the horizon changed, and an entropy pooling prior read the same view as a daily one. Now the update reads the moments over one period, and the posterior compounds to the horizon. The risk-free rate `rf` is a rate over one period too. This applies to [`BlackLittermanPrior`](@ref), [`BayesianBlackLittermanPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref).

There are two ways to keep an opinion over the horizon. Convert the number to one period, with the relation `(1 + q)^(1 / h) - 1` for a view of one asset. A return of 10 % over 252 days is 0.000378 for each day:

```julia
q = 0.10
q1 = (1 + q)^(1 / 252) - 1
views = LinearConstraintEstimator(; val = ["A == $q1"])
```

For a view of a difference of two assets, divide the number by the horizon. This is the first-order form. Or state the period of the views with the new field `view_period`:

```julia
BlackLittermanPrior(; pe = EmpiricalPrior(; horizon = 252), sets = sets,
                    views = LinearConstraintEstimator(; val = ["A - B == 0.05"]),
                    view_period = HorizonViews())
```

**The default `tau` of views over the horizon is now `h / T`.** Before, it was `1 / T`, with `T` the number of observations. The mean over `h` periods has an error of about `h` times the error over one period, and the covariance grows with `h` alone. So `1 / T` made the error of the mean too small. State `tau = 1 / T` to get the result of before. The default of a [`BayesianBlackLittermanPrior`](@ref) stays `1 / T`, because that prior weighs a view against the covariance of the returns.

**A `tau` that you state now scales the error of a mean over one period.** This changes a [`BlackLittermanPrior`](@ref), a [`FactorBlackLittermanPrior`](@ref) and an [`AugmentedBlackLittermanPrior`](@ref) over a prior with a `horizon`. The error of the mean grows with the square of the horizon, so the same `tau` adds more variance than before. With a daily variance of 0.0001, a horizon of 252 days, `tau = 0.05` and a view of low confidence, the variance over the horizon goes from 0.027 to 0.41. To keep about the same variance, divide the old `tau` by `h`. This is the first-order form.

**A view that states the loss of the whole investment over one period raises a [`SingularFitError`](@ref).** Such a mean has no compounded return. A solve of [`optimise`](@ref) then runs its fallback chain. A [`FactorBlackLittermanPrior`](@ref) gives the `NaN` estimate with a warning.

**A constructor call by position changes.** Each of the four priors has the new field `view_period`. It comes after `tau` in a [`BlackLittermanPrior`](@ref), and after `horizon_lift` in the others. A [`LowOrderPrior`](@ref) has the new last field `one_period_sigma`, so a call by position takes one more argument. A call with keywords does not change.

**A posterior states its covariance over one period.** The covariance of a Black-Litterman posterior holds the error of its mean, which is the same number in each period. It does not compound as the covariance of new returns does, so the moments over the horizon alone do not give the covariance over one period back. The result now holds it in `one_period_sigma`, with the horizon. Each reader that joins the moments and the scenarios takes it: an entropy pooling prior, a co-moment, the error of the mean in an uncertainty set, and a ratio or a sum with a risk of the scenarios. So their answers over a posterior do not change with the horizon. A prior that wraps such a posterior, or a factor model over one, states the field too. The field is `nothing` in each other case.

When you replace `sigma` in such a result with [`forward_prior`](@ref), name `one_period_sigma` too. Pass `nothing` when your covariance compounds as the one of new returns.

**[`PriorExpectedReturns`](@ref) gives a mean over one period.** This changes an adapter whose prior has a `horizon`. Before, the answer was the mean over the horizon. An outer [`EmpiricalPrior`](@ref) then put a yearly mean beside a daily covariance, with no error. Now the answer describes one period, as the answer of each other expected returns estimator does. To get both moments over a horizon, give the `horizon` to the outer prior:

```julia
EmpiricalPrior(; me = PriorExpectedReturns(; pe = EmpiricalPrior()), horizon = 252)
```

To get the mean over the horizon alone, read it from the prior, with `prior(EmpiricalPrior(; horizon = 252), X).mu`.

**A ratio whose risk reads the scenarios takes its return over one period.** This changes [`expected_ratio`](@ref), [`expected_risk_ret_ratio`](@ref), [`expected_sric`](@ref), [`expected_risk_ret_sric`](@ref), [`ExpectedReturnRiskRatio`](@ref) and [`MaximumRatio`](@ref), when the prior has a `horizon`. Before, a ratio with a [`ConditionalValueatRisk`](@ref) put the mean over the horizon above a risk over one period. At a horizon of 252 days the ratio of one book was 26.7. It is now 0.096, at each horizon. A ratio with a variance keeps the horizon for both parts.

The same rule holds for each quantity that joins the two parts of a prior:

- [`MaximumUtility`](@ref) with a risk of the scenarios.
- A sum of an [`ArithmeticReturn`](@ref) and a [`LogarithmicReturn`](@ref).
- A ratio of a [`LogarithmicReturn`](@ref) and a variance. Its variance describes one period.
- A vector of measures such as `[StandardDeviation(), ConditionalValueatRisk()]`, and a [`RiskRatio`](@ref) of two such measures.
- A [`GenericValueatRiskRange`](@ref) of a parametric tail and a tail of the scenarios. One measure joins the two parts here, so its bound describes one period too. This holds in a [`RiskTrackingError`](@ref) and in a ceiling of an allocation set.

**The risk-free rate of a ratio has the period of its return.** State `rf` over one period for a risk of the scenarios, and over the horizon for a variance. A rate of 3 % over 252 days is 0.000117 for each day:

```julia
rf = 0.03
rf1 = (1 + rf)^(1 / 252) - 1
MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(; rf = rf1), opt = opt)
MeanRisk(; r = Variance(), obj = MaximumRatio(; rf = rf), opt = opt)
```

**The co-moments of a high order prior describe the horizon.** This changes a [`HighOrderPriorEstimator`](@ref) and a [`HighOrderFactorPriorEstimator`](@ref) over a prior with a `horizon`. Before, `kt`, `sk` and `V` described one period, beside a covariance over the horizon. At 252 days the kurtosis of one asset was 0.000024, and no law has a kurtosis below one. It is now 4.05. So a [`Kurtosis`](@ref), a [`NegativeSkewness`](@ref), a [`Skewness`](@ref) or a [`VarianceSkewKurtosis`](@ref) has the period of a variance, and a bound on it is a bound over the horizon:

- Compounding adds a positive skewness. Over a long horizon, the negative spectral coskewness `V` can be zero, and a [`NegativeSkewness`](@ref) alone then ranks no portfolio. Use a shorter horizon for it.
- A co-moment estimator with [`DownsideDeviation`](@ref) raises an `ArgumentError` when the prior has a `horizon`. A downside co-moment over one period does not determine the one over the horizon. Use [`FullDeviation`](@ref), or remove the `horizon`.
- A cokurtosis estimator of your own needs a method of [`cokurtosis_processor`](@ref) in a [`HighOrderPriorEstimator`](@ref) too, when the prior has a `horizon`. Before, only a [`HighOrderFactorPriorEstimator`](@ref) called it.

**The coefficient `l` of a utility changes its meaning with the return.** With a risk of the scenarios, both parts now describe one period. State `l` as you do for a prior with no horizon.

**A bound on one term keeps the horizon.** A `lb` of a return term bounds the mean over the horizon, and an `ub` of a variance bounds the variance over the horizon. The model states such a bound with a term of its own. So `res.ret` of a result can hold a second term, which is not in the return of the objective.

**A value of your own keeps its period.** The rule moves the moments that a term takes from the prior. A `mu`, a `sigma` or a fitted uncertainty set that you state stays as it is. A moment of the same prior moves, also when `factory(r, pr)` or an optimisation put it in the measure. So you can give the `r` and the `ret` of a result to a ratio.

**The penalty of a SRIC counts horizons.** This changes [`expected_sric`](@ref) and [`expected_risk_ret_sric`](@ref) for a ratio of the moments of a prior with a `horizon`. A sample of `T` periods holds `T / h` observations of a ratio over `h` periods, so the penalty is now `h` times larger. At 252 days and 1500 observations, the SRIC of one book goes from 2.018 to 1.355.

**An estimator of your own can need a method of [`PortfolioOptimisers.prior_reads`](@ref).** This is for a subtype of `AbstractJuMPReturnsEstimator`, and for a composite measure with no [`risk_input_kind`](@ref), under a prior with a `horizon`. The method states whether your type reads the moments and the scenarios of the prior. With no method, the call raises an error. This type reads the moments alone:

```julia
PortfolioOptimisers.prior_reads(::MyReturn) = (true, false)
```

## From v0.89.0 to v0.90.0

### [A covariance forecast with a constant asset](@id migration-next-constant-asset-forecast)

**An evaluation with cash has a score.** A covariance forecast has a zero row for an asset with a constant return, so it has no inverse. Before, `covariance_forecast_evaluation` left each step of such a universe unscored, with a warning that the forecast was not positive definite. Now two cases follow.

- The test returns of the asset agree with its location. The step scores the other assets, as without the constant asset. `n_valid` counts those assets, and `diagonal_ratio` is `NaN` at the constant one. Inverse volatility gives the asset a weight of zero.
- A test return of the asset differs from its location. `mahalanobis_ratio` and `qlike` are `Inf` at that step, and so is the `diagonal_ratio` of the asset. A warning names the asset and the step. The means of a summary are then `Inf` too.

A test portfolio keeps its weight in the constant asset. A portfolio that holds constant assets alone has a `standardised_return` and a `portfolio_qlike` of `NaN` when they agree, and an infinite one when they move. When the moves sum to zero to round-off, the `standardised_return` is `NaN`, and the `portfolio_qlike` stays `Inf`. The comparison of two forecasts reads the same scores, so give the two forecasts one rule for cash: a shrunk covariance matrix can give cash a variance, and its QLIKE loss then counts one more asset.

The returns of cash that come from its prices differ in their last digits. The keyword `constant` of `covariance_forecast_evaluation` and of `covariance_forecast_step` takes the constant series rule that allows for that.

**`CovarianceForecastEvaluationResult` has a last field `constant`.** It holds the rule of the evaluation, and `covariance_forecast_portfolio` reads it. A call of the constructor by position needs the new argument, for example `PriceRatioRoundOff()`.

### [The bound of a constant series](@id migration-next-constant-series-bound)

**A rule of your own gives a bound.** A subtype of `AbstractConstantSeriesRule` had a method of `is_round_off_spread`, which returned `true` or `false`. Now it has a method of `round_off_bound`, which returns the largest deviation from the mean that is round-off. A ratio needs the number, because it compares a risk and not a series.

```julia
struct AbsoluteDistance{T} <: PortfolioOptimisers.AbstractConstantSeriesRule
    tol::T
end

# Before
function PortfolioOptimisers.is_round_off_spread(rule::AbsoluteDistance, d::Number,
                                                 a::Number, c::Number, n::Integer)
    return d <= rule.tol
end

# Now
function PortfolioOptimisers.round_off_bound(rule::AbsoluteDistance, a::Number, c::Number,
                                             n::Integer)
    return rule.tol
end
```

A risk measure of your own reads the bound of a deviation. When its value has another unit, such as a squared return, give `PortfolioOptimisers.risk_round_off` a method for it. The function is public now, as `round_off_bound` is.

**These functions have the new keyword `constant`.** `expected_ratio`, `expected_risk_ret_ratio`, `expected_sric`, `expected_risk_ret_sric`, `cross_sectional_regression_r2`, `cross_sectional_regression_adjusted_r2` and their two plot functions take a constant series rule. The default is `PriceRatioRoundOff()`.

**The ratio of a cash portfolio is infinite.** The returns of a cash account differ in their last digits. Its risk was a number near 1e-17, so `expected_ratio`, `expected_sric` and the four ratio measures gave a number near 1e13. Now a risk of round-off is zero. The ratio is `Inf` for a return above the risk-free rate, `-Inf` below it, and `NaN` when the two agree. A `RiskRatio` of two risks that are round-off is `NaN`. The ratio of a portfolio with a real risk does not move. A rank of portfolios by their ratio can put cash first, so give `rf` the rate of the cash account.

**Cash has no Sortino ratio at its own rate, and no Calmar ratio from a drawdown of round-off.** `performance_summary` gave a large number for each, and now gives `NaN`, as it does for the Sharpe ratio. A constant loss keeps its Calmar ratio, because its drawdown is real.

**Four ratio measures have a last field `constant`.** They are `ExpectedReturnRiskRatio`, `MeanReturnRiskRatio`, `RiskRatio` and `NonOptimisationRiskRatio`. A call by position needs the new argument, for example `PriceRatioRoundOff()`. A call by keywords does not change.

**A forecast that is flat to round-off has no book.** `forecast_portfolio` gives weights of zero to a date at which the forecasts of all assets agree to their last digits. Before, such a date had a long and short book of 200 % gross. The `:rank` book under `ties = :ordinal` also gave that book to forecasts that are exactly equal, in the order of the assets, and now gives zero. The rank coefficients under `ties = :ordinal` do not change.

**Equal values have no shape and no R².** When the returns of a date agree to round-off, `cross_sectional_regression_r2` and `cross_sectional_regression_adjusted_r2` give `NaN`. So do `idio_skewness` and `idio_kurtosis` when the standardised returns agree. A factor whose information coefficient is the same at each date to round-off has an `ic_ir` and a `t_stat` of `NaN`. Each of them was a number that only round-off made.

**Cash from prices takes no part in a rule.** `AntiCorrelation` and `CorrelationMatch` give a correlation of zero to an asset or a window that is constant to round-off. The tail decays `HillTailDecay` and `RadialTailDecay`, and the radii `ConcentrationRadius`, `DimensionalRateRadius` and `DualNormRadius`, leave the asset out, as they did for an exact constant. They also leave it out when a shrunk covariance matrix gives it a variance. So their results move when the universe holds such an asset.

**These seven rules have a last field `constant`** for the constant series rule. A call by position needs the new argument, for example `HillTailDecay(12, PriceRatioRoundOff())`. A call by keywords does not change.

### [Equal price relatives](@id migration-next-equal-price-relatives)

**`ConfidenceWeightedMeanReversion` holds its book when every return of a period is equal.** A market holiday is such a period. It says nothing of one asset against another. Before, the round-off of a weighted mean could move the book by up to 66 % of its value. Now the book and the belief stay. A period with returns that are almost equal keeps its digits too. The weights after an ordinary period change in their last digits alone.

**The standard deviation formulation keeps a finite belief.** Under `StandardDeviationUpdate`, price relatives that are almost equal could give a belief of `NaN`, and each later book then kept it. A spread of 1e-4 was enough in `Float64`, and an ordinary day of 1 % in `Float32`. The gain is now written with no difference of two almost equal numbers. A step that gave a finite belief gives the same one to rounding.

**`confidence_step` takes the dispersion of the price relatives.** It took the weighted mean `xbar` and the weighted sum `W`, and it subtracted two numbers that are almost equal. Now it takes the dispersion `d`. A formulation of your own changes its method.

```julia
# Before
function PortfolioOptimisers.confidence_step(::MyUpdate, V::Real, phi::Real, xbar::Real,
                                             W::Real, M::Real, eps::Real)
    # reads V - xbar * W
end

# Now
function PortfolioOptimisers.confidence_step(::MyUpdate, V::Real, phi::Real, d::Real,
                                             M::Real, eps::Real)
    # reads d
end
```

## From v0.90.0 to v0.90.1

### [An `Online` wrapper in a part that is fitted again](@id migration-next-online-in-a-refit-part)

**A part that the head fits again refuses an [`Online`](@ref) at any depth when you build it.** This changes three types that an [`OnlinePortfolioSelection`](@ref) head can hold: [`ProgrammeAllocationSet`](@ref), [`RiskLoss`](@ref) and [`FollowTheLeader`](@ref). Each of them fits its prior, its risk measure or its optimiser again on the rows that the head holds, so the part folds no row and the wrapper has no meaning there.

Before, most of these calls raised an error at the first step of the head. But a set whose constraints read no prior ran, and it ignored the wrapper and its `max_history`. The constructor now throws an `ArgumentError` that names the field. Remove the wrapper, and state the window with a windowed estimator:

```julia
#! Before: the wrapper had no effect, or the first step raised an error.
ProgrammeAllocationSet(; slv = slv,
                       pe = HighOrderPriorEstimator(;
                                                    pe = Online(EmpiricalPrior();
                                                                max_history = 60)),
                       cbe = cbe)

#! Now: each fit reads the last 60 rows.
ProgrammeAllocationSet(; slv = slv,
                       pe = HighOrderPriorEstimator(;
                                                    pe = EmpiricalPrior(;
                                                                        ce = WindowedCovariance(;
                                                                                                window = 60),
                                                                        me = WindowedExpectedReturns(;
                                                                                                     window = 60)),
                                                    kte = WindowedCokurtosis(; window = 60),
                                                    ske = WindowedCoskewness(; window = 60)),
                       cbe = cbe)
```

## From v0.90.1 to v0.91.0

### [The previous weights of a selection that moves](@id migration-next-previous-weights-of-a-moving-selection)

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

**The sale of an asset that a selection leaves out is charged.** The sale was free, because the rates of [`Fees`](@ref) left the fit with the column of the asset. The fee now charges the sale at the liquidation rate `lq` when you state it, and at the turnover rate `tn` of the asset otherwise. The fixed rate `flq` charges it too when you state it. So a walk-forward with one of these rates gives a lower net return when its selection moves. For example, with `tn` at 10 basis points, the sale of a third of the book costs 3.33 basis points, which is the cost when the optimiser itself sets the weight to zero. No turnover bound limits the sale. The benchmark of a [`WeightsTracking`](@ref) with a fee of its own pays the sale in the same way.

An asset that a step leaves out because it delisted pays `lq` and `flq` alone, as in every other fit. The last row of the fit decides which asset is delisted. The active mask of an [`AssetPanel`](@ref), or the `span` of the prices, decides alone when the data states it. An asset with no value on that row but on the listing had a holiday, and pays for its sale. With no listing, the last return, or the last price, must be finite. To leave the sale free, state `lq` with a rate of zero:

```julia
Fees(; tn = Turnover(; w = w, val = 0.001), lq = Turnover(; w = w, val = 0.0))
```

**The fee of each asset does not hold that sale.** [`calc_asset_fees`](@ref), [`calc_total_asset_fees`](@ref) and [`calc_net_asset_returns`](@ref) give one entry for each asset of the fit, and the asset that left has none. Their sum is thus less than the total fee after such a selection. [`calc_selection_exit_fees`](@ref) gives the difference, as an amortised part for each period and a part charged once:

```julia
amortised, one_time = calc_selection_exit_fees(size(X, 1), res.fees)
```

**The context of a schedule and `predict` take the weights over the input data.** A function in a [`TimeDependent`](@ref) schedule reads `ctx.w_prev` with one weight for each asset of `ctx.rd`. The keyword `w_prev` of `predict(res, data)` on a [`PipelineResult`](@ref) takes one weight for each asset of `data`, and not one for each asset that the steps keep:

```julia
#! Before: the weights of the assets that the fitted steps keep.
predict(res, rd; wd = SelfFinancingDrift(), w_prev = w[kept])

#! Now: the weights of each asset of `rd`.
predict(res, rd; wd = SelfFinancingDrift(), w_prev = w)
```

## From v0.91.0 to v0.92.0

### [The gaps of a constrained family](@id migration-next-family-gaps)

**The prior does not depend on the dropped member.** A `CrossSectionalFactorPrior` with constrained `families` drops one member of each family, and the factor prior `pe` read the other members alone. A holiday of a kept member gave a gap to that member, and a holiday of the dropped member gave none, so one model had another prior for each choice of the dropped member. Now `pe` reads every member of the family, and a member with no return is a gap alone. The sample and the moments of `pe` go onto the zero-sum condition of the latest observation, and no asset return moves. Each choice of the dropped member gives one prior to rounding, in the batch fit, in the carry fold and under new scenario weights. A prior with no constrained family gives the same results as before, unless its factors are collinear and one of them has no return on a day. The section on the regime multiplier states that case.

**The results that move.** With benchmark weights that do not move and no gap, the results stay to rounding, unless `pe` is not linear in its sample, such as one that removes noise or one with a `horizon`, which reads the logarithms of the returns. In every other case the prior of a constrained family moves:

| Case | 3 members | 11 members | 20 members | 40 members |
| --- | --- | --- | --- | --- |
| no gap | 0.8 % (2.3 %) | 0.4 % (1.0 %) | 0.3 % (0.6 %) | 0.3 % (0.4 %) |
| one holiday of one member | 0.8 % (2.2 %) | 0.4 % (1.0 %) | 0.3 % (0.6 %) | 0.3 % (0.4 %) |
| each member closed on 4 % of the rows | 1.5 % (3.8 %) | 0.8 % (1.4 %) | 1.0 % (1.7 %) | 7.9 % (22 %) |
| the largest member suspended for 120 rows | 58 % (62 %) | 12 % (14 %) | 7.1 % (7.9 %) | 1.4 % (3.9 %) |
| the smallest member suspended for 120 rows | 3.3 % (5.6 %) | 0.6 % (1.1 %) | 0.3 % (0.5 %) | 0.3 % (0.4 %) |

The values are the move of the covariance of the assets, as a share of its norm, in a simulation with the default `pe`, a market, 400 observations and benchmark weights that move. Each cell is the median over the samples, with the largest move in brackets. With a `pe` that removes noise, the median move is 12 % to 16 % with no gap, and 14 % to 17 % with each member closed on 4 % of the rows.

**The factor prior reads one more factor for each family.** The factor axis of `pe` is the raw one, in the order of `rr.nf`. Three things can need a change:

- A view or a value of `pe` that names a factor by its place. The place of a factor is now its place in `rr.nf`, for each choice of the dropped member. Before, a factor after the dropped member was one place earlier. A view can now name the dropped member too.
- A factor prior of your own that inverts the covariance of its sample. The members hold one zero-sum condition, so that covariance has a rank of one less than its size for each constrained family.
- Code that reads `rr.csr.uf`. The mask has a column for each factor of `rr.nf`, and `rr.csr.f` still has no column for the dropped member. Use `PortfolioOptimisers.retained_factor_indices(rr.fcb)` to take the columns of `f`.

**A factor prior that does not read gaps.** A plain `pe`, such as `EmpiricalPrior()`, states no moment for a member with a gap. The assets of that member then have no moment, for each choice of the dropped member, and the other assets keep theirs. Before, the same gap could take the moments of the dropped member too, or of no member. Give a `pe` that reads gaps, such as the default, or write `ufmask = UnmaskedUnfittedReturn()`.

**The carry fold.** With a constrained family, `partial_fit!` folds no factor return into `pe`, and `prior` with no data folds `pe` over every carried observation. A step costs less than before, and the cost of an answer grows with the stream. The state keeps the bias factors of the regime statistic, so only the first answer of a stream computes them.

**`FoldOnly()` refuses a constrained family.** The constructor of `CrossSectionalFactorPrior` raises an `ArgumentError` under `carry = FoldOnly()` when `families` constrains a family, because the cost of an answer grows with the stream. Before, a named dropped member or `choice = PinnedChoice()` passed. The call before:

```julia
CrossSectionalFactorPrior(; factors, families = ["industry" => "industry=Banks"], carry = FoldOnly())
```

The call now, with the default of `carry`:

```julia
CrossSectionalFactorPrior(; factors, families = ["industry" => "industry=Banks"], carry = FoldOrRefit())
```

**An earlier state.** An estimator that a later `partial_fit!` started from, two or more steps ago, answers and steps again when the prior constrains a family. Before, and with no constrained family, it raises an `ArgumentError`.

**A horizon.** A `pe` with a `horizon` gives one prior for each choice of the dropped member too, under each `horizon_lift`. The condition holds over one period, and the compounded returns of the members do not hold it. `CompoundedHorizonLift()` puts the moments over one period onto the condition, and then compounds the moments of the assets. `ScaledHorizonLift()` compounds the moments of every member, and then puts them onto the condition. Before, `ScaledHorizonLift()` compounded the members without the dropped one. With no gap and weights that do not move, the dropped member then moved the covariance by 2.6 % at a horizon of 21 periods and by 35 % at 252.

**The fields of the two regime estimators.** `RegimeAdjustedExpWeightedCovariance` and `RegimeAdjustedExpWeightedVariance` have a last field `memory`, with the default `nothing`. A call with every argument by position gives one more value.

**The regime multiplier after a missing return.** A `RegimeAdjustedExpWeightedCovariance` with `regime_target = MahalanobisTarget()` counted one direction too many when one column of its sample is an exact combination of the others and the sample has a missing return. The multiplier was then wrong. Now it counts the directions of the returns. A sample with no missing return, or with no such combination, gives the same results.

The default `CrossSectionalFactorPrior` with no constrained family reads this multiplier too. Its factor returns hold such a combination when its factors are collinear, such as a market beside every industry. In a simulation with 11 industries, one holiday of one industry made the systematic covariance of the assets 13.5 % larger than the one of the same model with the constrained family. The two now differ by 2e-7.

## From v0.92.0 to v0.93.0

### [A very small weight is no holding](@id migration-next-small-weight-is-no-holding)

A solver stops near a zero weight and not on it. Three parts of the library read such a rest as a holding. Each of them now asks [`PortfolioOptimisers.is_holding`](@ref), the rule that [`PreviousWeights`](@ref) already has. The number type of the weight gives the limit, about `1.2e-4` for `Float64`. An exact type, such as `Rational`, has a limit of zero.

**A fixed fee charges the positions that the book holds.** The fixed rates `fl`, `fs` and `flq` of a [`Fees`](@ref) charged each weight above `1e-8`, and an interior-point solver leaves more than that on each asset. So a book of 31 positions in 100 assets paid for 100. The charge falls for each portfolio whose solver left such rests, and the net returns rise by the same amount. The proportional rates do not change.

**The field `tol` takes the place of the field `kwargs`** in [`Fees`](@ref) and [`FeesEstimator`](@ref). It is the largest weight that is no holding. State the old value to get the old charge:

```julia
#! Before
Fees(; fl = 1e-4, kwargs = (; atol = 1e-8))

#! Now
Fees(; fl = 1e-4, tol = 1e-8)
```

State a larger `tol` when the tolerance of your solver is loose, and a smaller one when your book holds real weights below the default, such as a book of ten thousand assets.

**A missing return at such a weight gives no warning**, and `strict = true` does not refuse it. This changes no return, because a missing return counts as zero in each case. The report of a weight on an asset that is not investable follows the same rule.

**[`factor_attribution`](@ref) reads an unknown entry at such a weight as zero.** One rest on an asset in the warm-up of its variance made the total of the attribution `NaN`. [`EntrywiseUnknown`](@ref) has a new field `tol`, and `EntrywiseUnknown(; tol = 0)` keeps the exact test.
