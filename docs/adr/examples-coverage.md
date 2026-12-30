# Examples coverage

This page tracks which pipeline-stage topics have a worked example or user-guide page, which
are partially covered, and which are still unwritten. The grouping follows the structure that
[ADR 0014](0014-group-docs-by-pipeline-stage.md)
fixes. That ADR records the *decision*, and this page is the *current inventory*.

## Status rules

Mark a topic covered (✅) only when all of the following hold:

- The example runs end-to-end under Kaimon.
- `pre-commit run -a` passes.
- The page opens with a `!!! tip "When to reach for this"` admonition.
- The page ends with a digestible visualisation and carries a `#src` `## Findings` block.

| Symbol | Meaning |
| ------ | ------- |
| ✅ | Covered. An example or a user-guide page exists and runs. |
| ⬜ | Not yet written. |
| 🔶 | Partially covered. The topic is a supporting detail inside another page, and it needs its own example. |

## 1. Foundations

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | Getting started: `prices_to_returns`, `ReturnsResult`, basic `MeanRisk` solve | `examples/1_foundations/01_Getting_Started.jl` |
| ✅ | Data preprocessing: `price_ingestion`, the Listing Span, `PriceGapFill`, `MissingDataFilter`, `price_jumps`, `PriceJumpFilter`, handling stale prices and gaps around `prices_to_returns` | `examples/1_foundations/02_Data_Preprocessing.jl` |
| ✅ | Asset selection: `ScoreSelector` with `ThresholdRule`/`RankRule` (a `CountOf` and a `FractionOf`), `ZeroVarianceFilter`, `CompleteAssetSelector`, `RedundancySelector` with `PairwiseCorrelation` vs `CorrelationComponents` vs `ClusterGroups`, the universe as fitted state, step-order invalidation, tuning `best` as a hyperparameter, the trust-neither tie policy | `examples/1_foundations/03_Asset_Selection.jl` |

## 2. Moments and priors

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | Expected returns estimation (`SimpleExpectedReturns`, `ShrunkExpectedReturns`, `EquilibriumExpectedReturns`, windowed variants) | `examples/2_moments_priors/01_Expected_Returns_Estimation.jl` |
| ✅ | Covariance estimation (classical, Gerber, Smyth-Broby, mutual info, distance, denoising, detoning, `NonlinearShrinkage`, `GraphicalLassoCovariance`, an estimator of another package in a variance slot and in `covariance_forecast_evaluation`) | `examples/2_moments_priors/02_Covariance_Estimation.jl` |
| ✅ | Higher-moment estimation (coskewness, cokurtosis, `HighOrderPriorEstimator`) | `examples/2_moments_priors/03_Higher_Moment_Estimation.jl` |
| ✅ | Factor priors (`FactorPrior`, `HighOrderFactorPriorEstimator`, stepwise, dimension-reduction and penalised regression) | `examples/2_moments_priors/04_Factor_Priors.jl` |
| ✅ | Black-Litterman prior (views, `views_conf`, equilibrium prior, posterior, a view on constant assets) | `examples/2_moments_priors/05_Black_Litterman.jl` |
| ✅ | Advanced Black-Litterman variants: `BayesianBlackLittermanPrior`, `FactorBlackLittermanPrior` (`rsd`/`l`), `AugmentedBlackLittermanPrior` (asset + factor views) | `examples/2_moments_priors/06_Advanced_Black_Litterman.jl` |
| ✅ | Entropy pooling (views on every moment, tail views, functions of prior values, an upper bound on the value at risk) | `examples/2_moments_priors/07_Entropy_Pooling.jl` |
| ✅ | Opinion pooling | `examples/2_moments_priors/08_Opinion_Pooling.jl` |
| ✅ | Uncertainty sets (`NormalUncertaintySet` box/ellipsoidal, `q` sweep, mean and covariance forms, `DeltaUncertaintySet`, and a description of the `ARCHUncertaintySet` block bootstrap) | `examples/2_moments_priors/09_Uncertainty_Sets.jl` |
| ✅ | Windowed moment estimators: `WindowedCovariance`, `WindowedExpectedReturns` (trailing `window`, index-vector window for a named episode, `eweights` observation weights, prior wiring, caller-driven rolling demo) | `examples/2_moments_priors/10_Windowed_Estimators.jl` |
| ✅ | Robust covariance: `MinimumCovarianceDeterminant` (`DetMCD`, `FastMCD`, `MinimumCovarianceDeterminantReweighting`, `MinimumCovarianceDeterminantSmallSampleCorrection`, `KeepExactFit`), `SCovariance`, `MMCovariance`, `TylerCovariance` with `shr`, `RobustExpectedReturns`, `RobustCovarianceResult`, a `TimeDependent` setting, the rules of a defeated fit, `SingularFitError` and the optimiser fallback | `examples/2_moments_priors/12_Robust_Covariance.jl` |
| ⬜ | Regime-adjusted estimators: `RegimeAdjustedExpWeightedCovariance` and `RegimeAdjustedExpWeightedVariance`, the covariance conditioned on a regime model | none |
| 🔶 | Implied volatility estimator: `ImpliedVolatility`. It needs a live Python/PythonCall environment. A stub that shows how to plug it into `EmpiricalPrior` would help. | none |

## 3. Optimisers

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | `MeanRisk` objectives (`MinimumRisk`, `MaximumReturn`, `MaximumRatio`, `MaximumUtility`) | `examples/3_optimisers/01_MeanRisk_Objectives.jl` |
| ✅ | Efficient frontier: both directions, `Frontier` helper, `NearOptimalCentring` frontier | `examples/3_optimisers/02_Efficient_Frontier.jl` |
| ✅ | Pareto surface: multi-objective, `plot_measures` | `examples/3_optimisers/03_Pareto_Surface.jl` |
| ✅ | Multiple risk measures: vector of risk measures, scalariser sweep, `HighOrderPriorEstimator` | `examples/3_optimisers/04_Multiple_Risk_Measures.jl` |
| ✅ | OWA risk measures: `OrderedWeightsArray` with closed-form vectors (`owa_gmd`, `owa_cvar`, `owa_tg`, `owa_tgrg`, `owa_wr`, `owa_rg`, `owa_cvarrg`), approximate formulation, `OrderedWeightsArrayRange`, L-moment CRM with `NormalisedConstantRelativeRiskAversion`, observation weights | `examples/3_optimisers/05_OWA_Risk_Measures.jl` |
| ✅ | `BrownianDistanceVariance` and `VarianceSkewKurtosis`: the sorting-network, exact OWA, NormOneCone and inequality formulations of `alg2`, the closed form of the value, both rank-expression variants, and `VarianceSkewKurtosis` with `HighOrderPriorEstimator` + SCS, custom skewness/kurtosis scales | `examples/3_optimisers/06_Brownian_Distance_Variance_and_VarianceSkewKurtosis.jl` |
| ✅ | Drawdown-family risk measures: `AverageDrawdown`, `UlcerIndex`, `MaximumDrawdown`, `DrawdownatRisk`, `ConditionalDrawdownatRisk`, alpha sweep, drawdown upper-bound constraint, post-optimisation `drawdowns()` / `cumulative_returns()` analytics | `examples/3_optimisers/07_Drawdown_Risk_Measures.jl` |
| ✅ | Exotic / tail risk measures: `EntropicValueatRisk`, `RelativisticValueatRisk`, `PowerNormValueatRisk`, `GenericValueatRiskRange`, cross-evaluation vs CVaR, κ-interpolation (EVaR↔worst realisation), `p`-sweep, asymmetric two-sided range, a range as the objective, a bound and a `Frontier` on the gain tail, a range of your own with `RangeTails`, `DistributionallyRobustConditionalValueatRisk` | `examples/3_optimisers/08_Exotic_Tail_Risk_Measures.jl` |
| ✅ | Risk budgeting: `AssetRiskBudgeting`, `RelaxedRiskBudgeting`, `FactorRiskBudgeting`, a long-short `MixedIntegerRiskBudgeting` with `WeightBoundsHeldSide` and `LinearRelaxationHeldSide` | `examples/3_optimisers/09_Risk_Budgeting.jl` |
| ✅ | Risk contribution: asset and factor variance risk contributions using `rc` constraints, objective-function sweep (`MinimumRisk`, `MaximumUtility`, `MaximumRatio`) | `examples/3_optimisers/10_Risk_Contribution.jl` |
| ✅ | Clustering optimisers: `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` | `examples/3_optimisers/11_Clustering_Optimisers.jl` |
| ✅ | Clustering optimisers with mixed risks: mixed risk measures, scalariser sweep, constrained `HierarchicalEqualRiskContribution` | `examples/3_optimisers/12_Clustering_Mixed_Risks_And_Constraints.jl` |
| ✅ | Meta-optimisers overview: `NestedClustered`, `Stacking`, `SubsetResampling`, `min_solved` and the zero weight of a dropped sub-portfolio (#2322, #2677) | `examples/3_optimisers/13_Meta_Optimisers.jl` |
| ✅ | Subset resampling and cross-validation: `SubsetResampling`, `cross_val_predict`, frontier of a meta-optimiser, Deferred Quantities in a risk-measure slot (fold and subset stability, ADR 0051) | `examples/3_optimisers/14_Subset_Resampling_and_Cross_Validation.jl` |
| ✅ | Near optimal centering | `examples/3_optimisers/15_Near_Optimal_Centering.jl` |
| ✅ | Feature matrices as a distance source: `FeatureDistance` driving `ClustersEstimator`, all four producers (literal matrix, `AssetSetsFeatures` and its graded edge-authoring grammar, `RegressionFeatures`, `PhylogenyFeatures`), `Proximity`'s `decay` crossed against `HopCount`/`PathLength` separations, metric domains and the `sim` slot, static vs time-varying shapes and the four collapse rules, the `z_src` carrier selector (`:data` slices, `:prior` refits), the square-`Z` non-commutation with an asset view, the meta-optimiser collapse onto synthetic assets, and what cross-validation exposes (a time-varying literal `ze` fails an observation fold, and a bare `PathLength()` makes `Z`'s scale sample-dependent, additively) | `examples/3_optimisers/16_Feature_Distance_Clustering.jl` |
| ✅ | Exogenous graphs: `ExogenousGraph` (edge-list and block forms, the `At` layout, `adjacency`), `ExogenousGraphSeries` through `price_ingestion` and `graph_in_force`, `plot_exogenous_graph`, `graph_union` and `GraphUnion`, `WalkDistance` over a `WalkProfilePanel` in HRP, HERC, Schur and NCO (the drop of an unreadable asset, a fold reads its own graph, the online walk-forward), `BlendDistance` of the walk and the returns, `PrecomputedDistance`, `ExogenousNetwork` in `phylogeny_matrix` and a `CentralityConstraint`, `dependency_exposure`, `DependencySpace` and the section of `portfolio_report` (#2171, #2172, #2173, #2202, #2207, #2208, #2286, #2295, #2515, #2527, #2680) | `examples/3_optimisers/21_Exogenous_Graphs.jl` |
| ✅ | Maximum diversification: `MaximumRatio` with `rf = 0` of `StandardDeviation` on a prior whose `me` is `StandardDeviationExpectedReturns`, compared with `InverseVolatility`, minimum variance and equal weight, the identity with the minimum variance of a `CorrelationCovariance` prior, and a cap on the number of assets by `card` and by an `L1UncertaintySet` on the volatilities with `MaximumReturn` and `NoRisk` (#2152, #2177) | `examples/3_optimisers/19_Maximum_Diversification.jl` |
| ✅ | `Blend`: the weighted mean of the weights of members, `BlendResult`, a fixed Combination Weight `scale`, `Blend(res; v, ranks, scale, pred)` over the kept candidates of a search with `InverseRankWeight`, `LinearRankWeight`, `ExponentialScoreWeight` and `ProportionalScoreWeight`, the online step `partial_fit!(blend, rd)` and `Online(blend; max_history)` (#2531, #2535, #2536, #2677) | `examples/3_optimisers/20_Blend.jl` |

## 4. Constraints and costs

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | Budget constraints | `examples/4_constraints_costs/01_Budget_Constraints.jl` |
| ✅ | Linear and group constraints | `examples/4_constraints_costs/02_Linear_Group_Constraints.jl` |
| ✅ | Cardinality and threshold constraints (`card`, `gcarde`, `scard`/`slt`/`sst`, `sgcarde`/`sglt`/`sgst`, which need a MIP solver, `leak` and `kceil`) | `examples/4_constraints_costs/03_Cardinality_and_Threshold.jl` |
| ✅ | Phylogeny and centrality constraints: `ple`/`cte`, the `sep` separation dial (`HopCount` hop shells vs `PathLength` radius balls, the related-pair ladder, `separation_budget` and the diameter clamp), the unguarded bare-`PathLength()` collapse onto one name, and where `sep` is inert on a weighted centrality route | `examples/4_constraints_costs/04_Phylogeny_Centrality.jl` |
| ✅ | Turnover and tracking | `examples/4_constraints_costs/05_Turnover_and_Tracking.jl` |
| ✅ | Fees and net returns | `examples/4_constraints_costs/06_Fees_and_Net_Returns.jl` |
| ✅ | Regularisation and effective assets | `examples/4_constraints_costs/07_Regularisation.jl` |
| ✅ | Nested clustered optimisation with layered constraints and fees | `examples/4_constraints_costs/08_Nested_Clustered_Constraints.jl` |
| ✅ | Custom objectives and constraints (`cobj`/`ccnt`): `CustomJuMPObjective`/`CustomJuMPConstraint`, `add_custom_objective_term!`/`add_custom_constraint!`, the `get_w`/`get_k`/`get_constraint_scale` idiom, objective-sense sign, and vector composition | `examples/4_constraints_costs/09_Custom_Objectives_and_Constraints.jl` |
| ✅ | Benchmark tracker: `MinimumRisk` of a `TrackingRiskMeasure` with a `ReturnsTracking` index, a `card` sweep through a mixed-integer solver, and the check that each capped tracker beats the equal-weighted portfolio (#2152) | `examples/4_constraints_costs/11_Benchmark_Tracker.jl` |
| ✅ | Weight finalisers: `JuMPWeightFinaliser` with a group floor, a turnover limit and a `card` on clustering and naive optimisers, its `obj` (`ErrorWeightFinaliser`, `EuclideanProjection`, `EntropicProjection`), a failed solve as an `OptimisationFailure` and the fallback, `ThresholdWeightFinaliser` with its rules `wr`, `retry` and `net` against the mixed-integer threshold of a finaliser and of a `JuMPOptimiser` through a `Blend` (#2679) | `examples/4_constraints_costs/12_Weight_Finalisers.jl` |
| ✅ | EU fund mandate: the UCITS 5/10/40 rule with `ConcentrationLimitEstimator` per issuer, an exclusion list, an ESG floor and a carbon cap as factor-exposure constraints, `SumLargestConcentration`, `concentration_margins`, and gross and short caps with `PositionConstraintEstimator` (#2024) | `examples/4_constraints_costs/13_EU_Fund_Mandate.jl` |

## 5. Validation and tuning

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | Cross-validation: `KFold`, `CombinatorialCrossValidation`, `IndexWalkForward`, `NearestQuantilePrediction` | `examples/5_validation_tuning/01_Cross_Validation.jl` |
| ✅ | Hyperparameter tuning (grid and randomised search, many measures and scorers, `deflated_sharpe_ratio`, `multiple_testing_hurdle`) | `examples/5_validation_tuning/02_Hyperparameter_Tuning.jl` |
| ✅ | `DateWalkForward`: calendar-aligned walk-forward using Julia's `Dates` module (month-end `adjuster`, `previous` alignment) | `examples/5_validation_tuning/01_Cross_Validation.jl` (§2.3.2) |
| ✅ | `Pipeline`: end-to-end workflow as a fitted, tunable unit: `PricesResult`, `MissingDataFilter` (universe as fitted state), `Imputer` (train-only fill values), `PricesToReturns`, slot injection, price-level walk-forward CV, joint preprocessing + optimiser tuning, structural search, `ObservationWindow` first step with `observation_window_rows` and a window in each fold, `WeightsToShares` last step and `RealisedWeights` (#2533, #2534, #2678) | `examples/5_validation_tuning/03_Pipelines.jl` |
| ✅ | Time-dependent constraints: in-field `TimeDependent` schedules vs callables vs static under every CV scheme, `TimeDependentContext`, `PreviousWeightsFunction`, entry-substitution/fold-count validation, inertness outside fold loops, a schedule inside a prior (ADR 0030) | `examples/5_validation_tuning/04_Time_Dependent_Constraints.jl` |
| ✅ | Train/test splitting: `train_test_split` (keyword and estimator forms), `TrainTestSplit`/`TTS` as the first pipeline step, sizing by count vs fraction, complement and embargo, the leakage argument for the first-position rule, `fit_predict` on the held-out window, pass-through replay on fresh data, holdout-excludes-CV (ADR 0031) | `examples/5_validation_tuning/05_Train_Test_Split.jl` |
| ✅ | Weight drift and held weights: `wd`/`SelfFinancingDrift` and `pws`/`DriftedWeights` as two independent switches on a walk-forward, `HeldWeightsResult` and the weight path, the turnover cap that binds the decision or the trade, `AmortisedFees` as the one-off charge's clock (ADR 0110) | `examples/5_validation_tuning/08_Weight_Drift_and_Held_Weights.jl` |
| ✅ | The online walk-forward: `OnlineIndexWalkForward` as the Online Scheme, the identity with the batch expanding run fold for fold over a moving universe, `partial_fit!`/`optimise(opt)` by hand, `Online` as the wrapper for a member with no exact fold and `max_history` as the rolling window, the search through the one loop, `Resume`, the moment seam's accuracy on a level against the textbook formula, and the gain measured by prior family and by head (ADRs 0136 to 0144, and 0167) | `examples/5_validation_tuning/09_Online_Walk_Forward.jl` |

## 6. Post-processing

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | Finite allocation: rounding fractional weights to integer lots, `port_opt_view` of an allocator and of its `FiniteAllocationInput` after a selection, and the rule `wr` of an asset with no price (#2676) | `examples/6_post_processing/01_Finite_Allocation.jl` |
| ✅ | Plotting and reporting | `examples/6_post_processing/02_Plotting_and_Reporting.jl` |
| ✅ | Performance attribution: `cumulative_returns`, `drawdowns`, realised-performance scorecard, `calc_net_returns`/`calc_fees` cost drag, `risk_contribution` attribution (post-optimisation diagnostics) | `examples/6_post_processing/03_Performance_Attribution.jl` |
| ✅ | Portfolio Report (ADR 0228): `portfolio_report` over the three prediction types (the `ranked` candidates of a search with `n_best`, a `CombinatorialCrossValidation` population, one `predict` fold with a `DiscreteAllocation`), the `price` column of its Allocation table, `groups`, `measures` and `rf`, `default_report_figures` with one figure of the caller, `write_report` as HTML and Markdown with PNG figures, and the HTML file shown on the docs page in a frame and as a link (#1951) | `examples/6_post_processing/04_Portfolio_Report.jl` |

## 7. Putting it together (end-to-end profiles)

| Status | Topic | File |
| ------ | ----- | ---- |
| ✅ | Retail daily profile | `examples/7_putting_it_together/01_Profile_Retail_Daily.jl` |
| ✅ | Desk monthly profile | `examples/7_putting_it_together/02_Profile_Desk_Monthly.jl` |
| ✅ | Institutional profile | `examples/7_putting_it_together/03_Profile_Institutional.jl` |
| ✅ | Factor + Black-Litterman + JuMP pipeline: `FactorBlackLittermanPrior` (factor-premia views), then a constrained `MaximumRatio` (per-asset and sector caps), then `DiscreteAllocation`, isolated as a reusable factor-views profile | `examples/7_putting_it_together/04_Profile_Factor_Views.jl` |

## User guide gaps

| Status | Topic | Where |
| ------ | ----- | ----- |
| ✅ | Data preprocessing and imputation before `prices_to_returns` | `user_guide/01_Data_and_Priors.jl` §1 |
| ✅ | OWA vs moment-based vs quantile-based risk measure families, and when to choose each | `user_guide/03_Risk_Measures.jl` §3, §5 |
| ✅ | Drawdown as a risk measure vs as a post-optimisation diagnostic | `user_guide/03_Risk_Measures.jl` §3 + `user_guide/02_Optimisers.jl` §2 |
| ✅ | The full Black-Litterman family and how the Bayesian, Factor, and Augmented variants differ from the base form | `user_guide/01_Data_and_Priors.jl` §3 |
| ✅ | Windowed and regime-adjusted moment estimators: motivation and trade-offs vs full-sample estimators | `user_guide/01_Data_and_Priors.jl` §3 |
| ✅ | The online walk-forward: the one keyword, the identity with the batch run, the `Online` wrapper and the rolling window, the measured gain, and the resume | `user_guide/09_Online_Walk_Forward.jl` |
