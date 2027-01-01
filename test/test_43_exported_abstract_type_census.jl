@testset "Exported abstract type census: the export list is an allow-list" begin
    using PortfolioOptimisers, Test

    #=
    `CLAUDE.md`: "Never export an abstract type unless explicitly told to." The rule was
    stated and gated nowhere, and six abstract types gained an export across the feature
    matrix, prior, constraint generation, asset sets and similarity work before anyone
    counted: `AbstractFeatureMatrixEstimator`, `AbstractPhylogenyFeatureAlgorithm`,
    `AbstractConstraintSpace`, `AbstractSimilarityMatrixAlgorithm`
    and `AbstractNonNegativeSimilarityMatrixAlgorithm`. The exported abstract surface
    almost doubled, from seven names to thirteen, over five separate pieces of work.

    Neither gate in `test_26_docs.jl` can see an abstract type. `leaf_types` skips one by
    construction (`if !isabstracttype(T) && parentmodule(T) === PortfolioOptimisers`), and
    the "every exported function is accounted for" gate keeps only a `Function`. An
    exported abstract type is in neither population, so all six passed silently.

    This census closes that hole. Every exported abstract type must appear in the
    allow-list below, so an export becomes a deliberate edit to this file and never an
    accident. An export is public API: adding an entry was the maintainer's call, not a
    decision made in passing while landing a feature.

    Issue #1489 (2026-10-05) changed who makes that call. The section "A user-facing name
    is declared without approval" of `.github/instructions/julia-source-code.instructions.md`
    now declares a name without approval when it is unambiguously user-facing: `public` when
    users extend it, exported when users use it directly. An abstract type is extended, so
    it is `public` and goes on `allowed_public` below. The census still names every entry,
    so a declaration stays a deliberate edit, and an ambiguous case still goes to the
    maintainer.

    The list held seven names when the census was written. `AbstractTimeDependentCallable` and
    `AbstractTimeDependentOptimiserCallable` left it on 2026-08-19, when the time-dependent callable
    family was reclassified (ADR 0030, amendment): the family root moved to
    `AbstractEstimator` and gained a third member, `AbstractTimeDependentConstraintCallable`, and
    none of the three is exported. Five names remain.

    Both lists hold one name per line, in `sort` order, fenced from the formatter, so two
    branches that each add a name touch different lines and rebase cleanly.
    =#
    #! format: off
    allowed_export = Set([
        :AbstractCentralityAlgorithm,
        :AbstractHierarchicalRiskMeasure,
        :AbstractRegimeAdjustedTarget,
        :AbstractRiskMeasure,
        :AbstractUncertaintyEpsAlgorithm
    ])
    #! format: on

    #=
    `public` is the weaker declaration, and `names(PortfolioOptimisers)` returns both, so a
    census that reads that list alone reports names it should not. Two are deliberate from
    the start: a caller subtypes `AbstractCustomJuMPObjective` or `AbstractCustomJuMPConstraint` to write a
    custom objective or constraint (ADR 0036), and the two vector aliases are `AbstractVector`
    over those families, which `isabstracttype` also answers `true` for. ADR 0154 adds a
    second route: an abstract type whose docstring carries a `# Interfaces` section earns a
    `public` declaration on the type and on every verb the section names, one
    promotion-ticket directory at a time (issue #553) — `AbstractVectorToScalarMeasure` joined this
    way on 2026-09-17 (issue #1127), the nine `src/01_Base/` types joined the same day (issue
    #1126), the twenty-five `src/05_Moments/` types joined the same day (issue #1130), the five
    `src/03_InputData/` types joined the same day too (issue #1128), the six
    `src/04_MatrixProcessing/` types below joined the same day again (issue #1129),
    `AbstractPreorderBy` from `src/08_Phylogeny/` joined the same day (issue #1131), the
    three `src/09_ConstraintGeneration/` types joined the same day as well (issue #1132), the
    fifteen `src/11_UncertaintySets/` types joined the same day (issue #1134), the three
    `src/10_Prior/` types joined the same day (issue #1133), the four
    `src/16_RiskMeasures/` types below joined the same day too (issue #1137), the seventeen
    `src/17_Optimisation/` types below joined the same day again (issue #1138), the two
    `src/20_AssetSelection.jl` types below joined the same day once more (issue #1139), and
    the four `src/10_Prior/` family types below — `AbstractPriorEstimator`'s own section
    tells an author to subtype one of them — joined on 2026-09-17 too (issue #1146), and
    the five online-selection types below — the rule, the geometry, the set, the slack and
    the price-level statistic — joined on 2026-09-18 with their `# Interfaces` sections
    (issue #1161). The nine types whose `# Interfaces` sections the sweeps of #1040, #1042,
    #1044 and #1052 wrote — the six preprocessing types, `AbstractReturnsResult`,
    `AbstractAssetSelector` and `AbstractSubPortfolioUniverse` — joined on 2026-09-25 (issue #1301).
    `AbstractPricesResult`, `AbstractPhylogenyFeatureAlgorithm`, `AbstractCollateralAlgorithm`
    and `AbstractSchurComplementAlgorithm` joined on 2026-09-26 (PR #1204), after #1012, #848, #1337
    and #881 wrote their `# Interfaces` sections. `AbstractObservedExposureEstimator` joined
    with its `# Interfaces` section on 2026-09-28 (issue #1368). The two Calibration Slot
    families of `CrossSectionalFactorPrior`, `AbstractSpannedShrinkageCalibrationAlgorithm` and
    `AbstractOrthogonalForecastScaleCalibrationAlgorithm`, and the two families of the fields of
    their rules, `AbstractForecastErrorAlgorithm` and `AbstractForecastScaleWarmupAlgorithm`,
    joined with their first rules on 2026-10-05 (issue #1483, the maintainer's ruling).
    Seven families whose concrete members were already exported joined the same day under
    the rule of #1489: `AbstractLastObservationAlgorithm`, `AbstractEmptyPairAlgorithm`,
    `AbstractPanelCollapseAlgorithm`, `AbstractWindowRule`, `AbstractChoiceRule`,
    `AbstractNeutralisationWeights` and `AbstractOrthogonalForecastFit`.
    `AbstractSystematicRepair`, the family of the Systematic Repair rule of
    `CrossSectionalFactorPrior`, joined with its `# Interfaces` section and its two members on
    2026-10-08 (issue #1576). `AbstractCarryRule`, the family of the Carry Rule of the same
    prior, joined with its two members on 2026-10-08 (issue #1602). `AbstractUnseenMemberRule`,
    the family of the Unseen Member rule of the same prior, joined with its `# Interfaces`
    section and its two members on 2026-10-08 (issue #1606). `AbstractCrossSectionalSolveAlgorithm`,
    the family of the solve rule of the two cross-sectional regression estimators, joined with
    its `# Interfaces` section on 2026-10-15 (issue #1721, the maintainer's ruling).
    `AbstractRatioFormulation`, the family of the ratio of a lifted variance, joined with its
    `# Interfaces` section the same day under the rule of #1489, after #1676 exported its two
    members. `AbstractLeverageOneMask`, the family of the Leverage-One Mask of the
    Cross-Sectional Factor Prior, joined with its `# Interfaces` section and its two members the
    same day (issue #1720). `AbstractUnfittedReturnMask`, the family of the Unfitted Return Mask
    of the same prior, joined with its `# Interfaces` section and its two members on 2026-11-30
    (issue #2439). `AbstractScatterCompletion`, the family of the scatter completion rule of the
    same prior, joined with its `# Interfaces` section and its two members on 2026-12-06 (issue
    #2661). `AbstractShrunkExpectedReturnsIntensity`, the family of the rule
    that clamps the intensity of `JamesStein` and `BayesStein`, joined with its `# Interfaces`
    section and its three members on 2026-10-21 (issue #1784, the maintainer's ruling).
    `AbstractHighOrderPriorEstimator`, the fifth family that `AbstractPriorEstimator`'s own
    section tells an author to subtype, joined with its `# Interfaces` section on 2026-10-22
    (issue #531): `HighOrderPriorEstimator` subtypes it directly. On 2026-10-28 the holder
    `AbstractLastObservation` became the abstract family itself, with the `# Interfaces` section of
    `AbstractLastObservationAlgorithm`, which left the list. `LastRow` and `LastActiveRow`
    subtype it directly (issue #1861, the maintainer's ruling).
    `AbstractPipelineEstimator`, `AbstractPipelineResult` and `AbstractBaseSmythBrobyCovariance` joined
    with their `# Interfaces` sections on 2026-10-28 (issue #1890, from the verdict of #1874).
    `AbstractUnpricedWeightAlgorithm` joined with its `# Interfaces` section on 2026-11-02
    (issue #1950): the rule of `FiniteAllocationInput` for the weight of an Unpriced Asset. It
    became `AbstractWeightRedistributionAlgorithm` on 2026-12-03 (issue #2538), a rule for the
    weight of any mask of assets.
    `AbstractWeightBoundsEstimator` joined with its `# Interfaces` section on 2026-11-05
    (issue #2006): `WeightBoundsEstimator` and `ScoreWeightBounds` subtype it.
    `AbstractCountOrFraction` joined with its `# Interfaces` section on 2026-11-06
    (issue #2013): `CountOf` and `FractionOf` subtype it, and each field of a part of a set
    holds one of them.
    `AbstractSearchReduction` joined with its `# Interfaces` section on 2026-11-15 (issue
    #2002): `EachValue` and `PerCandidate` subtype it, and the slot `r_sca` of a search holds
    one of them. `AbstractPositionReading` and `AbstractConcentrationAlgorithm` joined with
    their `# Interfaces` sections on 2026-11-23 (issue #2018): the readings and the forms of
    a `ConcentrationLimit` subtype them. `AbstractHeldSideFormulation` joined with its `# Interfaces`
    section on 2026-12-03 (issue #2512): `WeightBoundsHeldSide` and `LinearRelaxationHeldSide`
    subtype it, and the field `held_side` of a `MixedIntegerRiskBudgeting` holds one of them.
    `AbstractGateLeakAction` joined with its `# Interfaces` section on 2026-12-15 (issue #2834):
    `PolishGateLeak`, `RefuseGateLeak` and `ResolveGateLeak` subtype it, and the field `leak`
    of a `JuMPOptimiser` holds one of them.
    `AbstractRelistingAlgorithm` and `AbstractBookRestart` joined with their `# Interfaces`
    sections on 2026-12-01 (issue #2346, the ruling after the re-audit of #2358): the `relist`
    and the `restart` rules of an `OnlinePortfolioSelection` subtype them.
    `AbstractDeficitSource` joined with its `# Interfaces` section on 2026-12-05 (issue
    #2566, the ruling J4-a.2): `NoDeficitSource` and `CashDeficitSource` subtype it, and the
    field `d_src` of a `ThresholdWeightFinaliser` holds one of them.
    `AbstractRightSideRule` joined with its `# Interfaces` section on 2026-12-06 (issue
    #2628, the maintainer's ruling): `FiniteSampleRightSide` and `AsymptoticRightSide` subtype
    it, and the field `rhs` of a `BisquareRho` holds one of them.
    `AbstractExactFitRule` joined with its `# Interfaces` section on 2026-12-05 (issue #2635,
    the ruling of judgement 4 of PR 2630): `DropExactFit` subtypes it, and the field
    `exact_fit` of a `MinimumCovarianceDeterminant` holds it or `nothing`.
    `AbstractExactFitTest` joined with its `# Interfaces` section on 2026-12-15 (issue #2832,
    the maintainer's ruling): `PivotShareTest` and `DeviationRankTest` subtype it, and the
    field `exact_fit_test` of a `MinimumCovarianceDeterminant` holds one of them.
    `AbstractFractionalCountRule` joined with its `# Interfaces` section on 2026-12-22 (issue
    #2875, the maintainer's ruling): `NeighbourMeanCount`, `RoundedCount` and
    `PolynomialCount` subtype it, and the field `fractional_count` of a `LinearMoment` holds
    one of them.
    `AbstractRetryRule` joined with its `# Interfaces` section on 2026-12-05 (issue #2605):
    `FailureRetry`, `BudgetRetry` and `LeastCashRetry` subtype it, and the field `retry` of a
    `ThresholdWeightFinaliser` holds one of them.
    `AbstractUnpricedAssetAlgorithm` joined with its `# Interfaces` section on 2026-12-08
    (issue #2599, the ruling N1 + M1 of 2026-12-05): `DropUnpricedAsset` and `HoldWholeStep`
    subtype it, and the field `unpriced` of an `OnlinePortfolioSelection` holds one of them.
    `AbstractDegenerateStartRule` joined with its `# Interfaces` section on 2026-12-05 (issue
    #2619, the ruling of judgement 4 of PR 2630): `DropDegenerateStart` subtypes it, and the
    field `degenerate` of an `SCovariance` holds it or `nothing`.
    `AbstractJointFitRule` joined with its `# Interfaces` section on 2026-12-05 (issue #2634,
    the rulings of judgements 2 and 3 of PR 2630): `ClimbJointFit`, `FixPilotCentre` and
    `BisectJointFit` subtype it, and the field `joint_fit` of a `ConditionNumberIntensity`
    holds one of them or `nothing`.
    `AbstractRobustTailFormulation` joined with its `# Interfaces` section on 2026-12-15 (issue
    #2799, the maintainer's ruling): `InlineDifferenceRobustTail` and
    `AuxiliaryDifferenceRobustTail` subtype it, and the field `formulation` of the three
    distributionally robust tail measures holds one of them.
    `AbstractFixedFitRule` joined with its `# Interfaces` section on 2026-12-15 (issue #2750,
    the maintainer's ruling of 2026-12-14): `TakePilotIntensity` subtypes
    it, and the field `fixed_fit` of an `OracleIntensity` holds one of them or `nothing`.
    `AbstractLinkThreshold` and `AbstractBlockCorrelation` joined with their `# Interfaces`
    sections on 2026-12-23 (issue #3006): `AdaptiveLinkThreshold` subtypes the first, and the
    field `t` of a `CorrelationLinks` holds it or a number. `PairwiseRows` and `JointRows`
    subtype the second, and the field `bcor` of a `BlockDiagonalCovariance` holds one of them
    or `nothing`. `AbstractUnfittedPairRule` joined with them: `KeepInnerEntry` and
    `StatedCorrelation` subtype it, and the field `unfitted` of the two rules holds one.
    `CommonCorrelation` joined the subtypes of `AbstractBlockCorrelation` on 2026-12-24
    (issue #3036), and its field `bcor` holds another member or `nothing`.
    `BlockAverageCorrelation` joined the subtypes of `AbstractUnfittedPairRule` with it
    (issue #3065).
    `AbstractLinkCountRule` joined with them too: `SharedRowCount` and
    `OwnRowCount` subtype it, and the field `count` of an `AdaptiveLinkThreshold`
    holds one.
    `AbstractScaleCeilingAction` joined with its `# Interfaces` section on 2026-12-16 (issue #2850,
    the maintainer's ruling on J2): `RefuseScaleCeiling` and `RaiseScaleCeiling` subtype it,
    and the field `kceil` of a `JuMPOptimiser` holds one of them or `nothing`.
    `AbstractSubspaceShareTest` joined with its `# Interfaces` section on 2026-12-22 (issue
    #2722, the maintainer's ruling of 2026-12-08): `LineShareTest` and `SubspaceShareTest`
    subtype it, and the field `share_test` of a `TylerCovariance` holds one of them or
    `nothing`.
    `AbstractConstantViewRule` joined with its `# Interfaces` section on 2026-12-22 (issue
    #2973, the maintainer's ruling): `EqualVarianceConstants` and `VarianceRatioConstants`
    subtype it, and the field `constant` of a `BlackLittermanPrior` holds one of them.
    `AbstractConstantChoiceRule` joined with its `# Interfaces` section on 2026-12-23 (issue
    #2975, the maintainer's ruling): `PendingConstantChoice` and `EmptyConstantChoice` subtype
    it, and the field `constant` of a `PinnedChoice` holds one of them.
    `AbstractConstantSeriesRule` joined with its `# Interfaces` section on 2026-12-25 (issue
    #3071, the maintainer's ruling): `PriceRatioRoundOff` and `EntryCountRoundOff` subtype
    it, and the field `constant` of a `DoubleBootstrap` holds one of them.
    `AbstractLeverageOneVariance` joined with its `# Interfaces` section on 2026-12-25 (issue
    #3121, the maintainer's ruling): `MeanLeverageOneVariance` and `ZeroLeverageOneVariance`
    subtype it, and the field `leverage_one_variance` of an `OrthogonalUncertaintySet` holds
    one of them.
    `AbstractCrossValidationEstimator` joined with its `# Interfaces` section on 2026-12-24 (issues #2984
    and #3013): the section names the two optional answers that a scheme of a caller gives to the
    calibration of a `TargetReturnForecast`.
    `AbstractResidualFillRule` joined with its `# Interfaces` section on 2026-12-25 (issue
    #3116, the maintainer's ruling): `MeanResidualFill` and `ZeroResidualFill` subtype it, and
    the field `residual_fill` of a `CrossSectionalFactorPrior` holds one of them.
    `AbstractEffectiveTrialsEstimator` joined with its `# Interfaces` section on 2026-12-28
    (issue #2942): `MatchedMaximumTrials` and `AllTrials` subtype it, and the keyword `ntrials`
    of `deflated_sharpe_ratio` takes one of them.
    `AbstractInverseVarianceFillRule` joined with its `# Interfaces` section on 2026-12-28 (issue
    #3165, the maintainer's ruling): `CapitalisationInverseVarianceFill` and
    `ZeroInverseVarianceFill` subtype it, and the field `inverse_variance_fill` of a
    `BlendedInverseVarianceWeights` holds one of them.
    They are held to their own list for the same reason — public is API too.
    `AbstractOffFactorAlgorithm` joined with its `# Interfaces` section on 2026-12-29 (issue
    #2948, the maintainer's ruling on its question 3): `FreeOffFactor` and `HedgedOffFactor`
    subtype it, and the field `off_factor` of a `FactorRiskContribution` and of a
    `FactorRiskBudgeting` holds one of them or `nothing`.
    `AbstractStrengthGrid` joined with its `# Interfaces` section on 2026-12-29 (issue #2882,
    the maintainer's ruling): `EstimatorStrengthGrid` and `StrengthGrid` subtype it, and the
    field `grid` of a `CrossValidatedStrength` holds one of them.
    `AbstractInfeasibleViewAlgorithm` joined with its `# Interfaces` section on 2026-12-31 (issue
    #3269, the maintainer's ruling): `InfeasibleViewRefusal` and `TargetLineFallback` subtype
    it, and the field `on_infeasible` of a `MeucciEntropyPoolingPrior` holds one of them.
    =#
    #! format: off
    allowed_public = Set([
        :AbstractARCHBootstrapSet,
        :AbstractAllocationSet,
        :AbstractAmbiguityRadiusCalibrationAlgorithm,
        :AbstractAmbiguityTailWeightCalibrationAlgorithm,
        :AbstractAssetScorer,
        :AbstractAssetSelector,
        :AbstractBaseGerberCovariance,
        :AbstractBaseGerberIQCovariance,
        :AbstractBaseHierarchicalOptimisationResult,
        :AbstractBaseOptimisationEstimator,
        :AbstractBaseSmythBrobyCovariance,
        :AbstractBinWidthBins,
        :AbstractBins,
        :AbstractBlockCorrelation,
        :AbstractBookRestart,
        :AbstractBootstrapDraws,
        :AbstractBootstrapUncertaintySetEstimator,
        :AbstractBranchOrder,
        :AbstractCalibrationWarmup,
        :AbstractCandidateWeightAlgorithm,
        :AbstractCarryRule,
        :AbstractCentring,
        :AbstractChoiceRule,
        :AbstractCokurtosisEstimator,
        :AbstractCollateralAlgorithm,
        :AbstractCompactRadiusAlgorithm,
        :AbstractConcentrationAlgorithm,
        :AbstractConfidenceUpdate,
        :AbstractConstantAssetRule,
        :AbstractConstantChoiceRule,
        :AbstractConstantSeriesRule,
        :AbstractConstantViewRule,
        :AbstractConstraintEstimator,
        :AbstractConstraintResult,
        :AbstractConstraintSpace,
        :AbstractCorrelationVolatility,
        :AbstractCoskewnessEstimator,
        :AbstractCountOrFraction,
        :AbstractCovarianceEstimator,
        :AbstractCovarianceShrinkageTarget,
        :AbstractCoverageAlgorithm,
        :AbstractCrossSectionalRegressionEstimator,
        :AbstractCrossSectionalSolveAlgorithm,
        :AbstractCrossSectionalTransform,
        :AbstractCrossSectionalWeightsAlgorithm,
        :AbstractCrossValidationEstimator,
        :AbstractCrossValidationSearchScorer,
        :AbstractCustomExpectedReturnsValueAlgorithm,
        :AbstractCustomJuMPConstraint,
        :AbstractCustomJuMPObjective,
        :AbstractDateAdjusterEstimator,
        :AbstractDeficitSource,
        :AbstractDeformationCalibrationAlgorithm,
        :AbstractDegenerateStartRule,
        :AbstractDenoiseAlgorithm,
        :AbstractDenoiseEstimator,
        :AbstractDependencyReach,
        :AbstractDescriptorEstimator,
        :AbstractDetoneEstimator,
        :AbstractDiagonalConstruction,
        :AbstractDistanceAlgorithm,
        :AbstractDistanceBlendAlgorithm,
        :AbstractDistanceEstimator,
        :AbstractDistanceScaleAlgorithm,
        :AbstractDynamicWeights,
        :AbstractEdgeDirection,
        :AbstractEdgeLength,
        :AbstractEdgeNormalisation,
        :AbstractEdgeWeightRule,
        :AbstractEffectiveTrialsEstimator,
        :AbstractEfficiencyTarget,
        :AbstractElasticNetAlgorithm,
        :AbstractEmptyPairAlgorithm,
        :AbstractEntropyPoolingViewFormulation,
        :AbstractEstimatorValueAlgorithm,
        :AbstractExactFitRule,
        :AbstractExactFitTest,
        :AbstractExogenousGraph,
        :AbstractExpectedReturnsEstimator,
        :AbstractExposureEstimator,
        :AbstractFiniteAllocationOptimisationEstimator,
        :AbstractFixedFitRule,
        :AbstractFoldAggregation,
        :AbstractFoldStatistic,
        :AbstractForecastErrorAlgorithm,
        :AbstractForecastScaleWarmupAlgorithm,
        :AbstractForecastTarget,
        :AbstractFractionalCountRule,
        :AbstractFrontierBoundEstimator,
        :AbstractGapReturnAlgorithm,
        :AbstractGateLeakAction,
        :AbstractGerberCovarianceAlgorithm,
        :AbstractGerberIQCovarianceAlgorithm,
        :AbstractGerberIQDecayEstimator,
        :AbstractGerberIQEpsilonEstimator,
        :AbstractGerberIQGammaEstimator,
        :AbstractGerberIQScalerEstimator,
        :AbstractGradientPredictor,
        :AbstractGradientTransform,
        :AbstractGraphRequirement,
        :AbstractHacVolatility,
        :AbstractHeldSideFormulation,
        :AbstractHierarchicalOptimisationResult,
        :AbstractHighOrderPriorEstimator,
        :AbstractHighOrderPriorEstimator_Factor,
        :AbstractHolidayPairRule,
        :AbstractHorizonLift,
        :AbstractHurdleTarget,
        :AbstractImpliedVolatilityAlgorithm,
        :AbstractIndefiniteBlockRule,
        :AbstractInfeasibleViewAlgorithm,
        :AbstractInverseVarianceFillRule,
        :AbstractJointFitRule,
        :AbstractJuMPWeightFinaliserFormulation,
        :AbstractLastObservation,
        :AbstractLearningRateSchedule,
        :AbstractLevelRecursion,
        :AbstractLeverageOneMask,
        :AbstractLeverageOneVariance,
        :AbstractLinkCountRule,
        :AbstractLinkThreshold,
        :AbstractLinkage,
        :AbstractLongRunForm,
        :AbstractLongRunKernel,
        :AbstractLowOrderPriorEstimator_Asset,
        :AbstractLowOrderPriorEstimator_AssetFactor,
        :AbstractLowOrderPriorEstimator_Factor,
        :AbstractMaskRecord,
        :AbstractMatrixPenalty,
        :AbstractMatrixProcessingAlgorithm,
        :AbstractMatrixProcessingEstimator,
        :AbstractMatrixSquareRootAlgorithm,
        :AbstractMeanTestEstimator,
        :AbstractMeanTestSpan,
        :AbstractMinimumCovarianceDeterminantAlgorithm,
        :AbstractMissingDataFilterAlgorithm,
        :AbstractNetworkScope,
        :AbstractNeutralisationWeights,
        :AbstractNonFiniteAllocationOptimisationEstimator,
        :AbstractNonFiniteAllocationOptimisationResult,
        :AbstractNonJuMPOptimisationResult,
        :AbstractNonlinearShrinkageAlgorithm,
        :AbstractNormCeilingCalibrationAlgorithm,
        :AbstractNormError,
        :AbstractNumberSubsetsEstimator,
        :AbstractObservationCountAlgorithm,
        :AbstractObservedExposureEstimator,
        :AbstractOffFactorAlgorithm,
        :AbstractOnlineObjective,
        :AbstractOnlinePortfolioSelectionAlgorithm,
        :AbstractOpinionPoolingAlgorithm,
        :AbstractOptimisationAlgorithm,
        :AbstractOptimisationEstimator,
        :AbstractOptimisationModelResult,
        :AbstractOptimisationResult,
        :AbstractOptimisationReturnCode,
        :AbstractOrderedWeightsArrayFunction,
        :AbstractOrthogonalForecastFit,
        :AbstractOrthogonalForecastScaleCalibrationAlgorithm,
        :AbstractOrthogonalScaling,
        :AbstractOrthogonalityMetric,
        :AbstractOverlapStudentLaw,
        :AbstractPairVarianceRule,
        :AbstractPanelCollapseAlgorithm,
        :AbstractPanelField,
        :AbstractPanelFieldInput,
        :AbstractPanelFillAlgorithm,
        :AbstractPartialFitState,
        :AbstractPassiveAggressiveSlack,
        :AbstractPathCalibration,
        :AbstractPatternMatchSelector,
        :AbstractPeel,
        :AbstractPenalisedRegressionTarget,
        :AbstractPenaltyPlacement,
        :AbstractPenaltyScaler,
        :AbstractPenaltyStrength,
        :AbstractPhylogenyFeatureAlgorithm,
        :AbstractPipelineEstimator,
        :AbstractPipelineResult,
        :AbstractPortfolioOptimiser,
        :AbstractPositionReading,
        :AbstractPositiveDefiniteEstimator,
        :AbstractPreorderBy,
        :AbstractPreprocessingEstimator,
        :AbstractPreprocessingResult,
        :AbstractPreviousWeightsSource,
        :AbstractPriceLevelStatistic,
        :AbstractPricesPreprocessingEstimator,
        :AbstractPricesPreprocessingResult,
        :AbstractPricesResult,
        :AbstractPriorEstimator,
        :AbstractPriorResult,
        :AbstractPriorStepRule,
        :AbstractPriorUncertaintySetEstimator,
        :AbstractProgrammeAllocationSet,
        :AbstractProjectionGeometry,
        :AbstractRangeRiskMeasure,
        :AbstractRatioFormulation,
        :AbstractRealisedTarget,
        :AbstractRedundancyAlgorithm,
        :AbstractRegimeAdjustedMethod,
        :AbstractRegimeDebias,
        :AbstractRegressionTarget,
        :AbstractRelistingAlgorithm,
        :AbstractReportBlock,
        :AbstractResidualFillRule,
        :AbstractRetryRule,
        :AbstractReturnForecastEstimator,
        :AbstractReturnsPreprocessingEstimator,
        :AbstractReturnsPreprocessingResult,
        :AbstractReturnsResult,
        :AbstractReturnsSource,
        :AbstractRightSideRule,
        :AbstractRiskMeasureSettings,
        :AbstractRobustCovarianceEstimator,
        :AbstractRobustReweighting,
        :AbstractRobustShrinkageIntensity,
        :AbstractRobustTailFormulation,
        :AbstractSAlgorithm,
        :AbstractSRho,
        :AbstractSampleSelector,
        :AbstractScalariser,
        :AbstractScaleCeilingAction,
        :AbstractScatterCompletion,
        :AbstractSchurComplementAlgorithm,
        :AbstractSearchCrossValidationResult,
        :AbstractSearchReduction,
        :AbstractSelectionRule,
        :AbstractSeriationEstimator,
        :AbstractSeriationResult,
        :AbstractShrunkDenoiseAlpha,
        :AbstractShrunkExpectedReturnsIntensity,
        :AbstractSignificanceCalibrationAlgorithm,
        :AbstractSortingNetworkMerge,
        :AbstractSortingNetworkOrdering,
        :AbstractSpannedShrinkageCalibrationAlgorithm,
        :AbstractSparsePortfolioAlgorithm,
        :AbstractStepWeighting,
        :AbstractStrengthDivergence,
        :AbstractStrengthGrid,
        :AbstractStrengthSelection,
        :AbstractSubPortfolioUniverse,
        :AbstractSubsetShrinkageIntensity,
        :AbstractSubsetSizeEstimator,
        :AbstractSubspaceShareTest,
        :AbstractSystematicRepair,
        :AbstractTimeDependentCallable,
        :AbstractTimeDependentConstraintCallable,
        :AbstractTimeDependentOptimiserCallable,
        :AbstractTimeSeriesRegressionEstimator,
        :AbstractTrackingAlgorithm,
        :AbstractTrendTest,
        :AbstractTylerShrinkageAlgorithm,
        :AbstractUncertaintyKAlgorithm,
        :AbstractUncertaintySetAlgorithm,
        :AbstractUncertaintySetClass,
        :AbstractUncertaintySetEstimator,
        :AbstractUncertaintySetResult,
        :AbstractUnfittedPairRule,
        :AbstractUnfittedReturnMask,
        :AbstractUnknownEntryRule,
        :AbstractUnpenalisedRegressionTarget,
        :AbstractUnpricedAssetAlgorithm,
        :AbstractUnseenMemberRule,
        :AbstractVarianceEstimator,
        :AbstractVectorEstimatorValueAlgorithm,
        :AbstractVectorToScalarMeasure,
        :AbstractViewPeriod,
        :AbstractWeightBoundsEstimator,
        :AbstractWeightDeviation,
        :AbstractWeightFinaliser,
        :AbstractWeightRedistributionAlgorithm,
        :AbstractWeightsSource,
        :AbstractWindowRule,
        :AbstractWindowSizeEstimator,
        :AbstractZeroStartDebias,
        :VecJuMPConstr,
        :VecJuMPObj
    ])
    #! format: on

    is_abstract(n) = isdefined(PortfolioOptimisers, n) &&
                     isa(getfield(PortfolioOptimisers, n), Type) &&
                     isabstracttype(getfield(PortfolioOptimisers, n))
    abstract_names = filter(is_abstract, names(PortfolioOptimisers))
    exported = Set(filter(n -> Base.isexported(PortfolioOptimisers, n), abstract_names))
    published = Set(filter(n -> !Base.isexported(PortfolioOptimisers, n), abstract_names))

    # Both directions are named, so a failure says which name moved and which way.
    for (label, found, allowed) in
        (("exported", exported, allowed_export), ("public", published, allowed_public))
        added = sort!(collect(setdiff(found, allowed)))
        dropped = sort!(collect(setdiff(allowed, found)))
        @test ("$label abstract types missing from the allow-list", added) ==
              ("$label abstract types missing from the allow-list", Symbol[])
        @test ("allow-list entries no longer $label", dropped) ==
              ("allow-list entries no longer $label", Symbol[])
    end

    #=
    Two floors on the census itself. A predicate that quietly stopped matching would satisfy
    every assertion above with an empty set on each side, so the shape has to be proven
    alive: the module still defines far more abstract types than it publishes, and the
    published ones are a small minority of them.
    =#
    defined = filter(names(PortfolioOptimisers; all = true)) do n
        return is_abstract(n) &&
               parentmodule(getfield(PortfolioOptimisers, n)) === PortfolioOptimisers
    end
    @test length(defined) > 200
    @test length(exported) < length(defined) / 10

    #=
    The three names stay reachable through the module prefix, which is what an extension
    needs to subtype them, and each keeps its docstring and its private mirror-page entry.
    Unexported is not undocumented. They are pinned by name so the regression cannot come
    back quietly. `AbstractConstraintSpace` left this list on 2026-09-17: its docstring
    carries a `# Interfaces` section, so ADR 0154 promotes it to `public` (issue #1132), and
    it now sits on `allowed_public` above. The time-dependent callable family
    (`AbstractTimeDependentCallable`, `AbstractTimeDependentConstraintCallable`,
    `AbstractTimeDependentOptimiserCallable`) left the same way on 2026-09-17 (issue #1138): the
    2026-08-19 amendment to ADR 0030 kept the family unexported by design, but did not
    anticipate ADR 0154 -- the root's own `# Interfaces` section already states "subtype one
    of the two children, not this root", so promoting the root to `public` alongside its
    children restates that rule as the public contract rather than contradicting it.
    `AbstractPhylogenyFeatureAlgorithm` left the same way on 2026-09-26: the sweep of #848 wrote
    its `# Interfaces` section, and it now sits on `allowed_public` above.
    =#
    for n in (:AbstractAssetPanelEstimator, :AbstractSimilarityMatrixAlgorithm,
              :AbstractNonNegativeSimilarityMatrixAlgorithm)
        @test is_abstract(n)
        @test !Base.isexported(PortfolioOptimisers, n)
        @test n ∉ names(PortfolioOptimisers)
    end
end
