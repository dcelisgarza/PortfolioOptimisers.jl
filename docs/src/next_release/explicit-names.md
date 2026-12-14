```@meta
Description = "Each type name with a short form now spells its words in full. An acronym that the glossary defines keeps an alias."
```

# [Type names are spelled in full words](@id migration-next-explicit-names)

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
