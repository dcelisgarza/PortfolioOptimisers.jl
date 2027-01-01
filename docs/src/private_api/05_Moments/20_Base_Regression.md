```@meta
Description = "Base regression, private API of PortfolioOptimisers.jl: PSEUDO_R2_VARIANTS, ADJUSTED_PSEUDO_R2_VARIANTS, MIN_VAL_STEPWISE_REGRESSION_CRITERIA, …"
```

# Base regression: private API

```@docs
PSEUDO_R2_VARIANTS
ADJUSTED_PSEUDO_R2_VARIANTS
MIN_VAL_STEPWISE_REGRESSION_CRITERIA
MAX_VAL_STEPWISE_REGRESSION_CRITERIA
STEPWISE_REGRESSION_CRITERIA
AbstractRegressionEstimator
AbstractRegressionResult
AbstractLoadingsRegressionResult
AbstractCrossSectionalRegressionResult
AbstractFactorFamilyBasis
AbstractRegressionAlgorithm
AbstractStepwiseRegressionAlgorithm
AbstractStepwiseRegressionCriterion
MinValStepwiseRegressionCriterion
MaxValStepwiseRegressionCriterion
MinMaxValStepwiseRegressionCriterion
RegE_Reg
set_idiosyncratic_covariance(re::Regression, esigma::Option{<:VecNum_MatNum}, edof::Option{<:VecNum}, ediv::Option{<:VecNum})
set_row_key(re::Regression, idx::Option{<:VecInt}, ts::Option{<:VecDate})
kept_row_positions
has_family_rebasis(rr::AbstractLoadingsRegressionResult)
default_regression_criterion_variant
regression_criterion_func
RegressionPolarity
regression_sample
regression_fit_gaps
regression_polarity
regression_threshold
pin_regression_choice(re::AbstractTimeSeriesRegressionEstimator, ::MatNum, ::MatNum, ::Option{<:ObsWeights} = nothing)
glm_fit_kwargs
assert_target_kwargs_weights
PortfolioOptimisers.assert_finite_factor_rows
constant_response_row
intercept_fit_coefficients
asset_fit_coefficients
is_saturated_fit
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
