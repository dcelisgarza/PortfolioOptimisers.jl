"""
$(DocStringExtensions.TYPEDEF)

Computes the Spanned Shrinkage, the `lambda` of a Cross-Sectional Factor Prior, from the fit.

The Spanned Shrinkage blends the expected factor returns of the nested factor prior with the spanned coefficients `g` of the Return Forecast, and it lies in `[0, 1]`. A rule of this family stands in the `lambda` slot of [`CrossSectionalFactorPrior`](@ref), and [`Num_SpanShrinkCal`](@ref) is the bound of that slot, so a rule of another family is refused at construction.

A rule is called as `alg(key, pr, w, slv, ctx)`, as [`resolve_calibration_slot`](@ref) states, and returns the shrinkage. The prior refuses a returned number outside `[0, 1]`.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractSpannedShrinkageCalibrationAlgorithm` and implement the following methods:

## The functor

  - `(alg::AbstractSpannedShrinkageCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the Spanned Shrinkage.

### Arguments

  - `key`: Name of the slot that is being resolved, `:lambda`.
  - `pr`: The factor moments of the nested factor prior, on the reduced factor axis of the estimated factors and the observed factors.
  - `w`: The observation weights of `pr`, or `nothing`.
  - `slv`: `nothing`.
  - `ctx`: A [`CalibrationContext`](@ref) whose `cs` carries the fit of the prior.

### Returns

  - `lambda::Number`: The Spanned Shrinkage, in `[0, 1]`.

## `reads_forecast_history`

  - `reads_forecast_history(alg::MySpannedShrinkage) -> Bool`: Returns `true` when the rule reads `ctx.cs.hist`. Add it only for a rule that reads the history, because the default answers `false`.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref)
  - [`Num_SpanShrinkCal`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_calibration`](@ref)
  - [`PrecisionBlend`](@ref): the default rule of the slot.
  - [`SteinShrinkage`](@ref): the family's rule that reads the intensity of a shrunk expected-returns estimator.
"""
abstract type AbstractSpannedShrinkageCalibrationAlgorithm <: AbstractCalibrationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Orthogonal Forecast Scale, the `c` of a Cross-Sectional Factor Prior, from the fit.

The Orthogonal Forecast Scale multiplies the part of the Return Forecast that the latest Factor Exposures do not span, and it lies in `[0, ∞)`. A rule of this family stands in the `c` slot of [`CrossSectionalFactorPrior`](@ref), and [`Num_OrthFcScaleCal`](@ref) is the bound of that slot, so a rule of another family is refused at construction.

A rule is called on the same terms as a rule of [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref), and returns the scale. The prior refuses a returned number that is negative or not finite.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractOrthogonalForecastScaleCalibrationAlgorithm` and implement the following methods:

## The functor

  - `(alg::AbstractOrthogonalForecastScaleCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the Orthogonal Forecast Scale.

### Arguments

  - `key`: Name of the slot that is being resolved, `:c`.
  - `pr`: The factor moments of the nested factor prior, on the reduced factor axis of the estimated factors and the observed factors.
  - `w`: The observation weights of `pr`, or `nothing`.
  - `slv`: `nothing`.
  - `ctx`: A [`CalibrationContext`](@ref) whose `cs` carries the fit of the prior.

### Returns

  - `c::Number`: The Orthogonal Forecast Scale, finite and `>= 0`.

## `reads_forecast_history`

  - `reads_forecast_history(alg::MyOrthogonalForecastScale) -> Bool`: Returns `true` when the rule reads `ctx.cs.hist`. Add it only for a rule that reads the history, because the default answers `false`.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`Num_OrthFcScaleCal`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_calibration`](@ref)
  - [`ForecastCalibrationSlope`](@ref): the family's rule that reads the calibration slope of the orthogonal forecast.
"""
abstract type AbstractOrthogonalForecastScaleCalibrationAlgorithm <:
              AbstractCalibrationAlgorithm end
"""
    const Num_SpanShrinkCal = Union{AbstractSpannedShrinkageCalibrationAlgorithm,
                                    Function, Number}

Field bound for the Spanned Shrinkage slot: the shrinkage itself, a rule of the family, or a plain function of the same five arguments.

The bound names one family, so a rule of the Orthogonal Forecast Scale family in the `lambda` slot is refused at construction. A function carries no family, so the name of the slot states the quantity there, as for [`Num_SigCal`](@ref).

# Related

  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`Num_OrthFcScaleCal`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
const Num_SpanShrinkCal = Union{AbstractSpannedShrinkageCalibrationAlgorithm, Function,
                                Number}
"""
    const Num_OrthFcScaleCal = Union{AbstractOrthogonalForecastScaleCalibrationAlgorithm,
                                     Function, Number}

Field bound for the Orthogonal Forecast Scale slot: the scale itself, a rule of the family, or a plain function of the same five arguments. It is the counterpart of [`Num_SpanShrinkCal`](@ref), and carries its reading unchanged.

# Related

  - [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref)
  - [`Num_SpanShrinkCal`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
const Num_OrthFcScaleCal = Union{AbstractOrthogonalForecastScaleCalibrationAlgorithm,
                                 Function, Number}
"""
    reads_forecast_history(rule) -> Bool

Answer whether the occupant of a slot of a Cross-Sectional Factor Prior reads the Return Forecast history.

A member that computes no history fits the Return Forecast again at each observation to make one, so the prior makes the history only when a slot asks for it, and it makes it once for both slots. [`forecast_history`](@ref) makes it, and the [`CalibrationContext`](@ref) carries it in `cs.hist`. The default answers `false`, so a stated number and a plain function never get the history. A rule type that reads it adds a method that answers `true`.

# Arguments

  - `rule`: The occupant of the slot.

# Returns

  - `flag::Bool`: Whether the occupant reads the Return Forecast history.

# Examples

```jldoctest
julia> PortfolioOptimisers.reads_forecast_history(0.5)
false
```

# Related

  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref)
  - [`assert_forecast_history_rule`](@ref)
  - [`forecast_history`](@ref)
"""
function reads_forecast_history(::Any)
    return false
end
"""
    assert_forecast_history_rule(slot, rfe::Nothing, key::Symbol)
    assert_forecast_history_rule(slot, rfe::CustomValueReturnForecast, key::Symbol)
    assert_forecast_history_rule(slot, rfe::AbstractReturnForecastEstimator, key::Symbol)

Refuse a rule that reads the Return Forecast history in a slot of a Cross-Sectional Factor Prior whose forecast has no history.

The constructor of [`CrossSectionalFactorPrior`](@ref) calls it on `lambda` and on `c`, so the refusal fires where the caller wrote the rule and not at the fit. A prior that states no Return Forecast Estimator has no forecast, and a [`CustomValueReturnForecast`](@ref) states one cross-section and fits none, so neither has a history. Every other member has one, and its method returns at once.

# Arguments

  - `slot`: The occupant of the slot.
  - `rfe`: The Return Forecast Estimator of the prior, or `nothing`.
  - `key`: Name of the slot, for the message.

# Validation

  - [`reads_forecast_history`](@ref) answers `false` for `slot` when `rfe` is `nothing` or a [`CustomValueReturnForecast`](@ref). Raises an `ArgumentError` that names the slot and the forecast.

# Returns

  - `nothing`.

# Related

  - [`reads_forecast_history`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`forecast_history`](@ref)
"""
function assert_forecast_history_rule(slot, ::Nothing, key::Symbol)
    @argcheck(!reads_forecast_history(slot),
              ArgumentError("`$key` holds a rule, a `$(nameof(typeof(slot)))`, that reads the Return Forecast history, and `rfe` is `nothing`, so the prior has no Return Forecast and no history. State a Return Forecast Estimator in `rfe`, or put a rule that reads no history in `$key`."))
    return nothing
end
function assert_forecast_history_rule(slot, ::CustomValueReturnForecast, key::Symbol)
    @argcheck(!reads_forecast_history(slot),
              ArgumentError("`$key` holds a rule, a `$(nameof(typeof(slot)))`, that reads the Return Forecast history, and `rfe` is a `CustomValueReturnForecast`, which states one cross-section and fits none, so no history of it exists. State a fitted Return Forecast Estimator in `rfe`, or put a rule that reads no history in `$key`."))
    return nothing
end
function assert_forecast_history_rule(::Any, ::AbstractReturnForecastEstimator, ::Symbol)
    return nothing
end
"""
    assert_spanned_shrinkage(lambda::Number)
    assert_spanned_shrinkage(lambda::UnresolvedValue)

Refuse a Spanned Shrinkage outside `[0, 1]`.

The constructor of [`CrossSectionalFactorPrior`](@ref) calls it on the occupant of `lambda`, and [`cross_sectional_calibration`](@ref) calls it on the number a rule returns. A rule is checked once it is resolved, so the method for an [`UnresolvedValue`](@ref), a calibration rule or a function, returns at once. Any other type is a `MethodError`.

# Arguments

  - `lambda`: The Spanned Shrinkage, or the rule that computes it.

# Validation

  - A number lies in `[0, 1]`, by [`assert_closed_unit_interval`](@ref). Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`assert_orthogonal_forecast_scale`](@ref)
  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_spanned_shrinkage(lambda::Number)
    assert_closed_unit_interval(lambda, :lambda)
    return nothing
end
function assert_spanned_shrinkage(::UnresolvedValue)
    return nothing
end
"""
    assert_orthogonal_forecast_scale(c::Number)
    assert_orthogonal_forecast_scale(c::UnresolvedValue)

Refuse an Orthogonal Forecast Scale that is negative or not finite.

The scale multiplies the part of the Return Forecast that the factors do not span, so it lies in `[0, ∞)`, and a value above one is a valid scale. The constructor of [`CrossSectionalFactorPrior`](@ref) calls it on the occupant of `c`, and [`cross_sectional_calibration`](@ref) calls it on the number a rule returns. A rule is checked once it is resolved, so the method for an [`UnresolvedValue`](@ref), a calibration rule or a function, returns at once. Any other type is a `MethodError`.

# Arguments

  - `c`: The Orthogonal Forecast Scale, or the rule that computes it.

# Validation

  - A number is finite, by [`assert_finite`](@ref). Raises a `DomainError`.
  - A number is `>= 0`, by [`assert_nonneg`](@ref). Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`assert_spanned_shrinkage`](@ref)
  - [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_orthogonal_forecast_scale(c::Number)
    assert_finite(c, :c)
    assert_nonneg(c, :c)
    return nothing
end
function assert_orthogonal_forecast_scale(::UnresolvedValue)
    return nothing
end
"""
    assert_orthogonal_forecast_fit(ofit::AbstractOrthogonalForecastFit, rfe)
    assert_orthogonal_forecast_fit(ofit::OrthogonalPartCalibration, rfe)

Refuse an Orthogonal Forecast Fit that the Return Forecast Estimator of a Cross-Sectional Factor Prior cannot run.

The constructor of [`CrossSectionalFactorPrior`](@ref) calls it on `ofit` and `rfe`, so the refusal fires where the caller wrote the rule and not at the fit. [`OrthogonalPartCalibration`](@ref) fits `κ⊥` in the calibration of the member, so it needs a member that answers `true` to [`calibrates_orthogonal_part`](@ref). Every other rule runs with every member, and its method returns at once.

# Arguments

  - `ofit`: The Orthogonal Forecast Fit of the prior.
  - `rfe`: The Return Forecast Estimator of the prior, or `nothing`.

# Validation

  - Under [`OrthogonalPartCalibration`](@ref), [`calibrates_orthogonal_part`](@ref) answers `true` for `rfe`. Raises an `ArgumentError` that names the default rule and the rule of the forecast history.

# Returns

  - `nothing`.

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`calibrates_orthogonal_part`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_orthogonal_forecast_fit(::AbstractOrthogonalForecastFit, ::Any)
    return nothing
end
function assert_orthogonal_forecast_fit(::OrthogonalPartCalibration, rfe)
    @argcheck(calibrates_orthogonal_part(rfe),
              ArgumentError("`ofit` is OrthogonalPartCalibration(), which fits the calibration slope of the orthogonal part in the calibration of the Return Forecast, and `rfe`, a `$(nameof(typeof(rfe)))`, has no such calibration. Only a TargetReturnForecast with calibrate = true has one, or a caller's member that answers true to calibrates_orthogonal_part. Use the default ScoreNeutralisation(), which repairs every fitted member, or put a rule in `c` that fits the slope on the Return Forecast history, ForecastCalibrationSlope."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Estimates a point-in-time cross-sectional factor model from an Asset Panel, and lifts it onto the assets.

The estimator reads per-asset Panel Fields, builds a Factor Exposure from each one, regresses the returns of every observation on the lagged exposures across the assets, and returns the asset moments beside a [`CrossSectionalFactorModel`](@ref) block. It is the cross-sectional counterpart of [`FactorPrior`](@ref), which regresses the returns of each asset on a factor-return series over time.

The factor list can also hold observed factors, whose returns the caller observes and the fit does not estimate. A member of [`AbstractObservedExposureEstimator`](@ref) declares them: [`CurrencyExposure`](@ref) gives one Currency Factor per currency, and [`ObservedExposure`](@ref) gives one factor, such as a macro series or an observed market return. Each reads its return from the Exogenous Series `rd.E` by name. A member that gives no factor on the data, such as a [`CurrencyExposure`](@ref) on a universe of its base currency alone, reads no series, and the fit is the fit without it. The regression reads the returns net of the observed factors: by default the fit derives them as `X - Z_obs * r_obs`, and `lx` can name a Panel Field of net returns the caller measured. [`cross_sectional_local_returns`](@ref) states both paths. Under Currency Factors the net returns are the local returns, and `rd.X` stays in the base currency. The observed factors then join the factor model after the estimated factors, whatever their place in the list, so the factor covariance, `mu`, the scenarios, the factor attribution and the exposure constraints see them, and the Neutralisation and the Factor Family Basis pass them through. An observed series can start after the first fitted observation. Its `NaN` rows drop the assets that hold the factor from the regression at those observations, and the factor prior `pe` states the moments of the factor by its own rule: the default, mask-aware, estimates them from the observations the series has, and `EmpiricalPrior()` leaves them `NaN`, so the assets that hold the factor leave the Investable Mask.

The warm-ups of a fit add up, so a caller who sizes a window must sum three of them rather than take the longest. The longest warm-up of the Descriptors sets the first observation of the factor-return history, and `lag` adds `lag` observations to it. `pe` then warms up over that history, and `ve` over the idiosyncratic returns beside it. The default `pe` and the default `ve` each need 40 observations, their `min_obs`, so a default fit needs 40 observations after the Descriptor warm-up and the lag. A window that covers the Descriptors alone can leave `pe` too few observations to state a factor covariance. The fit then gives the `NaN` estimate, with a warning that names the cause. A window that lies wholly inside the warm-up of the Descriptors gives it too. Cross-validation meets this most often. A fold gives the estimator its own rows alone, so the Descriptors warm up again in every fold, and a rolling train window never grows past the warm-up. Size the train window against the sum of the three warm-ups.

On the online step the prior takes one of two routes. Unwrapped, it folds as a carry: its first step of [`partial_fit!`](@ref) seeds a [`CrossSectionalCarryState`](@ref), and each step computes the exposures, the regression and the idiosyncratic variance of the new observations alone. Wrapped in [`Online`](@ref), it refits: each step records the returns, both masks and the Panel Fields in a sample buffer, the call with no data `prior(pe)` is the batch fit over the rows of the buffer, and a `max_history` on the wrapper bounds them. When a member reads the Exogenous Series, as [`reads_exogenous_series`](@ref) answers, the buffer records every column of the series too, so an observed factor takes the refit. The carry fold records the series of the rows it carries, so an observed factor takes the carry too. The automatic choice of a dropped member reads every row, so `choice` states whether each fit chooses again or the first fit pins it.

The Carry Rule `carry` states what the carry fold does with a part that has no fold of its own. Under [`FoldOrRefit`](@ref), the default, the carry fits such a part again over every row that it reads. The call with no data stays equal to the batch fit, but the cost of the refit grows with the stream:

  - A factor or a Return Forecast with no finite [`lookback`](@ref) makes the carry keep every panel row, and each step computes the Factor Exposures over all of them.
  - A Return Forecast with no fold of its rows fits again over every row at each call with no data.
  - A `ve` that does not fold, as [`supports_partial_fit`](@ref) answers, fits every idiosyncratic return again at each step.
  - A factor prior `pe` that does not fold, as [`carry_folds`](@ref) answers, fits every factor return again at each call with no data.
  - A `ce` that does not fold, such as a [`BlockDiagonalCovariance`](@ref), estimates the idiosyncratic correlation again at each call with no data. It reads every standardised idiosyncratic return. A `ce` that folds, such as a [`ThresholdedCovariance`](@ref) of an [`ExpWeightedCovariance`](@ref), folds the rows of each step.

[`FoldOnly`](@ref) makes the constructor refuse each of these parts, and names it. A batch fit and the refit under [`Online`](@ref) ignore the rule.

A Scenario Cap is a route through `pe`. The prior builds its asset scenarios from the last rows of the factor scenarios and of the standardised idiosyncratic returns, as [`cross_sectional_scenarios`](@ref) states. So `pe = EmpiricalPrior(; …, max_scenarios = w)` gives the last `w` asset scenarios, and `mu` and `sigma` stay fitted over every observation. The `max_history` of [`Online`](@ref) is a different knob: it is a window on the whole fit, so the moments move with it.

`ofit` is the Orthogonal Forecast Fit. A fitted Return Forecast regresses the forward idiosyncratic return, which the regression makes orthogonal to the Factor Exposures, so the part of its forecast that the exposures do not span is under-scaled. The default [`ScoreNeutralisation`](@ref) neutralises the scores of such a member against every estimated factor of the block before the fit, [`OrthogonalPartCalibration`](@ref) scales the orthogonal part by a slope fitted on it, and [`UnadjustedForecast`](@ref) reads the member as it stands.

`leverage_one_mask` is the Leverage-One Mask. The residual of a Leverage-One Pair is zero by construction, and the default [`MaskedLeverageOne`](@ref) reads it as a gap in the standardised idiosyncratic returns, as the forecast fit, the idiosyncratic diagnostics and the attribution do. [`UnmaskedLeverageOne`](@ref) standardises it as it stands. `variance_leverage_one_mask` is the rule of the reported idiosyncratic variance history, with [`UnmaskedLeverageOne`](@ref) as its default. The second pass of [`BlendedInverseVarianceWeights`](@ref) reads neither field: its variance always reads a gap there.

`residual_fill` is the rule that states a missing standardised residual in the scenarios. An asset that lists late, or that comes back, has no residual at the observations at which it is not listed. Its factor part is known there, through its latest loadings. The default [`MeanResidualFill`](@ref) gives it the average standardised residual of the other assets at the same observation, and [`ZeroResidualFill`](@ref) gives it zero. The same rule states an active asset with no finite standardised residual. The scenarios of every investable asset are thus finite, and an entropy pooling view and a scenario risk measure read no gap.

The idiosyncratic correlation reads no filled value.

`ufmask` is the Unfitted Return Mask. The regression of an observation states the return of a factor that no asset of its sample loads on, of an Unseen Member, and of a column that [`DependentColumnDrop`](@ref) dropped, with no data. The default [`MaskedUnfittedReturn`](@ref) gives the factor prior `pe` a gap there, so `pe` does not read the stated value as an observation of the factor. [`UnmaskedUnfittedReturn`](@ref) gives `pe` the stated value.

`lambda` and `c` are Calibration Slots. Each holds a number, or a rule that computes the number from the fit: `lambda` takes a rule of [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref), and `c` takes a rule of [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref). Each fit, each refit and each online step resolves the rules with [`cross_sectional_calibration`](@ref), after the split of the Return Forecast and before the mean. The block records the resolved numbers in its fields `lambda` and `c`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CrossSectionalFactorPrior(; factors::Dict_VecPair,
                              neutralise::Option{<:Dict_VecPair} = nothing,
                              families::Option{<:Dict_VecPair} = nothing,
                              unseen::AbstractUnseenMemberRule = ZeroUnseenMember(),
                              cre::AbstractCrossSectionalRegressionEstimator = CrossSectionalLinearRegression(),
                              wa::AbstractCrossSectionalWeightsAlgorithm = MarketCapWeights(),
                              pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor = EmpiricalPrior(; me = ExpWeightedExpectedReturns(), ce = RegimeAdjustedExpWeightedCovariance(; centring = PreCentred())),
                              ve::StatsBase.CovarianceEstimator = RegimeAdjustedExpWeightedVariance(; centring = PreCentred()),
                              ce::Option{<:StatsBase.CovarianceEstimator} = nothing,
                              scomp::AbstractScatterCompletion = DiagonalCompletion(),
                              min_core::Option{<:Real_CountFraction} = FractionOf(0.5),
                              f_mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                              mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                              srep::Option{<:AbstractSystematicRepair} = nothing,
                              bp::Real = 1.0,
                              mcap::AbstractString = "market_cap",
                              bw::AbstractString = "benchmark_weights", lag::Integer = 1,
                              min_assets::Option{<:Real_CountFraction} = nothing,
                              rfe::Option{<:AbstractReturnForecastEstimator} = nothing,
                              lambda::Num_SpanShrinkCal = PrecisionBlend(),
                              c::Num_OrthFcScaleCal = 1.0,
                              ofit::AbstractOrthogonalForecastFit = ScoreNeutralisation(),
                              leverage_one_mask::AbstractLeverageOneMask = MaskedLeverageOne(),
                              variance_leverage_one_mask::AbstractLeverageOneMask = UnmaskedLeverageOne(),
                              residual_fill::AbstractResidualFillRule = MeanResidualFill(),
                              ufmask::AbstractUnfittedReturnMask = MaskedUnfittedReturn(),
                              lx::Option{<:AbstractString} = nothing,
                              mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                              ex::FLoops.Transducers.Executor = ThreadedEx(),
                              choice::AbstractChoiceRule = BatchChoice(),
                              carry::AbstractCarryRule = FoldOrRefit(),
                              cache::Option{<:AbstractPartialFitState} = nothing, x_src::Option{<:AbstractReturnsSource} = nothing) -> CrossSectionalFactorPrior

Keywords correspond to the struct's fields. `factors`, `neutralise` and `families` also take a dictionary, and the constructor collects each one into a vector of Pairs.

## Validation

  - $(val_dict[:ce_cov]) `ve` reads only `var`, so it accepts a variance estimator.
  - `factors` is not empty and repeats no factor name.
  - No Factor Family holds both estimated and observed factors, and `families` constrains no observed family, as [`assert_cross_sectional_observed_families`](@ref) states.
  - `lx`, when it is stated, is not empty, and `factors` holds an observed factor, because the prior reads net returns only under observed factors.
  - `neutralise` and `families` repeat no key.
  - `bp` is finite and `>= 0`.
  - `mcap` and `bw` are not empty.
  - Every factor whose Exposure Estimator reads benchmark weights names `bw` in its own `bw`, as [`assert_cross_sectional_benchmark_field`](@ref) states.
  - `lag` is `> 0`.
  - A stated `min_assets` passes [`count_or_fraction`](@ref), whose constructors check it. A plain number then becomes a [`CountOf`](@ref) or a [`FractionOf`](@ref). A stated `min_core` passes it too.
  - A stated `lambda` lies in `[0, 1]`, by [`assert_spanned_shrinkage`](@ref).
  - A stated `c` is finite and `>= 0`, by [`assert_orthogonal_forecast_scale`](@ref).
  - A rule in `lambda` or in `c` that reads the Return Forecast history needs a fitted `rfe`, as [`assert_forecast_history_rule`](@ref) states. A rule of the wrong family is refused by the bound of the slot. The number a rule returns is checked when the prior resolves it.
  - [`OrthogonalPartCalibration`](@ref) in `ofit` needs a member that can fit the slope of the orthogonal part, as [`assert_orthogonal_forecast_fit`](@ref) states.
  - Under [`FoldOnly`](@ref) in `carry`, no part makes the cost of a step of the carry fold grow with the stream, as [`assert_carry_rule`](@ref) states.
  - Under `srep = nothing`, `mp` is a [`MatrixProcessing`](@ref), as [`assert_systematic_repair`](@ref) states.
  - `mp` states the estimator with which the lift repairs the asset covariance, see [`assert_matrix_processing_posdef`](@ref).
  - No moment estimator, regression or Descriptor that the prior holds has a [`FoldOnStep`](@ref) in its tree, see [`assert_fold_rule_place`](@ref). An `ArgumentError` is thrown otherwise.
  - `x_src` is `nothing`, `DataSource()` or `ExcessSource()`, see [`assert_returns_source`](@ref).
  - The `x_src` of `pe` is `nothing`, because the prior picks the returns that it reads, see [`assert_inner_reader`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `cre`: Recursively updated through [`factory`](@ref).
  - `wa`: Recursively updated through [`factory`](@ref).
  - `pe`: Recursively updated through [`factory`](@ref).
  - `ve`: Recursively updated through [`factory`](@ref).
  - `ce`: Recursively updated through [`factory`](@ref).
  - `f_mp`: Recursively updated through [`factory`](@ref).
  - `mp`: Recursively updated through [`factory`](@ref).
  - `rfe`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ve`: Recursively viewed through [`port_opt_view`](@ref).
  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> CrossSectionalFactorPrior(; factors = ["mkt" => ConstantExposure()], lag = 2).lag
2
```

# Related

  - [`AbstractLowOrderPriorEstimator_Asset`](@ref)
  - [`prior`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`FactorPrior`](@ref)
  - [`AssetPanel`](@ref)
  - [`factor_exposure`](@ref)
  - [`cross_sectional_regression`](@ref)
  - [`factor_family_basis`](@ref)
  - [`neutralise_exposures!`](@ref)
  - [`AbstractReturnForecastEstimator`](@ref)
  - [`CurrencyExposure`](@ref)
  - [`AbstractObservedExposureEstimator`](@ref)
  - [`ObservedExposure`](@ref)
  - [`cross_sectional_local_returns`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`Online`](@ref)
  - [`CrossSectionalCarryState`](@ref)
  - [`AbstractChoiceRule`](@ref)
  - [`AbstractSystematicRepair`](@ref)
  - [`AbstractCarryRule`](@ref)
"""
@propagatable @concrete struct CrossSectionalFactorPrior <:
                               AbstractLowOrderPriorEstimator_Asset
    """
    Pairs of `factor name => Exposure Estimator`. The estimated factors take the factor axis in the order they are written, and the observed factors follow them in the order they are written. A one-hot member contributes one factor per level of its categorical Panel Field, and so does a [`CurrencyExposure`](@ref), so a Pair is not always one factor. The list holds at least one estimated member, because the cross-sectional regression fits the estimated factors, and the constructor refuses a list of observed members alone.
    """
    factors
    """
    Neutralisation, as Pairs of `key => targets` run in order, or `nothing`. A key names a factor or a Factor Family, and so does each target.
    """
    neutralise
    """
    Constrained Factor Families, as Pairs of `family label => dropped member`, or `nothing`. When the dropped member is `nothing`, [`factor_family_basis`](@ref) chooses it. `unseen` states the return of a member that no asset of an observation loads on.
    """
    families
    """
    Unseen Member rule of the constrained Factor Families, a member of [`AbstractUnseenMemberRule`](@ref). An Unseen Member is a member that no asset of positive regression weight loads on at one observation. Under [`ZeroUnseenMember`](@ref), the default, it has a return of zero there, and the zero-sum condition of the observation holds over the other members. Under [`SolvedUnseenMember`](@ref) it stays in the condition, and the solve algorithm of `cre` gives its return, which then depends on the dropped member.
    """
    unseen
    """
    Cross-Sectional Regression Estimator of the fit, and of the Neutralisation. It must fit no intercept, because the prior states the moments through the factor returns alone, and the fit refuses an intercept. A `"market" => ConstantExposure()` factor states the common return instead.
    """
    @fprop cre
    """
    Weight policy of the cross-sectional fit. Its `p` is the power the regression weights raise the market capitalisation to.
    """
    @fprop wa
    """
    $(field_dict[:pe]) The fit gives it the reduced factor-return series, so a constrained Factor Family gives it a full-rank covariance. The default is an [`EmpiricalPrior`](@ref) of an [`ExpWeightedExpectedReturns`](@ref) and a [`RegimeAdjustedExpWeightedCovariance`](@ref) with `centring = PreCentred()`. Its half-life is the 40 observations of the default `ve`, so the systematic part and the specific part of `sigma` answer on one horizon, and after a change of regime both of them move. The factor covariance is centred, which is the convention of `ce` and of `ve`.
    """
    @fprop pe
    """
    $(field_dict[:ve_slot]) An estimator that reads no mask, and an estimator of another package is one, refuses an idiosyncratic return that is not finite. An asset that is alone in a level gives such a gap under a `wa` with two passes, or under `variance_leverage_one_mask = MaskedLeverageOne()`. A plain estimator raises there.

    [`variance_series`](@ref) on it gives the idiosyncratic variance history, whose last row is the idiosyncratic risk of the latest observation. The default is a [`RegimeAdjustedExpWeightedVariance`](@ref) with `centring = PreCentred()`, which measures the second moment of each idiosyncratic series about zero. The prior states the mean of an asset through the factors alone, so the model sets the mean of the idiosyncratic return to zero, and the specific risk is its second moment. A variance about a running mean would understate it, and would also move the regime multiplier. A [`PortfolioOptimisersCovariance`](@ref) with a step in its `mp`, as its default `mp` holds, raises on this history, as its docstring states.
    """
    @fprop @vprop ve
    """
    Covariance estimator of the standardised idiosyncratic returns, or `nothing`. It gives the correlations of the idiosyncratic covariance, and `ve` gives the variances.

      - `nothing`, the default: the idiosyncratic covariance is diagonal, and the block carries a vector.
      - A [`ThresholdedCovariance`](@ref): each correlation above a threshold stays. Its `pdm` repairs the idiosyncratic covariance. `mp.pdm` repairs a different matrix: the asset covariance, which is the sum of the systematic block and this one.
      - A [`BlockDiagonalCovariance`](@ref): the correlations inside blocks stay, such as those of the share classes of one issuer. Its `group` names a Panel Field, and the fit reads the labels over the whole panel.
      - Any other covariance estimator: every finite correlation stays, with no repair by the prior. An indefinite matrix has no square root, and the prior then warns and gives the `NaN` estimate. `ThresholdedCovariance(; ce)` keeps every correlation and repairs the matrix.

    The standardised returns have a mean of zero, so `centring = PreCentred()` in an exponentially weighted estimator states the fact. Under an exponentially weighted variance estimator with `centring = PreCentred()` in `ve`, as the default is, they divide by the variance of [`warmup_variance`](@ref). The correlations of an asset then read the rows of the warm-up too, once its variance is published. Any other `ve` leaves the returns of its warm-up out, see [`standardises_in_warmup`](@ref).

    [`gap_fill_value`](@ref) gives the value of the cell of an inactive asset. An estimator that reads gaps gives `NaN`, so the fit passes the gap and the active mask of the panel to it. A plain moment estimator gives zero. The fit then leaves out each observation with no finite cell, and writes zero into each other gap.

    A robust scatter, such as [`MinimumCovarianceDeterminant`](@ref) or [`TylerCovariance`](@ref), needs more observations than assets, and the fit counts only the observations that it keeps. Over a shorter window the prior gives the `NaN` estimate with a warning. A robust scatter also needs data in general position, as [`needs_general_position`](@ref) answers. Zero in the cells of a late listing, before it lists and while its variance warms up, puts the rows on a hyperplane. The scatter reads only the assets that are active at every observation of the window, and each other asset takes the diagonal. A missing return of such an asset takes zero, as for a plain estimator.

    Such an asset can also hold a block of gaps. A Leverage-One Pair under [`MaskedLeverageOne`](@ref) holds one, and so does an asset that lists inside the warm-up of a Descriptor. The scatter also leaves out each asset whose standardised return is finite at fewer of the observations that it keeps than `min_core` asks for. Under the default, this is an asset that is finite at no more than half of them. Such an asset takes the diagonal too, see [`cross_sectional_scatter_assets`](@ref).
    """
    @fprop @vprop ce
    """
    Scatter Completion, the rule that states the correlation of each pair with an asset outside the core of a robust `ce`, a member of [`AbstractScatterCompletion`](@ref). The core is the set of assets of [`cross_sectional_scatter_assets`](@ref). Under [`DiagonalCompletion`](@ref), the default, such an asset takes the diagonal. Under [`PairwiseCompletion`](@ref), each such pair takes the correlation of a fit of `ce` on the rows that the pair shares. The completed matrix can be indefinite, and a [`ThresholdedCovariance`](@ref) in `ce` repairs it. The fit reads the rule only when `ce` answers `true` to [`needs_general_position`](@ref).
    """
    scomp
    """
    Core Bound, the least part of the observations that the scatter keeps at which an asset must have a finite standardised return. A robust `ce` reads only an asset that meets it. The bound is a [`CountOf`](@ref) of observations, a [`FractionOf`](@ref) of them, or `nothing` for no bound. An asset that the bound leaves out takes the diagonal, or the correlations of `scomp`. A fraction with no mode asks for more than its part, and one with a mode for its rounded part, see [`cross_sectional_core_rows`](@ref). The fit reads it only when `ce` answers `true` to [`needs_general_position`](@ref).

    The default `FractionOf(0.5)` is safe for an estimator whose breakdown point is at most one half. Each robust scatter of the library has such a breakdown point at its default. The column of an asset holds one value at each kept observation at which it is not finite.

    An estimator of breakdown point `b` fits a part `1 - b` of the observations. It can fit them on a hyperplane when the block of one value holds them. The block holds them when the asset is finite at no more than the part `b`. A bound below the breakdown point of `ce`, or `nothing`, can thus give a fit out of general position. The prior then gives the `NaN` estimate with a warning. An estimator of a lower breakdown point, such as [`MinimumCovarianceDeterminant`](@ref) at a larger `alpha`, tolerates a lower bound.
    """
    min_core
    """
    $(field_dict[:f_mp]) It processes the factor covariance that `pe` states, which is a different matrix from the asset covariance that `mp` processes. The factor covariance is on the factor axis, `pe` estimates it from the factor-return series, and a Factor Family that drops a member can leave it singular. [`cross_sectional_lift`](@ref) takes its square root under `mtx_sqrt` for the low-rank square root, so under the default `mtx_sqrt` a factor covariance that is not positive definite fails there rather than in the asset block.
    """
    @fprop f_mp
    """
    $(field_dict[:mp])
    """
    @fprop mp
    """
    $(field_dict[:srep]) The default is `nothing`. The batch fit and the carry fold run the same lift when they read the prior, so the carry fold equals the batch fit under each rule.
    """
    srep
    """
    Power the benchmark weights raise the market capitalisation to. A value of zero gives every asset of the estimation universe the same benchmark weight, and reads no market capitalisation.
    """
    bp
    """
    Name of the numeric Panel Field holding the market capitalisation.
    """
    mcap
    """
    Name of the numeric Panel Field the prior writes its benchmark weights onto, and the one every Exposure Estimator reads them from. The Asset Panel must not already hold a field of this name.
    """
    bw
    """
    Number of observations by which the exposures lag the returns.
    """
    lag
    """
    Smallest eligible asset count an observation may carry. It is a [`CountOf`](@ref) of assets, a [`FractionOf`](@ref) of the assets of the window, or `nothing` for `max(2K, 30)` over the reduced factor count `K`. A fraction rounds up by default, see [`cross_sectional_minra`](@ref).
    """
    min_assets
    """
    Return Forecast Estimator whose forecast enters `mu`, or `nothing`. It is fitted on the coverage universe, after the factor model, and its forecast is split against the latest Factor Exposures into the part they span and the part they do not.
    """
    @fprop rfe
    """
    Spanned Shrinkage of the expected factor returns towards the spanned part of the Return Forecast, in `[0, 1]`, or a rule that computes it. A value of one keeps the fitted factor mean, and a value of zero takes the spanned forecast alone. With no Return Forecast Estimator the spanned part is zero, so the value shrinks the factor mean towards zero. The bound is [`Num_SpanShrinkCal`](@ref). The default is [`PrecisionBlend`](@ref), which weighs the factor mean and the spanned part by the error of each.
    """
    lambda
    """
    Orthogonal Forecast Scale of the Return Forecast, in `[0, ∞)`, or a rule that computes it. It scales the part of the forecast the factors do not span, which the block carries in `b`. A value of zero discards it where it is finite, and a value above one scales it up. The bound is [`Num_OrthFcScaleCal`](@ref). An asset whose forecast is not finite carries `NaN` in `b` whatever `c` is, because `0 * NaN` is `NaN`, so the prior states no expected return for it and it leaves the Investable Mask. A forecast that is not finite at every asset splits into two zero parts, and changes no moment.
    """
    c
    """
    Orthogonal Forecast Fit, the rule that makes the orthogonal part of a fitted Return Forecast carry the scale of its fit. [`ScoreNeutralisation`](@ref), the default, neutralises the scores of a member that answers `true` to [`fits_idiosyncratic_target`](@ref) against every estimated factor of the block, under the regression weights of the block, before the fit. [`OrthogonalPartCalibration`](@ref) fits the calibration slope of [`TargetReturnForecast`](@ref) on the orthogonal part of its prediction too, and scales the orthogonal part by the ratio of the two slopes. [`UnadjustedForecast`](@ref) reads the member as it stands. The rule acts before `c`, which multiplies the part that it gives.
    """
    ofit
    """
    Leverage-One Mask, the rule by which the prior reads the residual of a Leverage-One Pair when it standardises the idiosyncratic returns. [`MaskedLeverageOne`](@ref), the default, reads it as a gap, so `residual_fill` states the pair in the scenarios and the idiosyncratic correlation leaves it out. [`UnmaskedLeverageOne`](@ref) reads the zero residual as it stands: zero over a positive variance, and a gap over a zero variance.
    """
    leverage_one_mask
    """
    Leverage-One Mask of the idiosyncratic variance: how `ve` reads the residual of a Leverage-One Pair in the reported history `vs`. The last row of `vs` is the idiosyncratic risk of the prior. With a covariance estimator in `ce`, the rule also sets the variances that standardise the returns of the idiosyncratic correlation.

    [`UnmaskedLeverageOne`](@ref), the default, reads the zero as it stands. While the asset is alone, the risk of its level then holds its whole risk. After a sibling lists, the variance states too little risk until `ve` forgets the zeros.

    [`MaskedLeverageOne`](@ref) reads a gap, so each finite variance rests on true residuals. An asset that was alone from its first observation then has no variance and is not investable, until it has enough true residuals. A `ve` that reads no gap raises an [`IsNonFiniteError`](@ref) under that rule when a pair has a mark.
    """
    variance_leverage_one_mask
    """
    Rule for a missing standardised residual, a member of [`AbstractResidualFillRule`](@ref). It states the residual of each asset with no finite standardised residual at an observation, whether the asset is active there or is not listed. [`MeanResidualFill`](@ref), the default, states the average standardised residual of the other assets at the observation. [`ZeroResidualFill`](@ref) states zero, so the scenario is the factor part alone. The rule changes no moment, and the idiosyncratic correlation reads no filled value.
    """
    residual_fill
    """
    Unfitted Return Mask, the rule by which the factor prior `pe` reads a factor return that the regression of an observation states with no data, which the `uf` field of the regression marks. [`MaskedUnfittedReturn`](@ref), the default, reads it as a gap, so a mask-aware `pe` estimates the factor from the observations it has. [`UnmaskedUnfittedReturn`](@ref) reads the stated value as an observation.
    """
    ufmask
    """
    Name of a numeric Panel Field of the returns net of the observed factors, or `nothing` to derive them as `X - Z_obs * r_obs`. The regression reads the named field unchanged. Under Currency Factors the net returns are the local returns. A caller names a field when some asset has no currency label, which the derived path gives a `NaN` net return, or when their own local returns are not `X - Z_obs * r_obs`, which includes every panel of simple returns because of the cross term, see [`currency_excess_index`](@ref).
    """
    lx
    """
    $(field_dict[:mtx_sqrt])
    """
    mtx_sqrt
    """
    $(field_dict[:ex]) It computes the Factor Exposures of one dependency layer, whose members read no exposure of each other. Each member writes its own columns of the exposure history, so every executor gives the same prior. The regression runs under the executor of `cre`, and a Return Forecast under the executor of its own Descriptor Scores.
    """
    ex
    """
    Choice Rule of the dropped member of each Factor Family whose member is `nothing` in `families`. Under [`BatchChoice`](@ref), the default, each fit chooses again over every observation. Under [`PinnedChoice`](@ref), the online step writes the choice of the first fit into `families` of the estimator that it returns. The two agree in a batch fit. On the carry fold, a step that moves the member under [`BatchChoice`](@ref) solves no observation of full rank again: it selects the columns of the raw factor returns that the new member keeps, and folds the factor prior again over every carried factor return, as [`cross_sectional_fold_move`](@ref) states. So [`FoldOnly`](@ref) refuses [`BatchChoice`](@ref) with an automatic member.
    """
    choice
    """
    $(field_dict[:carry])
    """
    carry
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    """
    $(field_dict[:x_src_pe])
    """
    x_src
    function CrossSectionalFactorPrior(factors::AbstractVector{<:Pair},
                                       neutralise::Option{<:AbstractVector{<:Pair}},
                                       families::Option{<:AbstractVector{<:Pair}},
                                       unseen::AbstractUnseenMemberRule,
                                       cre::AbstractCrossSectionalRegressionEstimator,
                                       wa::AbstractCrossSectionalWeightsAlgorithm,
                                       pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor,
                                       ve::StatsBase.CovarianceEstimator,
                                       ce::Option{<:StatsBase.CovarianceEstimator},
                                       scomp::AbstractScatterCompletion,
                                       min_core::Option{<:Real_CountFraction},
                                       f_mp::AbstractMatrixProcessingEstimator,
                                       mp::AbstractMatrixProcessingEstimator,
                                       srep::Option{<:AbstractSystematicRepair}, bp::Real,
                                       mcap::AbstractString, bw::AbstractString,
                                       lag::Integer,
                                       min_assets::Option{<:Real_CountFraction},
                                       rfe::Option{<:AbstractReturnForecastEstimator},
                                       lambda::Num_SpanShrinkCal, c::Num_OrthFcScaleCal,
                                       ofit::AbstractOrthogonalForecastFit,
                                       leverage_one_mask::AbstractLeverageOneMask,
                                       variance_leverage_one_mask::AbstractLeverageOneMask,
                                       residual_fill::AbstractResidualFillRule,
                                       ufmask::AbstractUnfittedReturnMask,
                                       lx::Option{<:AbstractString},
                                       mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                                       ex::FLoops.Transducers.Executor,
                                       choice::AbstractChoiceRule, carry::AbstractCarryRule,
                                       cache::Option{<:AbstractPartialFitState},
                                       x_src::Option{<:AbstractReturnsSource})
        assert_returns_source(x_src, DATA_RETURNS_SOURCES, :CrossSectionalFactorPrior)
        assert_inner_reader(pe, :pe, :CrossSectionalFactorPrior)
        assert_fold_rule_place(ve, :ve, "CrossSectionalFactorPrior")
        assert_fold_rule_place(ce, :ce, "CrossSectionalFactorPrior")
        assert_idiosyncratic_slot(ce)
        assert_fold_rule_place(factors, :factors, "CrossSectionalFactorPrior")
        assert_fold_rule_place(neutralise, :neutralise, "CrossSectionalFactorPrior")
        assert_fold_rule_place(cre, :cre, "CrossSectionalFactorPrior")
        assert_fold_rule_place(wa, :wa, "CrossSectionalFactorPrior")
        assert_fold_rule_place(rfe, :rfe, "CrossSectionalFactorPrior")
        assert_finite(bp, :bp)
        assert_nonneg(bp, :bp)
        assert_panel_terms(mcap, :mcap)
        assert_panel_terms(bw, :bw)
        for (key, xe) in factors
            assert_cross_sectional_benchmark_field(key, xe, bw)
        end
        assert_cross_sectional_observed_families(factors, families)
        if !isnothing(lx)
            assert_panel_terms(lx, :lx)
            @argcheck(any(p -> isa(last(p), AbstractObservedExposureEstimator), factors),
                      ArgumentError("lx names the Panel Field of net returns \"$lx\", and the prior reads net returns only under observed factors. Add an observed member to factors, for example CurrencyExposure(), or drop lx"))
        end
        assert_gt0(lag, :lag)
        min_assets = count_or_fraction(min_assets)
        min_core = count_or_fraction(min_core)
        assert_spanned_shrinkage(lambda)
        assert_orthogonal_forecast_scale(c)
        assert_forecast_history_rule(lambda, rfe, :lambda)
        assert_forecast_history_rule(c, rfe, :c)
        assert_orthogonal_forecast_fit(ofit, rfe)
        assert_carry_rule(carry, (; factors, pe, ve, rfe, ce, choice, families))
        assert_systematic_repair(srep, mp)
        assert_matrix_processing_posdef(mp)
        # `fieldtypes` is inferred for each number of fields. `map(typeof, fs)` is not, for a tuple
        # of 32 or more entries.
        fs = (factors, neutralise, families, unseen, cre, wa, pe, ve, ce, scomp, min_core,
              f_mp, mp, srep, bp, mcap, bw, lag, min_assets, rfe, lambda, c, ofit,
              leverage_one_mask, variance_leverage_one_mask, residual_fill, ufmask, lx,
              mtx_sqrt, ex, choice, carry, cache, x_src)
        return new{fieldtypes(typeof(fs))...}(factors, neutralise, families, unseen, cre,
                                              wa, pe, ve, ce, scomp, min_core, f_mp, mp,
                                              srep, bp, mcap, bw, lag, min_assets, rfe,
                                              lambda, c, ofit, leverage_one_mask,
                                              variance_leverage_one_mask, residual_fill,
                                              ufmask, lx, mtx_sqrt, ex, choice, carry,
                                              cache, x_src)
    end
end
function CrossSectionalFactorPrior(; factors::Dict_VecPair,
                                   neutralise::Option{<:Dict_VecPair} = nothing,
                                   families::Option{<:Dict_VecPair} = nothing,
                                   unseen::AbstractUnseenMemberRule = ZeroUnseenMember(),
                                   cre::AbstractCrossSectionalRegressionEstimator = CrossSectionalLinearRegression(),
                                   wa::AbstractCrossSectionalWeightsAlgorithm = MarketCapWeights(),
                                   pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor = EmpiricalPrior(;
                                                                                                         me = ExpWeightedExpectedReturns(),
                                                                                                         ce = RegimeAdjustedExpWeightedCovariance(;
                                                                                                                                                  centring = PreCentred())),
                                   ve::StatsBase.CovarianceEstimator = RegimeAdjustedExpWeightedVariance(;
                                                                                                         centring = PreCentred()),
                                   ce::Option{<:StatsBase.CovarianceEstimator} = nothing,
                                   scomp::AbstractScatterCompletion = DiagonalCompletion(),
                                   min_core::Option{<:Real_CountFraction} = FractionOf(0.5),
                                   f_mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                                   mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                                   srep::Option{<:AbstractSystematicRepair} = nothing,
                                   bp::Real = 1.0, mcap::AbstractString = "market_cap",
                                   bw::AbstractString = "benchmark_weights",
                                   lag::Integer = 1,
                                   min_assets::Option{<:Real_CountFraction} = nothing,
                                   rfe::Option{<:AbstractReturnForecastEstimator} = nothing,
                                   lambda::Num_SpanShrinkCal = PrecisionBlend(),
                                   c::Num_OrthFcScaleCal = 1.0,
                                   ofit::AbstractOrthogonalForecastFit = ScoreNeutralisation(),
                                   leverage_one_mask::AbstractLeverageOneMask = MaskedLeverageOne(),
                                   variance_leverage_one_mask::AbstractLeverageOneMask = UnmaskedLeverageOne(),
                                   residual_fill::AbstractResidualFillRule = MeanResidualFill(),
                                   ufmask::AbstractUnfittedReturnMask = MaskedUnfittedReturn(),
                                   lx::Option{<:AbstractString} = nothing,
                                   mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                                   ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                                   choice::AbstractChoiceRule = BatchChoice(),
                                   carry::AbstractCarryRule = FoldOrRefit(),
                                   cache::Option{<:AbstractPartialFitState} = nothing,
                                   x_src::Option{<:AbstractReturnsSource} = nothing)::CrossSectionalFactorPrior
    return CrossSectionalFactorPrior(cross_sectional_prior_pairs(factors, :factors),
                                     cross_sectional_prior_pairs(neutralise, :neutralise),
                                     cross_sectional_prior_pairs(families, :families),
                                     unseen, cre, wa, pe, ve, ce, scomp, min_core, f_mp, mp,
                                     srep, bp, mcap, bw, lag, min_assets, rfe, lambda, c,
                                     ofit, leverage_one_mask, variance_leverage_one_mask,
                                     residual_fill, ufmask, lx, mtx_sqrt, ex, choice, carry,
                                     cache, x_src)
end
# `lambda` and `c` are the two Calibration Slots of the prior. The prior resolves them itself,
# inside `cross_sectional_assemble`, so the declaration serves the two `assert_` walks alone.
function calibration_slots(pe::CrossSectionalFactorPrior)
    return (; lambda = pe.lambda, c = pe.c)
end
"""
    prior(pe::CrossSectionalFactorPrior, X::MatNum, F::Option{<:MatNum} = nothing,
          pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, ne::Option{<:VecStr} = nothing,
          E::Option{<:MatNum} = nothing, iv::Option{<:MatNum} = nothing,
          ivpa::Option{<:Num_VecNum} = nothing, ts::Option{<:VecDate} = nothing,
          nx::Option{<:VecStr} = nothing, strict::Bool = false, cache_reg::Bool = false,
          kwargs...) -> LowOrderPrior

Fit a cross-sectional factor model on an Asset Panel, and return the asset prior it lifts.

This is the returns-matrix method that every prior estimator implements, and the fit runs in it. The panel is the third positional argument, so a wrapping prior composes this estimator when it forwards the panel it received. The method below that takes a [`ReturnsResult`](@ref) passes its fields to it.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{f}_{t} &= \\underset{\\boldsymbol{f}}{\\arg\\min} \\left(\\boldsymbol{x}^{\\mathrm{loc}}_{t} - \\mathbf{Z}_{t - \\ell} \\boldsymbol{f}\\right)^\\intercal \\mathbf{Q}_{t} \\left(\\boldsymbol{x}^{\\mathrm{loc}}_{t} - \\mathbf{Z}_{t - \\ell} \\boldsymbol{f}\\right)\\,, \\\\
\\boldsymbol{\\varepsilon}_{t} &= \\boldsymbol{x}^{\\mathrm{loc}}_{t} - \\mathbf{Z}_{t - \\ell} \\boldsymbol{f}_{t}\\,, \\\\
\\boldsymbol{g} &= \\underset{\\boldsymbol{g}}{\\arg\\min} \\left(\\boldsymbol{\\alpha}_{T} - \\mathbf{Z}_{T} \\boldsymbol{g}\\right)^\\intercal \\mathbf{Q}_{T} \\left(\\boldsymbol{\\alpha}_{T} - \\mathbf{Z}_{T} \\boldsymbol{g}\\right)\\,, \\\\
\\tilde{\\boldsymbol{\\mu}}_{f} &= \\lambda \\hat{\\boldsymbol{\\mu}}_{f} + (1 - \\lambda) \\boldsymbol{g}\\,, \\\\
\\boldsymbol{\\mu}_{\\mathcal{S}} &= \\mathbf{Z}_{T, \\mathcal{S}} \\tilde{\\boldsymbol{\\mu}}_{f} + c \\left(\\boldsymbol{\\alpha}_{T} - \\mathbf{Z}_{T} \\boldsymbol{g}\\right)_{\\mathcal{S}}\\,, \\\\
\\mathbf{\\Sigma}_{\\mathcal{S} \\mathcal{S}} &= \\mathbf{Z}_{T, \\mathcal{S}} \\hat{\\mathbf{\\Sigma}}_{f} \\mathbf{Z}_{T, \\mathcal{S}}^\\intercal + \\mathbf{D}_{\\mathcal{S} \\mathcal{S}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:f_t_att])
  - $(math_dict[:x_t_obs])
  - ``\\boldsymbol{x}^{\\mathrm{loc}}_{t}``: Returns the regression reads at observation ``t``, ``N \\times 1``. They are ``\\boldsymbol{x}_{t}`` without Currency Factors, and the local returns of [`cross_sectional_local_returns`](@ref) with them.
  - ``\\mathbf{Z}_{t}``: Factor Exposures of observation ``t``, ``N \\times K``, after the Neutralisation and on the reduced factor axis. ``\\mathbf{Z}_{T, \\mathcal{S}}`` holds the rows of the assets of ``\\mathcal{S}``. Under Currency Factors the regression reads the estimated exposures alone, and every other line reads ``\\mathbf{Z}_{t}`` with the currency exposures appended as its last columns, ``\\boldsymbol{f}_{t}`` with the Currency Excess Returns appended, and ``\\boldsymbol{g}`` with zeros appended. The shrinkage ``\\lambda`` then reaches the estimated factors alone, and the expected return of a Currency Factor is the mean the nested factor prior states for it.
  - $(math_dict[:ell_lag_cs])
  - $(math_dict[:Q_t_att]) An asset that is not eligible at observation ``t`` takes a weight of zero.
  - $(math_dict[:eps_t_att])
  - ``\\boldsymbol{g}``: Coefficients of the part of the Return Forecast that the latest exposures span, ``K \\times 1``. It is zero when the prior states no Return Forecast Estimator.
  - $(math_dict[:alpha_t_fc]) The weight of an asset whose forecast or whose exposures are not finite is zero in the fit of ``\\boldsymbol{g}``.
  - ``\\hat{\\boldsymbol{\\mu}}_{f}``, ``\\hat{\\mathbf{\\Sigma}}_{f}``: Expected factor returns and factor covariance that the nested factor prior states over the factor returns ``\\boldsymbol{f}_{t}``.
  - ``\\tilde{\\boldsymbol{\\mu}}_{f}``: Blended expected factor returns, ``K \\times 1``.
  - ``\\lambda \\in [0, 1]``: Spanned Shrinkage of the expected factor returns towards ``\\boldsymbol{g}``. A rule in the slot gives the number it returns.
  - ``c \\in [0, \\infty)``: Orthogonal Forecast Scale, the scale of the part of the Return Forecast that the latest exposures do not span. A rule in the slot gives the number it returns.
  - $(math_dict[:mu_er])
  - ``\\mathbf{\\Sigma}``: Asset covariance matrix, ``N \\times N``.
  - $(math_dict[:D_orth])
  - ``\\mathcal{S}``: Assets whose latest exposures are finite, whose systematic part the model states. An inactive asset has no finite exposure, so every asset of ``\\mathcal{S}`` is active at the latest observation.
  - ``\\mathcal{I}``: Investable assets, those that the Asset Panel activates at the latest observation and whose idiosyncratic variance and latest exposures are finite.
  - $(math_dict[:T])
  - $(math_dict[:N])
  - $(math_dict[:K])

The prior states an entry exactly when the model determines it. An asset of ``\\mathcal{S}`` outside ``\\mathcal{I}``, for example one in the warm-up of its idiosyncratic variance, has a finite expected return, and under a diagonal ``\\mathbf{D}`` a finite covariance with each other asset of ``\\mathcal{S}``, because the model sets the idiosyncratic covariance of two assets to zero. Its variance is `NaN`, and with a covariance estimator in `ce` so is each of its covariances, which read its variance. Every entry of ``\\boldsymbol{\\mu}`` and every row and column of ``\\mathbf{\\Sigma}`` outside ``\\mathcal{S}`` is `NaN`. The Investable Mask needs a finite mean and a finite variance, so an optimiser still reads ``\\mathcal{I}`` alone. An Empty Factor, an estimated factor whose exposure is zero at every pair of positive weight, has ``f_{tk} = 0`` at every observation, and ``\\hat{\\mathbf{\\Sigma}}_{f}`` holds a zero row and column for it. It keeps its place on every factor axis, so a sub-universe with no asset in one level of a one-hot factor still fits. Without a Return Forecast Estimator the forecast terms are zero, so ``\\boldsymbol{\\mu}_{\\mathcal{S}} = \\lambda \\mathbf{Z}_{T, \\mathcal{S}} \\hat{\\boldsymbol{\\mu}}_{f}``. At ``\\lambda = 0`` and ``c = 1`` the two parts of the forecast add up to ``\\boldsymbol{\\alpha}_{T}``, so the expected return of an asset of ``\\mathcal{S}`` with a finite forecast is that forecast.

# Algorithm

 1. Orient `X`, `F`, `E` and `iv` by `dims`, rebuild the returns data that the Descriptors read, from `X`, `F`, `ne`, `E`, `pnl`, `iv` and `ivpa`, and take the two universe masks off `pnl` with [`cross_sectional_panel_masks`](@ref). Split the factor list into estimated and observed members with [`cross_sectional_factor_partition`](@ref).
 2. Build the benchmark weights `BW` with [`cross_sectional_cap_weights`](@ref), over the assets of the estimation universe whose return and market capitalisation are finite, and write them onto a copy of the Asset Panel with [`cross_sectional_benchmark_returns`](@ref). The universe and the warm-up read `X`, or the named net returns under `lx`, so a gap in an observed series does not move them. A benchmark power of zero reads no market capitalisation.
 3. Read the observed factors from the copy with [`cross_sectional_observed`](@ref), so an observed member that wraps a [`CompositeExposure`](@ref) reads the benchmark weights. Take the returns the regression reads, `Xl`, with [`cross_sectional_local_returns`](@ref). Build every estimated Factor Exposure with [`cross_sectional_exposure_history`](@ref), one dependency layer after another and the members of a layer under `ex`, giving `Ms`, `nf` and `fam`. Under observed factors the estimated members read `Xl` in place of `X`, so a Descriptor of the returns measures the returns the regression explains. The first `pe.lag` rows of the derived `Xl` have no lagged exposure, so the derivation takes the exposure of the same observation there. An observed member cannot read `Xl`, because `Xl` is derived from its exposures. So the observed members that can read returns read `X` net of the observed members that read none, as [`cross_sectional_observed`](@ref) states.
 4. Drop the leading observations the Descriptors warm up over, with [`cross_sectional_warmup`](@ref) on the estimated and the observed exposures together, giving the rows `rw`. [`cross_sectional_exposure_stage`](@ref) runs steps 1 to 4. The window can lie wholly inside the Descriptor warm-up, or leave fewer than two factor returns after the exposure lag, see [`cross_sectional_rows_message`](@ref). Then warn and return the `NaN` estimate over `X` with [`cross_sectional_no_asset_prior`](@ref).
 5. Neutralise the exposures with [`neutralise_exposures!`](@ref), under the benchmark weights and the prior's own regression estimator.
 6. Build the Factor Family Basis `fb` with [`cross_sectional_family_basis`](@ref), and reduce the exposures through it.
 7. Lag the reduced exposures and the market capitalisation by `pe.lag`, giving `Zl` and `mcl`. Trim the observed factors to the fitted observations with [`cross_sectional_observed_block`](@ref), which refuses an infinite observed return among them and keeps a `NaN` as a gap. Take the eligibility mask `msk` of the fit with [`cross_sectional_eligible`](@ref) on `Xl`, and drop from it every pair whose lagged market capitalisation is not finite.
 8. Take the design of the regression under the Unseen Member rule `unseen` with [`unseen_member_design`](@ref). Regress each observation's `Xl` on the design it gives with [`cross_sectional_live_regression`](@ref), and map the coefficients back with [`unseen_member_returns`](@ref), giving `csr` and the mask `lv` of the factors that are not empty, under the weights `W` of [`cross_sectional_weights_initial`](@ref). Refuse a `csr` that carries an intercept with [`assert_cross_sectional_no_intercept`](@ref). When [`needs_second_pass`](@ref) answers `true`, refine the weights with [`cross_sectional_weights_refine`](@ref) and regress again. The refinement reads the idiosyncratic variance under the two universe masks, as step 9 does. It reads a gap at each pair that the leverage-one mask of the first pass marks. Mark the Unfitted Factor Returns of the last pass in `csr.uf` with [`cross_sectional_unfitted`](@ref).
 9. Take the residuals of the last pass under the rule `pe.variance_leverage_one_mask` with [`leverage_one_variance_residuals`](@ref). Take the idiosyncratic variance history `vs` of them with [`variance_series`](@ref), under the active mask and the estimation mask of the fitted observations. An estimator that reads the masks resets an asset that the active mask turns off, and measures its regime over the estimation universe alone. An estimator that reads no mask ignores them. Standardise the idiosyncratic returns by `vs` with [`cross_sectional_standardised_residuals`](@ref) under the rule `pe.residual_fill`, giving `S`. Take the latest idiosyncratic covariance `esigma` with [`cross_sectional_idiosyncratic_covariance`](@ref), from the same residuals with no fill, so a gap stays a gap for the correlation. With an estimator in `ce`, these residuals divide by the variances that [`cross_sectional_variance_history`](@ref) states. Record the degrees of freedom and the divisor of each variance with [`variance_count`](@ref), on the residuals that `vs` read, and [`cross_sectional_variance_counts`](@ref).
10. Append the observed factors after the estimated ones with [`cross_sectional_observed_append`](@ref): the observed returns after the factor returns, the observed exposures after the loadings and the exposure history, the names and the family labels, and pass-through factors on the Factor Family Basis. Fit `pe.pe` on the combined reduced factor returns of the factors that are not empty with [`cross_sectional_factor_moments`](@ref), read under the Unfitted Return Mask `pe.ufmask` with [`unfitted_factor_returns`](@ref), giving `f_pr`, which refuses a non-finite factor moment, divides the scenario weights by their sum, and processes the factor covariance under `pe.f_mp`, the matrix processing estimator of the factor axis and not the asset one. An Observed Factor is never empty. The method passes `strict` to `pe.pe`, as [`FactorPrior`](@ref) does, because the slot admits [`BlackLittermanPrior`](@ref) and [`EntropyPoolingPrior`](@ref), which resolve view names against a universe. [`cross_sectional_assemble`](@ref) runs the standardisation and the counts of step 9 and the steps 11 to 17, and the call with no data of the carry fold runs it too.
11. Build the [`CrossSectionalFactorModel`](@ref) block `csfm`, with the raw exposures of the latest observation in `M`, the reduced ones `L` beside them, a zero `b`, and the observed returns in `fx`. Record the rows of `X` that the fit covers, `rw[r]`, in `idx`, and their timestamps in `ts` when `ts` is given. Under a family re-basis, expand the combined factor returns onto the raw axis with [`cross_sectional_expand`](@ref), each row with the basis of its lagged exposures, and store them in `fr`.
12. Fit the Return Forecast with [`cross_sectional_return_forecast`](@ref), on the full returns data that the estimated members read, so that a Descriptor of the forecast warms up over every observation the panel has, giving the spanned coefficients `g` and the unscaled orthogonal part `ap`. Under observed factors the forecast thus reads `Xl`, and it forecasts the net return of each asset, which the split measures against loadings of the same returns. When the factor prior determines the factor moments of no asset, warn and return the `NaN` estimate with [`cross_sectional_no_asset_prior`](@ref). Resolve `lambda` and `c` with [`cross_sectional_calibration`](@ref), and write `b = c ap`, the Result and the two numbers onto the block `rr` with [`cross_sectional_forecast_block`](@ref). Blend the spanned part into the mean of the estimated factors with [`cross_sectional_forecast_mu`](@ref), and keep the mean of the observed factors, giving `f_mu`.
13. Expand the blended factor moments onto the raw factor axis with [`cross_sectional_expand`](@ref), so `f_pr` states the distribution of the factors the caller named. Its factor returns are `fr`, or the combined factor returns when no family is constrained.
14. Take the investable assets `idx` with [`cross_sectional_investable`](@ref). When `idx` is empty, warn and return the `NaN` estimate with [`cross_sectional_no_asset_prior`](@ref).
15. Rebuild the asset return scenarios `Xs` with [`cross_sectional_scenarios`](@ref).
16. Lift the reduced factor distribution onto the assets with [`cross_sectional_lift`](@ref), and add `b` to the expected return it answers. The lift states every entry the model determines: the investable block, and the mean and the systematic covariances of an asset with finite exposures and no idiosyncratic variance.
17. Assemble a [`LowOrderPrior`](@ref) over `Xs`, with the fitted base-currency returns under `o_X`, the three lifted moments, the factor prior's `w` divided by its sum, its `ens`, `kld` and `ow`, the block under `rr`, and the expanded factor prior under `f_pr`. The factor returns of `f_pr` and the returns of `o_X` keep the last rows alone, as many as `Xs` holds, so a factor prior with a Scenario Cap pairs each scenario with its own observation.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:F]) The fit does not read it, because this estimator builds its own factors from the panel. The method writes it onto the rebuilt returns data only so that the returns data states what the caller held.
  - $(arg_dict[:pnl_prior]) This estimator reads it, and refuses without it.
  - `dims`: Dimension along which the observations lie.
  - `ne`: Names of the Exogenous Series, written onto the rebuilt returns data.
  - `E`: The Exogenous Series, oriented by `dims` as `X` is. The observed factors read their returns from it.
  - `iv`: Implied volatilities, written onto the rebuilt returns data.
  - `ivpa`: Implied-volatility risk-premium adjustment, written onto the rebuilt returns data.
  - $(arg_dict[:ts]) It has one entry for each observation of `X`, and the block records the entries of the rows it fits, or `nothing`. A [`TargetReturnForecast`](@ref) that calibrates on folds cut at dates reads it too.
  - `nx`: The names of the assets of `X`, which a wrapper prior passes on. The method does not read them and does not pass them on. The verbs that take `kwargs...` fit the factor axis, and a [`PrecomputedDistance`](@ref) there names factors.
  - $(arg_dict[:strict]) It is forwarded to the nested factor prior `pe.pe`.
  - $(arg_dict[:cache_reg])
  - `kwargs...`: Additional keyword arguments passed to the verbs of the algorithm.

# Validation

  - `pnl` is not `nothing`. Raises an [`IsNothingError`](@ref).
  - If provided, `length(ts)` equals the number of observations of `X`. Raises a `DimensionMismatch`.
  - The Asset Panel is time-varying. Raises an `ArgumentError`.
  - The Asset Panel holds no Panel Field named `pe.bw`, because the fit writes its benchmark weights onto that name. Raises an `ArgumentError`.
  - Every fitted observation carries at least `min_assets` eligible assets. Raises an `ArgumentError`.
  - Under observed factors, `E` carries a column for every observed series, and no observed return of the fitted observations is infinite. Raises an [`IsNothingError`](@ref), an `ArgumentError` or an [`IsNonFiniteError`](@ref), from [`cross_sectional_observed`](@ref) and [`cross_sectional_observed_block`](@ref).
  - At least one estimated factor is not empty. Raises an `ArgumentError`.
  - The regression fits no intercept. The prior states the moments through the factor returns alone, so an intercept would leave its mean out of `mu` and its variance out of `sigma`. Raises an `ArgumentError`.
  - The scenario weights of the factor prior, when it carries any, sum to a positive number. Raises a `DomainError`, from [`cross_sectional_scenario_weights`](@ref).
  - The rules of every verb the algorithm names.

# Returns

  - `pr::LowOrderPrior`: The prior on the full asset universe. An entry that the model does not determine is `NaN`: the whole entry of `mu` and row and column of `sigma` of an asset with no finite latest exposure, each entry that reads a factor moment the factor prior does not state, and the variance of an asset with no idiosyncratic variance. With an estimator in `ce`, the covariances of that asset are `NaN` too. An asset that loads on a factor whose mean or variance the factor prior does not state leaves the Investable Mask, and every other asset keeps its moments. `rr` is a [`CrossSectionalFactorModel`](@ref), and `f_pr` is the factor prior on the raw factor axis. `w` holds the scenario weights of the factor prior divided by their sum, so they sum to one, and `f_pr` holds the same `w`. It is `nothing` when the factor prior carries no weights. The result is the `NaN` estimate, `NaN` at every entry of `mu` and `sigma`, in three cases. In the first, the factor prior determines the factor moments of no asset. In the second, no asset is investable at the latest observation. In the third, the window lies wholly inside the Descriptor warm-up, or is too short for the exposure lag, see [`cross_sectional_rows_message`](@ref). The estimate then holds every row of `X`. An asset is determined only when each factor that it loads on has a finite mean and a finite variance. A factor prior in its warm-up gives the first case. A warning names the cause, see [`cross_sectional_no_asset_prior`](@ref). A solve of [`optimise`](@ref) over this result fails with a [`NoInvestableAssetError`](@ref), and its fallback chain runs.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`investable_mask`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_forecast_mu`](@ref)
  - [`cross_sectional_regression_stage`](@ref)
"""
function prior(pe::CrossSectionalFactorPrior, X::MatNum, F::Option{<:MatNum} = nothing,
               pnl::Option{<:AssetPanel} = nothing; dims::Int = 1,
               ne::Option{<:VecStr} = nothing, E::Option{<:MatNum} = nothing,
               iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing,
               ts::Option{<:VecDate} = nothing, nx::Option{<:VecStr} = nothing,
               strict::Bool = false, cache_reg::Bool = false, kwargs...)
    X, F, E, iv = dims_oriented(dims, X, F, E, iv)
    # Checked before the early return below, so a short window refuses a wrong `ts` too.
    @argcheck(isnothing(ts) || length(ts) == size(X, 1),
              DimensionMismatch("ts ($(length(something(ts, ())))) must have one entry for each observation of X ($(size(X, 1)))"))
    st = cross_sectional_exposure_stage(pe, X, F, pnl; ne = ne, E = E, iv = iv, ivpa = ivpa)
    # A window inside the Descriptor warm-up, or too short for the lag, can cover every asset,
    # and the prior then prices none of them, so it gives the `NaN` estimate, as in the
    # warm-up of its factor prior (#2601, #2602).
    msg = cross_sectional_rows_message(st, pe.lag)
    if !isnothing(msg)
        return cross_sectional_no_asset_prior(msg, @log_id(), X)
    end
    rs = cross_sectional_regression_stage(pe, st, X; ts = ts)
    # The factor covariance takes its own estimator for the reason the asset one takes
    # `pe.mp`: they are different matrices. This one is estimated from the factor-return
    # series over a factor axis a constrained Family has already reduced, and
    # `cross_sectional_lift` factorises it for the low-rank square root, so under the default
    # `mtx_sqrt` a covariance that is merely positive SEMI-definite -- a short warm-up, a
    # collinear Family -- raises a `PosDefException` out of the Cholesky rather than
    # answering. The default `pdm` is a no-op on a matrix that is already positive definite,
    # so a healthy fit is untouched.
    # An Empty Factor has no return to estimate a variance from, so the factor prior and
    # `pe.f_mp` read the other factors.
    # `strict` reaches the nested factor prior for the reason it reaches `FactorPrior`'s:
    # the slot admits `BlackLittermanPrior` and `EntropyPoolingPrior`, whose views name
    # factors on an axis the caller declared, and a name the axis lacks is the caller's
    # error to hear about under `strict`. The labels let a notice of its fill name the
    # factors, not assets (#2726).
    fi = unfitted_factor_returns(pe.ufmask, rs.fit.csr.uf, rs.ca.f)
    fl = FactorFillLabels(rs.fit.csr.uf, rs.lv, rs.ca.nf, rs.ca.fcb)
    f_pr = cross_sectional_factor_moments(pe.pe, pe.f_mp, fi, rs.lv; fill_labels = fl,
                                          strict = strict, cache_reg = cache_reg, kwargs...)
    return cross_sectional_assemble(pe, f_pr, rs.ca, rs.fit, rs.rde; cache_reg = cache_reg,
                                    kwargs...)
end
"""
$(DocStringExtensions.TYPEDEF)

The split of the Return Forecast of a [`CrossSectionalFactorPrior`](@ref) into its spanned and orthogonal parts.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_return_forecast`](@ref) and the refit of [`scenario_prior`](@ref) make it. [`cross_sectional_calibration`](@ref), [`cross_sectional_forecast_block`](@ref) and [`cross_sectional_moment_prior`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_return_forecast`](@ref)
  - [`ForecastSplitResult`](@ref)
"""
@concrete struct SplitReturnForecast
    """
    `forecast`: The Return Forecast Result, or `nothing`.
    """
    forecast
    """
    `g`: The spanned coefficients, or `nothing`.
    """
    g
    """
    `ap`: The orthogonal part before the Orthogonal Forecast Scale, or `nothing`.
    """
    ap
    """
    `hist`: The Return Forecast history, or `nothing` when no Calibration Slot reads it.
    """
    hist
end
"""
    cross_sectional_assemble(pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                             ca::AppendedFactorModel, fit::NamedTuple, rde::ReturnsResult;
                             cache_reg::Bool = false, kwargs...) -> LowOrderPrior

Builds the Prior Result of a [`CrossSectionalFactorPrior`](@ref) from its fitted regression, its idiosyncratic variance history and its factor moments.

The returns-matrix method of [`prior`](@ref) calls it after the variance history. The call with no data of the carry fold calls it with the histories it carries and the factor moments of its folded factor prior. So the two routes build the result with one code, and they differ only in how they reach its inputs.

# Algorithm

 1. Record the degrees of freedom and the divisor of each variance with [`cross_sectional_variance_counts`](@ref), from the count `cnt`.
 2. Standardise the idiosyncratic returns by `vs` with [`cross_sectional_standardised_residuals`](@ref) under the rule `pe.residual_fill`, giving `S`, unless `fit` carries them. Rebuild the asset return scenarios `Xs` with [`cross_sectional_scenarios`](@ref), and take the base-currency returns of the rows that they keep. The covariance estimator `ce` can need more observations than the residuals hold, see [`cross_sectional_scatter_message`](@ref). Then return the `NaN` estimate over `Xs` with a warning that names the cause, through [`cross_sectional_no_asset_prior`](@ref). Otherwise, take the latest idiosyncratic covariance `esigma` with [`cross_sectional_idiosyncratic_covariance`](@ref), from the same residuals with no fill, so a gap stays a gap for the correlation. These residuals divide by `vp`. When `fit` carries the estimator that the carry fold folded over those residuals, read the covariance from its state instead.
 3. Build the [`CrossSectionalFactorModel`](@ref) block `csfm`, with the raw exposures of the latest observation in `M`, the reduced ones `L` beside them, a zero `b`, the Unseen Member rule `pe.unseen`, which the diagnostics and the attribution read, and the active mask `amr` and the rule `pe.variance_leverage_one_mask`, which each reader of the variances needs. Under a family re-basis, expand the factor returns onto the raw axis with [`cross_sectional_expand`](@ref), each row with the basis of its lagged exposures, and store them in `fr`.
 4. Fit the Return Forecast under the Orthogonal Forecast Fit `pe.ofit` with [`cross_sectional_return_forecast`](@ref) on `rde`, giving the spanned coefficients `g`, the orthogonal part `ap` before `c`, and the history when a slot answers `true` to [`reads_forecast_history`](@ref). The history extends the rows `hist` of `fit` when the carry fold carries them. The forecast is the Result `forecast` of `fit` when the carry fold carries it. Store the history on the block with [`cross_sectional_stored_cache`](@ref) when `cache_reg` is `true`.
 5. Run the steps that read the factor moments with [`cross_sectional_moment_prior`](@ref): the refusal of a fit that determines no asset, the Calibration Slots, the blend, the expansion, the investable assets and the lift.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `f_pr`: The factor moments that [`cross_sectional_factor_moments`](@ref) states over the combined reduced factor returns.
  - `ca`: The estimated factors with the observed factors appended, an [`AppendedFactorModel`](@ref) from [`cross_sectional_observed_append`](@ref).
  - `fit`: The fitted observations: `csr`, the regression; `W`, its weights; `vs` and `vp`, the idiosyncratic variance history and the variances that standardise the returns for `pe.ce`, see [`cross_sectional_variance_history`](@ref); `cnt`, the answer of [`variance_count`](@ref) on the residuals that `vs` read; `amr`, the active mask; `bwr`, the benchmark weights; `Xo`, the base-currency returns; `r`, the fitted rows among the rows after the Descriptor warm-up; `hist`, the rows of the Return Forecast history that the carry fold carries, or `nothing`; `S` and `Sc`, the standardised idiosyncratic returns with and with no fill that the carry fold carries, or `nothing`; `ce`, the [`cross_sectional_scatter_estimator`](@ref) of the prior that the carry fold folded over these returns, or `nothing`; `idx` and `groups`, the position of each fitted row in the returns data and the answer of [`cross_sectional_known_groups`](@ref) on those rows; `ts`, the timestamp of each fitted row, or `nothing`; and `forecast`, the Return Forecast Result that the carry fold of a forecast that folds carries, or `nothing`.
  - `rde`: The returns data that the estimated members read, which the Return Forecast reads.
  - `cache_reg`: If `true`, the block also stores the Return Forecast history when a slot reads it, so that the refit of [`scenario_prior`](@ref) runs no regression.
  - `kwargs...`: Additional keyword arguments passed to [`cross_sectional_lift`](@ref).

# Validation

  - The rules of [`cross_sectional_moment_prior`](@ref), and of every other verb the algorithm names.

# Returns

  - `pr::LowOrderPrior`: The prior on the full asset universe, as [`prior`](@ref) states it.

# Related

  - [`prior`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function cross_sectional_assemble(pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                                  ca::AppendedFactorModel, fit::NamedTuple,
                                  rde::ReturnsResult; cache_reg::Bool = false, kwargs...)
    (; csr, W, vs, cnt, amr, bwr, Xo, r) = fit
    (; edof, ediv) = cross_sectional_variance_counts(cnt, csr)
    # The carry fold keeps the standardised rows, because a row reads its own observation
    # alone (#1565). The residual of a Leverage-One Pair is a gap under the default mask
    # (#1720).
    S = if isnothing(fit.S)
        cross_sectional_standardised_residuals(leverage_one_residuals(pe.leverage_one_mask,
                                                                      csr.h1, csr.eps), vs,
                                               amr, pe.residual_fill)
    else
        fit.S
    end
    # The correlation reads the residuals with no fill: the value of the rule is no
    # observation of the pair, and the mean of the other assets of an observation correlates
    # the asset with each of them (#1384). It divides by the variances of
    # `cross_sectional_variance_history`. A diagonal reads no residual, and an estimator that
    # the carry fold folded reads its state alone (#1594).
    Sc = if isnothing(pe.ce)
        nothing
    elseif !isnothing(fit.ce)
        fit.ce
    elseif isnothing(fit.Sc)
        cross_sectional_standardised_residuals(leverage_one_residuals(pe.leverage_one_mask,
                                                                      csr.h1, csr.eps),
                                               fit.vp, amr, nothing)
    else
        fit.Sc
    end
    L = ca.L
    Xs = cross_sectional_scenarios(f_pr.X, L, S, vs[end, :])
    # A factor prior with a Scenario Cap carries its last rows alone, and the scenarios pair
    # the last rows of each history, so the original returns keep the rows the scenarios keep
    # (#1384).
    rs = (length(r) - size(Xs, 1) + 1):length(r)
    # A scatter that needs more observations than the residuals hold gives the `NaN` estimate
    # with its cause, as a member of an `EmpiricalPrior` does (#2604, #2608).
    msg = cross_sectional_scatter_message(pe.ce, pe.min_core, Sc, amr)
    if !isnothing(msg)
        return cross_sectional_no_asset_prior(msg, @log_id(), f_pr, Xs, Xo[rs, :])
    end
    # A robust scatter that cannot fit the values of the residuals gives the `NaN` estimate
    # too. No row limit states that cause, so the fit raises it (#2647).
    esigma = try
        cross_sectional_idiosyncratic_covariance(pe.ce, pe.scomp, pe.min_core, Sc,
                                                 vs[end, :], amr, fit.groups)
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        return cross_sectional_no_asset_prior(err.msg, @log_id(), f_pr, Xs, Xo[rs, :])
    end
    fnow = factor_basis_slice(ca.fcb, r)
    # The block's `fcb` covers its own rows alone, and the factor return of row `t` is stated
    # in the basis of row `t - lag`, so the raw-axis history is expanded here, where the basis
    # of the rows before the first fitted row still exists (#1422).
    fr = cross_sectional_expand(ca.fcb, r, pe.lag, ca.f)
    Msr = ca.Ms
    Tb = promote_type(real(eltype(L)), real(eltype(f_pr.mu)))
    csfm = CrossSectionalFactorModel(; M = view(Msr, :, :, size(Msr, 3)),
                                     L = cross_sectional_reduced_loadings(fnow, L),
                                     b = zeros(Tb, size(Xo, 2)), csr = csr, Ms = Msr,
                                     vs = vs, esigma = esigma, edof = edof, ediv = ediv,
                                     rw = W, bw = bwr, nf = ca.nf, fam = ca.fam, fcb = fnow,
                                     unseen = pe.unseen, lag = pe.lag, fx = ca.fx, fr = fr,
                                     idx = fit.idx, ts = fit.ts, amr = amr,
                                     variance_leverage_one_mask = pe.variance_leverage_one_mask)
    # The forecast reads the returns the estimated members read, so under observed factors it
    # forecasts the net return, which the split measures against loadings of the same returns.
    # The split comes first and the scale after it, because a rule in `c` reads the unscaled
    # orthogonal part.
    reads = reads_forecast_history(pe.lambda) || reads_forecast_history(pe.c)
    sp = cross_sectional_return_forecast(pe.ofit, pe.rfe, rde, csfm, pe.cre, reads,
                                         fit.hist, fit.forecast)
    csfm = cross_sectional_stored_cache(csfm, cache_reg, sp.hist)
    return cross_sectional_moment_prior(pe, f_pr, csfm, sp, L, view(amr, size(amr, 1), :),
                                        Xs, Xo[rs, :]; kwargs...)
end
"""
$(DocStringExtensions.TYPEDEF)

The Spanned Shrinkage and the Orthogonal Forecast Scale of a [`CrossSectionalFactorPrior`](@ref), resolved against its fit.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_calibration`](@ref) makes it. [`cross_sectional_moment_prior`](@ref) reads it. The two fields are numbers, so a positional swap would be silent. They can have two types: a stated `c` keeps its type, such as the `Int` target of a [`ForecastCalibrationSlope`](@ref) on a short history.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_calibration`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
@concrete struct CalibrationValues
    """
    `lambda`: The resolved Spanned Shrinkage, in `[0, 1]`.
    """
    lambda
    """
    `c`: The resolved Orthogonal Forecast Scale, finite and non-negative.
    """
    c
end
"""
    cross_sectional_calibration(pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                                csfm::CrossSectionalFactorModel, sp::SplitReturnForecast)
        -> CalibrationValues

Resolves the Spanned Shrinkage `lambda` and the Orthogonal Forecast Scale `c` of a [`CrossSectionalFactorPrior`](@ref) against its fit.

[`cross_sectional_assemble`](@ref) calls it after the split of the Return Forecast and before the mean, so the batch fit, the refit and each online step of the carry fold resolve the two slots alike. A stated number passes through [`resolve_calibration_slot`](@ref) unchanged, and the range check then applies to it as to the number of a rule.

# Algorithm

 1. Put the factor moments `f_pr` into a [`LowOrderPrior`](@ref) `pr`, on the reduced factor axis of the estimated factors and the observed factors, with [`cross_sectional_calibration_inputs`](@ref).
 2. With the same function, build a [`CalibrationContext`](@ref). Its `cs` holds the spanned coefficients `g`, the unscaled orthogonal part `ap` and the history `hist` of `sp`, the block `csfm`, and the Cross-Sectional Regression Estimator `cre` of the prior, which splits a row of the history.
 3. Resolve `pe.lambda` under the key `:lambda` and `pe.c` under the key `:c` with [`resolve_calibration_slot`](@ref), against `pr`, its observation weights `pr.w`, no solver, and the context.
 4. Refuse a resolved `lambda` outside `[0, 1]` with [`assert_spanned_shrinkage`](@ref), and a resolved `c` that is negative or not finite with [`assert_orthogonal_forecast_scale`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `f_pr`: The factor moments that [`cross_sectional_factor_moments`](@ref) states over the combined reduced factor returns.
  - `csfm`: The factor-model block, with a zero `b` and no Return Forecast.
  - `sp`: The split of the Return Forecast, a [`SplitReturnForecast`](@ref), as [`cross_sectional_return_forecast`](@ref) states it.

# Validation

  - Each slot resolves to a number. Raises a `TypeError` otherwise.
  - The rules of [`assert_spanned_shrinkage`](@ref) and [`assert_orthogonal_forecast_scale`](@ref) on the resolved numbers.

# Returns

  - `cv::CalibrationValues`: The resolved Spanned Shrinkage `lambda` and the resolved Orthogonal Forecast Scale `c`.

# Related

  - [`CalibrationValues`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_assemble`](@ref)
  - [`calibration_rows_message`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`CalibrationContext`](@ref)
  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref)
"""
function cross_sectional_calibration(pe::CrossSectionalFactorPrior,
                                     f_pr::FactorPriorMoments,
                                     csfm::CrossSectionalFactorModel,
                                     sp::SplitReturnForecast)
    pr, ctx = cross_sectional_calibration_inputs(pe, f_pr, csfm, sp)
    lambda = resolve_calibration_slot(pe.lambda, :lambda, pr, pr.w, nothing, ctx)
    c = resolve_calibration_slot(pe.c, :c, pr, pr.w, nothing, ctx)
    assert_spanned_shrinkage(lambda::Number)
    assert_orthogonal_forecast_scale(c::Number)
    return CalibrationValues(lambda, c)
end
"""
    cross_sectional_forecast_block(csfm::CrossSectionalFactorModel,
                                   sp::SplitReturnForecast, lambda::Number, c::Number)
        -> CrossSectionalFactorModel

Write the scaled orthogonal part of the Return Forecast, the Return Forecast Result and the resolved Calibration Slots onto the block of a [`CrossSectionalFactorPrior`](@ref).

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{b} &= c_{\\alpha} \\, \\boldsymbol{\\alpha}^{\\perp}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{b}``: Factor-orthogonal expected return of the block, one entry per asset.
  - ``c_{\\alpha}``: Orthogonal Forecast Scale, the resolved `c`.
  - $(math_dict[:alpha_perp]) [`cross_sectional_alpha_split`](@ref) states it.

# Algorithm

 1. Take `b = c * sp.ap`, or the zero `b` of `csfm` when the prior states no Return Forecast Estimator.
 2. Rebuild the block with `b`, with `sp.forecast` in its field `forecast`, and with `lambda` and `c` in its fields of the same names, through [`rebuild_struct`](@ref). It reads every field with `getfield`. The property `L` of [`CrossSectionalFactorModel`](@ref) gives `M` when `L` is unset, and the rebuilt block would then hold `M` as a set `L`. Every other field passes through, so the refit of an entropy pooling prior keeps the cache of the block.

# Arguments

  - `csfm`: The factor-model block, built with a zero `b` and no Return Forecast.
  - `sp`: The split of the Return Forecast, a [`SplitReturnForecast`](@ref), as [`cross_sectional_return_forecast`](@ref) states it.
  - `lambda`: The resolved Spanned Shrinkage.
  - `c`: The resolved Orthogonal Forecast Scale.

# Validation

  - The rules of [`CrossSectionalFactorModel`](@ref).

# Returns

  - `rr::CrossSectionalFactorModel`: The block, with `b`, `forecast`, `lambda` and `c` set.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_calibration`](@ref)
"""
function cross_sectional_forecast_block(csfm::CrossSectionalFactorModel,
                                        sp::SplitReturnForecast, lambda::Number, c::Number)
    b = isnothing(sp.ap) ? csfm.b : c * sp.ap
    return rebuild_struct(csfm, (; b = b, forecast = sp.forecast, lambda = lambda, c = c))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the number of leading observations a Cross-Sectional Factor Prior discards.

A Descriptor warms up, so the first observations of an exposure history carry no usable asset. An observation is cold when no asset of the estimation universe carries both a finite return and a finite Factor Exposure to every factor. The prior fits from the first observation that is not cold.

This function refuses a history whose every observation is cold. [`cross_sectional_exposure_stage`](@ref) counts the cold observations with [`cross_sectional_cold_rows`](@ref), which refuses nothing. A window wholly inside the warm-up then gives the `NaN` estimate of the prior, see [`cross_sectional_rows_message`](@ref).

# Mathematical definition

```math
\\begin{align}
n &= \\min\\left\\{t : \\exists\\, i,\\ e_{ti} = 1,\\ x_{t,\\,i} \\in \\mathbb{R},\\ B_{tik} \\in \\mathbb{R} \\ \\forall k \\in \\{1, \\ldots, K\\}\\right\\} - 1\\,.
\\end{align}
```

Where:

  - ``n``: Count of the leading cold observations.
  - $(math_dict[:e_ti_pnl])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:B_tik_cs])
  - $(math_dict[:K])

# Arguments

  - `X`: Asset returns, `observations × assets`.
  - `Ms`: The exposure history, `assets × factors × observations`.
  - `emsk`: The estimation mask, `observations × assets`.
  - `nf`: The name of each factor, the columns of `Ms` and then the columns of `Zo`. The refusal names the factors whose exposure history holds no finite value.
  - `Zo`: The exposure history of the observed factors, on the axes of `Ms`, or `nothing`. Its factors join the factors of the definition beside those of `Ms`, so a caller that holds the two histories apart does not join them to test them.

# Validation

  - The rules of [`cross_sectional_cold_rows`](@ref).
  - At least one observation is not cold. Raises an `ArgumentError` that names the factors whose exposure history holds no finite value, see [`cross_sectional_warmup_message`](@ref).

# Returns

  - `n::Int`: The count of leading cold observations.

# Related

  - [`cross_sectional_cold_rows`](@ref)
  - [`cross_sectional_eligible`](@ref)
  - [`cross_sectional_exposure_history`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_warmup(X::MatNum, Ms::Arr3Num, emsk::AbstractMatrix{Bool},
                                nf::VecStr, Zo::Option{<:Arr3Num} = nothing)::Int
    n = cross_sectional_cold_rows(X, Ms, emsk, nf, Zo)
    if n < size(X, 1)
        return n
    end
    return throw(ArgumentError(cross_sectional_warmup_message(cross_sectional_cold_factors(Ms,
                                                                                           nf,
                                                                                           Zo))))
end
"""
$(DocStringExtensions.TYPEDEF)

The steps of the fit of a [`CrossSectionalFactorPrior`](@ref) that give a value per observation: the masks, the benchmark weights, the observed factors, the returns that the regression reads and the exposure history.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_exposure_series`](@ref) makes it with no `rw`, and [`cross_sectional_exposure_stage`](@ref) gives it the rows after the Descriptor warm-up. The regression stage, the online step under a [`PinnedChoice`](@ref) and the carry fold read it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExposureSeries(; amsk, emsk, mcap, BW, Xu, cc, Xl, rde, Ms, nf, fam, xf, rw) -> ExposureSeries

Keywords correspond to the struct's fields. [`rebuild_struct`](@ref) calls this form when [`cross_sectional_exposure_stage`](@ref) replaces `rw`.

# Related

  - [`cross_sectional_exposure_series`](@ref)
  - [`cross_sectional_exposure_stage`](@ref)
  - [`BenchmarkSeries`](@ref)
"""
@concrete struct ExposureSeries
    """
    `amsk`: The active mask, `observations × assets`.
    """
    amsk
    """
    `emsk`: The estimation mask, `observations × assets`.
    """
    emsk
    """
    `mcap`: The market capitalisation, or `nothing`.
    """
    mcap
    """
    `BW`: The benchmark weights, `observations × assets`.
    """
    BW
    """
    `Xu`: The returns that the universe and the warm-up read.
    """
    Xu
    """
    `cc`: The observed factors, an [`ObservedFactors`](@ref), or `nothing`. Its exposures hold the last `n` rows and the `pe.lag` rows before them, or every row.
    """
    cc
    """
    `Xl`: The returns that the regression reads.
    """
    Xl
    """
    `rde`: The returns data that the estimated members read.
    """
    rde
    """
    `Ms`: The exposure history of the estimated factors over the last `n` rows or every row, `assets × factors × observations`.
    """
    Ms
    """
    `nf`: Name of each estimated factor.
    """
    nf
    """
    `fam`: Factor Family label of each estimated factor.
    """
    fam
    """
    `xf`: The factor list, with the state of each Descriptor after the rows of the step.
    """
    xf
    """
    `rw`: The rows after the Descriptor warm-up, or `nothing` before [`cross_sectional_exposure_stage`](@ref) takes them.
    """
    rw
end
function ExposureSeries(; amsk, emsk, mcap, BW, Xu, cc, Xl, rde, Ms, nf, fam, xf,
                        rw)::ExposureSeries
    return ExposureSeries(amsk, emsk, mcap, BW, Xu, cc, Xl, rde, Ms, nf, fam, xf, rw)
end
"""
    cross_sectional_exposure_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                   F::Option{<:MatNum}, pnl::AssetPanel;
                                   ne::Option{<:VecStr} = nothing,
                                   E::Option{<:MatNum} = nothing,
                                   iv::Option{<:MatNum} = nothing,
                                   ivpa::Option{<:Num_VecNum} = nothing) -> ExposureSeries
    cross_sectional_exposure_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                   F::Option{<:MatNum}, pnl::Nothing; kwargs...)

Runs the steps of the fit of a [`CrossSectionalFactorPrior`](@ref) that read the whole history: the benchmark weights, the observed factors, the returns that the regression reads, the exposure history, and the rows after the Descriptor warm-up.

The returns-matrix method of [`prior`](@ref) and the online step under a [`PinnedChoice`](@ref) both read these steps. So the choice that the step pins is the choice that the fit over the same rows makes.

# Algorithm

 1. Run the steps that give a value per observation with [`cross_sectional_exposure_series`](@ref): the benchmark weights, the observed factors, the returns the regression reads and the exposure history.
 2. Take the rows `rw` after the Descriptor warm-up with [`cross_sectional_cold_rows`](@ref), on the estimated and the observed exposures together. `rw` is empty when every row is in the warm-up, and [`cross_sectional_rows_message`](@ref) then names the cause.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X]) It holds one observation per row.
  - $(arg_dict[:F]) The steps do not read it. They write it onto the rebuilt returns data.
  - `pnl`: Time-varying Asset Panel of the rows of `X`.
  - `ne`: Names of the Exogenous Series.
  - `E`: The Exogenous Series, one observation per row. The observed factors read their returns from it.
  - `iv`: Implied volatilities, written onto the rebuilt returns data.
  - `ivpa`: Implied-volatility risk-premium adjustment, written onto the rebuilt returns data.

# Validation

  - `pnl` is not `nothing`. Raises an [`IsNothingError`](@ref).
  - The rules of every verb the algorithm names.

# Returns

  - `st::ExposureSeries`: The record of [`cross_sectional_exposure_series`](@ref), with `rw`, the rows after the warm-up.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`prior`](@ref)
  - [`cross_sectional_pinned_families`](@ref)
  - [`cross_sectional_exposure_series`](@ref)
"""
function cross_sectional_exposure_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                        F::Option{<:MatNum}, pnl::AssetPanel;
                                        ne::Option{<:VecStr} = nothing,
                                        E::Option{<:MatNum} = nothing,
                                        iv::Option{<:MatNum} = nothing,
                                        ivpa::Option{<:Num_VecNum} = nothing)
    st = cross_sectional_exposure_series(pe, X, F, pnl; ne = ne, E = E, iv = iv,
                                         ivpa = ivpa)
    # An observed member warms up too: one that wraps a Descriptor gives no exposure over the
    # warm-up of the Descriptor, and its derived net return is then not finite.
    # A window wholly inside the warm-up leaves `rw` empty, and the prior gives the `NaN`
    # estimate over it (#2602).
    Zo, nf = isnothing(st.cc) ? (nothing, st.nf) : (st.cc.Z, vcat(st.nf, st.cc.nf))
    rw = (cross_sectional_cold_rows(st.Xu, st.Ms, st.emsk, nf, Zo) + 1):size(X, 1)
    return rebuild_struct(st, (; rw = rw))
end
function cross_sectional_exposure_stage(::CrossSectionalFactorPrior, ::MatNum,
                                        ::Option{<:MatNum}, ::Nothing; kwargs...)
    return throw(IsNothingError("a Cross-Sectional Factor Prior reads its Factor Exposures off an Asset Panel, and the panel is nothing. Call prior(pe, rd) with a ReturnsResult whose `pnl` is the one asset_panel returns, or hand the panel to this method as its third positional argument."))
end
"""
    cross_sectional_exposure_series(pe::CrossSectionalFactorPrior, X::MatNum,
                                    F::Option{<:MatNum}, pnl::AssetPanel;
                                    ne::Option{<:VecStr} = nothing,
                                    E::Option{<:MatNum} = nothing,
                                    iv::Option{<:MatNum} = nothing,
                                    ivpa::Option{<:Num_VecNum} = nothing,
                                    kept::Option{<:NamedTuple} = nothing,
                                    g0::Integer = 0,
                                    n::Option{<:Integer} = nothing,
                                    xf::Option{<:AbstractVector} = nothing) -> ExposureSeries

Runs the steps of the fit of a [`CrossSectionalFactorPrior`](@ref) that give a value per observation: the benchmark weights, the observed factors, the returns that the regression reads, and the exposure history.

[`cross_sectional_exposure_stage`](@ref) runs it over every observation, and then drops the Descriptor warm-up. The carry fold runs it over the rows that it carries and the rows of a step. The returns net of the observed factors are derived series: the batch fit derives each row from the observed exposures of the row `pe.lag` observations before it, and the first `pe.lag` rows of the sample from the exposure of the same row. So the carry gives the derived rows of its carried rows in `kept`, and the function derives the rows of the step alone. The carry gives the number of rows of the step in `n` too, so the exposure history and the observed exposures hold those rows alone. A Descriptor that carries a state reads the rows of the step alone: the carry gives the members as it folded them in `xf`, and the function folds the rows of the step into them with [`cross_sectional_descriptor_carry`](@ref) and [`cross_sectional_observed`](@ref).

# Algorithm

 1. Rebuild the returns data, take the two universe masks and build the benchmark weights `BW` with [`cross_sectional_benchmark_stage`](@ref). Split the factor list `xf`, or the one of `pe`, into estimated and observed members with [`cross_sectional_factor_partition`](@ref).
 2. Read the observed factors with [`cross_sectional_observed`](@ref), and take the returns the regression reads, `Xl`, with [`cross_sectional_local_returns`](@ref). Both copy the rows of `kept` and derive the rows after them. When `n` is an integer, the observed members fold the rows of the step and compute their exposures alone.
 3. When `n` is an integer, fold the rows of the step into the Descriptors of the estimated members that carry a state with [`cross_sectional_descriptor_carry`](@ref).
 4. Build every estimated Factor Exposure with [`cross_sectional_exposure_history`](@ref), on the returns data `rde` whose returns are `Xl`. Under observed factors those are the net returns, so a Descriptor of the returns measures the move of an asset net of its currency, and not the move of the currency it holds.
 5. Join the folded members of both parts in the order of the factor list with [`cross_sectional_factor_join`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X]) It holds one observation per row.
  - $(arg_dict[:F]) The steps do not read it. They write it onto the rebuilt returns data.
  - `pnl`: Time-varying Asset Panel of the rows of `X`.
  - `ne`: Names of the Exogenous Series.
  - `E`: The Exogenous Series, one observation per row. The observed factors read their returns from it.
  - `iv`: Implied volatilities, written onto the rebuilt returns data.
  - `ivpa`: Implied-volatility risk-premium adjustment, written onto the rebuilt returns data.
  - `kept`: The derived rows of the first rows of `X` and the observed exposures of the last `pe.lag` of them, `(; Xn, Xl, Zo)` as the field `der` of a [`CrossSectionalCarryState`](@ref) holds them, or `nothing`.
  - `g0`: Number of observations before the first row of `X`.
  - `n`: Number of last rows of `X` whose exposure history to compute, or `nothing` for every row. The carry fold gives the number of rows of a step.
  - `xf`: The factor list as the carry fold folded it, or `nothing` for the factor list of `pe`.

# Validation

  - The rules of every verb the algorithm names.

# Returns

  - `st::ExposureSeries`: The fields `amsk` and `emsk`, the active mask and the estimation mask; `mcap`, the market capitalisation or `nothing`; `BW`, the benchmark weights; `Xu`, the returns that the universe and the warm-up read; `cc`, the observed factors or `nothing`, whose exposures hold the last `n` rows and the `pe.lag` rows before them, or every row; `Xl`, the returns the regression reads; `rde`, the returns data that the estimated members read; `Ms`, `nf` and `fam`, the exposure history of the estimated factors over the last `n` rows or every row, with their names and Factor Family labels; `xf`, the factor list with the state of each Descriptor after the rows of the step; and `rw = nothing`.

# Related

  - [`cross_sectional_exposure_stage`](@ref)
  - [`cross_sectional_observed`](@ref)
  - [`cross_sectional_local_returns`](@ref)
  - [`CrossSectionalCarryState`](@ref)
"""
function cross_sectional_exposure_series(pe::CrossSectionalFactorPrior, X::MatNum,
                                         F::Option{<:MatNum}, pnl::AssetPanel;
                                         ne::Option{<:VecStr} = nothing,
                                         E::Option{<:MatNum} = nothing,
                                         iv::Option{<:MatNum} = nothing,
                                         ivpa::Option{<:Num_VecNum} = nothing,
                                         kept::Option{<:NamedTuple} = nothing,
                                         g0::Integer = 0, n::Option{<:Integer} = nothing,
                                         xf::Option{<:AbstractVector} = nothing)
    (; amsk, emsk, mcap, BW, rdb, Xu) = cross_sectional_benchmark_stage(pe, X, F, pnl;
                                                                        ne = ne, E = E,
                                                                        iv = iv,
                                                                        ivpa = ivpa)
    fl = something(xf, pe.factors)
    (; est, obs) = cross_sectional_factor_partition(fl)
    cc = cross_sectional_observed(obs, rdb, pe.lag, kept, g0, n)
    Xl = cross_sectional_local_returns(pe.lx, cc, X, rdb, pe.lag,
                                       isnothing(kept) ? nothing : kept.Xl, g0)
    rde = if isnothing(cc)
        rdb
    else
        rebuild_struct(rdb, (; X = Xl))
    end
    dc = cross_sectional_descriptor_carry(est, rde, n)
    # The batch fit joins the observed exposures to the history after its regression, so the
    # history keeps spare factors for them, and the join is a view (#1973).
    Zo = cross_sectional_history_observed(cc, n)
    (; Ms, nf, fam, Zo) = cross_sectional_exposure_history(dc.xv, rde, pe.ex; n = n,
                                                           Zo = Zo)
    cc = cross_sectional_observed_rebacked(cc, Zo)
    return ExposureSeries(amsk, emsk, mcap, BW, Xu, cc, Xl, rde, Ms, nf, fam,
                          cross_sectional_factor_join(fl, dc.xf,
                                                      isnothing(cc) ? obs : cc.xf), nothing)
end
"""
    cross_sectional_history_observed(cc::Nothing, n) -> nothing
    cross_sectional_history_observed(cc::ObservedFactors, n::Nothing) -> AbstractArray
    cross_sectional_history_observed(cc::ObservedFactors, n::Integer) -> nothing

Return the observed exposures that the exposure history of [`cross_sectional_exposure_series`](@ref) shares a backing with, or `nothing`.

The batch fit joins the observed exposures to the history after its regression, so the two can share one backing, as [`cross_sectional_history_backing`](@ref) states. The carry fold computes the rows of a step alone, and its observed exposures hold `pe.lag` more rows than its history, so the two keep their own arrays.

# Algorithm

The method that Julia selects is the algorithm.

 1. No observed factor: return `nothing`.
 2. Every row of the batch fit, `n = nothing`: return `cc.Z`.
 3. The rows of a step of the carry fold: return `nothing`.

# Arguments

  - `cc`: The observed factors, as [`cross_sectional_observed`](@ref) returns them, or `nothing`.
  - `n`: Number of last rows of the step, or `nothing` for every row.

# Returns

  - `Zo::Option{<:AbstractArray}`: The observed exposures, or `nothing`.

# Related

  - [`cross_sectional_exposure_series`](@ref)
  - [`cross_sectional_observed_rebacked`](@ref)
"""
function cross_sectional_history_observed(::Nothing, ::Any)
    return nothing
end
function cross_sectional_history_observed(cc::ObservedFactors, ::Nothing)
    return cc.Z
end
function cross_sectional_history_observed(::ObservedFactors, ::Integer)
    return nothing
end
"""
    cross_sectional_observed_rebacked(cc, Zo::Nothing) -> Option{<:ObservedFactors}
    cross_sectional_observed_rebacked(cc::ObservedFactors, Zo::AbstractArray{<:Any, 3})
        -> ObservedFactors

Put the observed exposures that the exposure history returns into the observed factors `cc`.

When the history shares a backing with the observed exposures, it returns them as a view of that backing, and the observed factors carry the view, so the later join of the two is a view too. With no shared backing, the observed factors are unchanged.

# Algorithm

The method that Julia selects is the algorithm.

 1. No observed exposures: return `cc`.
 2. Observed exposures: return `cc` with `Z = Zo`.

# Arguments

  - `cc`: The observed factors, as [`cross_sectional_observed`](@ref) returns them, or `nothing`.
  - `Zo`: The observed exposures that [`cross_sectional_exposure_history`](@ref) returns, or `nothing`.

# Returns

  - `cc::Option{<:ObservedFactors}`: The observed factors, an [`ObservedFactors`](@ref).

# Related

  - [`cross_sectional_exposure_series`](@ref)
  - [`cross_sectional_history_observed`](@ref)
"""
function cross_sectional_observed_rebacked(cc, ::Nothing)
    return cc
end
function cross_sectional_observed_rebacked(cc::ObservedFactors, Zo::AbstractArray{<:Any, 3})
    return rebuild_struct(cc, (; Z = Zo))
end
"""
$(DocStringExtensions.TYPEDEF)

The masks, the benchmark weights and the rebuilt returns data of a [`CrossSectionalFactorPrior`](@ref).

This type is an implementation detail and is not intended for direct use. [`cross_sectional_benchmark_stage`](@ref) makes it. [`cross_sectional_exposure_series`](@ref) and the forecast history of the carry fold read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_benchmark_stage`](@ref)
  - [`ExposureSeries`](@ref)
"""
@concrete struct BenchmarkSeries
    """
    `amsk`: The active mask, `observations × assets`.
    """
    amsk
    """
    `emsk`: The estimation mask, `observations × assets`.
    """
    emsk
    """
    `mcap`: The market capitalisation, or `nothing`.
    """
    mcap
    """
    `BW`: The benchmark weights, `observations × assets`.
    """
    BW
    """
    `rdb`: The returns data with the benchmark weights on its panel.
    """
    rdb
    """
    `Xu`: The returns that the universe and the warm-up read.
    """
    Xu
end
"""
    cross_sectional_benchmark_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                    F::Option{<:MatNum}, pnl::AssetPanel;
                                    ne::Option{<:VecStr} = nothing,
                                    E::Option{<:MatNum} = nothing,
                                    iv::Option{<:MatNum} = nothing,
                                    ivpa::Option{<:Num_VecNum} = nothing) -> BenchmarkSeries

Rebuilds the returns data of a [`CrossSectionalFactorPrior`](@ref), and writes its benchmark weights onto the Asset Panel.

[`cross_sectional_exposure_stage`](@ref) runs it first. The carry fold runs it on the rows that it carries, because each of its outputs is a value per row: the benchmark weights of a row read the market capitalisation and the returns of that row alone.

# Algorithm

 1. Rebuild the returns data that the Descriptors read, from `X`, `F`, `ne`, `E`, `pnl`, `iv` and `ivpa`. The names of the assets are the column numbers. Take the two universe masks off `pnl` with [`cross_sectional_panel_masks`](@ref).
 2. Take the returns `Xu` that the universe and the warm-up read: `X`, or the named net returns under `pe.lx`.
 3. Build the benchmark weights `BW` with [`cross_sectional_cap_weights`](@ref), over the assets of the estimation universe whose return and market capitalisation are finite. A benchmark power of zero reads no market capitalisation.
 4. Write `BW` onto a copy of the Asset Panel with [`cross_sectional_benchmark_returns`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X]) It holds one observation per row.
  - $(arg_dict[:F]) The steps do not read it. They write it onto the rebuilt returns data.
  - `pnl`: Time-varying Asset Panel of the rows of `X`.
  - `ne`: Names of the Exogenous Series.
  - `E`: The Exogenous Series, one observation per row.
  - `iv`: Implied volatilities, written onto the rebuilt returns data.
  - `ivpa`: Implied-volatility risk-premium adjustment, written onto the rebuilt returns data.

# Validation

  - The rules of every verb the algorithm names.

# Returns

  - `st::BenchmarkSeries`: The fields `amsk` and `emsk`, the active mask and the estimation mask; `mcap`, the market capitalisation or `nothing`; `BW`, the benchmark weights; `rdb`, the returns data with the benchmark weights on its panel; and `Xu`, the returns that the universe and the warm-up read.

# Related

  - [`cross_sectional_exposure_stage`](@ref)
  - [`cross_sectional_cap_weights`](@ref)
  - [`cross_sectional_benchmark_returns`](@ref)
"""
function cross_sectional_benchmark_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                         F::Option{<:MatNum}, pnl::AssetPanel;
                                         ne::Option{<:VecStr} = nothing,
                                         E::Option{<:MatNum} = nothing,
                                         iv::Option{<:MatNum} = nothing,
                                         ivpa::Option{<:Num_VecNum} = nothing)
    # Every Descriptor of the fit reads its Panel Fields off the returns data, so the
    # returns data is rebuilt here rather than demanded from the caller: the panel is the
    # one field of it a wrapping prior can forward, and no verb of the fit reads `nx`,
    # `nb` or `B`. The Return Forecast can read `ts`, and the caller adds it for that
    # forecast (`forecast_timestamps`).
    #
    # A `ReturnsResult` holds names for its returns, and neither a matrix nor a panel
    # states any, so the names are the column numbers. They are read nowhere. Their length
    # is: it is the asset axis `check_asset_panel` binds the panel to, which is the check
    # this rebuild is worth making.
    rd = ReturnsResult(; nx = string.(1:size(X, 2)), X = X,
                       nf = isnothing(F) ? nothing : string.(1:size(F, 2)), F = F, ne = ne,
                       E = E, iv = iv, ivpa = ivpa, pnl = pnl)
    amsk, emsk = cross_sectional_panel_masks(pnl)
    # The warm-up and the benchmark universe read the returns the caller stated: `X`, or the
    # named net returns. The derived net returns hold the observed returns, so a gap in an
    # observed series over the warm-up would otherwise move it. Neither reads the observed
    # factors, so the benchmark weights are written before any member reads the panel: an
    # observed member that wraps a composite reads them too.
    Xu = isnothing(pe.lx) ? X : descriptor_field_values(rd, pe.lx)
    mcap = if cross_sectional_needs_market_cap(pe.bp, pe.wa)
        descriptor_field_values(rd, pe.mcap)
    else
        nothing
    end
    bmsk = isfinite.(Xu) .& emsk
    cross_sectional_cap_finite!(bmsk, mcap)
    BW = cross_sectional_cap_weights(pe.bp, mcap, bmsk)
    rdb = cross_sectional_benchmark_returns(rd, pe.bw, BW)
    return BenchmarkSeries(amsk, emsk, mcap, BW, rdb, Xu)
end
"""
    prior(pe::CrossSectionalFactorPrior, rd::ReturnsResult; strict::Bool = false,
          dims::Int = 1, cache_reg::Bool = false) -> LowOrderPrior

Fit a Cross-Sectional Factor Prior from a [`ReturnsResult`](@ref).

The method passes the fields of `rd` to the returns-matrix method above, which runs the fit. The file defines this method instead of using [`prior(pe::AbstractPriorEstimator, rd::ReturnsResult)`](@ref), so that the refusal of an `rd` with no Asset Panel names `rd.pnl`, the field of `rd` that the caller built.

# Algorithm

 1. Check that `rd` carries asset returns.
 2. Drop the observations of a gap of a vector benchmark under `pe.x_src = ExcessSource()` with [`shared_series_view`](@ref). The estimator does not read the factor returns, so a gap in them drops nothing.
 3. Read the asset returns with [`benchmark_relative_returns`](@ref) under `pe.x_src`, giving `X`.
 4. Call the returns-matrix method with `X`, `rd.F` and `rd.pnl`, forwarding `rd.ne`, `rd.E`, `rd.iv`, `rd.ivpa`, `rd.ts`, `strict` and `cache_reg` as keyword arguments, and `dims = 1`, because a `ReturnsResult` holds its observations along the rows.
 5. Record the observations that step 2 dropped with [`shared_series_record`](@ref), and `pe.x_src` with [`stamp_returns_source`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:rd]) It must carry asset returns in `rd.X`, and a time-varying Asset Panel in `rd.pnl` when an exposure reads a Panel Field. With no panel, the fit reads the mask-only panel of [`returns_with_universe`](@ref).
  - $(arg_dict[:strict_prior_rd])
  - $(arg_dict[:dims_rd])
  - $(arg_dict[:cache_reg])

# Validation

  - `rd.X` is not `nothing`. Raises an [`IsNothingError`](@ref).
  - The rules of [`benchmark_relative_returns`](@ref).
  - The rules of the returns-matrix method.

# Returns

  - `pr::LowOrderPrior`: The prior the returns-matrix method fitted.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`prior`](@ref)
  - [`ReturnsResult`](@ref)
"""
function prior(pe::CrossSectionalFactorPrior, rd::ReturnsResult; strict::Bool = false,
               dims::Int = 1, cache_reg::Bool = false)
    @argcheck(!isnothing(rd.X),
              IsNothingError("a Cross-Sectional Factor Prior regresses asset returns on their Factor Exposures, and rd.X is nothing"))
    rd = returns_with_universe(rd)
    T = size(rd.X, 1)
    rows = shared_series_rows(rd, pe.x_src, false)
    rd = shared_series_view(rd, pe.x_src, false)
    pr = prior(shared_series_estimator(pe, rows, T),
               benchmark_relative_returns(rd, pe.x_src), rd.F, rd.pnl; ne = rd.ne, E = rd.E,
               iv = rd.iv, ivpa = rd.ivpa, ts = rd.ts, strict = strict, dims = 1,
               cache_reg = cache_reg)
    return stamp_returns_source(shared_series_record(pr, rows, T), pe)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the Factor Families of a Cross-Sectional Factor Prior with the dropped member of each one named, or `nothing` when the rows give no fit. The fit over `X` chooses the member.

[`pin_prior_choice`](@ref) calls it at a step of a [`PinnedChoice`](@ref), over the rows that the fit of the prior reads. The function runs the steps of that fit that the choice reads: [`cross_sectional_exposure_stage`](@ref), the Neutralisation and [`factor_family_basis`](@ref). The name that it gives is the member that the call with no data after the same step drops. Every later call with no data drops it too.

# Algorithm

 1. With no `pnl`, the other method answers `nothing`. The fit refuses such rows, so there is no first fit.
 2. Run [`cross_sectional_exposure_stage`](@ref) over `X`, with the Exogenous Series and the implied volatilities. Answer `nothing` when fewer than `pe.lag + 2` rows remain after the Descriptor warm-up. The fit gives the `NaN` estimate over them, so no first fit is made yet.
 3. Neutralise the exposures after the warm-up with [`neutralise_exposures!`](@ref), and build the Factor Family Basis with [`factor_family_basis`](@ref).
 4. Name the dropped member of each family in the order of `pe.families`.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator whose `families` is not `nothing`.
  - `X`: The returns of the fit, `observations × assets`, with no observation that has a Shared Series gap.
  - $(arg_dict[:pnl_prior])
  - `kwargs...`: The keywords of the fit. The function reads `ne`, `E`, `iv` and `ivpa`.

# Validation

  - The rules of every verb the algorithm names.

# Returns

  - `families::Option{<:Vector{<:Pair}}`: Pairs of `family label => dropped member`, or `nothing`.

# Related

  - [`pin_prior_choice`](@ref)
  - [`PinnedChoice`](@ref)
  - [`factor_family_basis`](@ref)
"""
function cross_sectional_pinned_families(::CrossSectionalFactorPrior, ::MatNum, ::Nothing;
                                         kwargs...)
    return nothing
end
function cross_sectional_pinned_families(pe::CrossSectionalFactorPrior, X::MatNum,
                                         pnl::AssetPanel; ne::Option{<:VecStr} = nothing,
                                         E::Option{<:MatNum} = nothing,
                                         iv::Option{<:MatNum} = nothing,
                                         ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
    (; BW, Ms, nf, fam, rw) = cross_sectional_exposure_stage(pe, X, nothing, pnl; ne = ne,
                                                             E = E, iv = iv, ivpa = ivpa)
    if length(rw) - pe.lag < 2
        return nothing
    end
    # The choice reads `Ms` through `Msw` alone, so the Neutralisation can write into it (#1973).
    Msw = view(Ms, :, :, rw)
    bww = BW[rw, :]
    neutralise_exposures!(Msw, pe.neutralise, pe.cre, bww, nf, fam)
    return cross_sectional_dropped_names(pe.families,
                                         factor_family_basis(pe.families, Msw, bww, nf,
                                                             fam), nf)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the cross-sectional factor axis a [`CrossSectionalFactorPrior`](@ref) will produce, before any fit.

The method forwards `pe.factors` to the Pairs method of [`cross_sectional_factor_axis`](@ref), with its observed members moved after the estimated ones by [`cross_sectional_axis_pairs`](@ref), so a caller who holds the estimator reads the axis off it rather than copying the Pairs. The observed factors are the last names of the axis, as they are in the fitted block. The method reads the levels of a one-hot member off the Asset Panel that `rd` carries, so the field index of the panel sets the answer, and the answer is the same in every fold.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `rd`: Returns data carrying the Asset Panel the one-hot levels are read from.

# Validation

  - The rules of the Pairs method of [`cross_sectional_factor_axis`](@ref).

# Returns

  - `ax::CrossSectionalFactorAxisResult`: The raw factor names in column order, in `ax.nf`, and the Factor Family label of each name, in `ax.fam`.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalFactorAxisResult`](@ref)
  - [`cross_sectional_factor_axis`](@ref)
  - [`cross_sectional_factor_sets`](@ref)
"""
function cross_sectional_factor_axis(pe::CrossSectionalFactorPrior,
                                     rd::ReturnsResult)::CrossSectionalFactorAxisResult
    return cross_sectional_factor_axis(cross_sectional_axis_pairs(pe.factors), rd)
end
"""
    cross_sectional_factor_sets(pe::CrossSectionalFactorPrior, rd::ReturnsResult,
                                sets::Option{<:UniverseSets} = nothing) -> UniverseSets

Declare the cross-sectional factor axis a [`CrossSectionalFactorPrior`](@ref) will produce, and its Factor Family groups, on a [`UniverseSets`](@ref).

The method forwards `pe.factors` to the Pairs method of [`cross_sectional_factor_sets`](@ref), with its observed members moved after the estimated ones by [`cross_sectional_axis_pairs`](@ref), so the observed factors take their names and a group under their family labels. A caller who writes a [`FactorSpace`](@ref) mandate against the estimator, in a [`Pipeline`](@ref) step or in a fold of a cross-validation, declares the universe from the estimator it will fit, so nobody types the list of one-hot levels by hand.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `rd`: Returns data carrying the Asset Panel the one-hot levels are read from, and the asset names a new sets declares.
  - `sets`: A declared universe to widen. When it is `nothing`, a new one is built over `rd.nx` with the default key prefixes.

# Validation

  - The rules of the Pairs method of [`cross_sectional_factor_sets`](@ref).

# Returns

  - `sets::UniverseSets`: The declared universe, carrying the cross-sectional factor axis and one group per Factor Family.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_factor_sets`](@ref)
  - [`cross_sectional_factor_axis`](@ref)
  - [`UniverseSets`](@ref)
  - [`FactorSpace`](@ref)
"""
function cross_sectional_factor_sets(pe::CrossSectionalFactorPrior, rd::ReturnsResult,
                                     sets::Option{<:UniverseSets} = nothing)::UniverseSets
    return cross_sectional_factor_sets(cross_sectional_axis_pairs(pe.factors), rd, sets)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the Pairs whose factor axis a [`CrossSectionalFactorPrior`](@ref) produces: its estimated members, then its observed members.

The fit puts the observed factors after the estimated factors, so the axis declared before the fit puts them in the same place.

# Arguments

  - `factors`: Pairs of `factor name => Exposure Estimator`.

# Returns

  - `pr::Vector{<:Pair}`: The Pairs of the axis.

# Related

  - [`cross_sectional_factor_partition`](@ref)
  - [`cross_sectional_factor_axis`](@ref)
  - [`cross_sectional_factor_sets`](@ref)
"""
function cross_sectional_axis_pairs(factors::AbstractVector{<:Pair})
    (; est, obs) = cross_sectional_factor_partition(factors)
    return vcat(est, obs)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`CrossSectionalFactorPrior`](@ref) except `cache`.

The state a `cache` holds is the running detail of an incremental fit, not the configuration a reader looks the type up for. Set `set_show_nothing_fields!(:CrossSectionalFactorPrior, true)` to render it.

# Arguments

  - `::CrossSectionalFactorPrior`: Prior estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, every field but `cache`.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(::CrossSectionalFactorPrior)
    return (:factors, :neutralise, :families, :unseen, :cre, :wa, :pe, :ve, :ce, :scomp,
            :min_core, :f_mp, :mp, :srep, :bp, :mcap, :bw, :lag, :min_assets, :rfe, :lambda,
            :c, :ofit, :leverage_one_mask, :variance_leverage_one_mask, :residual_fill,
            :ufmask, :lx, :mtx_sqrt, :ex, :choice, :carry, :x_src)
end
function factor_residual_config(::CrossSectionalFactorPrior)
    # The declaration names a variance estimator that a consumer re-runs on the
    # reconstruction error to rebuild the residual block and subtract it (see
    # [`factor_residual_config`](@ref)). This estimator's block is not that quantity: it is
    # the last row of an idiosyncratic variance history, and with a covariance estimator in `ce`
    # it is a full matrix. The block it added is on the result, at `rr.esigma`, so a consumer reads
    # it there rather than rebuilding it. An explicit `nothing` would say that no block was
    # added, which is false, so the method refuses instead.
    return throw(ArgumentError("a Cross-Sectional Factor Prior states no residual declaration. The block it adds is the idiosyncratic covariance it measured, which the result carries at `rr.esigma`; it is not `var(ve, X - posterior_X)`, so a consumer that rebuilds the block from a variance estimator would subtract a different matrix."))
end

export CrossSectionalFactorPrior
public AbstractSpannedShrinkageCalibrationAlgorithm,
       AbstractOrthogonalForecastScaleCalibrationAlgorithm, reads_forecast_history
