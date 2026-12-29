"""
    return_forecast(rfe::AbstractReturnForecastEstimator, rd::ReturnsResult,
                    csfm::CrossSectionalFactorModel,
                    cre::Option{<:AbstractCrossSectionalRegressionEstimator} = nothing) -> AbstractReturnForecastResult

Compute the Return Forecast of the returns data `rd` and a fitted factor-model block.

This is the verb every Return Forecast Estimator answers. The block carries the exposure history, the idiosyncratic variance history and the factor axis the members read, so a caller fits a forecast on a stored prior result without refitting the prior.

Every member follows two conventions. The value at an observation uses information up to and including that observation. And `mu` is in return units, whatever the Forecast Unit that the member scores in.

Every member takes the last argument `cre`, the regression that the Orthogonal Forecast Fit of a [`CrossSectionalFactorPrior`](@ref) gives it, as [`orthogonal_forecast_regression`](@ref) answers. A member that reads no regression takes `nothing` alone, so a regression given to it raises a `MethodError`. [`TargetReturnForecast`](@ref) reads it to fit `κ⊥`.

# Arguments

  - `rfe`: Return Forecast Estimator.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block.
  - `cre`: The Cross-Sectional Regression Estimator that the member reads, or `nothing`.

# Returns

  - `rf::AbstractReturnForecastResult`: The member's own Result.

# Related

  - [`AbstractReturnForecastEstimator`](@ref)
  - [`AbstractReturnForecastResult`](@ref)
  - [`CustomValueReturnForecast`](@ref)
  - [`FixedWeightedReturnForecast`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function return_forecast end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Forecast Unit tags.

A Forecast Unit says what the Descriptors of a fitted member forecast, before the member converts the answer to return units. The unit is a tag rather than a flag, so the conversion is a method and no member writes a branch over it.

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`IdiosyncraticReturnUnit`](@ref)
  - [`IdiosyncraticSharpeUnit`](@ref)
  - [`forecast_return_units`](@ref)
"""
abstract type AbstractForecastUnit <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

The Descriptors forecast the idiosyncratic return itself.

This is the default unit. The forecast is already in return units, so [`forecast_return_units`](@ref) returns it unchanged and the member reads no idiosyncratic variance.

# Related

  - [`AbstractForecastUnit`](@ref)
  - [`IdiosyncraticSharpeUnit`](@ref)
  - [`forecast_return_units`](@ref)
  - [`FixedWeightedReturnForecast`](@ref)
"""
struct IdiosyncraticReturnUnit <: AbstractForecastUnit end
"""
$(DocStringExtensions.TYPEDEF)

The Descriptors forecast the idiosyncratic return divided by the idiosyncratic volatility.

The forecast is a Sharpe ratio, so [`forecast_return_units`](@ref) multiplies it by the idiosyncratic volatility of the same observation. The block must then carry its idiosyncratic variance history in `vs`.

# Related

  - [`AbstractForecastUnit`](@ref)
  - [`IdiosyncraticReturnUnit`](@ref)
  - [`forecast_return_units`](@ref)
  - [`FixedWeightedReturnForecast`](@ref)
"""
struct IdiosyncraticSharpeUnit <: AbstractForecastUnit end
"""
    forecast_return_units(unit::IdiosyncraticReturnUnit, F::MatNum,
                          vs::Option{<:MatNum}) -> MatNum
    forecast_return_units(unit::IdiosyncraticSharpeUnit, F::MatNum, vs::Nothing) -> MatNum
    forecast_return_units(unit::IdiosyncraticSharpeUnit, F::MatNum, vs::MatNum) -> MatNum
    forecast_return_units(unit::AbstractForecastUnit, Fs::VecMatNum,
                          vs::Option{<:MatNum}) -> VecMatNum

Convert a Return Forecast history from its Forecast Unit to return units.

# Mathematical definition

```math
\\begin{align}
\\alpha_{ti} &= g_{ti} \\, f_{ti}\\,.
\\end{align}
```

Where:

  - $(math_dict[:alpha_ti_fc])
  - ``f_{ti}``: Return Forecast of asset ``i`` at observation ``t`` in the Forecast Unit.
  - $(math_dict[:g_ti_unit])
  - $(math_dict[:v_ti_idio])

A `NaN` variance gives a `NaN` forecast.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`IdiosyncraticReturnUnit`](@ref): return `F` unchanged. The method does not read `vs`.
 2. [`IdiosyncraticSharpeUnit`](@ref) with no `vs`: refuse the call, because the conversion needs the idiosyncratic volatility.
 3. [`IdiosyncraticSharpeUnit`](@ref) with a `vs`: check the size of `vs`, and multiply every cell of `F` by its unit factor. A negative variance raises a `DomainError` from `sqrt`.
 4. A vector of histories, one for each test path of a calibration: convert each history by the method of `unit`.

# Arguments

  - `unit`: The Forecast Unit the member scores in.
  - `F`: The Return Forecast history in that unit, `observations × assets`.
  - `Fs`: Several such histories.
  - `vs`: Idiosyncratic variance history, `observations × assets`, or `nothing`.

# Validation

  - `vs` is given when the unit is [`IdiosyncraticSharpeUnit`](@ref). Raises an [`IsNothingError`](@ref).
  - `size(vs) == size(F)`. Raises a `DimensionMismatch`.

# Returns

  - `F::MatNum`: The Return Forecast history in return units, or a vector of them for `Fs`.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_return_units(IdiosyncraticSharpeUnit(), [1.0 2.0], [0.04 0.25])
1×2 Matrix{Float64}:
 0.2  1.0
```

# Related

  - [`AbstractForecastUnit`](@ref)
  - [`IdiosyncraticReturnUnit`](@ref)
  - [`IdiosyncraticSharpeUnit`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function forecast_return_units(::IdiosyncraticReturnUnit, F::MatNum,
                               ::Option{<:MatNum})::MatNum
    return F
end
function forecast_return_units(::IdiosyncraticSharpeUnit, ::MatNum, ::Nothing)::MatNum
    return throw(IsNothingError("a Sharpe unit forecast is converted to return units with the idiosyncratic volatility, and the factor model block carries no vs. Fit the block with an idiosyncratic variance history, or score in return units with IdiosyncraticReturnUnit()"))
end
function forecast_return_units(::IdiosyncraticSharpeUnit, F::MatNum, vs::MatNum)::MatNum
    @argcheck(size(vs) == size(F),
              DimensionMismatch("vs ($(size(vs, 1))×$(size(vs, 2))) must match the Return Forecast history ($(size(F, 1))×$(size(F, 2)))"))
    return F .* sqrt.(vs)
end
function forecast_return_units(unit::AbstractForecastUnit, Fs::VecMatNum,
                               vs::Option{<:MatNum})::VecMatNum
    return map(F -> forecast_return_units(unit, F, vs), Fs)
end
"""
    return_forecast_weights(rd::ReturnsResult) -> MatNum

Return the cross-sectional weights that the transforms of a Return Forecast use.

The weights are the estimation mask of the Asset Panel read as numbers, so an asset that does not enter the cross-sectional estimate of an observation carries no weight there. The Return Forecast family uses this weighting and no other. A Descriptor score is standardised over the estimation universe, not over the benchmark, so no member has a benchmark weight field.

# Arguments

  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`, or returns in `rd.X`, which give the mask-only panel of [`returns_with_universe`](@ref).

# Validation

  - The rules of [`descriptor_asset_panel`](@ref).
  - The Asset Panel is time-varying, so it carries an estimation mask. Raises an [`IsNothingError`](@ref).

# Returns

  - `w::MatNum`: The cross-sectional weights, `observations × assets`, one where the asset enters the estimate and zero where it does not, in the number type of `rd.X`.

# Related

  - [`DescriptorScores`](@ref)
  - [`descriptor_scores`](@ref)
  - [`AssetPanel`](@ref)
  - [`cross_sectional_transform`](@ref)
"""
function return_forecast_weights(rd::ReturnsResult)::MatNum
    pnl = descriptor_asset_panel(rd)
    emsk = pnl.emsk
    @argcheck(!isnothing(emsk),
              IsNothingError("a Return Forecast scores its Descriptors over the estimation universe of each observation, and this Asset Panel is static, so it carries no estimation mask"))
    # The mask is read in the number type of the returns it weighs, so `Float32` returns
    # data is not widened by its own weights.
    T = real(eltype(rd.X))
    return T.(emsk)
end
"""
    return_forecast_history_rows(A::Nothing) -> Nothing
    return_forecast_history_rows(A::MatNum) -> Integer
    return_forecast_history_rows(A::Arr3Num) -> Integer

Return the observation count of one history of a factor-model block, or `nothing`.

A per-asset history lays its observations on its first axis, as the returns do, and an exposure history lays them on its last axis. The method that Julia selects reads the axis of the rank. An absent history gives `nothing`. So [`return_forecast_block_observations`](@ref) reads the first history that the block carries with no `isnothing` test of its own.

# Arguments

  - `A`: One history of the block, or `nothing`.

# Returns

  - `T::Option{<:Integer}`: The observation count, or `nothing` when the block carries no such history.

# Related

  - [`return_forecast_block_observations`](@ref)
  - [`return_forecast_rows`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function return_forecast_history_rows(::Nothing)::Nothing
    return nothing
end
function return_forecast_history_rows(A::MatNum)::Integer
    return size(A, 1)
end
function return_forecast_history_rows(A::Arr3Num)::Integer
    return size(A, 3)
end
"""
    return_forecast_block_observations(csfm::CrossSectionalFactorModel) -> Option{<:Integer}

Return the observation count of the histories of a factor-model block, or `nothing`.

The constructor of [`CrossSectionalFactorModel`](@ref) pins the three per-asset histories `rw`, `vs` and `bw` to one observation axis, so the first of them that the block carries states the count. A block that carries none of them falls back to the exposure history. A block that carries no history at all states no window, and the answer is `nothing`.

# Arguments

  - `csfm`: The fitted factor-model block.

# Returns

  - `Tb::Option{<:Integer}`: The observation count of the block, or `nothing`.

# Related

  - [`return_forecast_rows`](@ref)
  - [`return_forecast_history_rows`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function return_forecast_block_observations(csfm::CrossSectionalFactorModel)::Option{<:Integer}
    Tb = return_forecast_history_rows(csfm.rw)
    Tb = isnothing(Tb) ? return_forecast_history_rows(csfm.vs) : Tb
    Tb = isnothing(Tb) ? return_forecast_history_rows(csfm.bw) : Tb
    return isnothing(Tb) ? return_forecast_history_rows(csfm.Ms) : Tb
end
"""
    return_forecast_rows(rd::ReturnsResult, csfm::CrossSectionalFactorModel) -> AbstractUnitRange
    return_forecast_rows(Tc::Integer, csfm::CrossSectionalFactorModel) -> AbstractUnitRange

Return the rows of the returns data the histories of a factor-model block live on.

A [`CrossSectionalFactorPrior`](@ref) drops the leading observations that its Descriptors warm up over, and fits on the observations that remain. So the block is always a suffix of the returns data. The function finds the suffix by size, not by a stored offset. A stored offset must survive every view of the block, and the size arithmetic holds on every view.

A Return Forecast Estimator scores its own Descriptors over all the returns data, so they warm up on every observation of the panel. Each member then cuts the scores to these rows. Returns data of the same length as the block gives the whole range. A caller who hands in returns data that is already narrowed gets this answer.

# Mathematical definition

```math
\\begin{align}
\\mathcal{R} &= \\left\\{T_{c} - T_{b} + 1, \\dots, T_{c}\\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{R}``: The rows of the returns data that the block lives on.
  - ``T_{c}``: Number of observations of the returns data.
  - ``T_{b}``: Number of observations of the block. A block that carries no history states no window, and then ``T_{b} = T_{c}``.

# Arguments

  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`, or returns in `rd.X`, which give the mask-only panel of [`returns_with_universe`](@ref).
  - `Tc`: Number of observations of the returns data, in place of `rd`. [`return_forecast_step`](@ref) reads it off the scores it gets.
  - `csfm`: The fitted factor-model block.

# Validation

  - The rules of [`descriptor_asset_panel`](@ref).
  - The returns data is at least as long as the block. Raises a `DimensionMismatch`.

# Returns

  - `rows::AbstractUnitRange`: The rows of the returns data the block lives on.

# Related

  - [`return_forecast_block_observations`](@ref)
  - [`return_forecast_cut`](@ref)
  - [`return_forecast_pad`](@ref)
  - [`descriptor_scores`](@ref)
"""
function return_forecast_rows(rd::ReturnsResult,
                              csfm::CrossSectionalFactorModel)::AbstractUnitRange
    return return_forecast_rows(size(descriptor_asset_panel(rd).amsk, 1), csfm)
end
function return_forecast_rows(Tc::Integer,
                              csfm::CrossSectionalFactorModel)::AbstractUnitRange
    Tb = return_forecast_block_observations(csfm)
    if isnothing(Tb)
        return 1:Tc
    end
    @argcheck(Tb <= Tc,
              DimensionMismatch("the factor model block is fitted on a suffix of the returns data, so the returns data ($Tc observations) cannot be shorter than the block ($Tb observations). Hand in the returns data that the prior was fitted on."))
    return (Tc - Tb + 1):Tc
end
"""
    return_forecast_cut(A::Nothing, rows::AbstractUnitRange) -> Nothing
    return_forecast_cut(A::MatNum, rows::AbstractUnitRange) -> MatNum
    return_forecast_cut(A::Arr3Num, rows::AbstractUnitRange) -> Arr3Num
    return_forecast_cut(A::PanelScores, rows::AbstractUnitRange) -> PanelScores

Cut a history that lives on the observation axis of the returns data down to the block's rows.

The Return Forecast family computes its Descriptor scores over all the returns data and answers on the block's rows. So this verb cuts each whole-axis history that the family carries beside the scores, once. The cut is a copy and not a view, because a view of an array whose element type is open names no numeric array. A [`PanelScores`](@ref) is cut field by field.

# Arguments

  - `A`: A history on the observation axis of the returns data, a [`PanelScores`](@ref), or `nothing`.
  - `rows`: The rows of the returns data the block lives on.

# Returns

  - `A`: The same history on the block's rows, or `nothing`.

# Related

  - [`return_forecast_rows`](@ref)
  - [`return_forecast_pad`](@ref)
  - [`descriptor_scores`](@ref)
"""
function return_forecast_cut(::Nothing, ::AbstractUnitRange)::Nothing
    return nothing
end
function return_forecast_cut(A::MatNum, rows::AbstractUnitRange)::MatNum
    return A[rows, :]
end
function return_forecast_cut(A::Arr3Num, rows::AbstractUnitRange)::Arr3Num
    return A[:, :, rows]
end
"""
    return_forecast_pad(A::Nothing, rows::AbstractUnitRange, T::Integer) -> Nothing
    return_forecast_pad(A::MatNum, rows::AbstractUnitRange, T::Integer) -> MatNum

Place a history of a factor-model block into the rows of the returns data it was fitted on.

The rows before the block carry no information of the factor model, so they are `NaN`. A member that fits over all the returns data reads them as it reads any missing cell. Where the history that a pair needs is not finite, the pair drops out of the fit.

# Arguments

  - `A`: A history on the block's observation axis, or `nothing`.
  - `rows`: The rows of the returns data the block lives on.
  - `T`: Number of observations of the returns data.

# Validation

  - The element type of `A` holds `NaN`. A `Rational` element type raises an `ArgumentError`.

# Returns

  - `A`: The same history on the axis of the returns data, `NaN` before the block, or `nothing`. Its element type is the element type of `A`.

# Related

  - [`return_forecast_rows`](@ref)
  - [`return_forecast_cut`](@ref)
  - [`TargetReturnForecast`](@ref)
"""
function return_forecast_pad(::Nothing, ::AbstractUnitRange, ::Integer)::Nothing
    return nothing
end
function return_forecast_pad(A::MatNum, rows::AbstractUnitRange, T::Integer)::MatNum
    Tf = real(eltype(A))
    @argcheck(!(Tf <: Rational),
              ArgumentError("a factor model history is NaN on the observations before the block, and its element type $Tf cannot hold NaN. Convert the history to a floating-point type."))
    B = fill(Tf(NaN), T, size(A, 2))
    B[rows, :] = A
    return B
end
"""
    forecast_unit_target(unit::IdiosyncraticReturnUnit, y::MatNum,
                         vs::Option{<:MatNum}) -> MatNum
    forecast_unit_target(unit::IdiosyncraticSharpeUnit, y::MatNum, vs::MatNum) -> MatNum

Convert a forward idiosyncratic return into the Forecast Unit a fitted member scores in.

This is the inverse of [`forecast_return_units`](@ref). A fitted member regresses its Descriptor scores on a target, and the target must be in the unit of the scores. So the two conversions are one pair of methods on the tag.

# Mathematical definition

```math
\\begin{align}
\\tilde{y}_{ti} &= \\frac{y_{ti}}{g_{ti}}\\,.
\\end{align}
```

Where:

  - ``\\tilde{y}_{ti}``: Target of asset ``i`` at observation ``t`` in the Forecast Unit.
  - $(math_dict[:y_ti_fwd])
  - $(math_dict[:g_ti_unit])
  - $(math_dict[:v_ti_idio])

A zero variance gives an infinite target. That target is not finite, so the pair drops out of the fit.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`IdiosyncraticReturnUnit`](@ref): return `y` unchanged. The method does not read `vs`.
 2. [`IdiosyncraticSharpeUnit`](@ref): check the size of `vs`, and divide every cell of `y` by its unit factor.

# Arguments

  - `unit`: The Forecast Unit the member scores in.
  - `y`: Forward idiosyncratic returns, `observations × assets`.
  - `vs`: Idiosyncratic variance history, `observations × assets`.

# Validation

  - `size(vs) == size(y)` when the unit is [`IdiosyncraticSharpeUnit`](@ref). Raises a `DimensionMismatch`.

# Returns

  - `y::MatNum`: The target in the Forecast Unit.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_unit_target(IdiosyncraticSharpeUnit(), [0.2 1.0], [0.04 0.25])
1×2 Matrix{Float64}:
 1.0  2.0
```

# Related

  - [`AbstractForecastUnit`](@ref)
  - [`forecast_return_units`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function forecast_unit_target(::IdiosyncraticReturnUnit, y::MatNum,
                              ::Option{<:MatNum})::MatNum
    return y
end
function forecast_unit_target(::IdiosyncraticSharpeUnit, y::MatNum, vs::MatNum)::MatNum
    @argcheck(size(vs) == size(y),
              DimensionMismatch("vs ($(size(vs, 1))×$(size(vs, 2))) must match the forward target ($(size(y, 1))×$(size(y, 2)))"))
    return y ./ sqrt.(vs)
end
"""
    forecast_idiosyncratic_returns(csfm::CrossSectionalFactorModel) -> MatNum

Return the idiosyncratic return history a fitted Return Forecast builds its target from.

The history lives on the cross-sectional fit the block nests, which is optional, so this is the one place that states the refusal.

A pair whose leverage is one, which the `h1` field of the fit marks, reads `NaN` through [`leverage_one_nan`](@ref). Its residual is zero by construction, so it is not an observation of the idiosyncratic return, and a forward target that reads it skips it. The block does not change.

The fit marks active pairs alone. The block of an online step takes its mask from [`leverage_one_variance_mask`](@ref), which also marks a variance that an inactive asset keeps from a Leverage-One Pair. The residual of such a pair can be a true one, as the return of the day of a delisting is. The function therefore reads the marks at the active pairs of `amr` alone. An online step then reads the targets of the batch fit.

# Algorithm

 1. Refuse a block with no cross-sectional fit.
 2. When the mask marks a pair and the block holds the active mask `amr`, keep the marks at the active pairs. Take the mask as it is otherwise.
 3. Write `NaN` at every pair that the mask of step 2 marks, with [`leverage_one_nan`](@ref).

# Arguments

  - `csfm`: The fitted factor-model block.

# Validation

  - `csfm.csr` is given. Raises an [`IsNothingError`](@ref).

# Returns

  - `eps::MatNum`: Idiosyncratic returns, `observations × assets`, `NaN` at an active pair that `h1` marks.

# Related

  - [`CrossSectionalFactorModel`](@ref)
  - [`CrossSectionalRegression`](@ref)
  - [`leverage_one_nan`](@ref)
  - [`leverage_one_variance_mask`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function forecast_idiosyncratic_returns(csfm::CrossSectionalFactorModel)::MatNum
    csr = csfm.csr
    @argcheck(!isnothing(csr),
              IsNothingError("a fitted Return Forecast regresses its Descriptor scores on the forward idiosyncratic return, and the factor model block carries no cross-sectional fit in csr"))
    h1 = csr.h1
    am = csfm.amr
    m = isnothing(h1) || isnothing(am) || !any(h1) ? h1 : h1 .& am
    return leverage_one_nan(m, csr.eps)
end
"""
    forecast_idiosyncratic_variances(csfm::CrossSectionalFactorModel) -> MatNum

Return the idiosyncratic variance history a fitted Return Forecast weighs its fit by.

A fitted member reads the variances whatever its Forecast Unit. In the return unit they are the regression weights, and in the Sharpe unit they scale the target and the fit. The forecast of the latest row reads `csfm.vs` itself, so it does not pass through this function.

A pair whose leverage is one, which the `h1` field of the cross-sectional fit marks, reads `NaN` through [`leverage_one_variances`](@ref), so the fit leaves it out. The variance of a marked pair reads residuals that are zero by construction, so it states nothing about the asset. The variance that an active asset with no return keeps from such a pair reads `NaN` too. The test reads the mask first, because a rounding of zero passes a test of the value. The block does not change.

This holds for a block whose `variance_leverage_one_mask` is [`UnmaskedLeverageOne`](@ref), the default. Under [`MaskedLeverageOne`](@ref) each finite variance rests on true residuals, and the function keeps it.

The function refuses a finite variance that is not strictly positive at every other pair. Such a variance is a weight of infinity in the return unit and a division by zero in the Sharpe unit, so it is a data error.

# Arguments

  - `csfm`: The fitted factor-model block.

# Validation

  - `csfm.vs` is given. Raises an [`IsNothingError`](@ref).
  - Every finite entry of `csfm.vs` that [`leverage_one_variances`](@ref) keeps is strictly positive. Raises a `DomainError`.
  - The rules of [`leverage_one_variances`](@ref).

# Returns

  - `vs::MatNum`: Idiosyncratic variances, `observations × assets`, `NaN` where the variance states nothing, as [`leverage_one_variances`](@ref) answers.

# Related

  - [`CrossSectionalFactorModel`](@ref)
  - [`leverage_one_variances`](@ref)
  - [`forecast_unit_target`](@ref)
  - [`forecast_return_units`](@ref)
"""
function forecast_idiosyncratic_variances(csfm::CrossSectionalFactorModel)::MatNum
    @argcheck(!isnothing(csfm.vs),
              IsNothingError("a fitted Return Forecast weighs its fit by the idiosyncratic variance, and the factor model block carries no variance history in vs"))
    vs = leverage_one_variances(csfm.variance_leverage_one_mask, csfm.csr, csfm.vs,
                                csfm.amr)
    for idx in CartesianIndices(vs)
        v = vs[idx]
        @argcheck(!isfinite(v) || v > zero(v),
                  DomainError(v,
                              "every finite idiosyncratic variance of a pair whose leverage is not one weighs a fit, so it must be strictly positive, got vs[$(idx[1]), $(idx[2])] = $v"))
    end
    return vs
end
"""
    forward_mean_returns(X::MatNum, horizon::Integer, lag::Integer) -> Matrix{<:Real}

Return the forward mean of a return history, one target per observation and asset.

The target of observation `t` is the mean of the returns over the observations `t + lag` to `t + lag + horizon - 1`. The fitted members of the Return Forecast family regress on this target, so a member states a `horizon` and a `lag` and not a single offset.

The mean skips a cell that is not finite, so a window with one missing return still gives a target.

# Mathematical definition

```math
\\begin{align}
y_{ti} &= \\begin{cases}
\\dfrac{1}{\\lvert \\mathcal{W}_{ti} \\rvert} \\displaystyle\\sum_{s \\in \\mathcal{W}_{ti}} x_{si} & \\text{if } t + \\ell + h - 1 \\leq T \\text{ and } \\mathcal{W}_{ti} \\neq \\emptyset\\,, \\\\
\\mathrm{NaN} & \\text{otherwise}\\,,
\\end{cases} \\\\
\\mathcal{W}_{ti} &= \\left\\{s \\in \\left\\{t + \\ell, \\dots, t + \\ell + h - 1\\right\\} : x_{si} \\in \\mathbb{R}\\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:y_ti_fwd])
  - ``x_{si}``: Return of asset ``i`` at observation ``s``.
  - ``\\ell``: The lag.
  - ``h``: The horizon.
  - ``\\mathcal{W}_{ti}``: The observations of the forward window of asset ``i`` at observation ``t`` that carry a finite return.
  - $(math_dict[:T])

So the last ``\\ell + h - 1`` observations are `NaN`.

# Arguments

  - `X`: Return history, `observations × assets`.
  - $(arg_dict[:rf_horizon])
  - $(arg_dict[:rf_lag])

# Validation

  - The element type of `X` holds `NaN`. A `Rational` element type raises an `ArgumentError`.

# Returns

  - `Y::Matrix{<:Real}`: Forward mean returns, `observations × assets`. Its element type is the element type of `X`.

# Examples

```jldoctest
julia> PortfolioOptimisers.forward_mean_returns([1.0; 2.0; NaN; 4.0; 5.0;;], 2, 1)
5×1 Matrix{Float64}:
   2.0
   4.0
   4.5
 NaN
 NaN
```

# Related

  - [`forecast_idiosyncratic_returns`](@ref)
  - [`forecast_unit_target`](@ref)
  - [`return_forecast`](@ref)
"""
function forward_mean_returns(X::MatNum, horizon::Integer, lag::Integer)::Matrix{<:Real}
    Tf = real(eltype(X))
    @argcheck(!(Tf <: Rational),
              ArgumentError("a forward mean is NaN where its window holds no finite return and on the last lag + horizon - 1 observations, and the element type $Tf cannot hold NaN. Convert the returns to a floating-point type."))
    T = size(X, 1)
    Y = fill(Tf(NaN), T, size(X, 2))
    gap = lag + horizon - 1
    for i in axes(X, 2), t in 1:(T - gap)
        s = zero(Tf)
        n = 0
        for k in (t + lag):(t + gap)
            x = X[k, i]
            if isfinite(x)
                s += x
                n += 1
            end
        end
        if n > 0
            Y[t, i] = s / n
        end
    end
    return Y
end
"""
    fits_idiosyncratic_target(rfe) -> Bool
    fits_idiosyncratic_target(rfe::ExpWeightedReturnForecast) -> Bool
    fits_idiosyncratic_target(rfe::TargetReturnForecast) -> Bool

Answer whether a Return Forecast Estimator fits its forecast on the forward idiosyncratic return.

Such a member regresses the forward idiosyncratic return of the block on its scores. The cross-sectional fit of the block makes that return orthogonal to the Factor Exposures under its regression weights. By the Frisch–Waugh theorem, the only slope that the member can estimate is the slope on the part of its scores that the exposures do not span. Its slope on the whole score is attenuated by the share of the variance of that part, so the part of its forecast that the exposures do not span is under-scaled, and the part that they span has no evidence from the fit. [`ScoreNeutralisation`](@ref), the default Orthogonal Forecast Fit of a [`CrossSectionalFactorPrior`](@ref), neutralises the scores of a member that answers `true`.

The fallback answers `false`, so the prior keeps the forecast of a member whose weights and scale the caller states, such as [`FixedWeightedReturnForecast`](@ref) and [`CustomValueReturnForecast`](@ref): a spanned part can be the view of a factor that the caller intends. [`TargetReturnForecast`](@ref) and [`ExpWeightedReturnForecast`](@ref) answer `true`. A caller's own fitted member opts in with a method that answers `true`, and it must then hold its [`DescriptorScores`](@ref) in a field named `scores`.

# Arguments

  - `rfe`: Return Forecast Estimator.

# Returns

  - `flag::Bool`: Whether the member fits its forecast on the forward idiosyncratic return.

# Examples

```jldoctest
julia> PortfolioOptimisers.fits_idiosyncratic_target(CustomValueReturnForecast(; mu = [0.1]))
false
```

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`ScoreNeutralisation`](@ref)
  - [`calibrates_orthogonal_part`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function fits_idiosyncratic_target(::Any)::Bool
    return false
end
"""
    calibrates_orthogonal_part(rfe) -> Bool
    calibrates_orthogonal_part(rfe::TargetReturnForecast) -> Bool

Answer whether a Return Forecast Estimator can fit its calibration slope on the orthogonal part of its prediction.

[`OrthogonalPartCalibration`](@ref) asks the member for that slope, `κ⊥`, beside the slope `κ` of its whole prediction. Only a member whose forecast is a calibrated prediction has a slope to fit, so the fallback answers `false`, and the constructor of [`CrossSectionalFactorPrior`](@ref) refuses the rule with such a member. [`TargetReturnForecast`](@ref) answers its own `calibrate`. A caller's own member that answers `true` must state the four-argument method of [`return_forecast`](@ref), whose Result carries `κ` in `calib` and `κ⊥` in `ocalib`.

# Arguments

  - `rfe`: Return Forecast Estimator, or `nothing`.

# Returns

  - `flag::Bool`: Whether the member can fit `κ⊥`.

# Examples

```jldoctest
julia> PortfolioOptimisers.calibrates_orthogonal_part(nothing)
false
```

# Related

  - [`OrthogonalPartCalibration`](@ref)
  - [`fits_idiosyncratic_target`](@ref)
  - [`TargetReturnForecast`](@ref)
"""
function calibrates_orthogonal_part(::Any)::Bool
    return false
end
"""
    folds_forecast_rows(rfe) -> Bool
    folds_forecast_rows(rfe::FixedWeightedReturnForecast) -> Bool
    folds_forecast_rows(rfe::ExpWeightedReturnForecast) -> Bool

Answer whether a Return Forecast Estimator computes the rows of its history one observation at a time.

The carry fold of a [`CrossSectionalFactorPrior`](@ref) asks the member. A member that answers `true` computes the rows of its new observations from a fold state and from the scores of its [`DescriptorScores`](@ref) and the block on those observations and on the [`forecast_target_gap`](@ref) observations before them. So the carry keeps the scores of every fitted observation, the rows of the history and the fold state, and keeps only the panel rows that a new observation reads. The fallback answers `false`, and the carry then keeps every panel row and fits the member again at each call with no data. [`FixedWeightedReturnForecast`](@ref) and [`ExpWeightedReturnForecast`](@ref) answer `true`.

A member that answers `true` holds its [`DescriptorScores`](@ref) in a field named `scores`, and states [`return_forecast_step`](@ref) and [`return_forecast_result`](@ref).

# Arguments

  - `rfe`: Return Forecast Estimator, or `nothing`.

# Returns

  - `flag::Bool`: Whether the member computes its history one observation at a time.

# Examples

```jldoctest
julia> PortfolioOptimisers.folds_forecast_rows(CustomValueReturnForecast(; mu = [0.1]))
false
```

# Related

  - [`return_forecast_step`](@ref)
  - [`return_forecast_result`](@ref)
  - [`forecast_target_gap`](@ref)
  - [`CrossSectionalCarryState`](@ref)
"""
function folds_forecast_rows(::Any)::Bool
    return false
end
"""
    forecast_target_gap(rfe) -> Integer
    forecast_target_gap(rfe::ExpWeightedReturnForecast) -> Integer

Return the number of observations that a target of a Return Forecast Estimator takes to mature.

A fitted member regresses the scores of an observation on the forward mean return that [`forward_mean_returns`](@ref) takes over the observations `lag` to `lag + horizon - 1` after it. So the target of an observation matures `lag + horizon - 1` observations later. A step of the carry fold of a [`CrossSectionalFactorPrior`](@ref) gives a member that folds, as [`folds_forecast_rows`](@ref) answers, its new observations and this number of observations before them, because the targets of those observations mature at the step. The fallback answers `0`, for a member whose row reads its own observation alone. [`ExpWeightedReturnForecast`](@ref) answers `lag + horizon - 1`.

# Arguments

  - `rfe`: Return Forecast Estimator.

# Returns

  - `gap::Integer`: The number of observations that a target takes to mature.

# Examples

```jldoctest
julia> ds = DescriptorScores(; descriptors = [Passthrough(; field = "a")]);

julia> PortfolioOptimisers.forecast_target_gap(ExpWeightedReturnForecast(; scores = ds,
                                                                         horizon = 3, lag = 2))
4

julia> PortfolioOptimisers.forecast_target_gap(FixedWeightedReturnForecast(; scores = ds,
                                                                           scale = 1.0))
0
```

# Related

  - [`folds_forecast_rows`](@ref)
  - [`return_forecast_step`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function forecast_target_gap(::Any)::Integer
    return 0
end
"""
    estimated_factor_columns(csfm::CrossSectionalFactorModel) -> AbstractUnitRange

Return the columns of the raw factor axis of a block that hold the estimated factors.

The observed factors are the trailing columns of the raw axis, one per column of `csfm.fx`, and the fit does not estimate them. The idiosyncratic return of the fit is therefore orthogonal to the exposures of the estimated factors alone, and the split of a Return Forecast reads those columns alone.

# Arguments

  - `csfm`: The fitted factor-model block.

# Returns

  - `idx::AbstractUnitRange`: The columns of the estimated factors on the raw factor axis.

# Related

  - [`CrossSectionalFactorModel`](@ref)
  - [`ScoreNeutralisation`](@ref)
  - [`OrthogonalPartCalibration`](@ref)
"""
function estimated_factor_columns(csfm::CrossSectionalFactorModel)::AbstractUnitRange
    fx = csfm.fx
    return 1:(size(csfm.M, 2) - (isnothing(fx) ? 0 : size(fx, 2)))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Orthogonal Forecast Fit rules of a [`CrossSectionalFactorPrior`](@ref).

The prior splits its Return Forecast into the part `L g` that the latest Factor Exposures span and the orthogonal part `α⊥`. A fitted member, one that answers `true` to [`fits_idiosyncratic_target`](@ref), regresses the forward idiosyncratic return, which is orthogonal to the exposures. So the scale of its whole forecast is the scale of `α⊥` attenuated by `var(α⊥) / var(α)`, and its `g` has no evidence from the fit. A rule of this family states how the prior makes `α⊥` carry the scale of the fit. The prior applies it inside [`cross_sectional_return_forecast`](@ref), so the batch fit, the Return Forecast history, the online refit and the carry fold all read it.

The Orthogonal Forecast Fit is not the Orthogonal Forecast Scale `c`. The fit repairs the scale that the member fits, before the split is scaled, and `c` then multiplies the repaired part.

# Interfaces

In order to implement a new Orthogonal Forecast Fit which will work seamlessly with the library, subtype `AbstractOrthogonalForecastFit`. A rule is a marker for dispatch, and it holds no data. The prior holds it in its `ofit` field. The prior dispatches on it at three steps, and the batch fit and the carry fold read the same three. Each step has a method for this abstract type that leaves the forecast as it stands, so a new rule adds a method only for the step that it changes. A rule that changes the fit of the member returns its own Return Forecast Estimator from the first step.

## The member that the prior fits

  - `orthogonal_forecast_member(ofit::MyRule, rfe, csfm::CrossSectionalFactorModel)`: Returns the Return Forecast Estimator that the prior fits under the rule.

### Arguments

  - `ofit`: The rule.
  - `rfe`: The Return Forecast Estimator of the prior.
  - `csfm`: The factor-model block, whose names and observed factors state the estimated factors.

### Returns

  - `rfe`: The member that the prior fits.

## The regression that the member reads

  - `orthogonal_forecast_regression(ofit::MyRule, cre::AbstractCrossSectionalRegressionEstimator) -> Option{<:AbstractCrossSectionalRegressionEstimator}`: Returns the regression that the member reads, or `nothing`.

The batch fit gives the answer to the last argument of [`return_forecast`](@ref), and the carry fold gives it to the last argument of the step of a member that folds. So the two paths fit the member in the same way.

### Arguments

  - `ofit`: The rule.
  - `cre`: The Cross-Sectional Regression Estimator of the prior, which splits each row.

### Returns

  - `cre::Option{<:AbstractCrossSectionalRegressionEstimator}`: The regression that the member reads, or `nothing`.

## The scale of the orthogonal part

  - `orthogonal_forecast_rescale(ofit::MyRule, rf::AbstractReturnForecastResult, g::VecNum, ap::VecNum) -> ForecastSplitResult`: Scales the orthogonal part of the split of the Return Forecast.

### Arguments

  - `ofit`: The rule.
  - `rf`: The Result of the member.
  - `g`: The spanned coefficients of the split.
  - `ap`: The unscaled orthogonal part of the split.

### Returns

  - `res::ForecastSplitResult`: The spanned coefficients, and the orthogonal part that the Orthogonal Forecast Scale multiplies. The method builds it with the constructor of [`ForecastSplitResult`](@ref), which checks the two parts.

# Related

  - [`ForecastSplitResult`](@ref)
  - [`ScoreNeutralisation`](@ref)
  - [`OrthogonalPartCalibration`](@ref)
  - [`UnadjustedForecast`](@ref)
  - [`orthogonal_forecast_member`](@ref)
  - [`orthogonal_forecast_regression`](@ref)
  - [`orthogonal_forecast_rescale`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractOrthogonalForecastFit <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Neutralise the scores of a fitted member against every estimated factor of the block, before the fit.

This is the default Orthogonal Forecast Fit of a [`CrossSectionalFactorPrior`](@ref). When the member answers `true` to [`fits_idiosyncratic_target`](@ref), the prior adds the name of every estimated factor of the block to the Neutralisation names of its [`DescriptorScores`](@ref), and sets the weights of the Neutralisation to [`BlockRegressionWeights`](@ref). The score of each observation is then orthogonal to the exposures under the inner product of the cross-sectional fit, which is the one that the split reads. By the Frisch–Waugh theorem the member then fits the slope on the orthogonal part of its score, so `α⊥` carries the scale of the fit and `g` is about zero. The observed factors are not neutralised: the regression does not estimate them, so the idiosyncratic return is not orthogonal to their exposures, and the split leaves them out.

A member that answers `false` keeps its forecast. A neutralised score is `NaN` before the block, so under `whole_history = true` a [`TargetReturnForecast`](@ref) trains on no row before the block. Under a rule that does not neutralise it trains on the last `lag + horizon - 1` rows before the block, which are the rows whose forward window reaches into the block.

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`OrthogonalPartCalibration`](@ref)
  - [`UnadjustedForecast`](@ref)
  - [`BlockRegressionWeights`](@ref)
  - [`fits_idiosyncratic_target`](@ref)
"""
struct ScoreNeutralisation <: AbstractOrthogonalForecastFit end
"""
$(DocStringExtensions.TYPEDEF)

Fit the calibration slope of a [`TargetReturnForecast`](@ref) on the orthogonal part of its prediction too, and scale `α⊥` by it.

The prior asks the member for `κ⊥` through the four-argument method of [`return_forecast`](@ref). The calibration splits each row of the prediction that `κ` reads against the exposures of the estimated factors of that row, under the regression weights of that row and the Cross-Sectional Regression Estimator of the prior, and runs the regression of `κ` on the orthogonal parts. The member still publishes `α = κ p`. The prior keeps `g` from `α`, and scales `α⊥` by `κ⊥ / κ` before the Orthogonal Forecast Scale `c`. A ratio that is not finite, in the warm-up of either slope, gives the zero split of a forecast that is not finite.

The constructor of [`CrossSectionalFactorPrior`](@ref) refuses the rule with a member that answers `false` to [`calibrates_orthogonal_part`](@ref). The rule repairs `α⊥` alone and leaves the scores as they are, so only the member that asks for it pays for it.

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`ScoreNeutralisation`](@ref)
  - [`UnadjustedForecast`](@ref)
  - [`calibrates_orthogonal_part`](@ref)
  - [`TargetReturnForecastResult`](@ref)
"""
struct OrthogonalPartCalibration <: AbstractOrthogonalForecastFit end
"""
$(DocStringExtensions.TYPEDEF)

Read the Return Forecast as the member states it.

The prior splits the forecast of the member as it stands, so a fitted member keeps the under-scale of `α⊥`. This is the form of the oracle that the library is measured against. It stays one keyword away, and the parity cases of the prior state it.

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`ScoreNeutralisation`](@ref)
  - [`OrthogonalPartCalibration`](@ref)
"""
struct UnadjustedForecast <: AbstractOrthogonalForecastFit end
"""
    orthogonal_forecast_member(ofit::AbstractOrthogonalForecastFit, rfe,
                               csfm::CrossSectionalFactorModel)
    orthogonal_forecast_member(ofit::ScoreNeutralisation, rfe,
                               csfm::CrossSectionalFactorModel)

Return the Return Forecast Estimator that a [`CrossSectionalFactorPrior`](@ref) fits under its Orthogonal Forecast Fit.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`ScoreNeutralisation`](@ref): when `rfe` answers `true` to [`fits_idiosyncratic_target`](@ref), rebuild its `scores` with the Neutralisation names of the caller followed by the names of the estimated factors of `csfm`, and with [`BlockRegressionWeights`](@ref). A name that the caller also gave keeps its first place. Otherwise return `rfe`.
 2. Any other rule: return `rfe`.

# Arguments

  - `ofit`: The Orthogonal Forecast Fit of the prior.
  - `rfe`: Return Forecast Estimator.
  - `csfm`: The factor-model block, whose names and observed factors state the estimated factors.

# Returns

  - `rfe`: The member that the prior fits.

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`estimated_factor_columns`](@ref)
"""
function orthogonal_forecast_member(::AbstractOrthogonalForecastFit, rfe,
                                    ::CrossSectionalFactorModel)
    return rfe
end
function orthogonal_forecast_member(::ScoreNeutralisation, rfe,
                                    csfm::CrossSectionalFactorModel)
    if !fits_idiosyncratic_target(rfe)
        return rfe
    end
    ds = rfe.scores
    nms = unique(vcat(if isnothing(ds.neutralise)
                          String[]
                      else
                          neutralisation_names(ds.neutralise)
                      end, csfm.nf[estimated_factor_columns(csfm)]))
    return rebuild_with_slots(rfe,
                              (;
                               scores = rebuild_with_slots(ds,
                                                           (; neutralise = nms,
                                                            nw = BlockRegressionWeights()))))
end
"""
    orthogonal_forecast_regression(ofit::AbstractOrthogonalForecastFit,
                                   cre::AbstractCrossSectionalRegressionEstimator) -> Nothing
    orthogonal_forecast_regression(ofit::OrthogonalPartCalibration,
                                   cre::AbstractCrossSectionalRegressionEstimator) -> AbstractCrossSectionalRegressionEstimator

Return the regression that the member of a [`CrossSectionalFactorPrior`](@ref) reads under its Orthogonal Forecast Fit.

The batch fit calls `return_forecast(rfe, rd, csfm, orthogonal_forecast_regression(ofit, cre))`, and a step of the carry fold calls [`return_forecast_step`](@ref) with the same last argument. So the rule decides once, for both paths, whether the member fits `κ⊥`.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`OrthogonalPartCalibration`](@ref): return `cre`, so the Result of the member also carries `κ⊥` in `ocalib`.
 2. Any other rule: return `nothing`. The answer is "no regression", which is true for every rule that does not read `κ⊥`.

# Arguments

  - `ofit`: The Orthogonal Forecast Fit of the prior.
  - `cre`: Cross-Sectional Regression Estimator of the prior, which splits each row.

# Returns

  - `cre::Option{<:AbstractCrossSectionalRegressionEstimator}`: The regression that the member reads, or `nothing`.

# Examples

```jldoctest
julia> cre = CrossSectionalLinearRegression();

julia> PortfolioOptimisers.orthogonal_forecast_regression(ScoreNeutralisation(), cre) === nothing
true

julia> PortfolioOptimisers.orthogonal_forecast_regression(OrthogonalPartCalibration(), cre) === cre
true
```

# Related

  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`return_forecast`](@ref)
  - [`return_forecast_step`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
"""
function orthogonal_forecast_regression(::AbstractOrthogonalForecastFit,
                                        ::AbstractCrossSectionalRegressionEstimator)::Nothing
    return nothing
end
function orthogonal_forecast_regression(::OrthogonalPartCalibration,
                                        cre::AbstractCrossSectionalRegressionEstimator)::AbstractCrossSectionalRegressionEstimator
    return cre
end
"""
$(DocStringExtensions.TYPEDEF)

The split of a **Return Forecast** against the latest Factor Exposures: the spanned coefficients, which the exposures span, and the orthogonal part, which they do not.

[`orthogonal_forecast_rescale`](@ref) returns it, and an Orthogonal Forecast Fit of a caller builds it in its own method of that verb, as the `# Interfaces` section of [`AbstractOrthogonalForecastFit`](@ref) states. So the type is the contract of the interface, and its constructor checks the two parts. The split of the prior returns it too, with `nothing` for both parts when the prior has no Return Forecast. The prior blends `g` into its factor mean under the Spanned Shrinkage, and adds `ap` to its mean vector under the Orthogonal Forecast Scale. A caller reads the fields by name, as `res.ap` or `(; g, ap) = res`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastSplitResult(g::Option{<:VecNum}, ap::Option{<:VecNum})
    ForecastSplitResult(; g::Option{<:VecNum}, ap::Option{<:VecNum})

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - `g` and `ap` are both vectors, or both `nothing`. Otherwise, the constructor raises an `ArgumentError`.

# Examples

```jldoctest
julia> res = PortfolioOptimisers.ForecastSplitResult(; g = [0.01], ap = [0.002, -0.002]);

julia> (res.g, res.ap)
([0.01], [0.002, -0.002])

julia> PortfolioOptimisers.ForecastSplitResult([0.01], nothing)
ERROR: ArgumentError: g and ap must both be vectors, or both be nothing. Got
g => [0.01]
ap => nothing
[...]
```

# Related

  - [`orthogonal_forecast_rescale`](@ref)
  - [`AbstractOrthogonalForecastFit`](@ref)
  - [`cross_sectional_alpha_split`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
@concrete struct ForecastSplitResult <: AbstractResult
    """
    The spanned coefficients, one per estimated factor, or `nothing` with no Return Forecast.
    """
    g
    """
    The orthogonal part, one entry per asset, or `nothing` with no Return Forecast.
    """
    ap
    function ForecastSplitResult(g::Option{<:VecNum}, ap::Option{<:VecNum})
        @argcheck(isnothing(g) == isnothing(ap),
                  ArgumentError("g and ap must both be vectors, or both be nothing. Got\ng => $g\nap => $ap"))
        return new{typeof(g), typeof(ap)}(g, ap)
    end
end
function ForecastSplitResult(; g::Option{<:VecNum},
                             ap::Option{<:VecNum})::ForecastSplitResult
    return ForecastSplitResult(g, ap)
end
"""
    orthogonal_forecast_rescale(ofit::AbstractOrthogonalForecastFit,
                                rf::AbstractReturnForecastResult, g::VecNum, ap::VecNum)
        -> ForecastSplitResult
    orthogonal_forecast_rescale(ofit::OrthogonalPartCalibration,
                                rf::TargetReturnForecastResult, g::VecNum, ap::VecNum)
        -> ForecastSplitResult

Scale the orthogonal part of the split of a Return Forecast under the Orthogonal Forecast Fit.

# Mathematical definition

Under [`OrthogonalPartCalibration`](@ref):

```math
\\begin{align}
\\boldsymbol{\\alpha}^{\\perp}_{\\kappa} &= \\frac{\\kappa_{\\perp}}{\\kappa} \\, \\boldsymbol{\\alpha}^{\\perp}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{\\alpha}^{\\perp}_{\\kappa}``: The orthogonal part that the prior scales by `c`.
  - ``\\kappa``, ``\\kappa_{\\perp}``: The calibration slopes of the whole prediction and of its orthogonal part, `rf.calib` and `rf.ocalib`.
  - $(math_dict[:alpha_perp])

# Algorithm

The method that Julia selects is the algorithm.

 1. Any rule but [`OrthogonalPartCalibration`](@ref), or a Result that carries no `κ⊥`: return `g` and `ap` unchanged. The prior refuses [`OrthogonalPartCalibration`](@ref) with a member that answers `false` to [`calibrates_orthogonal_part`](@ref). So the second case happens only for a caller's member that answers `true` and gives a Result of its own type, and that member adds a method of this function for its Result, or its orthogonal part keeps the scale of its fit.
 2. [`OrthogonalPartCalibration`](@ref) with a [`TargetReturnForecastResult`](@ref): return the zero split unchanged. Otherwise return a zero `g` and a zero `ap` when `κ⊥ / κ` is not finite, which is the warm-up of either slope, and `g` with `ap` times the ratio when it is finite.

# Arguments

  - `ofit`: The Orthogonal Forecast Fit of the prior.
  - `rf`: The Result of the member. A [`TargetReturnForecastResult`](@ref) carries `calib` and `ocalib`.
  - `g`: The spanned coefficients of the split.
  - `ap`: The unscaled orthogonal part of the split.

# Returns

  - `res::ForecastSplitResult`: `g`, the spanned coefficients, and `ap`, the orthogonal part that the Orthogonal Forecast Scale multiplies.

# Related

  - [`ForecastSplitResult`](@ref)
  - [`OrthogonalPartCalibration`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_alpha_split`](@ref)
"""
function orthogonal_forecast_rescale(::AbstractOrthogonalForecastFit,
                                     ::AbstractReturnForecastResult, g::VecNum,
                                     ap::VecNum)::ForecastSplitResult
    return ForecastSplitResult(g, ap)
end

export return_forecast, IdiosyncraticReturnUnit, IdiosyncraticSharpeUnit,
       ScoreNeutralisation, OrthogonalPartCalibration, UnadjustedForecast
public AbstractOrthogonalForecastFit, ForecastSplitResult, orthogonal_forecast_member,
       orthogonal_forecast_regression, orthogonal_forecast_rescale
