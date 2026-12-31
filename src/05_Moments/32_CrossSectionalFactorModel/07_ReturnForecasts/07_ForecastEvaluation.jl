"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the quantities a Return Forecast is scored against out of sample.

A Return Forecast states one number per asset and observation, and an evaluation pairs that number with what happened next. A member of this family names the history the forward window reads. [`forward_mean_returns`](@ref) turns that history into the target, and the horizon and the lag are parameters of the evaluation, not of the target.

All concrete subtypes should subtype `AbstractForecastTarget`.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype
`AbstractForecastTarget` and implement the following methods:

## Required method name

  - `forecast_target_history(target::AbstractForecastTarget, rd::ReturnsResult, csfm::CrossSectionalFactorModel) -> MatNum`: Return the history the forward target is taken over, on the block's observation axis.

### Arguments

  - `target`: The concrete subtype instance.
  - $(arg_dict[:rd])
  - `csfm`: The fitted factor-model block.

### Returns

  - `X::MatNum`: The history, `observations × assets`, on the block's rows.

# Related

  - [`IdiosyncraticTarget`](@ref)
  - [`AssetReturnTarget`](@ref)
  - [`PanelFieldTarget`](@ref)
  - [`forecast_target_history`](@ref)
  - [`forecast_evaluation`](@ref)
"""
abstract type AbstractForecastTarget <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Scores a Return Forecast against the forward idiosyncratic return.

It is the default target, because it is the component a Return Forecast forecasts. A fitted member regresses its Descriptor scores on the forward idiosyncratic return inside [`CrossSectionalFactorPrior`](@ref), so the forecast answers for the idiosyncratic history. [`forecast_idiosyncratic_returns`](@ref) refuses a block that carries no cross-sectional fit, and gives `NaN` at a pair whose leverage is one, so that pair is not a sample of the target.

# Examples

```jldoctest
julia> IdiosyncraticTarget()
IdiosyncraticTarget()
```

# Related

  - [`AbstractForecastTarget`](@ref)
  - [`AssetReturnTarget`](@ref)
  - [`PanelFieldTarget`](@ref)
  - [`forecast_idiosyncratic_returns`](@ref)
"""
struct IdiosyncraticTarget <: AbstractForecastTarget end
"""
$(DocStringExtensions.TYPEDEF)

Scores a Return Forecast against the forward asset return.

The asset return carries the factor component as well as the idiosyncratic one. A forecast that ranks the idiosyncratic return perfectly has a rank coefficient of one against [`IdiosyncraticTarget`](@ref). Here it has one only at a date where the factor component leaves the order of the assets as it is, and less than one at every other date. It is the target of a caller who asks what the forecast is worth on the return a portfolio earns, not on the component the forecast was fitted to.

# Examples

```jldoctest
julia> AssetReturnTarget()
AssetReturnTarget()
```

# Related

  - [`AbstractForecastTarget`](@ref)
  - [`IdiosyncraticTarget`](@ref)
  - [`PanelFieldTarget`](@ref)
"""
struct AssetReturnTarget <: AbstractForecastTarget end
"""
$(DocStringExtensions.TYPEDEF)

Scores a Return Forecast against the forward mean of numeric Panel Fields, or of a Descriptor.

`fields` gives the history that the forward window reads, in one of four forms:

 1. A name reads that one Panel Field, such as an excess return that the panel holds.
 2. A vector of `name => coefficient` pairs reads their sum. `[\"total_return\" => 1, \"rf\" => -1]` reads an excess return out of two fields.
 3. A vector of names reads their product.
 4. A Descriptor Estimator reads its Descriptor through [`descriptor`](@ref).

The first three forms are a [`PanelTermType`](@ref). [`descriptor_field_values`](@ref) reads each form, so a cell the panel fill touched comes back as `NaN` and never enters the target. The target holds the term or the estimator, not its values. So the Result can carry and print it, and the read refuses a field that the panel does not hold. Two targets are the same target when their terms or their estimators state the same configuration, see [`same_configuration`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PanelFieldTarget(; fields::Union{PanelTermType, AbstractDescriptorEstimator}) -> PanelFieldTarget

Keywords correspond to the struct's fields.

## Validation

  - The rules of [`assert_panel_terms`](@ref) for a [`PanelTermType`](@ref): a name is not the empty string, a combination or a product holds at least one name, no name in it is empty, and each coefficient is finite. Raises an [`IsEmptyError`](@ref) or a `DomainError`. A Descriptor Estimator checks its own fields in its constructor.

# Examples

```jldoctest
julia> PanelFieldTarget(; fields = "excess_return")
PanelFieldTarget
  fields ┴ String: "excess_return"
```

# Related

  - [`AbstractForecastTarget`](@ref)
  - [`IdiosyncraticTarget`](@ref)
  - [`AssetReturnTarget`](@ref)
  - [`PanelTermType`](@ref)
  - [`descriptor_field_values`](@ref)
"""
@concrete struct PanelFieldTarget <: AbstractForecastTarget
    """
    The history the forward target is taken over: a [`PanelTermType`](@ref), which names one numeric Panel Field, a sum or a product of them, or a Descriptor Estimator, whose Descriptor is the history.
    """
    fields
    function PanelFieldTarget(fields::Union{PanelTermType, AbstractDescriptorEstimator})
        assert_panel_terms(fields, :fields)
        return new{typeof(fields)}(fields)
    end
end
function PanelFieldTarget(; fields::Union{PanelTermType, AbstractDescriptorEstimator})
    return PanelFieldTarget(fields)
end
"""
    forecast_target_history(target::IdiosyncraticTarget, rd::ReturnsResult,
                            csfm::CrossSectionalFactorModel) -> MatNum
    forecast_target_history(target::AssetReturnTarget, rd::ReturnsResult,
                            csfm::CrossSectionalFactorModel) -> MatNum
    forecast_target_history(target::PanelFieldTarget, rd::ReturnsResult,
                            csfm::CrossSectionalFactorModel) -> MatNum

Return the history a forward target is taken over, on the observation axis of a factor-model block.

It is the one method that each member of the [`AbstractForecastTarget`](@ref) family implements, and the one place that reconciles the two observation axes. The idiosyncratic history lives on the block's rows already. The asset returns and the Panel Fields live on the rows of the returns data, and the block is a suffix of the returns data, so the method cuts both through [`return_forecast_rows`](@ref) and [`return_forecast_cut`](@ref). Every member answers on the same axis as the `hist` of a Return Forecast Result.

# Arguments

  - `target`: The forward target.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block.

# Validation

  - `csfm.csr` is given, for [`IdiosyncraticTarget`](@ref). Raises an [`IsNothingError`](@ref).
  - The rules of [`return_forecast_rows`](@ref), for the other two members.
  - The rules of [`descriptor_field_values`](@ref), for [`PanelFieldTarget`](@ref).

# Returns

  - `X::MatNum`: The history, `observations × assets`, on the block's rows.

# Related

  - [`AbstractForecastTarget`](@ref)
  - [`forward_mean_returns`](@ref)
  - [`forecast_evaluation`](@ref)
"""
function forecast_target_history(::IdiosyncraticTarget, ::ReturnsResult,
                                 csfm::CrossSectionalFactorModel)::MatNum
    return forecast_idiosyncratic_returns(csfm)
end
function forecast_target_history(::AssetReturnTarget, rd::ReturnsResult,
                                 csfm::CrossSectionalFactorModel)::MatNum
    X::MatNum = rd.X
    return return_forecast_cut(X, return_forecast_rows(rd, csfm))
end
function forecast_target_history(target::PanelFieldTarget, rd::ReturnsResult,
                                 csfm::CrossSectionalFactorModel)::MatNum
    fields::Union{PanelTermType, AbstractDescriptorEstimator} = target.fields
    return return_forecast_cut(descriptor_field_values(rd, fields),
                               return_forecast_rows(rd, csfm))
end
"""
    forecast_evaluation_history(rfr::AbstractReturnForecastResult) -> MatNum

Return the Return Forecast history an evaluation scores, refusing a member that carries none.

`hist` is the `observations × assets` matrix the whole evaluation runs on, and it is optional on the family. [`CustomValueReturnForecastResult`](@ref) states a forecast and computes none, and [`TargetReturnForecastResult`](@ref) fits one cross-section. Both carry `nothing`, so this function states the refusal once, and no statistic states it again.

# Arguments

  - `rfr`: A fitted Return Forecast Result.

# Validation

  - `rfr.hist` is given. Raises an [`IsNothingError`](@ref) naming the member and the field.

# Returns

  - `alpha::MatNum`: Return Forecast history, `observations × assets`, in return units.

# Related

  - [`AbstractReturnForecastResult`](@ref)
  - [`forecast_evaluation`](@ref)
"""
function forecast_evaluation_history(rfr::AbstractReturnForecastResult)::MatNum
    hist = rfr.hist
    @argcheck(!isnothing(hist),
              IsNothingError("an evaluation scores a Return Forecast at every observation, and $(nameof(typeof(rfr))) carries nothing in hist"))
    return hist
end
"""
    forecast_evaluation_dates(alpha::MatNum, y::MatNum, step::Integer) -> Vector{Int}

Return the observations an evaluation scores, as row indices into the forecast and the target.

The dates start at the first observation at which an asset carries a finite forecast, and they run in strides of `step`. An observation is scorable when at least one asset carries both a finite forecast and a finite target there. The last scorable observation is the upper bound of the dates. The last date is the last one of the stride that does not pass the bound, so it can come before the last scorable observation.

The start reads the forecast alone, so a missing target moves no date. With a stride above one, a start that moves by one observation moves every date after it. Two evaluations that differ in one missing row of targets then share no date.

A stride of the horizon gives forward windows that do not overlap, so no return of the target enters two dates. The scores of two dates can still depend on each other, for example through a persistent forecast. A stride of one gives every observation and overlapping windows, and the t-statistic of the summaries reads that overlap through [`forecast_ic_lags`](@ref).

An observation of the stride that is not scorable stays a date, at the start of the sample too. A drop would make the stride mean different things in different parts of the sample. Its statistics are `NaN`.

# Mathematical definition

```math
\\begin{align}
\\underline{t} &= \\min \\left\\{ t : \\mathcal{A}_{t} \\neq \\emptyset \\right\\}\\,, \\qquad \\overline{t} = \\max \\left\\{ t : \\mathcal{V}_{t} \\neq \\emptyset \\right\\}\\,,\\\\
t_{j} &= \\underline{t} + (j - 1)\\,s\\,, \\quad j = 1, \\ldots, \\left\\lfloor \\frac{\\overline{t} - \\underline{t}}{s} \\right\\rfloor + 1\\,.
\\end{align}
```

Where:

  - $(math_dict[:A_t_fc])
  - $(math_dict[:V_t_cs])
  - ``\\underline{t}``: The first observation with a finite forecast.
  - ``\\overline{t}``: The last scorable observation.
  - $(math_dict[:t_j_eval])
  - $(math_dict[:s_eval_stride])

# Arguments

  - `alpha`: Return Forecast history, `observations × assets`.
  - `y`: Forward target, `observations × assets`.
  - `step`: Number of observations between two evaluation dates.

# Validation

  - At least one evaluation date is scorable. Raises an [`IsEmptyError`](@ref). With a stride above one, each scorable observation can lie between two dates, and no statistic of the evaluation then has a value.

# Returns

  - `dates::Vector{Int}`: Row indices of the observations the evaluation scores.

# Examples

```jldoctest
julia> alpha = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0];

julia> y = [NaN NaN; 1.0 2.0; 3.0 4.0; 5.0 6.0];

julia> PortfolioOptimisers.forecast_evaluation_dates(alpha, y, 2)
2-element Vector{Int64}:
 1
 3
```

The first date has no target, so its statistics are `NaN`. The dates are those of a target with no gap.

# Related

  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_evaluation_dates(alpha::MatNum, y::MatNum, step::Integer)::Vector{Int}
    T, N = size(alpha)
    has_forecast(t) = any(i -> isfinite(alpha[t, i]), 1:N)
    is_scorable(t) = any(i -> isfinite(alpha[t, i]) && isfinite(y[t, i]), 1:N)
    # A sample with no scorable observation gives the empty range that ends at `0`.
    lo = something(findfirst(has_forecast, 1:T), 1)
    hi = something(findlast(is_scorable, 1:T), 0)
    dates = collect(lo:step:hi)
    @argcheck(any(is_scorable, dates),
              IsEmptyError("an evaluation needs one evaluation date at which some asset carries both a finite forecast and a finite target, and no date does. The dates start at the first observation with a finite forecast and have a stride of $(step). A pair can lie between two dates of a stride above one, and a smaller step reaches it"))
    return dates
end
"""
$(DocStringExtensions.TYPEDEF)

The out-of-sample pairing of a Return Forecast with what happened next.

`ForecastEvaluationResult` is what [`forecast_evaluation`](@ref) returns. It carries the forecast, the forward target it is scored against, the observations it is scored at, and the parameters that produced all three. Every statistic of the evaluation is a verb over it, not a field on it, so a caller re-parameterises a statistic without re-running the pairing.

# The pairing is computed once

Producing `alpha` can cost a rolling refit, so the Result stores it rather than the estimator that made it. That is what separates this Result from the diagnostics of [`factor_model_summary`](@ref), whose verbs read their block directly and are cheap to call twice.

# The dates are row indices

`idx` indexes the rows of `alpha` and `y`, which live on the observation axis of the factor-model block rather than on that of the returns data. A caller who wants timestamps reads them off the `ts` of the returns data at the block's rows, through [`return_forecast_rows`](@ref).

# The universe is carried, not re-read

`umsk` is the estimation mask of the Asset Panel, cut to the block's rows, and it is what [`forecast_coverage`](@ref) divides by. The Result carries it for two reasons. The coverage reads it at the Result layer, where no returns data is in hand, and every consumer of the evaluation must read the same universe: the summary, the window tables and the plots. On a point-in-time panel it keeps an asset that has not listed yet, or has delisted, out of the denominator. A late lister is not a lost Descriptor. The bare method of [`forecast_evaluation`](@ref) takes it as a keyword and defaults it to every asset.

# The forecast is written on the universe

`alpha` carries `NaN` wherever `umsk` is `false`, because [`forecast_evaluation`](@ref) writes it there once, through [`forecast_evaluation_mask`](@ref), before it finds the dates. A member standardises its Descriptors over the estimation universe, so the score of an asset outside it is standardised against a population the asset does not belong to. No statistic of the evaluation reads such a score. The coefficients, the books, the calibration and the factor correlations take the universe from `alpha` and apply no mask of their own. The coverage reads the mask itself as its denominator.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastEvaluationResult(
        alpha, y, umsk, idx, target, horizon, lag, step, min_count, ties, ppy
    ) -> ForecastEvaluationResult
    ForecastEvaluationResult(; alpha::MatNum, y::MatNum, umsk::AbstractMatrix{Bool},
                             idx::AbstractVector{<:Integer},
                             target::AbstractForecastTarget, horizon::Integer,
                             lag::Integer, step::Integer, min_count::Integer,
                             ties::Symbol, ppy::Number) -> ForecastEvaluationResult

Arguments correspond to the struct's fields, in the order they are declared. The type is a
Result, so [`forecast_evaluation`](@ref) builds it and a caller reads it. It validates nothing
of its own. The keyword constructor takes every field by its name, so a verb that changes one
field of an evaluation rebuilds it through [`rebuild_struct`](@ref).

# Related

  - [`forecast_evaluation`](@ref)
  - [`AbstractForecastTarget`](@ref)
  - [`forward_mean_returns`](@ref)
  - [`AbstractReturnForecastResult`](@ref)
"""
@concrete struct ForecastEvaluationResult <: AbstractResult
    """
    Return Forecast history `observations × assets`, in return units.
    """
    alpha
    """
    Forward target `observations × assets`, on the same axis as `alpha`.
    """
    y
    """
    Universe mask `observations × assets`, on the same axis as `alpha`: `true` where the asset is in the estimation universe of the observation. It is the denominator of [`forecast_coverage`](@ref), and `alpha` is `NaN` wherever it is `false`.
    """
    umsk
    """
    Row indices of the observations the evaluation scores, in increasing order.
    """
    idx
    """
    The [`AbstractForecastTarget`](@ref) the forward target was taken over.
    """
    target
    """
    $(field_dict[:rf_horizon])
    """
    horizon
    """
    $(field_dict[:rf_lag])
    """
    lag
    """
    Number of observations between two evaluation dates.
    """
    step
    """
    Least number of assets a cross-section needs before a statistic of it is reported.
    """
    min_count
    """
    $(field_dict[:cross_sectional_ties]) Every rank statistic of the evaluation reads it.
    """
    ties
    """
    $(field_dict[:ps_ppy]) It counts the observations in a year, whatever the `horizon` is. It defaults to `1`, which reports the statistics per observation.
    """
    ppy
end
function ForecastEvaluationResult(; alpha::MatNum, y::MatNum, umsk::AbstractMatrix{Bool},
                                  idx::AbstractVector{<:Integer},
                                  target::AbstractForecastTarget, horizon::Integer,
                                  lag::Integer, step::Integer, min_count::Integer,
                                  ties::Symbol, ppy::Number)::ForecastEvaluationResult
    return ForecastEvaluationResult(alpha, y, umsk, idx, target, horizon, lag, step,
                                    min_count, ties, ppy)
end
"""
    forecast_evaluation_assert_parameters(; horizon::Integer, lag::Integer, step::Integer,
                                          min_count::Integer, ties::Symbol, ppy::Number)

Refuse an evaluation parameter outside its domain, before any history is built.

Each method of [`forecast_evaluation`](@ref) runs this check first. The two methods that take returns data build the forward target through [`forward_mean_returns`](@ref), which reads the history at observation `t + lag`. A negative `lag` reads before the first observation, so the check runs before the target is built, and all three methods refuse the same parameter with the same `DomainError`. The Estimator method also refits a member before it pairs, and the check runs before the refit, so a refused call costs no refit.

# Arguments

  - $(arg_dict[:rf_horizon])
  - $(arg_dict[:rf_lag])
  - `step`: Number of observations between two evaluation dates.
  - `min_count`: Least number of assets a cross-section needs before a statistic of it is reported.
  - $(arg_dict[:cross_sectional_ties])
  - `ppy`: Observations per year.

# Validation

  - `horizon >= 1`, `lag >= 0`, `step >= 1`, `min_count >= 1` and `ppy > 0`. Raise a `DomainError`.
  - `ties` is `:average` or `:ordinal`. Raises a [`ConflictingArgumentError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`forecast_evaluation`](@ref)
  - [`forecast_evaluation_pairing`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function forecast_evaluation_assert_parameters(; horizon::Integer, lag::Integer,
                                               step::Integer, min_count::Integer,
                                               ties::Symbol, ppy::Number)
    @argcheck(horizon >= one(horizon), DomainError(horizon, "horizon must be >= 1"))
    @argcheck(lag >= zero(lag), DomainError(lag, "lag must be >= 0"))
    @argcheck(step >= one(step), DomainError(step, "step must be >= 1"))
    @argcheck(min_count >= one(min_count), DomainError(min_count, "min_count must be >= 1"))
    @argcheck(ppy > zero(ppy), DomainError(ppy, "ppy must be positive"))
    @argcheck(ties in (:average, :ordinal),
              ConflictingArgumentError("ties must be :average or :ordinal, got :$(ties)"))
    return nothing
end
"""
    forecast_evaluation_pairing(alpha::MatNum, rd::ReturnsResult,
                                csfm::CrossSectionalFactorModel;
                                target::AbstractForecastTarget = IdiosyncraticTarget(),
                                horizon::Integer = 1, lag::Integer = 1,
                                step::Integer = horizon, min_count::Integer = 3,
                                ties::Symbol = :average,
                                ppy::Number = 1) -> ForecastEvaluationResult

Pair a Return Forecast history with the forward target built from returns data and a block.

The two methods of [`forecast_evaluation`](@ref) that take returns data and a block differ only in where the history comes from. A fitted Result publishes one, and [`forecast_history`](@ref) builds one for an Estimator. So this function builds the target once for both, together with the axis check that refuses returns data that the forecast was not fitted on. It also reads the universe that the coverage divides by. That is the estimation mask of the Asset Panel, cut to the block's rows through [`return_forecast_rows`](@ref), because the block is a suffix of the returns data and the mask lives on the axis of the returns data.

# Algorithm

 1. Check the parameters with [`forecast_evaluation_assert_parameters`](@ref), before the target reads the history at `t + lag`.
 2. Build the target history with [`forecast_target_history`](@ref), and check that its shape is the shape of `alpha`.
 3. Take its forward mean with [`forward_mean_returns`](@ref), into `y`.
 4. Cut the estimation mask of the Asset Panel to the block's rows, into `umsk`.
 5. Pair `alpha` with `y` on `umsk` through the bare method of [`forecast_evaluation`](@ref).

# Arguments

  - `alpha`: Return Forecast history `observations × assets`, in return units, on the block's rows.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block.
  - `target`: The [`AbstractForecastTarget`](@ref) the forward target is taken over.
  - $(arg_dict[:rf_horizon])
  - $(arg_dict[:rf_lag])
  - `step`: Number of observations between two evaluation dates.
  - `min_count`: Least number of assets a cross-section needs before a statistic of it is reported.
  - $(arg_dict[:cross_sectional_ties])
  - `ppy`: Observations per year.

# Validation

  - The rules of [`forecast_evaluation_assert_parameters`](@ref), checked before any history is read.
  - The target history has the shape of `alpha`. Raises a `DimensionMismatch`.
  - The rules of [`forecast_target_history`](@ref), [`return_forecast_rows`](@ref) and [`forecast_evaluation`](@ref).

# Returns

  - `fe::ForecastEvaluationResult`: The pairing, the universe and the parameters that produced them.

# Related

  - [`forecast_evaluation`](@ref)
  - [`forecast_target_history`](@ref)
  - [`forward_mean_returns`](@ref)
  - [`return_forecast_rows`](@ref)
"""
function forecast_evaluation_pairing(alpha::MatNum, rd::ReturnsResult,
                                     csfm::CrossSectionalFactorModel;
                                     target::AbstractForecastTarget = IdiosyncraticTarget(),
                                     horizon::Integer = 1, lag::Integer = 1,
                                     step::Integer = horizon, min_count::Integer = 3,
                                     ties::Symbol = :average,
                                     ppy::Number = 1)::ForecastEvaluationResult
    forecast_evaluation_assert_parameters(; horizon, lag, step, min_count, ties, ppy)
    X = forecast_target_history(target, rd, csfm)
    @argcheck(size(X, 1) == size(alpha, 1) && size(X, 2) == size(alpha, 2),
              DimensionMismatch("the target history ($(size(X, 1))×$(size(X, 2))) must match the Return Forecast history ($(size(alpha, 1))×$(size(alpha, 2))). Hand in the returns data and the block that the forecast was fitted on."))
    y = forward_mean_returns(X, horizon, lag)
    umsk = descriptor_asset_panel(rd).emsk[return_forecast_rows(rd, csfm), :]
    return forecast_evaluation(alpha, y; umsk = umsk, target = target, horizon = horizon,
                               lag = lag, step = step, min_count = min_count, ties = ties,
                               ppy = ppy)
end
"""
    forecast_evaluation(alpha::MatNum, y::MatNum;
                        umsk::AbstractMatrix{Bool} = trues(size(alpha)),
                        target::AbstractForecastTarget = IdiosyncraticTarget(),
                        horizon::Integer = 1, lag::Integer = 1, step::Integer = horizon,
                        min_count::Integer = 3, ties::Symbol = :average,
                        ppy::Number = 1) -> ForecastEvaluationResult
    forecast_evaluation(rfr::AbstractReturnForecastResult, rd::ReturnsResult,
                        csfm::CrossSectionalFactorModel;
                        target::AbstractForecastTarget = IdiosyncraticTarget(),
                        horizon::Integer = 1, lag::Integer = 1, step::Integer = horizon,
                        min_count::Integer = 3, ties::Symbol = :average,
                        ppy::Number = 1) -> ForecastEvaluationResult
    forecast_evaluation(rfe::AbstractReturnForecastEstimator, rd::ReturnsResult,
                        csfm::CrossSectionalFactorModel;
                        target::AbstractForecastTarget = IdiosyncraticTarget(),
                        horizon::Integer = 1, lag::Integer = 1, step::Integer = horizon,
                        min_count::Integer = 3, ties::Symbol = :average,
                        ppy::Number = 1) -> ForecastEvaluationResult

Pair a Return Forecast with the forward target it is answerable for, out of sample.

This is the bottom of the evaluation hierarchy. The bare method takes the two matrices, writes the forecast onto the universe and finds the evaluation dates, and computes nothing else. So every statistic above it is testable without a fit, and a caller can score a forecast the library did not produce. It takes the universe as a keyword, and defaults it to every asset. The Result method reads the forecast history off a fitted member and builds the target from the returns data and the block, so a caller who holds a Result writes one call. The Estimator method asks [`forecast_history`](@ref) for the history instead, which refits a member that publishes none, so every member the family ships is evaluable through it.

The evaluation and every statistic above it compute in the element types of `alpha` and `y`, so each of the two must hold every value a statistic writes: a fraction, and `NaN` for a value that cannot be scored. A floating-point type holds both. An integer type holds neither, so an integer forecast or target raises an `InexactError` at the first statistic that writes one, and at the pairing itself when a universe mask writes `NaN` into the forecast. A `Rational` holds a fraction and no `NaN`, so [`forecast_ic`](@ref) scores it and [`forecast_portfolio`](@ref) raises. Convert such a matrix to a floating-point type before the call. The evaluation does not convert the pair and does not refuse it by its type, because both would close it to number types it has never seen. A conversion picks a floating-point type on the caller's behalf, and a check for `AbstractFloat` refuses a type that holds both values without being one, such as an automatic-differentiation dual number. A `Float32` or a `BigFloat` pair is scored in its own precision.

# Algorithm

 1. For every method, check the parameters with [`forecast_evaluation_assert_parameters`](@ref), before any history is built or read.
 2. For the Result method, read `hist` through [`forecast_evaluation_history`](@ref), which refuses a member that carries none. For the Estimator method, build the history through [`forecast_history`](@ref) at the evaluation's own `step`, so a refit lands on every date the evaluation scores.
 3. For both, build the target history through [`forecast_target_history`](@ref) and take its forward mean with [`forward_mean_returns`](@ref), and cut the estimation mask of the Asset Panel to the block's rows, in [`forecast_evaluation_pairing`](@ref).
 4. Write the forecast onto the universe with [`forecast_evaluation_mask`](@ref), so an asset off the estimation mask of an observation carries `NaN` there.
 5. Find the evaluation dates with [`forecast_evaluation_dates`](@ref), on the masked forecast.
 6. Collect the pair, the universe, the dates and the parameters into a [`ForecastEvaluationResult`](@ref).

# Arguments

  - `alpha`: Return Forecast history `observations × assets`, in return units. Its element type holds a fraction and `NaN`, as the text above states.
  - `y`: Forward target `observations × assets`, on the same axis as `alpha`, with an element type that holds the same two values. The bare method takes it already matured, and records `horizon` and `lag` as the parameters that matured it.
  - `umsk`: Universe mask `observations × assets`, on the same axis as `alpha`, `true` where the asset is in the estimation universe of the observation. It is the denominator of [`forecast_coverage`](@ref), and the forecast is written `NaN` off it, so no statistic reads an asset outside the universe. The bare method takes it, and defaults it to every asset. The two other methods read it off the Asset Panel's estimation mask, cut to the block's rows.
  - `rfr`: A fitted Return Forecast Result.
  - `rfe`: A Return Forecast Estimator.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block.
  - `target`: The [`AbstractForecastTarget`](@ref) the forward target is taken over. The default is the idiosyncratic return, which is the component a fitted member forecasts.
  - $(arg_dict[:rf_horizon])
  - $(arg_dict[:rf_lag])
  - `step`: Number of observations between two evaluation dates. The default of `horizon` gives forward windows that do not overlap. A smaller stride scores more dates whose windows overlap, and the t-statistic of every summary reads that overlap through [`forecast_ic_lags`](@ref), so a smaller stride does not inflate it.
  - `min_count`: Least number of assets a cross-section needs before a statistic of it is reported. It is carried rather than applied here, because the pairing is the same whatever the threshold.
  - $(arg_dict[:cross_sectional_ties]) It is carried rather than applied here, and [`forecast_ic`](@ref), [`forecast_factor_correlation`](@ref) and the `:rank` book of [`forecast_portfolio`](@ref) read it. The default gives equal forecasts equal ranks. A caller who wants the other rule on the same pairing calls the bare method again on `fe.alpha`, `fe.y` and `umsk = fe.umsk`, which refits nothing.
  - `ppy`: Observations per year, whatever the `horizon` is. `252` annualises a daily fit, and the default of `1` reports the statistics per observation. It is carried rather than applied here. A forward target is the mean of `horizon` observations, so the verbs above read `ppy / horizon` windows in a year, as [`forecast_book_summary`](@ref) states.

# Validation

  - `!isempty(alpha)`. Raises an [`IsEmptyError`](@ref).
  - `size(alpha) == size(y)` and `size(alpha) == size(umsk)`. Raise a `DimensionMismatch`.
  - `horizon >= 1`, `lag >= 0`, `step >= 1`, `min_count >= 1` and `ppy > 0`, and `ties` is `:average` or `:ordinal`, through [`forecast_evaluation_assert_parameters`](@ref), for all three methods and before any history is built or read. Raise a `DomainError`, and a [`ConflictingArgumentError`](@ref) for `ties`.
  - The rules of [`forecast_evaluation_mask`](@ref) and of [`forecast_evaluation_dates`](@ref).
  - For the Result method, the rules of [`forecast_evaluation_history`](@ref) and of [`forecast_evaluation_pairing`](@ref).
  - For the Estimator method, the rules of [`forecast_history`](@ref) and of [`forecast_evaluation_pairing`](@ref).

# Returns

  - `fe::ForecastEvaluationResult`: The pairing, the universe and the parameters that produced them.

# Examples

```jldoctest
julia> alpha = [1.0 2.0; 2.0 1.0; 3.0 4.0; 4.0 3.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> fe = forecast_evaluation(alpha, y);

julia> fe.idx
3-element Vector{Int64}:
 1
 2
 3
```

# Related

  - [`ForecastEvaluationResult`](@ref)
  - [`forecast_evaluation_dates`](@ref)
  - [`forecast_evaluation_history`](@ref)
  - [`forecast_evaluation_mask`](@ref)
  - [`forecast_evaluation_pairing`](@ref)
  - [`forecast_history`](@ref)
  - [`forecast_target_history`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function forecast_evaluation(alpha::MatNum, y::MatNum;
                             umsk::AbstractMatrix{Bool} = trues(size(alpha)),
                             target::AbstractForecastTarget = IdiosyncraticTarget(),
                             horizon::Integer = 1, lag::Integer = 1,
                             step::Integer = horizon, min_count::Integer = 3,
                             ties::Symbol = :average,
                             ppy::Number = 1)::ForecastEvaluationResult
    @argcheck(!isempty(alpha), IsEmptyError("alpha cannot be empty"))
    @argcheck(size(alpha, 1) == size(y, 1) && size(alpha, 2) == size(y, 2),
              DimensionMismatch("y ($(size(y, 1))×$(size(y, 2))) must match alpha ($(size(alpha, 1))×$(size(alpha, 2)))"))
    @argcheck(size(alpha, 1) == size(umsk, 1) && size(alpha, 2) == size(umsk, 2),
              DimensionMismatch("umsk ($(size(umsk, 1))×$(size(umsk, 2))) must match alpha ($(size(alpha, 1))×$(size(alpha, 2)))"))
    forecast_evaluation_assert_parameters(; horizon, lag, step, min_count, ties, ppy)
    am = forecast_evaluation_mask(alpha, umsk)
    dates = forecast_evaluation_dates(am, y, step)
    return ForecastEvaluationResult(am, y, umsk, dates, target, horizon, lag, step,
                                    min_count, ties, ppy)
end
"""
    forecast_evaluation_mask(alpha::MatNum, umsk::AbstractMatrix{Bool}) -> MatNum

Write a Return Forecast history onto the universe of the evaluation.

The evaluation scores an asset at an observation only when the asset is in the estimation universe there. It applies that rule once, at the pairing, and writes `NaN` into the forecast off the mask. Every verb above the pairing reads `fe.alpha` and takes the universe from it, so none carries a mask of its own. A mask that admits every asset, which is the default of the bare method, hands the history back as it is, so the pairing carries the caller's matrix and not a copy of it. Any other mask gives a copy, and the function does not write to the caller's history.

# Mathematical definition

```math
\\tilde{\\alpha}_{ti} = \\begin{cases} \\alpha_{ti} & m_{ti} \\\\ \\mathrm{NaN} & \\neg m_{ti} \\end{cases}
```

Where:

  - $(math_dict[:alpha_ti_fc])
  - $(math_dict[:m_ti_univ])
  - ``\\tilde{\\alpha}_{ti}``: The forecast written onto the universe.

# Arguments

  - `alpha`: Return Forecast history `observations × assets`.
  - `umsk`: Universe mask `observations × assets`, `true` where the asset is in the estimation universe of the observation.

# Validation

  - `size(umsk) == size(alpha)`. Raises a `DimensionMismatch`.

# Returns

  - `alpha::MatNum`: The history itself when the mask admits every asset, and otherwise a copy of it with `NaN` wherever the mask is `false`.

# Examples

```jldoctest
julia> alpha = [1.0 2.0; 3.0 4.0];

julia> PortfolioOptimisers.forecast_evaluation_mask(alpha, trues(2, 2)) === alpha
true

julia> PortfolioOptimisers.forecast_evaluation_mask(alpha, [true false; true true])
2×2 Matrix{Float64}:
 1.0  NaN
 3.0    4.0
```

# Related

  - [`forecast_evaluation`](@ref)
  - [`forecast_evaluation_pairing`](@ref)
  - [`ForecastEvaluationResult`](@ref)
  - [`return_forecast_weights`](@ref)
"""
function forecast_evaluation_mask(alpha::MatNum, umsk::AbstractMatrix{Bool})::MatNum
    @argcheck(size(umsk, 1) == size(alpha, 1) && size(umsk, 2) == size(alpha, 2),
              DimensionMismatch("umsk ($(size(umsk, 1))×$(size(umsk, 2))) must match alpha ($(size(alpha, 1))×$(size(alpha, 2)))"))
    if all(umsk)
        return alpha
    end
    # The copy is filled in a loop rather than built by a two-dimensional comprehension.
    # A comprehension over two ranges is a `Base.Generator` whose iterator type JET cannot
    # pin when the history arrives as a bare `MatNum`, and reading a field of that
    # generator is what its analysis reports.
    am = similar(alpha)
    for i in axes(alpha, 2), t in axes(alpha, 1)
        am[t, i] = umsk[t, i] ? alpha[t, i] : convert(eltype(alpha), NaN)
    end
    return am
end
function forecast_evaluation(rfr::AbstractReturnForecastResult, rd::ReturnsResult,
                             csfm::CrossSectionalFactorModel;
                             target::AbstractForecastTarget = IdiosyncraticTarget(),
                             horizon::Integer = 1, lag::Integer = 1,
                             step::Integer = horizon, min_count::Integer = 3,
                             ties::Symbol = :average,
                             ppy::Number = 1)::ForecastEvaluationResult
    return forecast_evaluation_pairing(forecast_evaluation_history(rfr), rd, csfm;
                                       target = target, horizon = horizon, lag = lag,
                                       step = step, min_count = min_count, ties = ties,
                                       ppy = ppy)
end
function forecast_evaluation(rfe::AbstractReturnForecastEstimator, rd::ReturnsResult,
                             csfm::CrossSectionalFactorModel;
                             target::AbstractForecastTarget = IdiosyncraticTarget(),
                             horizon::Integer = 1, lag::Integer = 1,
                             step::Integer = horizon, min_count::Integer = 3,
                             ties::Symbol = :average,
                             ppy::Number = 1)::ForecastEvaluationResult
    forecast_evaluation_assert_parameters(; horizon, lag, step, min_count, ties, ppy)
    return forecast_evaluation_pairing(forecast_history(rfe, rd, csfm; step = step), rd,
                                       csfm; target = target, horizon = horizon, lag = lag,
                                       step = step, min_count = min_count, ties = ties,
                                       ppy = ppy)
end

export IdiosyncraticTarget, AssetReturnTarget, PanelFieldTarget, ForecastEvaluationResult,
       forecast_evaluation
public AbstractForecastTarget, forecast_target_history
