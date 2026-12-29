"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all walk-forward cross-validation estimators.

Walk-forward estimators split time series data into sequential training and testing windows, advancing the test window forward at each step. Subtypes implement index-based or date-based walk-forward schemes.

# Related

  - [`IndexWalkForward`](@ref)
  - [`DateWalkForward`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`AbstractSequentialCrossValidationEstimator`](@ref)
"""
abstract type AbstractWalkForwardEstimator <: AbstractSequentialCrossValidationEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Result type produced by [`AbstractWalkForwardEstimator`](@ref) subtypes after splitting time series data.

Stores the train and test index vectors for each fold of the walk-forward cross-validation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    WalkForwardResult(; train_idx::VecVecInt, test_idx::VecVecInt) -> WalkForwardResult

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(train_idx)` (sufficient data to cover training + testing periods).
  - `!isempty(test_idx)` (sufficient data to cover training + testing periods).
  - `length(train_idx) == length(test_idx)`.

# Related

  - [`AbstractWalkForwardEstimator`](@ref)
  - [`IndexWalkForward`](@ref)
  - [`DateWalkForward`](@ref)
  - [`AbstractSequentialCrossValidationResult`](@ref)
"""
@concrete struct WalkForwardResult <: AbstractSequentialCrossValidationResult
    """
    $(field_dict[:train_idx])
    """
    train_idx
    """
    $(field_dict[:test_idx])
    """
    test_idx
    function WalkForwardResult(train_idx::VecVecInt, test_idx::VecVecInt)
        @argcheck(!isempty(train_idx),
                  IsEmptyError("not enough data to cover the training + testing periods, please check your inputs to ensure they are compatible."))
        @argcheck(!isempty(test_idx),
                  IsEmptyError("not enough data to cover the training + testing periods, please check your inputs to ensure they are compatible."))
        @argcheck(length(train_idx) == length(test_idx),
                  DimensionMismatch("train_idx ($(length(train_idx))) must match test_idx ($(length(test_idx)))"))
        return new{typeof(train_idx), typeof(test_idx)}(train_idx, test_idx)
    end
end
function WalkForwardResult(; train_idx::VecVecInt, test_idx::VecVecInt)::WalkForwardResult
    return WalkForwardResult(train_idx, test_idx)
end
"""
    const WalkForward_Onl = Union{AbstractWalkForwardEstimator, Online{<:AbstractWalkForwardEstimator}}

Alias for a walk-forward scheme, plain or an Online Scheme.

An Online Scheme is an [`Online`](@ref) around a walk-forward, built by the scheme's function constructor — [`OnlineIndexWalkForward`](@ref), [`OnlineDateWalkForward`](@ref), [`OnlineHindsightSplit`](@ref). It is not an [`AbstractWalkForwardEstimator`](@ref) by supertype, because a struct has one, so every bound that admits a walk-forward is written on this alias and the wrapped form reaches the same methods as the plain one. `split`, `n_splits` and [`fold_evaluation`](@ref) forward to the wrapped scheme; [`folds_are_stepped`](@ref) is where the two differ.

# Related

  - [`AbstractWalkForwardEstimator`](@ref)
  - [`Online`](@ref)
  - [`CVE_Onl`](@ref)
  - [`WFCVER`](@ref)
"""
const WalkForward_Onl = Union{AbstractWalkForwardEstimator,
                              Online{<:AbstractWalkForwardEstimator}}
"""
    const WFCVER = Union{WalkForward_Onl, WalkForwardResult}

Alias for a walk-forward cross-validation scheme, plain or online, or its result.

# Related

  - [`WalkForward_Onl`](@ref)
  - [`WalkForwardResult`](@ref)
"""
const WFCVER = Union{WalkForward_Onl, WalkForwardResult}
"""
    const OptCVE_Onl = Union{AbstractOptimisationCrossValidationEstimator, Online{<:AbstractWalkForwardEstimator}}

Alias for the schemes that the `cv` field of a meta-optimiser takes: an optimisation cross-validation scheme, plain or an Online Scheme.

[`NestedClustered`](@ref) and [`Stacking`](@ref) bind their `cv` field to it, and [`predict_outer_returns`](@ref) dispatches on it. It takes no split result, because an estimator holds no result. An Online Scheme is an [`Online`](@ref) around a walk-forward, so it is not an [`AbstractOptimisationCrossValidationEstimator`](@ref) by supertype, and the alias names it.

# Related

  - [`AbstractOptimisationCrossValidationEstimator`](@ref)
  - [`WalkForward_Onl`](@ref)
  - [`CVE_Onl`](@ref)
  - [`predict_outer_returns`](@ref)
"""
const OptCVE_Onl = Union{AbstractOptimisationCrossValidationEstimator,
                         Online{<:AbstractWalkForwardEstimator}}
"""
$(DocStringExtensions.TYPEDEF)

Implements index-based walk-forward cross-validation for time series, supporting purging and flexible train/test windowing.

`purged_size` drops the last `purged_size` rows of each training window. This opens a gap of that many observations before the test window, and removes the training rows whose labels reach into the test period. The test windows do not move, so a purge costs training rows rather than test coverage.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    IndexWalkForward(
        train_size::Integer,
        test_size::Integer;
        purged_size::Integer = 0,
        expand_train::Bool = false,
        reduce_test::Bool = false,
        wd::Option{<:AbstractWeightDrift} = nothing,
        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> IndexWalkForward

Positional and keyword arguments correspond to the struct's fields.

## Online form

The scheme refits every fold from its training window. Its online form, under which the fold loop warms one estimator up on the first training window and then folds each fold's new observations into it, is the Online Scheme [`OnlineIndexWalkForward`](@ref) builds: the same keywords minus `expand_train`, which it sets `true`, because a fold cannot un-fold an observation.

## Weight drift and previous weights

Each switch is `nothing` by default. An unset `pws` follows `wd`, so `wd` alone gives a consistent pair of the series and the previous weights.

`wd` is the Weight Drift of the scheme. `nothing` reads a fold's return series as `X * w` net of fees, at the target weights of that fold. A [`SelfFinancingDrift`](@ref) reads the series as the wealth ratio of the drifted holdings instead. `store_weight_path` makes the fold store the weight path it computed, which a reader otherwise rebuilds on demand. `strict` decides what a **Held Gap** does: an asset that delists inside a test window carries a non-zero weight and a missing return, and the fold zeroes that pair and warns, or refuses with an `ArgumentError` under `strict`.

`pws` is the Previous-Weights Source. A [`TargetWeights`](@ref) threads the target weights of the previous fold into the next one. A [`DriftedWeights`](@ref) threads the weights held after the last observation of the previous fold instead, so a turnover, a tracking or a fee estimator measures the trades a fund places rather than the change in the decision. A fold enumeration of this scheme is a timeline, so the source has a previous fold to read.

`nothing` follows `wd`, through [`resolve_previous_weights_source`](@ref): the target weights when `wd` is `nothing`, and the drifted weights when `wd` is set. If the series drifts, the fund holds the drifted weights at the end of the fold, so the next trade starts there. An explicit `pws` overrides the rule. `wd` with `pws = TargetWeights()` drifts the series and still measures the change in the decision, which separates the turnover of the decision from the turnover the fund executes. The table of [`AbstractPreviousWeightsSource`](@ref) gives the four settings of `wd` and `pws`.

## Fee clock

`fa` is the clock the fold's **realised** series charges the two fixed fee terms on, and it overrides the `fa` of the fee itself. `nothing` inherits that fee's clock, which is the library's original behaviour. A [`FirstObservationFees`](@ref) charges the two terms on the first observation of the fold, and an [`AmortisedFees`](@ref) spreads them over the fold. The field reaches the fit not at all, so the optimiser keeps pricing the fee the way its own objective must.

## Validation

  - `train_size` and `purged_size` must be non-empty, non-negative, and finite.
  - `test_size` must be non-empty, greater than zero, and finite.
  - `purged_size < train_size`, because the purge is taken out of the training window.

The rule `train_size < T`, where `T` is the number of observations, belongs to the data rather
than to the estimator, so [`Base.split`](@ref) checks it.

# Examples

```jldoctest
julia> IndexWalkForward(100, 20; purged_size = 5, expand_train = true, reduce_test = false)
IndexWalkForward
         train_size ┼ Int64: 100
          test_size ┼ Int64: 20
        purged_size ┼ Int64: 5
       expand_train ┼ Bool: true
        reduce_test ┼ Bool: false
                 wd ┼ nothing
                pws ┼ nothing
                 fa ┼ nothing
  store_weight_path ┼ Bool: false
             strict ┴ Bool: false
```

# Related

  - [`cross_val_predict`](@ref)
  - [`search_cross_validation`](@ref)
  - [`AbstractWalkForwardEstimator`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`n_splits`](@ref)

# References

  - $(ref_dict[:cajas2025]) Section 15.1.
  - $(ref_dict[:lopezdeprado2018]) Chapter 7.
"""
@concrete struct IndexWalkForward <: AbstractWalkForwardEstimator
    """
    $(field_dict[:train_size])
    """
    train_size
    """
    $(field_dict[:test_size])
    """
    test_size
    """
    $(field_dict[:purged_size])
    """
    purged_size
    """
    $(field_dict[:expand_train])
    """
    expand_train
    """
    $(field_dict[:reduce_test])
    """
    reduce_test
    """
    $(field_dict[:wd])
    """
    wd
    """
    $(field_dict[:pws])
    """
    pws
    """
    $(field_dict[:fa_cv])
    """
    fa
    """
    $(field_dict[:store_weight_path])
    """
    store_weight_path
    """
    $(field_dict[:cv_strict])
    """
    strict
    function IndexWalkForward(train_size::Integer, test_size::Integer, purged_size::Integer,
                              expand_train::Bool, reduce_test::Bool,
                              wd::Option{<:AbstractWeightDrift},
                              pws::Option{<:AbstractPreviousWeightsSource},
                              fa::Option{<:AbstractFeeAmortisation},
                              store_weight_path::Bool, strict::Bool)
        assert_nonempty_gt0_finite_val(test_size, :test_size)
        assert_nonempty_nonneg_finite_val(train_size, :train_size)
        assert_nonempty_nonneg_finite_val(purged_size, :purged_size)
        @argcheck(purged_size < train_size,
                  DomainError(purged_size,
                              "purged_size ($purged_size) must be less than train_size ($train_size), because the purge is taken out of the training window"))
        return new{typeof(train_size), typeof(test_size), typeof(purged_size),
                   typeof(expand_train), typeof(reduce_test), typeof(wd), typeof(pws),
                   typeof(fa), typeof(store_weight_path), typeof(strict)}(train_size,
                                                                          test_size,
                                                                          purged_size,
                                                                          expand_train,
                                                                          reduce_test, wd,
                                                                          pws, fa,
                                                                          store_weight_path,
                                                                          strict)
    end
end
function IndexWalkForward(train_size::Integer, test_size::Integer; purged_size::Integer = 0,
                          expand_train::Bool = false, reduce_test::Bool = false,
                          wd::Option{<:AbstractWeightDrift} = nothing,
                          pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                          fa::Option{<:AbstractFeeAmortisation} = nothing,
                          store_weight_path::Bool = false, strict::Bool = false)
    return IndexWalkForward(train_size, test_size, purged_size, expand_train, reduce_test,
                            wd, pws, fa, store_weight_path, strict)
end
"""
    OnlineIndexWalkForward(
        train_size::Integer,
        test_size::Integer;
        purged_size::Integer = 0,
        reduce_test::Bool = false,
        wd::Option{<:AbstractWeightDrift} = nothing,
        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> Online{<:IndexWalkForward}

Build the Online Scheme of an [`IndexWalkForward`](@ref): the scheme wrapped in [`Online`](@ref), under which the fold loop fits each fold by the online step instead of a refit.

The keywords are the scheme's, minus `expand_train`, which is set `true`: a fold cannot un-fold an observation, so an online run is expanding by construction, and the mismatch a rolling window would be cannot be written. A rolling window computed online is the estimator's to declare, through `Online(pe; max_history = train_size - purged_size)` on the prior. This constructor is the only way to build the wrapped scheme; `Online(cv)` by hand is refused with an error that names it.

Under the Online Scheme the loop takes its online arm, [`online_folds`](@ref). It resolves every [`Online`](@ref) wrapper in the estimator through [`update_online_estimator`](@ref), folds the first training window in with [`partial_fit!`](@ref), and then, per fold, folds only the rows the training window has gained since the last fold and reads the estimator out through `optimise(opt)`. The estimator is threaded from fold to fold, so fold `i` never re-reads the rows fold `i - 1` read, and the run reaches the weights of the batch expanding-window scheme, `IndexWalkForward(train_size, test_size; purged_size, expand_train = true)`, fold for fold.

The loop starts cold: an estimator carrying a partial-fit state at entry is refused with an error that names it. A [`TimeDependent`](@ref) schedule of the prior, or of the optimiser itself, replaces the value that carries the state. At a fold whose entry is the entry of the last fold, the loop steps it. At any other fold the loop fits the new entry again from every row that the fold trains on, see [`swap_step_schedules`](@ref). Each fold gives the weights of its batch fit. A schedule on any other field composes with no rule.

# Examples

```jldoctest
julia> OnlineIndexWalkForward(100, 20; purged_size = 5)
Online
          est ┼ IndexWalkForward
              │          train_size ┼ Int64: 100
              │           test_size ┼ Int64: 20
              │         purged_size ┼ Int64: 5
              │        expand_train ┼ Bool: true
              │         reduce_test ┼ Bool: false
              │                  wd ┼ nothing
              │                 pws ┼ nothing
              │                  fa ┼ nothing
              │   store_weight_path ┼ Bool: false
              │              strict ┴ Bool: false
  max_history ┴ nothing
```

# Related

  - [`IndexWalkForward`](@ref)
  - [`Online`](@ref)
  - [`OnlineDateWalkForward`](@ref)
  - [`OnlineHindsightSplit`](@ref)
  - [`online_folds`](@ref)
  - [`folds_are_stepped`](@ref)
  - [`Resume`](@ref)
"""
function OnlineIndexWalkForward(train_size::Integer, test_size::Integer;
                                purged_size::Integer = 0, reduce_test::Bool = false,
                                wd::Option{<:AbstractWeightDrift} = nothing,
                                pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                                fa::Option{<:AbstractFeeAmortisation} = nothing,
                                store_weight_path::Bool = false, strict::Bool = false)
    cv = IndexWalkForward(train_size, test_size, purged_size, true, reduce_test, wd, pws,
                          fa, store_weight_path, strict)
    return Online{typeof(cv), Nothing}(cv, nothing)
end
"""
    Base.split(iwf::IndexWalkForward, rd::Prices_RR) -> WalkForwardResult

Split the returns data `rd` into sequential walk-forward folds using integer observation
indices. Each fold advances the test window by `test_size` observations.

# Arguments

  - `iwf::IndexWalkForward`: Index-based walk-forward cross-validation estimator.
  - `rd`: Returns-level or price-level data to split ([`Prices_RR`](@ref)).

# Validation

  - `train_size < T`, where `T` is the number of observations in `rd`.

# Returns

  - `WalkForwardResult`: Result containing train and test index ranges for each fold.

# Related

  - [`IndexWalkForward`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`n_splits`](@ref)
"""
function Base.split(iwf::IndexWalkForward, rd::Prices_RR)
    (; expand_train, reduce_test) = iwf
    T = cv_nobs(rd)
    train_size, test_size, purged_size = size_in_rows.((iwf.train_size, iwf.test_size,
                                                        iwf.purged_size), T)
    @argcheck(train_size < T,
              DomainError(iwf.train_size,
                          "train_size ($(iwf.train_size)) must be less than T ($T)"))
    idx = 1:T
    test_start = train_size
    train_indices = Vector{typeof(idx)}(undef, 0)
    test_indices = Vector{typeof(idx)}(undef, 0)
    while test_start < T
        full = test_size <= T - test_start
        if !full && !reduce_test
            break
        end
        test_end = full ? test_start + test_size : T
        train_start = expand_train ? 1 : test_start - train_size + 1
        push!(test_indices, idx[(test_start + 1):test_end])
        push!(train_indices, idx[train_start:(test_start - purged_size)])
        test_start = test_end
    end

    return WalkForwardResult(; train_idx = train_indices, test_idx = test_indices)
end
"""
    n_splits(cv, rd::Prices_RR)
    n_splits(cv)

Return the number of cross-validation splits (folds) that would be produced by `cv` for the given returns data `rd`.

# Arguments

  - `cv`: A cross-validation estimator or result (e.g. [`KFold`](@ref), [`IndexWalkForward`](@ref), [`DateWalkForward`](@ref), [`CombinatorialCrossValidation`](@ref), [`MultipleRandomised`](@ref), or their corresponding result types).
  - `rd`: Returns-level or price-level data used to determine the number of splits ([`Prices_RR`](@ref)).

# Validation

  - For an [`IndexWalkForward`](@ref), `train_size < T`, where `T` is the number of observations in `rd`. This is the rule [`Base.split`](@ref) checks, so the count and the split agree on data too short to test.

# Returns

  - `Integer`: The number of folds.

# Related

  - [`KFold`](@ref)
  - [`IndexWalkForward`](@ref)
  - [`DateWalkForward`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`CombinatorialCrossValidation`](@ref)
"""
function n_splits(iwf::IndexWalkForward, rd::Prices_RR)
    T = cv_nobs(rd)
    train_size, test_size = size_in_rows.((iwf.train_size, iwf.test_size), T)
    # The same rule `split` checks, so the two never disagree on short data: without it a
    # `train_size` of `T` or more gives a count of zero or less where `split` refuses.
    @argcheck(train_size < T,
              DomainError(iwf.train_size,
                          "train_size ($(iwf.train_size)) must be less than T ($T)"))
    N = T - train_size
    return iwf.reduce_test ? cld(N, test_size) : div(N, test_size)
end
function calibrates_out_of_fold(iwf::IndexWalkForward, rd::ReturnsResult)::Bool
    T = cv_nobs(rd)
    return iwf.train_size < T && (iwf.reduce_test || iwf.test_size <= T - iwf.train_size)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for date adjustment estimators in walk-forward cross-validation.

Subtypes implement specific strategies for adjusting dates used in walk-forward splits. A subtype
reaches a [`DateWalkForward`](@ref) through its `adjuster` field, whose type bound is
[`DateAdjType`](@ref). The default `adjuster` is `identity`, which keeps every date of the range.

# Interfaces

To implement a new date adjuster, subtype `AbstractDateAdjusterEstimator` and make an instance callable as below.

## Call

  - `(a::MyDateAdjuster)(dates::AbstractVector{<:Dates.TimeType}) -> AbstractVector{<:Dates.TimeType}`: The dates that the test windows of the split align to.

### Arguments

  - `a`: The date adjuster.
  - `dates`: The dates of a schedule that steps by the `period` of the [`DateWalkForward`](@ref) from the first timestamp of the data. The caller `walk_forward_date_range` extends the schedule past the last timestamp when the `period_offset` is negative. When it is positive, the caller calls the adjuster a second time, with the same schedule extended before the first timestamp.

### Returns

  - `dates::AbstractVector{<:Dates.TimeType}`: The adjusted dates. They must stay sorted in increasing order, because `date_index_positions` reads them in order and stops at the first date after the last timestamp. The caller adds the `period_offset` to each date after the call. Then it checks that the dates are sorted, and raises an `ArgumentError` when they are not.

# Examples

A date adjuster that moves a date on a weekend to the next Monday.

```jldoctest
julia> struct NextWeekday <: PortfolioOptimisers.AbstractDateAdjusterEstimator end

julia> function (::NextWeekday)(dates)
           return unique!([Dates.dayofweek(d) > 5 ? d + Dates.Day(8 - Dates.dayofweek(d)) : d
                           for d in dates])
       end

julia> NextWeekday()(Dates.Date(2024, 1, 5):Dates.Day(1):Dates.Date(2024, 1, 8))
2-element Vector{Date}:
 2024-01-05
 2024-01-08

julia> DateWalkForward(252, 21; adjuster = NextWeekday()).adjuster
NextWeekday()
```

# Related

  - [`DateWalkForward`](@ref)
  - [`DateAdjType`](@ref)
  - [`walk_forward_date_range`](@ref)
  - [`date_index_positions`](@ref)
"""
abstract type AbstractDateAdjusterEstimator <: AbstractEstimator end
"""
    const DatesUnionPeriod = Union{Dates.Period, Dates.CompoundPeriod}

Alias for a Dates period or compound period.

Used internally to accept either simple date periods (e.g., `Dates.Month(1)`) or compound periods (e.g., `Dates.Month(1) + Dates.Day(1)`) as date offsets in walk-forward cross-validation.

# Related

  - [`IntPeriodDateRange`](@ref)
  - [`DateWalkForward`](@ref)
"""
const DatesUnionPeriod = Union{Dates.Period, Dates.CompoundPeriod}
"""
    const IntPeriodDateRange = Union{Integer, DatesUnionPeriod}

Alias for an integer or date period used to specify window sizes.

Matches either a plain integer (number of observations) or a date period ([`DatesUnionPeriod`](@ref)) for walk-forward cross-validation splits.

# Related

  - [`DatesUnionPeriod`](@ref)
  - [`DateWalkForward`](@ref)
"""
const IntPeriodDateRange = Union{Integer, DatesUnionPeriod}
"""
    const DateAdjType = Union{Function, AbstractDateAdjusterEstimator}

Alias for a date adjustment function or estimator.

Matches either a plain `Function` or an [`AbstractDateAdjusterEstimator`](@ref) for adjusting dates in walk-forward cross-validation.

# Related

  - [`AbstractDateAdjusterEstimator`](@ref)
  - [`DateWalkForward`](@ref)
"""
const DateAdjType = Union{Function, AbstractDateAdjusterEstimator}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that the period `p` moves a date forward.

A `Dates.Period` must be greater than zero. A `Dates.CompoundPeriod` must hold at least one positive part, so a form such as `Month(1) - Day(1)` passes. A compound period whose parts are all zero or negative moves no date forward.

# Arguments

  - `p`: The period to check ([`DatesUnionPeriod`](@ref)).
  - $(arg_dict[:sym_msg])

# Validation

  - A positive period, as above, which raises a `DomainError` that names `sym` and `p`.

# Returns

  - `nothing`.

# Related

  - [`DateWalkForward`](@ref)
  - [`DatesUnionPeriod`](@ref)
"""
function assert_positive_period(p::DatesUnionPeriod, sym::Sym_Str)::Nothing
    parts = isa(p, Dates.CompoundPeriod) ? p.periods : (p,)
    @argcheck(any(x -> x > zero(x), parts),
              DomainError(p,
                          "$sym ($p) must be a positive period, so that it moves a date forward"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Implements date-based walk-forward cross-validation for time series, supporting flexible windowing, purging, and custom date adjustment.

`purged_size` drops the last `purged_size` rows of each training window. This opens a gap of that many observations before the test window, and removes the training rows whose labels reach into the test period. The test window itself is not shortened, so `purged_size` must be smaller than the training window.

A range of `ZonedDateTime` timestamps of TimeZones.jl steps by `period` under the rules of TimeZones.jl. A calendar period, such as `Dates.Day(1)` or `Dates.Month(1)`, keeps the wall-clock time across a change to or from daylight saving time. A fixed period, such as `Dates.Hour(24)`, adds an absolute duration, so the wall-clock time of the range moves by one hour at the change. Then each date of the range after the change is one hour away from its observation. For daily observations at noon, a range date falls at 13:00 after the change to daylight saving time, and `previous = false` maps it to the observation of the next day. Use a calendar period for zoned timestamps.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DateWalkForward(
        train_size::IntPeriodDateRange,
        test_size::Integer;
        period::DatesUnionPeriod = Dates.Day(1),
        period_offset::Option{<:DatesUnionPeriod} = nothing,
        purged_size::Integer = 0,
        adjuster::DateAdjType = identity,
        previous::Bool = false,
        expand_train::Bool = false,
        reduce_test::Bool = false,
        wd::Option{<:AbstractWeightDrift} = nothing,
        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> DateWalkForward

Positional and keyword arguments correspond to the struct's fields.

## Online form

The scheme refits every fold from its training window. Its online form, under which the fold loop warms one estimator up on the first training window and then folds each fold's new observations into it, is the Online Scheme [`OnlineDateWalkForward`](@ref) builds: the same keywords minus `expand_train`, which it sets `true`, because a fold cannot un-fold an observation.

## Weight drift and previous weights

Each switch is `nothing` by default. An unset `pws` follows `wd`, so `wd` alone gives a consistent pair of the series and the previous weights.

`wd` is the Weight Drift of the scheme. `nothing` reads a fold's return series as `X * w` net of fees, at the target weights of that fold. A [`SelfFinancingDrift`](@ref) reads the series as the wealth ratio of the drifted holdings instead. `store_weight_path` makes the fold store the weight path it computed, which a reader otherwise rebuilds on demand. `strict` decides what a **Held Gap** does: an asset that delists inside a test window carries a non-zero weight and a missing return, and the fold zeroes that pair and warns, or refuses with an `ArgumentError` under `strict`.

`pws` is the Previous-Weights Source. A [`TargetWeights`](@ref) threads the target weights of the previous fold into the next one. A [`DriftedWeights`](@ref) threads the weights held after the last observation of the previous fold instead, so a turnover, a tracking or a fee estimator measures the trades a fund places rather than the change in the decision. A fold enumeration of this scheme is a timeline, so the source has a previous fold to read.

`nothing` follows `wd`, through [`resolve_previous_weights_source`](@ref): the target weights when `wd` is `nothing`, and the drifted weights when `wd` is set. If the series drifts, the fund holds the drifted weights at the end of the fold, so the next trade starts there. An explicit `pws` overrides the rule. `wd` with `pws = TargetWeights()` drifts the series and still measures the change in the decision, which separates the turnover of the decision from the turnover the fund executes. The table of [`AbstractPreviousWeightsSource`](@ref) gives the four settings of `wd` and `pws`.

## Fee clock

`fa` is the clock the fold's **realised** series charges the two fixed fee terms on, and it overrides the `fa` of the fee itself. `nothing` inherits that fee's clock, which is the library's original behaviour. A [`FirstObservationFees`](@ref) charges the two terms on the first observation of the fold, and an [`AmortisedFees`](@ref) spreads them over the fold. The field reaches the fit not at all, so the optimiser keeps pricing the fee the way its own objective must.

## Validation

  - `test_size` must be non-empty, greater than zero, and finite.
  - `purged_size` must be non-empty, non-negative, and finite.
  - If `train_size` is an integer, it must be non-empty, greater than zero, and finite. A training window of zero dates holds no observation.
  - If `train_size` is a period, it must be positive, through [`assert_positive_period`](@ref). A training window of a zero or a negative period holds no observation.
  - `period` must be positive, through [`assert_positive_period`](@ref). A zero step gives no date range, and a negative step gives an empty one.
  - [`Base.split(dwf::DateWalkForward, rd::Prices_RR)`](@ref) and [`n_splits`](@ref) throw an [`IsEmptyError`](@ref) if a fold of the data has a training window that is empty after the purge. They drop a fold whose test window holds no observation, which happens when many dates of the range map to one timestamp, for example the two days of a weekend under a daily `period` over business-day data.

# Examples

```jldoctest
julia> DateWalkForward(252, 21; period = Dates.Day(1), purged_size = 5, expand_train = true)
DateWalkForward
         train_size ┼ Int64: 252
          test_size ┼ Int64: 21
             period ┼ Dates.Day: Dates.Day(1)
      period_offset ┼ nothing
        purged_size ┼ Int64: 5
           adjuster ┼ typeof(identity): identity
           previous ┼ Bool: false
       expand_train ┼ Bool: true
        reduce_test ┼ Bool: false
                 wd ┼ nothing
                pws ┼ nothing
                 fa ┼ nothing
  store_weight_path ┼ Bool: false
             strict ┴ Bool: false
```

# Related

  - [`cross_val_predict`](@ref)
  - [`search_cross_validation`](@ref)
  - [`AbstractWalkForwardEstimator`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`OnlineDateWalkForward`](@ref)
  - [`n_splits`](@ref)

# References

  - $(ref_dict[:cajas2025]) Section 15.1.
  - $(ref_dict[:lopezdeprado2018]) Chapter 7.
"""
@concrete struct DateWalkForward <: AbstractWalkForwardEstimator
    """
    $(field_dict[:train_size])
    """
    train_size
    """
    $(field_dict[:test_size])
    """
    test_size
    """
    $(field_dict[:period])
    """
    period
    """
    $(field_dict[:period_offset])
    """
    period_offset
    """
    $(field_dict[:purged_size])
    """
    purged_size
    """
    $(field_dict[:adjuster])
    """
    adjuster
    """
    $(field_dict[:previous])
    """
    previous
    """
    $(field_dict[:expand_train])
    """
    expand_train
    """
    $(field_dict[:reduce_test])
    """
    reduce_test
    """
    $(field_dict[:wd])
    """
    wd
    """
    $(field_dict[:pws])
    """
    pws
    """
    $(field_dict[:fa_cv])
    """
    fa
    """
    $(field_dict[:store_weight_path])
    """
    store_weight_path
    """
    $(field_dict[:cv_strict])
    """
    strict
    function DateWalkForward(train_size::IntPeriodDateRange, test_size::Integer,
                             period::DatesUnionPeriod,
                             period_offset::Option{<:DatesUnionPeriod},
                             purged_size::Integer, adjuster::DateAdjType, previous::Bool,
                             expand_train::Bool, reduce_test::Bool,
                             wd::Option{<:AbstractWeightDrift},
                             pws::Option{<:AbstractPreviousWeightsSource},
                             fa::Option{<:AbstractFeeAmortisation}, store_weight_path::Bool,
                             strict::Bool)
        assert_nonempty_gt0_finite_val(test_size, :test_size)
        if isa(train_size, Integer)
            assert_nonempty_gt0_finite_val(train_size, :train_size)
        else
            assert_positive_period(train_size, :train_size)
        end
        assert_positive_period(period, :period)
        assert_nonempty_nonneg_finite_val(purged_size, :purged_size)
        return new{typeof(train_size), typeof(test_size), typeof(period),
                   typeof(period_offset), typeof(purged_size), typeof(adjuster),
                   typeof(previous), typeof(expand_train), typeof(reduce_test), typeof(wd),
                   typeof(pws), typeof(fa), typeof(store_weight_path), typeof(strict)}(train_size,
                                                                                       test_size,
                                                                                       period,
                                                                                       period_offset,
                                                                                       purged_size,
                                                                                       adjuster,
                                                                                       previous,
                                                                                       expand_train,
                                                                                       reduce_test,
                                                                                       wd,
                                                                                       pws,
                                                                                       fa,
                                                                                       store_weight_path,
                                                                                       strict)
    end
end
function DateWalkForward(train_size::IntPeriodDateRange, test_size::Integer;
                         period::DatesUnionPeriod = Dates.Day(1),
                         period_offset::Option{<:DatesUnionPeriod} = nothing,
                         purged_size::Integer = 0, adjuster::DateAdjType = identity,
                         previous::Bool = false, expand_train::Bool = false,
                         reduce_test::Bool = false,
                         wd::Option{<:AbstractWeightDrift} = nothing,
                         pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                         fa::Option{<:AbstractFeeAmortisation} = nothing,
                         store_weight_path::Bool = false, strict::Bool = false)
    return DateWalkForward(train_size, test_size, period, period_offset, purged_size,
                           adjuster, previous, expand_train, reduce_test, wd, pws, fa,
                           store_weight_path, strict)
end
"""
    OnlineDateWalkForward(
        train_size::IntPeriodDateRange,
        test_size::Integer;
        period::DatesUnionPeriod = Dates.Day(1),
        period_offset::Option{<:DatesUnionPeriod} = nothing,
        purged_size::Integer = 0,
        adjuster::DateAdjType = identity,
        previous::Bool = false,
        reduce_test::Bool = false,
        wd::Option{<:AbstractWeightDrift} = nothing,
        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> Online{<:DateWalkForward}

Build the Online Scheme of a [`DateWalkForward`](@ref): the scheme wrapped in [`Online`](@ref), under which the fold loop fits each fold by the online step instead of a refit.

The keywords are the scheme's, minus `expand_train`, which is set `true`: a fold cannot un-fold an observation, so an online run is expanding by construction, and the mismatch a rolling window would be cannot be written. A rolling window computed online is the estimator's to declare, through `Online(pe; max_history = …)` on the prior, with the cap the window's rows count to. This constructor is the only way to build the wrapped scheme; `Online(cv)` by hand is refused with an error that names it. What the loop does under it is what [`OnlineIndexWalkForward`](@ref) describes, over the folds the date scheme cuts.

# Examples

```jldoctest
julia> OnlineDateWalkForward(252, 21; purged_size = 5)
Online
          est ┼ DateWalkForward
              │          train_size ┼ Int64: 252
              │           test_size ┼ Int64: 21
              │              period ┼ Dates.Day: Dates.Day(1)
              │       period_offset ┼ nothing
              │         purged_size ┼ Int64: 5
              │            adjuster ┼ typeof(identity): identity
              │            previous ┼ Bool: false
              │        expand_train ┼ Bool: true
              │         reduce_test ┼ Bool: false
              │                  wd ┼ nothing
              │                 pws ┼ nothing
              │                  fa ┼ nothing
              │   store_weight_path ┼ Bool: false
              │              strict ┴ Bool: false
  max_history ┴ nothing
```

# Related

  - [`DateWalkForward`](@ref)
  - [`Online`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`OnlineHindsightSplit`](@ref)
  - [`online_folds`](@ref)
  - [`folds_are_stepped`](@ref)
"""
function OnlineDateWalkForward(train_size::IntPeriodDateRange, test_size::Integer;
                               period::DatesUnionPeriod = Dates.Day(1),
                               period_offset::Option{<:DatesUnionPeriod} = nothing,
                               purged_size::Integer = 0, adjuster::DateAdjType = identity,
                               previous::Bool = false, reduce_test::Bool = false,
                               wd::Option{<:AbstractWeightDrift} = nothing,
                               pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                               fa::Option{<:AbstractFeeAmortisation} = nothing,
                               store_weight_path::Bool = false, strict::Bool = false)
    cv = DateWalkForward(train_size, test_size, period, period_offset, purged_size,
                         adjuster, previous, true, reduce_test, wd, pws, fa,
                         store_weight_path, strict)
    return Online{typeof(cv), Nothing}(cv, nothing)
end
"""
    schedule_date(ti::Dates.TimeType, period::Dates.Period, k::Integer)
    schedule_date(ti::Dates.TimeType, period::Dates.CompoundPeriod, k::Integer)

Return the date `k` steps of `period` after `ti`, or before it when `k` is negative.

The step counts from `ti` and not from the date before it, as the element of a date range does. A calendar step from the last day of a month does not drift: two steps of `Dates.Month(1)` after 2024-01-31 give 2024-03-31. A compound period adds `k` times each of its parts, in their order.

# Arguments

  - `ti`: Date from which the steps count.
  - `period`: Step ([`DatesUnionPeriod`](@ref)).
  - `k`: Number of steps, of either sign.

# Returns

  - The date.

# Related

  - [`forward_schedule`](@ref)
  - [`backward_schedule`](@ref)
"""
function schedule_date(ti::Dates.TimeType, period::Dates.Period, k::Integer)
    return ti + k * period
end
function schedule_date(ti::Dates.TimeType, period::Dates.CompoundPeriod, k::Integer)
    return foldl((d, p) -> d + k * p, Dates.periods(period); init = ti)
end
"""
    forward_schedule(ti::Dates.TimeType, period::Dates.Period, tf::Dates.TimeType)
    forward_schedule(ti::Dates.TimeType, period::Dates.CompoundPeriod, tf::Dates.TimeType)

Return the dates `ti`, `ti + period`, `ti + 2 * period` and so on, up to `tf`.

A `Dates.Period` gives the range `ti:period:tf`. No date range takes a compound step, so a `Dates.CompoundPeriod` gives a vector.

# Arguments

  - `ti`: First date.
  - `period`: Step ([`DatesUnionPeriod`](@ref)).
  - `tf`: Last date that the schedule can hold.

# Validation

  - Each step of a compound period moves the date forward, else a `DomainError` is thrown. `Dates.Month(1) - Dates.Day(31)` moves back from a month of 30 days.

# Returns

  - The dates, in increasing order.

# Related

  - [`schedule_date`](@ref)
  - [`backward_schedule`](@ref)
  - [`walk_forward_date_range`](@ref)
"""
function forward_schedule(ti::Dates.TimeType, period::Dates.Period, tf::Dates.TimeType)
    return ti:period:tf
end
function forward_schedule(ti::Dates.TimeType, period::Dates.CompoundPeriod,
                          tf::Dates.TimeType)
    dates = [ti]
    date = schedule_date(ti, period, 1)
    while date <= tf
        @argcheck(date > last(dates),
                  DomainError(period,
                              "the period $period of the walk forward does not move the date $(last(dates)) forward"))
        push!(dates, date)
        date = schedule_date(ti, period, length(dates))
    end
    return dates
end
"""
    backward_schedule(ti::Dates.TimeType, period::DatesUnionPeriod,
                      period_offset::DatesUnionPeriod)

Return the dates `ti - period`, `ti - 2 * period` and so on, down to the first date that `period_offset` leaves before `ti`.

A positive offset can move a date before `ti` into the data. The dates before `ti` lie on the schedule of `ti`. The result holds one date that the offset leaves before `ti`, because an `adjuster` can move that date forward.

The stop compares the moved date with `ti`. The date `ti - period_offset` is not that bound for a calendar offset, because the end of a month clamps the day. For example, 2024-03-01 less `Dates.Month(2) + Dates.Day(3)` is 2023-12-29. But the offset moves the earlier 2023-12-27 to 2024-03-01.

# Arguments

  - `ti`: First date of the schedule. The result does not hold it.
  - `period`: Step ([`DatesUnionPeriod`](@ref)).
  - `period_offset`: Positive offset that moves the dates.

# Validation

  - Each step moves the date back, else a `DomainError` is thrown.

# Returns

  - `Vector{<:Dates.TimeType}`: The dates, in increasing order.

# Related

  - [`schedule_date`](@ref)
  - [`forward_schedule`](@ref)
  - [`walk_forward_date_range`](@ref)
"""
function backward_schedule(ti::Dates.TimeType, period::DatesUnionPeriod,
                           period_offset::DatesUnionPeriod)
    dates = [ti]
    while last(dates) + period_offset >= ti
        date = schedule_date(ti, period, -length(dates))
        @argcheck(date < last(dates),
                  DomainError(period,
                              "the period $period of the walk forward does not move the date $(last(dates)) back"))
        push!(dates, date)
    end
    return reverse!(dates)[1:(end - 1)]
end
"""
    schedule_end(ti::Dates.TimeType, period::DatesUnionPeriod,
                 period_offset::DatesUnionPeriod, te::Dates.TimeType)

Return the last date of the schedule from `ti` that lies in the data, or that `period_offset` moves into the data.

A negative offset moves a date after `te` back into the data. The function steps past `te` while the moved date stays in the data. The date `te - period_offset` is not the end for a calendar offset, because the end of a month clamps the day. For example, 2024-03-29 and 2024-03-31 minus `Dates.Month(1)` both give 2024-02-29.

# Arguments

  - `ti`: First date of the schedule.
  - `period`: Step ([`DatesUnionPeriod`](@ref)).
  - `period_offset`: Offset that moves the dates.
  - `te`: Last timestamp of the data.

# Returns

  - The date.

# Related

  - [`schedule_date`](@ref)
  - [`forward_schedule`](@ref)
  - [`walk_forward_date_range`](@ref)
"""
function schedule_end(ti::Dates.TimeType, period::DatesUnionPeriod,
                      period_offset::DatesUnionPeriod, te::Dates.TimeType)
    schedule = forward_schedule(ti, period, te)
    tf = last(schedule)
    k = length(schedule)
    date = schedule_date(ti, period, k)
    # The first test ends the loop for a compound period that moves a date back.
    while tf < date && date + period_offset <= te
        tf = date
        k += 1
        date = schedule_date(ti, period, k)
    end
    return tf
end
"""
    walk_forward_date_range(ts::AbstractVector, period::DatesUnionPeriod,
                            period_offset::Nothing, adjuster::DateAdjType)
    walk_forward_date_range(ts::AbstractVector, period::DatesUnionPeriod,
                            period_offset::DatesUnionPeriod, adjuster::DateAdjType)

Build the dates that a [`DateWalkForward`](@ref) estimator walks over the timestamps `ts`.

The schedule starts at `ts[1]`, steps by `period` and ends at `ts[end]`. The `adjuster` then moves its dates. A `period_offset` moves each adjusted date by the same amount, so the dates with no offset, moved by it, are all in the result.

A date outside the data can move into the data, and the schedule grows at one end for it:

  - Under a negative offset, it ends at the last date that the offset moves to `ts[end]` or before it ([`schedule_end`](@ref)).
  - Under a positive offset, it extends back before `ts[1]` on the same schedule ([`backward_schedule`](@ref)). The `adjuster` gets this longer schedule in a second call. Only a date in the data that comes before the first date of the first call joins the result. An `adjuster` can move `ts[1]` back, as the first day of a month does, and that date stays.

A sum of a date and a period is monotone in the date, so the offset keeps the order of the dates. The function checks the order last, because an `adjuster` of the caller can break it.

# Arguments

  - `ts`: Sorted timestamp vector ([`cv_timestamps`](@ref)).
  - `period`: Step of the schedule.
  - `period_offset`: Offset applied to every adjusted date, or `nothing`.
  - `adjuster`: Function applied to the dates before the offset, e.g. a business-day adjuster.

# Validation

  - The dates are sorted in increasing order, else an `ArgumentError` is thrown.

# Returns

  - The dates walked by [`Base.split`](@ref) and [`n_splits`](@ref).

# Related

  - [`DateWalkForward`](@ref)
  - [`forward_schedule`](@ref)
  - [`backward_schedule`](@ref)
  - [`schedule_end`](@ref)
  - [`date_index_positions`](@ref)
"""
function walk_forward_date_range(ts::AbstractVector, period::DatesUnionPeriod, ::Nothing,
                                 adjuster::DateAdjType)
    dates = adjuster(forward_schedule(ts[1], period, ts[end]))
    assert_sorted_dates(dates, adjuster)
    return dates
end
function walk_forward_date_range(ts::AbstractVector, period::DatesUnionPeriod,
                                 period_offset::DatesUnionPeriod, adjuster::DateAdjType)
    ti = ts[1]
    schedule = forward_schedule(ti, period,
                                schedule_end(ti, period, period_offset, ts[end]))
    # Each date takes the offset. A range plus a period keeps its step from the moved start, and a
    # calendar step can then miss a date: `(2020-12-22):Month(1):(2021-02-19)` has no 2021-02-19.
    dates = [d + period_offset for d in adjuster(schedule)]
    if ti + period_offset > ti
        # The second call reads the whole schedule, and not the dates before `ts[1]` alone. An
        # adjuster can drop the dates after the last one that it gets.
        schedule = vcat(backward_schedule(ti, period, period_offset), schedule)
        lead = [d + period_offset for d in adjuster(schedule)]
        stop = Iterators.take(dates, 1)
        dates = vcat([d for d in lead if ti <= d && all(>(d), stop)], dates)
    end
    assert_sorted_dates(dates, adjuster)
    return dates
end
"""
    assert_sorted_dates(dates, adjuster::DateAdjType)

Assert that the dates of a walk forward are sorted in increasing order.

[`date_index_positions`](@ref) reads the dates in order and stops at the first one after the data. Dates out of order give test windows out of order with no message.

# Arguments

  - `dates`: The dates after the `adjuster` and the offset.
  - `adjuster`: The adjuster that the message names.

# Validation

  - `issorted(dates)`, else an `ArgumentError` is thrown.

# Returns

  - `nothing`.

# Related

  - [`walk_forward_date_range`](@ref)
"""
function assert_sorted_dates(dates, adjuster::DateAdjType)::Nothing
    @argcheck(issorted(dates),
              ArgumentError("the date range of the walk forward must be sorted in increasing order after the adjuster and the period_offset. The adjuster $(adjuster) returned dates out of order."))
    return nothing
end
"""
    date_index_positions(ts::AbstractVector, date_range, previous::Bool,
                         ::Type{T} = Int) where {T <: Integer}

Map every date of `date_range` to a position in the sorted timestamp vector `ts`.

A date that falls between two timestamps maps to the previous timestamp if `previous` is `true`, and
to the next timestamp if `previous` is `false`. A date before `ts[1]` maps to the first timestamp.
The mapping stops at the first date that falls after `ts[end]`, so the result is not longer than
`date_range`.

# Arguments

  - `ts`: Sorted timestamp vector ([`cv_timestamps`](@ref)).
  - `date_range`: Date range from [`walk_forward_date_range`](@ref).
  - `previous`: If `true`, a date between two timestamps takes the previous timestamp.
  - `T`: Element type of the returned vector.

# Returns

  - `Vector{T}`: Positions in `ts`, in the order of `date_range`.

# Related

  - [`DateWalkForward`](@ref)
  - [`walk_forward_date_range`](@ref)
"""
function date_index_positions(ts::AbstractVector, date_range, previous::Bool,
                              ::Type{T} = Int) where {T <: Integer}
    idx = Vector{T}(undef, 0)
    for date in date_range
        # A date after the data closes no window, whatever `previous` says.
        if date > ts[end]
            break
        end
        i = searchsortedlast(ts, date)
        if iszero(i) || !previous && ts[i] != date
            i += 1
        end
        push!(idx, i)
    end
    return idx
end
"""
    date_walk_forward_train_starts(train_size, ts::AbstractVector, date_range,
                                   idx::AbstractVector{<:Integer})

Return the row where the training window of each test start begins, one entry per position of
`idx`, and zero where no training window fits inside the data.

An `Integer` `train_size` counts dates of the range, so the training window of the test that starts
at the date in position `p` starts at the row of the date in position `p - train_size`. A `Period`
`train_size` is subtracted from the date in position `p`, and the training window starts at the last
timestamp on or before the result.

# Arguments

  - `train_size`: Training size of the [`DateWalkForward`](@ref) estimator.
  - `ts`: Sorted timestamp vector ([`cv_timestamps`](@ref)).
  - `date_range`: Date range from [`walk_forward_date_range`](@ref).
  - `idx`: Rows of the dates of the range, from [`date_index_positions`](@ref).

# Returns

  - `Vector{<:Integer}`: The first training row for each position of `idx`, or zero.

# Related

  - [`date_walk_forward_bounds`](@ref)
"""
function date_walk_forward_train_starts(train_size::Integer, ::AbstractVector, ::Any,
                                        idx::AbstractVector{<:Integer})
    # Compare before subtracting, so a large `train_size` cannot overflow.
    return [p > train_size ? idx[p - train_size] : zero(eltype(idx))
            for p in eachindex(idx)]
end
function date_walk_forward_train_starts(train_size::DatesUnionPeriod, ts::AbstractVector,
                                        date_range, idx::AbstractVector{<:Integer})
    return [searchsortedlast(ts, date - train_size)
            for date in Iterators.take(date_range, length(idx))]
end
"""
    date_walk_forward_rows(dwf::DateWalkForward, rd::Prices_RR) -> NTuple{4, <:AbstractVector}

Compute the rows of every fold that the date walk-forward `dwf` makes over the returns data `rd`, with no check of the training windows.

Fold `k` trains on `train_lo[k]:train_hi[k]` and tests on `test_lo[k]:test_hi[k]`. `train_lo` already
holds the start that `expand_train` sets, and `train_hi` is `test_lo` less `purged_size + 1`. Both
sizes take the type of the row count through [`size_in_rows`](@ref). `test_size` compares with the
count of the dates of the range, and `purged_size` with the count of the rows. The first test
starts at the first position whose training window starts inside the data
([`date_walk_forward_train_starts`](@ref)).

Two dates of the range can map to one timestamp, for example the two days of a weekend under a daily
`period` over business-day data. A fold whose test window holds no observation for this reason is
dropped. A fold can also have a training window that holds no observation, because of such a gap in
the timestamps or because of the purge. The function keeps that fold, and each caller has a rule for
it: [`date_walk_forward_bounds`](@ref) raises, and [`calibration_split`](@ref) leaves it out.

# Arguments

  - `dwf`: Date-based walk-forward estimator.
  - `rd`: Returns-level or price-level data with timestamps ([`Prices_RR`](@ref)).

# Validation

  - The timestamp vector ([`cv_timestamps`](@ref)) must not be `nothing`.
  - The timestamp vector must be in increasing order, else an `ArgumentError` is thrown.

# Returns

  - `(train_lo, train_hi, test_lo, test_hi)`: Four vectors with one entry per fold.

# Related

  - [`DateWalkForward`](@ref)
  - [`date_walk_forward_bounds`](@ref)
  - [`walk_forward_date_range`](@ref)
  - [`date_index_positions`](@ref)
"""
function date_walk_forward_rows(dwf::DateWalkForward, rd::Prices_RR)
    ts = cv_timestamps(rd)
    @argcheck(!isnothing(ts), IsNothingError)
    @argcheck(issorted(ts),
              ArgumentError("a DateWalkForward finds the rows of a date by a search over the timestamps, so the timestamps (ts) must be in increasing order. Sort the observations from the oldest to the newest."))
    (; train_size, period, period_offset, adjuster, previous, expand_train, reduce_test) = dwf
    T = cv_nobs(rd)
    tt = typeof(T)
    date_range = walk_forward_date_range(ts, period, period_offset, adjuster)
    idx = date_index_positions(ts, date_range, previous, tt)
    N = length(idx)
    # The range can hold more dates than the data holds rows.
    test_size = size_in_rows(dwf.test_size, N)
    purged_size = size_in_rows(dwf.purged_size, T)
    starts = date_walk_forward_train_starts(train_size, ts, date_range, idx)
    train_lo, train_hi, test_lo, test_hi = empty(idx), empty(idx), empty(idx), empty(idx)
    first_p = findfirst(!iszero, starts)
    if isnothing(first_p)
        return train_lo, train_hi, test_lo, test_hi
    end
    last_p = reduce_test ? N : N - test_size
    for p in first_p:test_size:last_p
        lo = idx[p]
        hi = test_size <= N - p ? idx[p + test_size] - 1 : T
        if hi < lo
            continue
        end
        push!(train_lo, expand_train ? one(tt) : starts[p])
        push!(train_hi, lo - purged_size - 1)
        push!(test_lo, lo)
        push!(test_hi, hi)
    end
    return train_lo, train_hi, test_lo, test_hi
end
"""
    date_walk_forward_bounds(dwf::DateWalkForward, rd::Prices_RR) -> NTuple{4, <:AbstractVector}

Compute the bounds of every fold that the date walk-forward `dwf` makes over the returns data `rd`, and refuse a fold with no training observation.

[`date_walk_forward_rows`](@ref) computes the folds.

# Arguments

  - `dwf`: Date-based walk-forward estimator.
  - `rd`: Returns-level or price-level data with timestamps ([`Prices_RR`](@ref)).

# Validation

  - The rules of [`date_walk_forward_rows`](@ref).
  - Every fold must have a training window that is not empty after `expand_train` and `purged_size`, else an [`IsEmptyError`](@ref) is thrown before a fold is returned.

# Returns

  - `(train_lo, train_hi, test_lo, test_hi)`: Four vectors with one entry per fold.

# Related

  - [`DateWalkForward`](@ref)
  - [`date_walk_forward_rows`](@ref)
"""
function date_walk_forward_bounds(dwf::DateWalkForward, rd::Prices_RR)
    train_lo, train_hi, test_lo, test_hi = date_walk_forward_rows(dwf, rd)
    (; train_size, period, purged_size, expand_train) = dwf
    for (a, b, c) in zip(train_lo, train_hi, test_lo)
        @argcheck(a <= b,
                  IsEmptyError("the training window of the fold whose test starts on $(cv_timestamps(rd)[c]) holds no observation (train_size = $train_size, period = $period, expand_train = $expand_train, purged_size = $purged_size). Increase train_size, or reduce purged_size."))
    end
    return train_lo, train_hi, test_lo, test_hi
end
"""
    Base.split(dwf::DateWalkForward, rd::Prices_RR) -> WalkForwardResult

Split the returns data `rd` into sequential walk-forward folds using date-aligned indices.

The test windows are aligned to the `period` date range and advance by `test_size` dates at a time.
An `Integer` `train_size` is a number of dates of the range. A `Period` `train_size` (e.g.
`Dates.Month(6)`) is subtracted from the first date of each test window, which gives a calendar
length to the training window. A fold whose test window holds no observation is dropped, which
happens when many dates of the range map to one timestamp. [`date_walk_forward_bounds`](@ref)
computes the folds.

# Arguments

  - `dwf::DateWalkForward`: Date-based walk-forward estimator.
  - `rd`: Returns-level or price-level data with timestamps ([`Prices_RR`](@ref)).

# Validation

  - The timestamp vector ([`cv_timestamps`](@ref)) must not be `nothing`, and it must be in increasing order.
  - Every fold must have a training window that is not empty after `expand_train` and
    `purged_size`, else an [`IsEmptyError`](@ref) is thrown.
  - The data must hold at least one fold, else [`WalkForwardResult`](@ref) throws an
    [`IsEmptyError`](@ref).

# Returns

  - `WalkForwardResult`: Result containing train and test index ranges for each fold.

# Related

  - [`DateWalkForward`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`n_splits`](@ref)
"""
function Base.split(dwf::DateWalkForward, rd::Prices_RR)
    train_lo, train_hi, test_lo, test_hi = date_walk_forward_bounds(dwf, rd)
    train_indices = [a:b for (a, b) in zip(train_lo, train_hi)]
    test_indices = [a:b for (a, b) in zip(test_lo, test_hi)]
    return WalkForwardResult(; train_idx = train_indices, test_idx = test_indices)
end
"""
    n_splits(dwf::DateWalkForward, rd::Prices_RR) -> Integer

Return the number of walk-forward folds that `dwf` produces for the returns data `rd`.

The count reads the same fold bounds as [`Base.split(dwf::DateWalkForward, rd::Prices_RR)`](@ref),
so it equals the number of folds that `split` returns. It throws where a fold has an empty training
window, as `split` does. Where the data holds no fold, it returns zero, and `split` throws an
[`IsEmptyError`](@ref).

# Arguments

  - `dwf::DateWalkForward`: Date-based walk-forward estimator.
  - `rd`: Returns-level or price-level data with timestamps ([`Prices_RR`](@ref)).

# Returns

  - `Integer`: The number of folds.

# Related

  - [`DateWalkForward`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`date_walk_forward_bounds`](@ref)
"""
function n_splits(dwf::DateWalkForward, rd::Prices_RR)
    return length(first(date_walk_forward_bounds(dwf, rd)))
end
function splits_by_date(::DateWalkForward)::Bool
    return true
end
function calibrates_out_of_fold(dwf::DateWalkForward, rd::ReturnsResult)::Bool
    return !isnothing(calibration_split(dwf, rd, Returns(true)))
end
function purge_empties_training(dwf::DateWalkForward, rd::ReturnsResult)::Bool
    train_lo, train_hi, test_lo, _ = date_walk_forward_rows(dwf, rd)
    # The window holds rows before the purge, and none after it.
    return any(((a, b, c),) -> b < a < c, zip(train_lo, train_hi, test_lo))
end
function calibration_split(dwf::DateWalkForward, rd::ReturnsResult,
                           usable::F)::Option{<:Tuple} where {F}
    train_lo, train_hi, test_lo, test_hi = date_walk_forward_rows(dwf, rd)
    # A fold with no training row trains no model, whatever took its rows.
    return usable_calibration_folds(range.(train_lo, train_hi), range.(test_lo, test_hi),
                                    (tr, te) -> !isempty(tr) && usable(tr, te))
end
"""
$(DocStringExtensions.TYPEDEF)

A cross-validator whose training set contains its test row by design: fold `t` trains on the rows through `t`, or on row `t` alone, and tests on row `t`.

`HindsightSplit` is the Hindsight Comparator rule of [`log_wealth_regret`](@ref) taken per row. An estimator run through it with [`cross_val_predict`](@ref) reads the row it is scored on before it is scored on it, which no causal scheme may do and which this scheme does by declaration, so that the run yields the per-row comparators dynamic regret is stated against. Under `expand_train = true` fold `t` trains on rows `1:t`: [`MeanRisk`](@ref) under [`LogarithmicReturn`](@ref) and [`MaximumReturn`](@ref), or [`BestConstantRebalancedPortfolio`](@ref), is then **be-the-leader**, the best constant rebalanced portfolio over the rows through `t` played on row `t`. Under `expand_train = false` fold `t` trains on row `t` alone: the top-1 [`ScoreSelector`](@ref) under [`RankRule`](@ref)`(; best = 1)` and [`MeanReturn`](@ref)`(; log_returns = true)` composed with [`EqualWeighted`](@ref) in a [`Pipeline`](@ref) is then the **per-period minimiser**, one-hot on the row's best asset, whose terminal wealth is ``\\prod_t \\max_i x_{t,i}`` over the price relatives ``x``. A ``K``-switch comparator is any piecewise-constant path the caller builds. The test window is one row, and every row from `start` to the last is a fold, so the scheme's rows are those of an [`IndexWalkForward`](@ref)`(start - 1, 1)` over the same data, and the two prediction results share the timestamps the regret verb demands.

The scheme is a walk-forward in every other respect: its folds are a timeline, it carries the Weight Drift, the Previous-Weights Source, the Fee Clock and the two flags of [`IndexWalkForward`](@ref), and [`fold_evaluation`](@ref) reads them. Its online form is [`OnlineHindsightSplit`](@ref), the prefix split under which the training windows are nested and the loop steps; the row-alone split has none.

A fold can train on one row: every fold of the row-alone split does, and so does the first fold of the prefix split at `start = 1`. The corrected covariance of one row is `NaN`, so a JuMP estimator under the default [`EmpiricalPrior`](@ref) throws there, in the `PositiveDefinite` step of its [`MatrixProcessing`](@ref). A comparator whose programme reads no covariance, such as [`MeanRisk`](@ref) under [`LogarithmicReturn`](@ref) and [`MaximumReturn`](@ref), fits one row under a prior that takes the uncorrected covariance and skips that step, `EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = Covariance(; ce = GeneralCovariance(; ce = StatsBase.SimpleCovariance())), mp = MatrixProcessing(; pdm = nothing)))`. The covariance of one row is then the zero matrix, and the log-optimal programme does not read it. [`BestConstantRebalancedPortfolio`](@ref) fits no prior and needs none of this.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HindsightSplit(;
        start::Integer = 1,
        expand_train::Bool = true,
        wd::Option{<:AbstractWeightDrift} = nothing,
        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> HindsightSplit

Keyword arguments correspond to the struct's fields.

## Validation

  - `start >= 1`.

The rule `start <= T`, where `T` is the number of observations, belongs to the data rather
than to the estimator, so [`Base.split`](@ref) checks it.

# Examples

```jldoctest
julia> HindsightSplit(; start = 21, expand_train = false)
HindsightSplit
              start ┼ Int64: 21
       expand_train ┼ Bool: false
                 wd ┼ nothing
                pws ┼ nothing
                 fa ┼ nothing
  store_weight_path ┼ Bool: false
             strict ┴ Bool: false
```

# Related

  - [`log_wealth_regret`](@ref)
  - [`LogWealthRegretResult`](@ref)
  - [`cross_val_predict`](@ref)
  - [`IndexWalkForward`](@ref)
  - [`AbstractWalkForwardEstimator`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`BestConstantRebalancedPortfolio`](@ref)
  - [`OnlineHindsightSplit`](@ref)
  - [`n_splits`](@ref)
"""
@concrete struct HindsightSplit <: AbstractWalkForwardEstimator
    """
    `start`: First row scored. Every row from it to the last is a fold, so a scheme over the rows of an [`IndexWalkForward`](@ref)`(train_size, 1)` sets `start = train_size + 1`.
    """
    start
    """
    `expand_train`: If `true`, fold `t` trains on rows `1:t`, the prefix through its test row; if `false`, on row `t` alone.
    """
    expand_train
    """
    $(field_dict[:wd])
    """
    wd
    """
    $(field_dict[:pws])
    """
    pws
    """
    $(field_dict[:fa_cv])
    """
    fa
    """
    $(field_dict[:store_weight_path])
    """
    store_weight_path
    """
    $(field_dict[:cv_strict])
    """
    strict
    function HindsightSplit(start::Integer, expand_train::Bool,
                            wd::Option{<:AbstractWeightDrift},
                            pws::Option{<:AbstractPreviousWeightsSource},
                            fa::Option{<:AbstractFeeAmortisation}, store_weight_path::Bool,
                            strict::Bool)
        assert_nonempty_gt0_finite_val(start, :start)
        return new{typeof(start), typeof(expand_train), typeof(wd), typeof(pws), typeof(fa),
                   typeof(store_weight_path), typeof(strict)}(start, expand_train, wd, pws,
                                                              fa, store_weight_path, strict)
    end
end
function HindsightSplit(; start::Integer = 1, expand_train::Bool = true,
                        wd::Option{<:AbstractWeightDrift} = nothing,
                        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                        fa::Option{<:AbstractFeeAmortisation} = nothing,
                        store_weight_path::Bool = false, strict::Bool = false)
    return HindsightSplit(start, expand_train, wd, pws, fa, store_weight_path, strict)
end
"""
    OnlineHindsightSplit(;
        start::Integer = 1,
        wd::Option{<:AbstractWeightDrift} = nothing,
        pws::Option{<:AbstractPreviousWeightsSource} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> Online{<:HindsightSplit}

Build the Online Scheme of a [`HindsightSplit`](@ref): the prefix split wrapped in [`Online`](@ref), under which the fold loop fits each fold by the online step instead of a refit.

The keywords are the scheme's, minus `prefix`, which is set `true`: fold `t` then trains on rows `1:t` and tests on row `t`, and those training windows are nested prefixes, so the loop warms up on `1:start`, folds row `t`, makes the call with no data, and scores row `t`, exactly as it does under [`OnlineIndexWalkForward`](@ref). The row-alone split, `prefix = false`, is a window of one row that a fold cannot un-fold, so it has no online form and cannot be written here. The call with no data after rows `1:t` equals the batch fit over `1:t`, so the comparators this scheme yields are the batch ones fold for fold; the step is faster than the refit only where the estimator's batch fit is itself a row recursion, and a comparator whose step is a solve, or a fixed point over every row it holds, runs no faster.

# Examples

```jldoctest
julia> OnlineHindsightSplit(; start = 21)
Online
          est ┼ HindsightSplit
              │               start ┼ Int64: 21
              │        expand_train ┼ Bool: true
              │                  wd ┼ nothing
              │                 pws ┼ nothing
              │                  fa ┼ nothing
              │   store_weight_path ┼ Bool: false
              │              strict ┴ Bool: false
  max_history ┴ nothing
```

# Related

  - [`HindsightSplit`](@ref)
  - [`Online`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`OnlineDateWalkForward`](@ref)
  - [`log_wealth_regret`](@ref)
  - [`folds_are_stepped`](@ref)
"""
function OnlineHindsightSplit(; start::Integer = 1,
                              wd::Option{<:AbstractWeightDrift} = nothing,
                              pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                              fa::Option{<:AbstractFeeAmortisation} = nothing,
                              store_weight_path::Bool = false, strict::Bool = false)
    cv = HindsightSplit(start, true, wd, pws, fa, store_weight_path, strict)
    return Online{typeof(cv), Nothing}(cv, nothing)
end
"""
    Base.split(hs::HindsightSplit, rd::Prices_RR) -> WalkForwardResult

Split the returns data `rd` into one fold per row from `start` to the last: fold `t` tests on
row `t` and trains on rows `1:t` under `expand_train = true`, on row `t` alone otherwise.

# Arguments

  - `hs::HindsightSplit`: Hindsight splitter.
  - `rd`: Returns-level or price-level data to split ([`Prices_RR`](@ref)).

# Validation

  - `start <= T`, where `T` is the number of observations in `rd`.

# Returns

  - `WalkForwardResult`: Result containing train and test index ranges for each fold.

# Related

  - [`HindsightSplit`](@ref)
  - [`WalkForwardResult`](@ref)
  - [`n_splits`](@ref)
"""
function Base.split(hs::HindsightSplit, rd::Prices_RR)
    prefix = hs.expand_train
    T = cv_nobs(rd)
    start = size_in_rows(hs.start, T)
    @argcheck(start <= T,
              DomainError(hs.start, "start ($(hs.start)) must not exceed T ($T)"))
    idx = 1:T
    train_idx = [prefix ? idx[1:t] : idx[t:t] for t in start:T]
    test_idx = [idx[t:t] for t in start:T]
    return WalkForwardResult(; train_idx = train_idx, test_idx = test_idx)
end
function n_splits(hs::HindsightSplit, rd::Prices_RR)
    T = cv_nobs(rd)
    return T - size_in_rows(hs.start, T) + 1
end
function calibrates_out_of_fold(hs::HindsightSplit, rd::ReturnsResult)::Bool
    return cv_nobs(rd) >= hs.start
end
"""
    Base.split(o::Online{<:AbstractWalkForwardEstimator}, rd::Prices_RR) -> WalkForwardResult
    n_splits(o::Online{<:AbstractWalkForwardEstimator}, rd::Prices_RR) -> Integer
    fold_evaluation(o::Online{<:AbstractWalkForwardEstimator})
    folds_are_stepped(o::Online{<:AbstractWalkForwardEstimator}) -> Bool
    splits_by_date(o::Online{<:AbstractWalkForwardEstimator}) -> Bool
    calibrates_out_of_fold(o::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult) -> Bool
    purge_empties_training(o::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult) -> Bool
    calibration_split(o::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult, usable)
        -> Option{<:Tuple}

The scheme verbs of an Online Scheme.

The fold enumeration is the wrapped walk-forward's and does not change, and neither do its evaluation switches. The functions `split`, `n_splits` and [`fold_evaluation`](@ref) forward to `o.est`, and so do the four verbs of the calibration of a [`TargetReturnForecast`](@ref). What changes is how each fold is fitted, and [`folds_are_stepped`](@ref) is where the wrapped form answers `true`: the fold loop reads it off the type and takes its online arm.

# Related

  - [`WalkForward_Onl`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`OnlineDateWalkForward`](@ref)
  - [`OnlineHindsightSplit`](@ref)
  - [`fold_loop`](@ref)
"""
function Base.split(o::Online{<:AbstractWalkForwardEstimator}, rd::Prices_RR)
    return split(o.est, rd)
end
function n_splits(o::Online{<:AbstractWalkForwardEstimator}, rd::Prices_RR)
    return n_splits(o.est, rd)
end
function fold_evaluation(o::Online{<:AbstractWalkForwardEstimator})
    return fold_evaluation(o.est)
end
function folds_are_stepped(::Online{<:AbstractWalkForwardEstimator})
    return true
end
function splits_by_date(o::Online{<:AbstractWalkForwardEstimator})::Bool
    return splits_by_date(o.est)
end
function calibrates_out_of_fold(o::Online{<:AbstractWalkForwardEstimator},
                                rd::ReturnsResult)::Bool
    return calibrates_out_of_fold(o.est, rd)
end
function purge_empties_training(o::Online{<:AbstractWalkForwardEstimator},
                                rd::ReturnsResult)::Bool
    return purge_empties_training(o.est, rd)
end
function calibration_split(o::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult,
                           usable::F)::Option{<:Tuple} where {F}
    return calibration_split(o.est, rd, usable)
end
function fit_and_predict(opt::Union{OptE_TD,
                                    Online{<:AbstractNonFiniteAllocationOptimisationEstimator}},
                         rd::ReturnsResult, cv::WFCVER,
                         cv_res::AbstractSequentialCrossValidationResult = split(cv, rd);
                         cols = :, ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                         id = nothing)
    (; train_idx, test_idx) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions, est = fold_loop(opt, length(train_idx), ex; rd = rd, train_idx = train_idx,
                                 test_idx = test_idx, cv = cv, pws = pws) do fold
        return fit_and_predict(fold.est, fold.rd, fold.train, fold.test, cols; wd = wd,
                               hwd = hwd, fa = fa, store_weight_path = store_weight_path,
                               strict = strict, w_prev = fold.w_prev)
    end
    return MultiPeriodPredictionResult(; pred = predictions, id = id, opt = est)
end
function fit_and_predict(res::AbstractNonFiniteAllocationOptimisationResult,
                         rd::ReturnsResult, cv::WFCVER,
                         cv_res::AbstractSequentialCrossValidationResult = split(cv, rd);
                         ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                         id = nothing)
    test_idx = cv_res.test_idx
    assert_unshuffled_folds(cv, cv_res.train_idx)
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions = parallel_folds(length(test_idx), ex) do i
        return StatsAPI.predict(res, rd, test_idx[i], :; wd = wd, hwd = hwd, fa = fa,
                                store_weight_path = store_weight_path, strict = strict)
    end
    return MultiPeriodPredictionResult(; pred = predictions, id = id)
end

"""
    resolve_previous_weights_source(pws::Nothing, wd::Nothing)
    resolve_previous_weights_source(pws::Nothing, wd::AbstractWeightDrift)
    resolve_previous_weights_source(pws::TargetWeights, wd::Option{<:AbstractWeightDrift})
    resolve_previous_weights_source(pws::AbstractPreviousWeightsSource, wd::Option{<:AbstractWeightDrift})

Resolve the Previous-Weights Source a fold loop runs, from the two switches of a walk-forward scheme.

An unset `pws` follows `wd`. If the series drifts, the fund holds the drifted weights at the end of the fold, so the trade it places next is the distance from them. A turnover charged against the targets while the series drifts, or the reverse, prices a trade that no one placed. So the two consistent pairs are no drift with the target weights, and a drift with the drifted weights. An explicit `pws` overrides the rule, for the two mixed pairs.

The fold loop reads `nothing` as the target weights. So the resolution maps [`TargetWeights`](@ref) to `nothing`, and every reader of the source keeps its two arms.

# Algorithm

 1. `pws` and `wd` are both unset: give `nothing`, the target weights.
 2. `pws` is unset and `wd` is set: give [`DriftedWeights`](@ref), and [`held_weights_drift`](@ref) runs `wd`.
 3. `pws` is a [`TargetWeights`](@ref): give `nothing`, the target weights, whatever `wd` is.
 4. Any other `pws`: give it unchanged.

# Arguments

  - `pws`: Previous-weights source of the scheme, or `nothing`.
  - `wd`: Weight drift of the scheme, or `nothing`.

# Returns

  - `Option{<:AbstractPreviousWeightsSource}`: The source the fold loop reads, where `nothing` is the target weights.

# Related

  - [`AbstractPreviousWeightsSource`](@ref)
  - [`TargetWeights`](@ref)
  - [`DriftedWeights`](@ref)
  - [`held_weights_drift`](@ref)
  - [`fold_evaluation`](@ref)
"""
function resolve_previous_weights_source(::Nothing, ::Nothing)
    return nothing
end
function resolve_previous_weights_source(::Nothing, ::AbstractWeightDrift)
    return DriftedWeights()
end
function resolve_previous_weights_source(::TargetWeights, ::Option{<:AbstractWeightDrift})
    return nothing
end
function resolve_previous_weights_source(pws::AbstractPreviousWeightsSource,
                                         ::Option{<:AbstractWeightDrift})
    return pws
end
"""
    fold_evaluation(cv::AbstractWalkForwardEstimator)

Read the evaluation switches of a walk-forward scheme, in one record.

The folds of a walk-forward scheme are a timeline, so it carries both weight switches and states both of them here, beside the Fee Clock of its realised series. It states the Previous-Weights Source that [`resolve_previous_weights_source`](@ref) gives, so an unset `pws` follows `wd`.

# Returns

  - `fe::FoldEvaluation`: The Weight Drift, the Previous-Weights Source, the Fee Clock of the fold's realised series, the flag that stores a fold's weight path, and the flag that makes a Held Gap raise rather than warn.

# Related

  - [`fold_evaluation`](@ref)
  - [`FoldEvaluation`](@ref)
  - [`IndexWalkForward`](@ref)
  - [`DateWalkForward`](@ref)
  - [`HindsightSplit`](@ref)
  - [`held_weights_drift`](@ref)
  - [`resolve_previous_weights_source`](@ref)
  - [`override_fee_amortisation`](@ref)
"""
function fold_evaluation(cv::AbstractWalkForwardEstimator)
    return FoldEvaluation(cv.wd, resolve_previous_weights_source(cv.pws, cv.wd), cv.fa,
                          cv.store_weight_path, cv.strict)
end
export WalkForwardResult, IndexWalkForward, DateWalkForward, HindsightSplit,
       OnlineIndexWalkForward, OnlineDateWalkForward, OnlineHindsightSplit, n_splits
public AbstractDateAdjusterEstimator
