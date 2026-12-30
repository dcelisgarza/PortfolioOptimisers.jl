"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the reweighting steps that follow a raw robust fit.

The raw MCD reads only `h` of the observations, so its efficiency is low. A reweighting step fits the location and the scatter again from the raw fit. [`MinimumCovarianceDeterminantReweighting`](@ref) gives the hard weights of [rousseeuw1999](@cite) to the observations that the raw fit does not flag. [`BisquareReweighting`](@ref) gives the soft weights of a bisquare M-step, which is also the second part of [`MMCovariance`](@ref).

# Interfaces

To implement a new reweighting step, subtype `AbstractRobustReweighting`, keep each parameter in a field, and implement one method:

  - `PortfolioOptimisers.mcd_reweight(rw, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult, C::Option{<:LinearAlgebra.Cholesky}) -> RobustCovarianceResult`: Returns the fit of the step from the raw fit. `C` is the factor of the raw scatter in the coordinates of `smp.Y`, or `nothing` at an exact fit, see [`mcd_fit`](@ref).

# Related

  - [`MinimumCovarianceDeterminantReweighting`](@ref)
  - [`BisquareReweighting`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
"""
abstract type AbstractRobustReweighting <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Fits the location and the scatter again over the observations that the raw fit does not flag as outliers.

Step 7 of the algorithm of [rousseeuw1999](@cite) gives the weight one to an observation whose raw squared distance is inside the quantile `q` of the ``\\chi^2_p`` distribution, and zero to the rest. After a raw exact fit of [`KeepExactFit`](@ref) on `k` hyperplanes, the distribution is ``\\chi^2_{p - k}``, the rank of the raw fit. With a shrinkage, the cut-off is the one of [`robust_outliers`](@ref). The new location is the mean of the kept observations, and the new scatter is their covariance with the divisor ``k - 1``, where ``k`` is their number. The scatter then gets the consistency factor of [`mcd_consistency`](@ref) at `q`, and the small-sample factor of the reweighted MCD when [`MinimumCovarianceDeterminant`](@ref) has one. When every observation is kept, the scatter gets no factor, as in the R package `robustbase`, version 0.99-7.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MinimumCovarianceDeterminantReweighting(;
        q::TD{<:Number} = 0.975
    ) -> MinimumCovarianceDeterminantReweighting

Keywords correspond to the struct's fields. `q` can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves the schedule at each fold. A fit with no fold sets it to its `default`, or to `0.975`, see [`reset_time_dependent_fields`](@ref).

## Validation

  - `0 < q < 1`. A schedule meets the rule at each entry.

# Examples

```jldoctest
julia> MinimumCovarianceDeterminantReweighting()
MinimumCovarianceDeterminantReweighting
  q ┴ Float64: 0.975
```

# Related

  - [`AbstractRobustReweighting`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Section 4, step 7.
"""
@concrete struct MinimumCovarianceDeterminantReweighting <: AbstractRobustReweighting
    """
    $(field_dict[:rw_q])
    """
    q
    function MinimumCovarianceDeterminantReweighting(q::TD{<:Number})
        assert_open_probability(q, :q)
        assert_time_dependent_substitution(MinimumCovarianceDeterminantReweighting, (; q),
                                           time_dependent_field_defaults(MinimumCovarianceDeterminantReweighting))
        return new{typeof(q)}(q)
    end
end
function MinimumCovarianceDeterminantReweighting(;
                                                 q::TD{<:Number} = 0.975)::MinimumCovarianceDeterminantReweighting
    return MinimumCovarianceDeterminantReweighting(q)
end
function time_dependent_field_defaults(::Type{<:MinimumCovarianceDeterminantReweighting})::NamedTuple
    return (; q = 0.975)
end
"""
    assert_open_probability(q::Number, name::Symbol)
    assert_open_probability(q::UnresolvedValue, name::Symbol)

Refuses a probability outside the open interval from zero to one.

An [`UnresolvedValue`](@ref), such as a [`TimeDependent`](@ref) schedule, has no number to test, so its method checks nothing. The constructor of the estimator checks each entry of a schedule.

# Arguments

  - `q`: The probability.
  - `name`: The name of the field, for the message.

# Validation

  - `0 < q < 1`. Otherwise, the function raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`TylerCovariance`](@ref)
"""
function assert_open_probability(q::Number, name::Symbol)
    @argcheck(zero(q) < q < one(q), DomainError(q, "`$(name)` must be in (0, 1), got $q"))
    return nothing
end
function assert_open_probability(::UnresolvedValue, ::Symbol)
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Estimates the location and the covariance of the returns from the subset of `h` observations whose covariance matrix has the smallest determinant.

The minimum covariance determinant of [rousseeuw1999](@cite) reads only the `h` observations that are nearest to each other, so up to ``n - h`` bad observations cannot move it. At the default subset fraction of one half, ``h = \\lfloor (n + p + 1)/2 \\rfloor`` and the breakdown point is about one half. The estimate goes through these steps:

 1. The search `alg` finds the subset, see [`DetMCD`](@ref) and [`FastMCD`](@ref). A subset of `h` observations that lie on a hyperplane is an exact fit. The rule `exact_fit` states what the fit does with it, see [`AbstractExactFitRule`](@ref). The default, [`DropExactFit`](@ref), keeps the best subset that is not an exact fit. [`KeepExactFit`](@ref) returns the exact fit, whose covariance is singular, with its hyperplane, a diagnostic. The test `exact_fit_test` reads whether a subset is an exact fit, see [`AbstractExactFitTest`](@ref).
 2. The raw location is the mean of the subset, and the raw scatter is its covariance. The scatter gets the consistency factor of [croux1999](@cite), see [`mcd_consistency`](@ref). The factor reads the rank of the fit, and the share of its population that the subset holds. The scatter also gets the small-sample factor `ssc` of [pison2002](@cite), see [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref).
 3. The reweighting step `rw` fits the location and the scatter again over the observations that the raw fit does not flag, see [`MinimumCovarianceDeterminantReweighting`](@ref). [`BisquareReweighting`](@ref) gives soft weights in place of the hard ones. `rw = nothing` gives the raw MCD.

`StatsAPI.fit` returns the location, the scatter, and the squared distance, the weight and the outlier flag of each observation in a [`RobustCovarianceResult`](@ref). `cov` returns the scatter of that fit.

`me = nothing` gives the joint location of the MCD. A given `me`, or a `mean` keyword, fixes the centre, and the search then reads the scatter of each subset about that centre with the divisor ``h``. That scatter has rank ``h``, not ``h - 1``. The subset then needs ``h \\ge p`` observations, not ``h > p``. With no shrinkage, the fit needs ``n \\ge p`` observations, not ``n > p``, see [`mcd_rows_message`](@ref).

!!! warning

    A fixed centre that is not robust moves with the outliers. The search then measures the distances from a wrong centre. `SimpleExpectedReturns` is such an estimator. Use `me = nothing`, a [`MedianExpectedReturns`](@ref), or a [`RobustExpectedReturns`](@ref).

`shr` shrinks the scatter of each subset to a target, see [`MinimumCovarianceDeterminantShrinkage`](@ref). The estimate is then the minimum regularised covariance determinant of [boudt2020](@cite), and it exists with fewer observations than assets. These rules change:

  - The subset holds ``\\lceil \\alpha n \\rceil`` observations, see [`mcd_subset_size`](@ref).
  - `ssc` is `nothing`, because the small-sample factors hold for a scatter with no shrinkage.
  - The squared distance of an observation of the subset is its distance from the fit that leaves it out, and the cut-off of the outliers does not assume the ``\\chi^2_p`` distribution, see [`leave_one_out!`](@ref) and [`robust_outliers`](@ref).
  - `rw = nothing` gives the estimate of [boudt2020](@cite). The default reweights it, which is an addition of this library. The last paragraph of that work states that a better cut-off would improve the estimate by reweighting. On normal samples with one factor and the subset fraction one half, the reweighting makes the error of the covariance 46 % smaller with 100 observations of 100 assets, and 24 % smaller with 250 observations of 500 assets.

The estimator has no field of observation weights. [`factory`](@ref) passes the weights to `me`, and the scatter ignores them, because no standard weighted MCD exists.

The estimator has no exact update, so an [`Online`](@ref) wrapper refits it over the rows of its Sample Buffer, see [`SampleBufferState`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MinimumCovarianceDeterminant(;
        me::TD_Option{<:AbstractExpectedReturnsEstimator} = nothing,
        alg::TD{<:AbstractMinimumCovarianceDeterminantAlgorithm} = DetMCD(),
        exact_fit::TD_Option{<:AbstractExactFitRule} = DropExactFit(),
        exact_fit_test::TD{<:AbstractExactFitTest} = PivotShareTest(),
        max_iters::TD{<:Integer} = 200,
        alpha::TD{<:Number} = 0.5,
        shr::TD_Option{<:MinimumCovarianceDeterminantShrinkage} = nothing,
        ssc::TD_Option{<:MinimumCovarianceDeterminantSmallSampleCorrection} = mcd_default_ssc(shr),
        rw::TD_Option{<:AbstractRobustReweighting} = MinimumCovarianceDeterminantReweighting(),
        q::TD{<:Number} = 0.975,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> MinimumCovarianceDeterminant

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `cache` holds the state of an incremental fit, so it takes no schedule.

The default of `ssc` reads the value of `shr` outside every fold loop, see [`mcd_default_ssc`](@ref). With a schedule in `shr`, a fold can hold a shrinkage and the default correction. That breaks the rule that one of the two is `nothing`, and the constructor raises an error. Schedule `ssc` too, with `nothing` at each fold that shrinks.

## Validation

  - `max_iters` is positive.
  - `1/2 <= alpha <= 1`.
  - `0 < q < 1`.
  - `shr` or `ssc` is `nothing`.
  - `shr` is `nothing` when `rw` is a [`BisquareReweighting`](@ref). The M-step needs more observations than assets, and it does not shrink.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref). The rebuild at each fold checks the rules again.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `me`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `me`: Recursively viewed through [`port_opt_view`](@ref).
  - `shr`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> MinimumCovarianceDeterminant()
MinimumCovarianceDeterminant
              me ┼ nothing
             alg ┼ DetMCD()
       exact_fit ┼ DropExactFit()
  exact_fit_test ┼ PivotShareTest()
       max_iters ┼ Int64: 200
           alpha ┼ Float64: 0.5
             shr ┼ nothing
             ssc ┼ MinimumCovarianceDeterminantSmallSampleCorrection()
              rw ┼ MinimumCovarianceDeterminantReweighting
                 │   q ┴ Float64: 0.975
               q ┴ Float64: 0.975
```

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`DetMCD`](@ref)
  - [`FastMCD`](@ref)
  - [`DropExactFit`](@ref)
  - [`KeepExactFit`](@ref)
  - [`PivotShareTest`](@ref)
  - [`DeviationRankTest`](@ref)
  - [`MinimumCovarianceDeterminantReweighting`](@ref)
  - [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
  - [`TylerCovariance`](@ref)
  - [`RobustExpectedReturns`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Sections 2 and 4.
  - $(ref_dict[:hubert2012]) Section 3.
  - $(ref_dict[:croux1999]) Not read. See [`mcd_consistency`](@ref).
  - $(ref_dict[:pison2002]) Sections 3 and 4.
  - $(ref_dict[:boudt2020]) Sections 2 and 3.
"""
@propagatable @concrete struct MinimumCovarianceDeterminant <:
                               AbstractRobustCovarianceEstimator
    """
    $(field_dict[:rob_me])
    """
    @fprop @vprop me
    """
    $(field_dict[:mcd_alg])
    """
    alg
    """
    $(field_dict[:mcd_exact_fit])
    """
    exact_fit
    """
    $(field_dict[:mcd_exact_fit_test])
    """
    exact_fit_test
    """
    $(field_dict[:mcd_iters])
    """
    max_iters
    """
    $(field_dict[:mcd_alpha])
    """
    alpha
    """
    $(field_dict[:mcd_shr])
    """
    @vprop shr
    """
    $(field_dict[:mcd_ssc])
    """
    ssc
    """
    $(field_dict[:mcd_rw])
    """
    rw
    """
    $(field_dict[:rob_q])
    """
    q
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function MinimumCovarianceDeterminant(me::TD_Option{<:AbstractExpectedReturnsEstimator},
                                          alg::TD{<:AbstractMinimumCovarianceDeterminantAlgorithm},
                                          exact_fit::TD_Option{<:AbstractExactFitRule},
                                          exact_fit_test::TD{<:AbstractExactFitTest},
                                          max_iters::TD{<:Integer}, alpha::TD{<:Number},
                                          shr::TD_Option{<:MinimumCovarianceDeterminantShrinkage},
                                          ssc::TD_Option{<:MinimumCovarianceDeterminantSmallSampleCorrection},
                                          rw::TD_Option{<:AbstractRobustReweighting},
                                          q::TD{<:Number},
                                          cache::Option{<:AbstractPartialFitState})
        assert_nonempty_gt0_finite_val(max_iters, :max_iters)
        if !isa(alpha, TimeDependent)
            @argcheck(one(alpha) / 2 <= alpha <= one(alpha),
                      DomainError(alpha, "`alpha` must be in [1/2, 1], got $alpha"))
        end
        assert_open_probability(q, :q)
        if !isa(shr, TimeDependent) && !isa(ssc, TimeDependent)
            @argcheck(isnothing(shr) || isnothing(ssc),
                      ArgumentError("the small-sample correction holds for an MCD with no shrinkage. Set `ssc = nothing` with a `shr`"))
        end
        if !isa(shr, TimeDependent) && !isa(rw, TimeDependent)
            @argcheck(isnothing(shr) || !isa(rw, BisquareReweighting),
                      ArgumentError("the bisquare M-step needs more observations than assets, and it does not shrink. Use `rw = MinimumCovarianceDeterminantReweighting()` or `rw = nothing` with a `shr`"))
        end
        assert_time_dependent_substitution(MinimumCovarianceDeterminant,
                                           (; me, alg, exact_fit, exact_fit_test, max_iters,
                                            alpha, shr, ssc, rw, q, cache),
                                           merge(time_dependent_field_defaults(MinimumCovarianceDeterminant),
                                                 (; ssc = mcd_default_ssc(shr))))
        return new{typeof(me), typeof(alg), typeof(exact_fit), typeof(exact_fit_test),
                   typeof(max_iters), typeof(alpha), typeof(shr), typeof(ssc), typeof(rw),
                   typeof(q), typeof(cache)}(me, alg, exact_fit, exact_fit_test, max_iters,
                                             alpha, shr, ssc, rw, q, cache)
    end
end
function MinimumCovarianceDeterminant(;
                                      me::TD_Option{<:AbstractExpectedReturnsEstimator} = nothing,
                                      alg::TD{<:AbstractMinimumCovarianceDeterminantAlgorithm} = DetMCD(),
                                      exact_fit::TD_Option{<:AbstractExactFitRule} = DropExactFit(),
                                      exact_fit_test::TD{<:AbstractExactFitTest} = PivotShareTest(),
                                      max_iters::TD{<:Integer} = 200,
                                      alpha::TD{<:Number} = 0.5,
                                      shr::TD_Option{<:MinimumCovarianceDeterminantShrinkage} = nothing,
                                      ssc::TD_Option{<:MinimumCovarianceDeterminantSmallSampleCorrection} = mcd_default_ssc(shr),
                                      rw::TD_Option{<:AbstractRobustReweighting} = MinimumCovarianceDeterminantReweighting(),
                                      q::TD{<:Number} = 0.975,
                                      cache::Option{<:AbstractPartialFitState} = nothing)::MinimumCovarianceDeterminant
    return MinimumCovarianceDeterminant(me, alg, exact_fit, exact_fit_test, max_iters,
                                        alpha, shr, ssc, rw, q, cache)
end
function time_dependent_field_defaults(::Type{<:MinimumCovarianceDeterminant})::NamedTuple
    return (; alg = DetMCD(), exact_fit = DropExactFit(), exact_fit_test = PivotShareTest(),
            max_iters = 200, alpha = 0.5, ssc = NoDefault(),
            rw = MinimumCovarianceDeterminantReweighting(), q = 0.975)
end
function time_dependent_field_defaults(ce::MinimumCovarianceDeterminant)::NamedTuple
    return merge(time_dependent_field_defaults(MinimumCovarianceDeterminant),
                 (; ssc = mcd_default_ssc(ce.shr)))
end
"""
    mcd_default_ssc(shr) -> Option{<:MinimumCovarianceDeterminantSmallSampleCorrection}

Returns the default of the small-sample correction `ssc` of a [`MinimumCovarianceDeterminant`](@ref) from its shrinkage `shr`.

The correction holds for a scatter with no shrinkage, so the default is [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref) when `shr` is `nothing`, and `nothing` otherwise. A [`TimeDependent`](@ref) schedule in `shr` answers with its value outside every fold loop, see [`fold_less_value`](@ref). The keyword constructor, the check of the schedules at construction, and the reset of a fit with no fold read this function. The three then take one default.

# Arguments

  - `shr`: The shrinkage, `nothing`, or a schedule of them.

# Returns

  - `ssc::Option{<:MinimumCovarianceDeterminantSmallSampleCorrection}`: The default correction.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`time_dependent_field_defaults`](@ref)
"""
function mcd_default_ssc(shr)
    return if isnothing(fold_less_value(shr, nothing))
        MinimumCovarianceDeterminantSmallSampleCorrection()
    else
        nothing
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`MinimumCovarianceDeterminant`](@ref) except `cache`.

A `cache` holds the state of an incremental fit, not a part of the configuration. Set `set_show_nothing_fields!(:MinimumCovarianceDeterminant, true)` to render it.

# Arguments

  - `::MinimumCovarianceDeterminant`: The estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The names of the fields to render, `(:me, :alg, :exact_fit, :exact_fit_test, :max_iters, :alpha, :shr, :ssc, :rw, :q)`.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`show_fields`](@ref)
"""
function show_fields(::MinimumCovarianceDeterminant)
    return (:me, :alg, :exact_fit, :exact_fit_test, :max_iters, :alpha, :shr, :ssc, :rw, :q)
end
"""
    StatsAPI.fit(ce::MinimumCovarianceDeterminant, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
        -> RobustCovarianceResult

Fits the minimum covariance determinant of [`MinimumCovarianceDeterminant`](@ref) to the data.

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule. An estimator with no schedule passes unchanged.
 2. Orient `X` with [`dims_oriented`](@ref) and the keywords with [`dims_oriented_keywords`](@ref), and refuse a gapped sample with [`assert_finite_sample`](@ref).
 3. Refuse a sample that is too small with the cause of [`mcd_fit_message`](@ref): the subset, then the small-sample factors. The fit reads each limit of the rows before the centre, in the order of [`fit_rows_message`](@ref). The centre is fixed when the `mean` keyword or `ce.me` is not `nothing`. Compute the subset size `h` with [`mcd_subset_size`](@ref).
 4. Take the fixed centre with [`robust_centre`](@ref): the `mean` keyword, the mean of `ce.me`, or `nothing` for a joint location.
 5. Standardise the data with [`mcd_sample`](@ref), and find the subset and the shrinkage intensity with [`mcd_search`](@ref).
 6. Fit the raw location and scatter of the subset with [`mcd_fit`](@ref), which reads an exact fit as the search does. The factor of the scatter is the product of [`mcd_consistency`](@ref) at `h / n` and of the raw factor of [`mcd_correction`](@ref). The rule `ce.exact_fit` gives the fit of a subset that is an exact fit, see [`exact_fit_result`](@ref). Its factor reads the share of [`exact_fit_share`](@ref).
 7. Reweight with [`mcd_reweight`](@ref). Warn when the fit is an exact fit of [`KeepExactFit`](@ref), whose `hyperplane` is not `nothing`.

# Arguments

  - `ce`: The MCD covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - `kwargs...`: More keyword arguments for `ce.me`.

# Validation

  - $(val_dict[:dims])
  - `all(isfinite, X)`.
  - With `shr = nothing`, the number of observations is more than `p`. With a fixed centre off the affine hull of the observations, it is at least `p`, see [`centre_in_affine_hull`](@ref). With a shrinkage, it is more than one. At a fixed intensity of zero, the subset size `h` is more than `p`. With a fixed centre it is at least `p`, unless the centre lies in the hull and `h = n`. Otherwise, the method raises a `DomainError` with the cause of [`mcd_rows_message`](@ref).
  - A fixed centre is finite. Otherwise, the method raises the [`SingularFitError`](@ref) of [`robust_centre`](@ref), as for a `mean` keyword with a `NaN` entry.
  - No column of `X` is constant, see [`mcd_standardise`](@ref).
  - The factor of `ce.ssc` is positive, see [`mcd_correction`](@ref).
  - The scatter of each subset is positive definite. With `shr = nothing` this means that no subset of `h` observations lies on a hyperplane. Otherwise, with `exact_fit = nothing`, the method raises the [`SingularFitError`](@ref) of [`exact_fit_objective`](@ref) or of [`squared_distances`](@ref). With [`DropExactFit`](@ref), the default, it raises the [`SingularFitError`](@ref) of [`best_mcd_subset`](@ref) when each start is an exact fit. When the search did not read the raw exact fit, it raises the [`SingularFitError`](@ref) of [`exact_fit_result`](@ref), such as at `h = n`. With [`KeepExactFit`](@ref), it returns the exact fit with a warning.

# Returns

  - `res::RobustCovarianceResult`: The fit. The weight of an observation comes from [`mcd_reweight`](@ref). With `rw = nothing` or [`MinimumCovarianceDeterminantReweighting`](@ref), it is one when the observation is in the last subset that defines `sigma`, and zero otherwise.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`mcd_search`](@ref)
"""
function StatsAPI.fit(ce::MinimumCovarianceDeterminant, X::MatNum; dims::Int = 1,
                      mean = nothing, kwargs...)
    ce = reset_time_dependent_fit(ce)
    X = dims_oriented(dims, X)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    assert_finite_sample(X)
    n, p = size(X)
    # The limits of the rows come before the centre, in the order of `fit_rows_message` (#2705).
    msg = mcd_fit_message(ce, n, p, centre_off_hull(ce.me, mean))
    if !isnothing(msg)
        throw(DomainError((n, p), msg))
    end
    h = mcd_subset_size(ce.shr, ce.alpha, n, p)
    smp = mcd_sample(ce.shr, X, robust_centre(ce.me, X; mean = mean, kwargs...))
    c = mcd_consistency(p, h / n)
    idx, rho = mcd_search(ce.alg, smp, h, c, ce.max_iters, ce.exact_fit, ce.exact_fit_test)
    raw, C = mcd_fit(ce, smp, idx, c * mcd_correction(ce.ssc, p, n, ce.alpha, :raw), h / n,
                     rho, ce.exact_fit)
    res = mcd_reweight(ce.rw, ce, smp, raw, C)
    if !isnothing(res.hyperplane)
        k = size(res.hyperplane.normal, 2)
        @warn("The fit of the MCD is an exact fit: $(count(isfinite, res.d2)) of the $n observations lie on $k hyperplane(s), so its covariance matrix is singular, with the rank $(p - k). The field `hyperplane` of the fit holds their normals and offsets. A singular covariance gives a variance of zero to a combination of the assets. Use `exact_fit = DropExactFit()` for an estimate.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return res
end
# The subset and the small-sample factors read the observations of the window and the assets
# of its Coverage Universe, as the fit does (#2604, #2612). A schedule takes its value outside
# every fold loop first, as in the fit. `fit_rows_message` documents every method.
function fit_rows_message(ce::MinimumCovarianceDeterminant, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    ce = reset_time_dependent_fit(ce)
    off_hull = centre_off_hull(ce.me, nothing)
    return leaf_rows_message(p -> mcd_fit_message(ce, size(X, 1), p, off_hull), ce, X, pnl,
                             amsk)
end
# A start fits the estimator with the `mean` keyword, so the centre is fixed (#2672), and the
# fit does not read `me` (#2706). A schedule takes its value outside every fold loop first, as
# in the fit.
function fixed_centre_rows_message(ce::MinimumCovarianceDeterminant, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   amsk::Option{<:AbstractMatrix{<:Bool}}, off_hull::Bool)
    ce = reset_time_dependent_fit(ce)
    return leaf_rows_message(p -> mcd_fit_message(ce, size(X, 1), p, off_hull), ce, X, pnl,
                             amsk, (:me,))
end
"""
    mcd_fit_message(ce::MinimumCovarianceDeterminant, n::Integer, p::Integer, off_hull::Option{Bool})
        -> Option{String}

Return the first cause that stops the fit of a [`MinimumCovarianceDeterminant`](@ref) over `n` observations of `p` assets, else `nothing`.

The fit reads three limits that depend on `n` and `p` alone. The function reads them in the order in which the fit raises them:

 1. The size of the subset, see [`mcd_rows_message`](@ref).
 2. The raw small-sample factor, see [`mcd_correction_message`](@ref).
 3. The reweighted small-sample factor, see [`mcd_reweight_message`](@ref).

# Arguments

  - `ce`: The estimator.
  - `n`: The number of observations.
  - `p`: The number of assets.
  - `off_hull`: Where the centre lies, see [`centre_off_hull`](@ref). A prior passes no `mean` keyword, so [`fit_rows_message`](@ref) reads [`centre_off_hull`](@ref) of `ce.me`, which is `nothing` when `ce.me` is not set. A start fits the estimator with the `mean` keyword, so [`fixed_centre_rows_message`](@ref) passes the answer for the centre of its caller, which is never `nothing`.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`fit_rows_message`](@ref)
  - [`fixed_centre_rows_message`](@ref)
  - [`mcd_rows_message`](@ref)
  - [`mcd_correction_message`](@ref)
"""
function mcd_fit_message(ce::MinimumCovarianceDeterminant, n::Integer, p::Integer,
                         off_hull::Option{Bool})
    msg = mcd_rows_message(ce.shr, ce.alpha, n, p, off_hull)
    if isnothing(msg)
        msg = mcd_correction_message(ce.ssc, p, n, ce.alpha, :raw)
    end
    return isnothing(msg) ? mcd_reweight_message(ce.rw, ce, n, p) : msg
end
"""
    mcd_sample(shr::Nothing, X::MatNum, centre::Option{<:VecNum}) -> MinimumCovarianceDeterminantSample
    mcd_sample(shr::MinimumCovarianceDeterminantShrinkage, X::MatNum, centre::Option{<:VecNum}) -> MinimumCovarianceDeterminantSample

Builds the data that the fit of a [`MinimumCovarianceDeterminant`](@ref) reads.

The `nothing` method standardises the data with [`mcd_standardise`](@ref). The [`MinimumCovarianceDeterminantShrinkage`](@ref) method also builds the target with [`robust_target`](@ref) from the pilot of [`mcd_pilot`](@ref), and multiplies the standardised data by the inverse of the symmetric root of the target. The target is then the identity matrix.

Each method also keeps the data of the fit in the coordinates of the search, without the bound of [`mcd_standardise`](@ref). It keeps the origin and the matrix that take these coordinates to the units of the data, see [`mcd_units`](@ref).

[boudt2020](@cite) takes the eigenvectors of the target in place of the symmetric root. The search then reads rotated data, and the rotation is not unique when two eigenvalues are equal, as in an equicorrelation target. The two give one target, and differ in the starts of the search alone.

# Arguments

  - `shr`: The shrinkage, or `nothing`.
  - `X`: The data matrix, `observations × assets`.
  - `centre`: The fixed centre, or `nothing`.

# Returns

  - `smp::MinimumCovarianceDeterminantSample`: The data of the fit.

# Related

  - [`MinimumCovarianceDeterminantSample`](@ref)
  - [`mcd_search`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 2.2, Equations 6 to 8.
"""
function mcd_sample(::Nothing, X::MatNum, centre::Option{<:VecNum})
    Z, s, c, U = mcd_standardise(X, centre)
    return MinimumCovarianceDeterminantSample(X, Z, U, nothing, nothing, centre, c,
                                              LinearAlgebra.Diagonal(s))
end
function mcd_sample(shr::MinimumCovarianceDeterminantShrinkage, X::MatNum,
                    centre::Option{<:VecNum})
    Z, s, c, U = mcd_standardise(X, centre)
    # A column with no robust scale has the scale one in `s`, so its variance in the pilot is zero.
    ps = ifelse.(iszero.(quantile_scale.(eachcol(Z), nothing, c ./ s)), zero(eltype(s)), s)
    T = robust_target(shr.target, mcd_pilot(shr.target, X, ps))
    D = LinearAlgebra.Diagonal(inv.(s))
    R = symmetric_root(D * T * D)
    W = Z / R
    # When no value reaches the bound of `mcd_standardise`, the search and the fit share one matrix.
    Y = U === Z ? W : U / R
    return MinimumCovarianceDeterminantSample(X, W, Y, T, shr.intensity, centre, c,
                                              R * LinearAlgebra.Diagonal(s))
end
"""
    mcd_pilot(tgt::Union{IdentityTarget, ScaledIdentityTarget, DiagonalTarget, MatNum},
              X::MatNum, s::VecNum) -> LinearAlgebra.Diagonal
    mcd_pilot(tgt::CovarianceShrinkageTarget, X::MatNum, s::VecNum) -> Matrix

Returns the robust pilot covariance that the target rule of a [`MinimumCovarianceDeterminantShrinkage`](@ref) reads.

A rule that reads the variances alone gets the diagonal matrix of the robust variances. Another rule gets the sine transform of the Kendall correlations, ``\\sin(\\pi \\tau / 2)``, scaled by the robust scales. [boudt2020](@cite) takes the mean Kendall correlation for its equicorrelation target. The sine transform is an addition of this library. It makes the correlation consistent at an elliptical model. The R package `rrcov`, version 1.7-7, applies the same transform to the Spearman correlations, for which it is not the consistent one, so the two equicorrelation targets differ.

# Arguments

  - `tgt`: The target.
  - `X`: The data matrix, `observations × assets`.
  - `s`: The robust scale of each column, zero for a column with no robust scale.

# Returns

  - `pilot::AbstractMatrix`: The pilot, in the units of the data.

# Related

  - [`robust_target`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 2.4, Equation 15, and Section 4.
"""
function mcd_pilot(::Union{IdentityTarget, ScaledIdentityTarget, DiagonalTarget, MatNum},
                   ::MatNum, s::VecNum)
    return LinearAlgebra.Diagonal(abs2.(s))
end
function mcd_pilot(::CovarianceShrinkageTarget, X::MatNum, s::VecNum)
    return s .* sinpi.(StatsBase.corkendall(X) ./ 2) .* transpose(s)
end
"""
    subset_shrinkage(rho::Nothing, c::Number, p::Integer) -> Nothing
    subset_shrinkage(rho::Number, c::Number, p::Integer) -> SubsetShrinkage

Returns the [`SubsetShrinkage`](@ref) of a search, whose target is the identity matrix.

# Arguments

  - `rho`: The intensity, or `nothing`.
  - `c`: The consistency factor.
  - `p`: The number of assets.

# Returns

  - `reg::Option{<:SubsetShrinkage}`: The shrinkage of the search, or `nothing`.

# Related

  - [`mcd_search`](@ref)
"""
function subset_shrinkage(::Nothing, ::Number, ::Integer)
    return nothing
end
function subset_shrinkage(rho::Number, c::Number, p::Integer)
    return SubsetShrinkage(rho, c, LinearAlgebra.Diagonal(fill(one(rho), p)))
end
"""
    mcd_intensity(intensity::Nothing, W::MatNum, idx::AbstractVector{<:Integer}, c::Number, fixed::Bool)
    mcd_intensity(rho::Number, W::MatNum, idx::AbstractVector{<:Integer}, c::Number, fixed::Bool)
    mcd_intensity(rule::ConditionNumberIntensity, W::MatNum, idx::AbstractVector{<:Integer},
                  c::Number, fixed::Bool)
    mcd_intensity(rule::SphericityIntensity, W::MatNum, idx::AbstractVector{<:Integer},
                  c::Number, fixed::Bool)

Returns the shrinkage intensity of one subset of a [`MinimumCovarianceDeterminant`](@ref).

A number is the intensity, and `nothing` gives `nothing`. Each rule states its formula under `# Mathematical definition`.

# Arguments

  - `intensity`: The rule, the intensity, or `nothing`.
  - `W`: The data, in the coordinates that turn the target into the identity matrix.
  - `idx`: The positions of the subset.
  - `c`: The factor of the scatter of the subset.
  - `fixed`: Whether the centre is fixed at zero.

# Returns

  - `rho::Option{<:Number}`: The intensity.

# Related

  - [`AbstractSubsetShrinkageIntensity`](@ref)
  - [`tyler_intensity`](@ref)
  - [`pooled_intensity`](@ref)
"""
function mcd_intensity(::Nothing, ::MatNum, ::AbstractVector{<:Integer}, ::Number, ::Bool)
    return nothing
end
function mcd_intensity(rho::Number, ::MatNum, ::AbstractVector{<:Integer}, ::Number, ::Bool)
    return rho
end
function mcd_intensity(rule::ConditionNumberIntensity, W::MatNum,
                       idx::AbstractVector{<:Integer}, c::Number, fixed::Bool)
    S = mcd_subset_fit(W, idx, fixed)[2]
    vals = LinearAlgebra.eigvals!(LinearAlgebra.Symmetric(shrink_scatter!(S, c)))
    a = last(vals) - rule.max_cond * max(first(vals), zero(eltype(vals)))
    # A scatter inside the bound has a negative `a`, which can also make the denominator negative.
    a = max(a, zero(a))
    return a / (rule.max_cond - 1 + a)
end
function mcd_intensity(::SphericityIntensity, W::MatNum, idx::AbstractVector{<:Integer},
                       ::Number, fixed::Bool)
    p = size(W, 2)
    D = fixed ? W : W .- Statistics.median(W; dims = 1)
    wt = observation_weight_vector(D, nothing)
    # The scatter leaves out the observations at the centre, and so do its count and the count
    # of the subset about a fixed centre (#3011). A subset mean moves, so it counts every one.
    v = away_weights(D, wt)
    g = sphericity(spatial_sign_scatter(D, wt), count(!iszero, v))
    h = fixed ? count(i -> !iszero(v[i]), idx) : length(idx) - 1
    if iszero(h)
        return one(g)
    end
    b = (g + p) / h
    return b / (g - 1 + b)
end
"""
    pooled_intensity(intensity::Nothing, W::MatNum, starts, c::Number, fixed::Bool)
    pooled_intensity(intensity::Union{Number, AbstractSubsetShrinkageIntensity}, W::MatNum,
                     starts, c::Number, fixed::Bool)

Returns one shrinkage intensity for every start of an MCD search, and the starts that it permits.

Every subset must have the same intensity, so that the determinants compare. Steps 3.3 to 3.5 of the algorithm of [boudt2020](@cite) take the intensity of each start. A start that holds outliers can make its own intensity too large, so a start whose intensity is above the largest of 0.1 and of the median leaves the search. The pooled intensity is the largest one of the starts that stay, the smallest value at which each of them meets the rule. The R package `rrcov`, version 1.7-7, does the same. The text of [boudt2020](@cite) takes the cut-off itself when an intensity is above 0.1.

# Arguments

  - `intensity`: The rule, the intensity, or `nothing`.
  - `W`: The data, in the coordinates that turn the target into the identity matrix.
  - `starts`: The start subsets.
  - `c`: The consistency factor.
  - `fixed`: Whether the centre is fixed at zero.

# Returns

  - `(rho, starts)`: The intensity, or `nothing` with no shrinkage, and the starts.

# Related

  - [`mcd_intensity`](@ref)
  - [`mcd_search`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 3, steps 3.3 to 3.5 of the algorithm.
"""
function pooled_intensity(::Nothing, ::MatNum, starts, ::Number, ::Bool)
    return nothing, starts
end
function pooled_intensity(intensity::Union{Number, AbstractSubsetShrinkageIntensity},
                          W::MatNum, starts, c::Number, fixed::Bool)
    rhos = [mcd_intensity(intensity, W, idx, c, fixed) for idx in starts]
    lim = one(eltype(rhos)) / 10
    keep = rhos .<= max(lim, Statistics.median(rhos))
    return maximum(rhos[keep]), starts[keep]
end
"""
    mcd_fit(ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample, idx::AbstractVector{<:Integer}, c::Number,
            a::Number, rho::Option{<:Number}, exact::Option{<:AbstractExactFitRule} = nothing,
            raw::Option{<:RobustCovarianceResult} = nothing)
        -> Tuple{RobustCovarianceResult, Option{LinearAlgebra.Cholesky}}

Fits the location and the scatter of the observations `idx`, and returns them in the units of the data.

The function also returns the factor of the scatter in the coordinates of the search.

The observations can lie on a hyperplane, an exact fit. The raw subset is one under [`KeepExactFit`](@ref). The observations that a reweighting step keeps can be one too. An asset whose return is zero on most days gives this. The raw fit then flags each day of a return that is not zero. A rule `exact` then gives the fit of [`exact_fit_result`](@ref), see [`exact_fit_stop`](@ref).

The fit reads the observations in the coordinates of the search, `smp.Y`. It factorises the scatter that the search factorises for the subset, with no shrinkage the scatter before the factor `c`. The fit of the raw subset then reads an exact fit where the search reads one.

A scatter that is singular in one set of coordinates can be regular in another by the rounding alone. In the units of the data, a fit can then read the subset of the search as an exact fit. It can also read an exact fit as regular. The distances do not depend on the coordinates. [`mcd_units`](@ref) takes the location and the scatter to the units of the data.

# Algorithm

 1. Compute the location and the scatter of `smp.Y` with [`mcd_subset_fit`](@ref).
 2. With a shrinkage, multiply the scatter by `c`. Blend it with the identity matrix, the target in these coordinates, at the intensity `rho`, with [`shrink_scatter!`](@ref).
 3. Factorise the scatter with [`scatter_factor`](@ref), at the test `ce.exact_fit_test`. Return the fit of [`exact_fit_result`](@ref) when [`exact_fit_stop`](@ref) reads an exact fit.
 4. Compute the squared distance of each observation with [`squared_distances`](@ref), divided by `c` with no shrinkage. With a shrinkage, replace the distance of each observation of `idx` with [`leave_one_out!`](@ref).
 5. Take the location and the scatter, times `c` with no shrinkage, to the units of the data with [`mcd_units`](@ref).
 6. Flag the outliers at `ce.q` with [`robust_outliers`](@ref).

# Arguments

  - `ce`: The estimator, for its `q` and its test of an exact fit.
  - `smp`: The data of the fit.
  - `idx`: The positions of the observations.
  - `c`: The factor of the scatter.
  - `a`: The fraction at which `c` reads [`mcd_consistency`](@ref). An exact fit takes the factor at the rank and at the share of [`exact_fit_share`](@ref) in its place.
  - `rho`: The shrinkage intensity, or `nothing`.
  - `exact`: The rule for an exact fit, or `nothing`.
  - `raw`: The raw fit that a rule keeps, or `nothing` for the raw fit itself.

# Validation

  - With `exact = nothing`, the scatter is positive definite. Otherwise, the function raises the [`SingularFitError`](@ref) of [`squared_distances`](@ref).
  - With a rule, see [`exact_fit_result`](@ref).

# Returns

  - `(fit, C)`: The fit and the factor of its scatter.
      + `fit::RobustCovarianceResult`: The fit, or the fit of [`exact_fit_result`](@ref) at an exact fit under a rule. The weight of an observation is one when it is in `idx`, and zero otherwise.
      + `C::Option{<:LinearAlgebra.Cholesky}`: The Cholesky factorisation of step 3, in the coordinates of `smp.Y`. It is `nothing` at an exact fit under a rule. The covariance of `fit` rounds a pivot share near `eps` away, and this factor keeps it.

# Related

  - [`MinimumCovarianceDeterminantSample`](@ref)
  - [`mcd_reweight`](@ref)
  - [`mcd_units`](@ref)
  - [`DropExactFit`](@ref)
"""
function mcd_fit(ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample,
                 idx::AbstractVector{<:Integer}, c::Number, a::Number,
                 rho::Option{<:Number}, exact::Option{<:AbstractExactFitRule} = nothing,
                 raw::Option{<:RobustCovarianceResult} = nothing)
    fixed = !isnothing(smp.centre)
    m, S, D = mcd_subset_fit(smp.Y, idx, fixed)
    reg = subset_shrinkage(rho, c, length(m))
    # The scatter that the search factorises, so the two read one answer on an exact fit (#2827).
    C = scatter_factor(ce.exact_fit_test, shrink_scatter!(S, reg), D, length(idx) - !fixed,
                       reg)
    f, ureg = mcd_fit_scale(rho, c, smp.target)
    if exact_fit_stop(exact, C)
        return exact_fit_result(exact, ce, smp, idx, ureg, a, rho, raw), nothing
    end
    d2 = squared_distances(smp.Y, m, S, C)
    d2 ./= f
    leave_one_out!(d2, idx, ureg, fixed)
    # The type of the data and of the centre, which a target of another type does not change.
    T = promote_type(eltype(smp.X), eltype(smp.loc))
    mu, sigma = mcd_units(smp.scl, smp.loc, m, S, C, f, T)
    w = zeros(eltype(sigma), size(smp.X, 1))
    w[idx] .= one(eltype(w))
    fit = RobustCovarianceResult(mu, sigma, d2, w,
                                 robust_outliers(rho, d2, length(mu), ce.q), rho)
    # `mcd_units` takes a factor alone, so `C` is one here. Without a rule for an exact fit the
    # compiler does not see it, and the pair would then take memory of its own.
    return fit, C::LinearAlgebra.Cholesky
end
"""
    mcd_fit_scale(rho::Nothing, c::Number, tgt::Option{<:MatNum}) -> Tuple{Number, Number}
    mcd_fit_scale(rho::Number, c::Number, tgt::MatNum) -> Tuple{Number, SubsetShrinkage}

Returns the factor of the fit of [`mcd_fit`](@ref) over the scatter of the search, and its factor or shrinkage in the units of the data.

With no shrinkage, the scatter of the fit is `c` times the scatter of the search, and the method of `nothing` returns `(c, c)`. With a shrinkage, the scatter of the search is the blend of [`shrink_scatter!`](@ref), which holds the factor `c`. The method of a number returns one and the [`SubsetShrinkage`](@ref) of the intensity `rho`, the factor `c` and the target `tgt`.

# Arguments

  - `rho`: The shrinkage intensity, or `nothing`.
  - `c`: The factor of the scatter.
  - `tgt`: The target of the shrinkage in the units of the data, or `nothing` with no shrinkage.

# Returns

  - `(f, reg)`: The factor of the scatter of the fit over the one of the search, and the factor `c` or the [`SubsetShrinkage`](@ref). [`leave_one_out!`](@ref) and [`exact_fit_result`](@ref) read `reg`.

# Related

  - [`mcd_fit`](@ref)
  - [`SubsetShrinkage`](@ref)
"""
function mcd_fit_scale(::Nothing, c::Number, ::Option{<:MatNum})
    return c, c
end
function mcd_fit_scale(rho::Number, c::Number, tgt::MatNum)
    return one(c), SubsetShrinkage(rho, c, tgt)
end
"""
    mcd_units(scl::LinearAlgebra.Diagonal, loc::VecNum, m::VecNum, S::MatNum,
              C::LinearAlgebra.Cholesky, f::Number, T::Type) -> Tuple{VecNum, MatNum}
    mcd_units(scl::MatNum, loc::VecNum, m::VecNum, S::MatNum,
              C::LinearAlgebra.Cholesky, f::Number, T::Type) -> Tuple{VecNum, MatNum}

Takes the location `m` and `f` times the scatter `S` of a fit in the coordinates of the search to the units of the data.

An observation `y` of the search is `loc + scl' * y` in the units of the data, see [`MinimumCovarianceDeterminantSample`](@ref). The location is then `loc + scl' * m`, and the scatter is `f * scl' * S * scl`. The method of a diagonal `scl` scales each entry of `S` in place. A fit with no shrinkage or with a diagonal target has such coordinates. The method of a full `scl` reads the scatter as `B' * B`, with `B = C.U * scl`, so the result is symmetric in the arithmetic.

The result has the element type `T`, the type of the data and of the centre. A target of another element type, such as the `Float64` correlations of [`ConstantCorrelationTarget`](@ref) for `Float32` data, sets the type of `scl`, `m` and `S`.

# Arguments

  - `scl`: The matrix that takes the coordinates of the search to the units of the data.
  - `loc`: The origin of the coordinates of the search, in the units of the data.
  - `m`: The location in the coordinates of the search.
  - `S`: The scatter in the coordinates of the search.
  - `C`: The Cholesky factorisation of `S`, from [`scatter_cholesky`](@ref).
  - `f`: The factor of the scatter.
  - `T`: The element type of the result.

# Returns

  - `(mu, sigma)`: The location and the scatter in the units of the data. The diagonal method returns `m` and `S`, changed in place, when their element type is `T`.

# Related

  - [`mcd_fit`](@ref)
  - [`MinimumCovarianceDeterminantSample`](@ref)
"""
function mcd_units(scl::LinearAlgebra.Diagonal, loc::VecNum, m::VecNum, S::MatNum,
                   ::LinearAlgebra.Cholesky, f::Number, T::Type)
    s = scl.diag
    # A target of another element type than the data sets the type of `S`. The result then
    # takes new arrays of the type `T`, and otherwise the arrays of the fit.
    sigma = eltype(S) === T ? S : similar(S, T)
    mu = eltype(m) === T ? m : similar(m, T)
    # The product of the two scales comes first, so the result is symmetric in the arithmetic.
    sigma .= S .* (f .* (s .* transpose(s)))
    mu .= loc .+ s .* m
    return mu, sigma
end
function mcd_units(scl::MatNum, loc::VecNum, m::VecNum, ::MatNum, C::LinearAlgebra.Cholesky,
                   f::Number, T::Type)
    B = C.U * scl
    # A target of another element type than the data sets the type of `scl`, so the result is
    # written into arrays of the type `T`.
    mu = LinearAlgebra.mul!(copyto!(similar(m, T), loc), transpose(scl), m, true, true)
    sigma = similar(B, T, size(B, 2), size(B, 2))
    sigma .= (transpose(B) * B) .* f
    return mu, sigma
end
"""
    exact_fit_result(exact::AbstractExactFitRule, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample,
                     idx::AbstractVector{<:Integer}, reg::Union{Number, SubsetShrinkage}, a::Number,
                     rho::Option{<:Number}, raw::Option{<:RobustCovarianceResult}) -> RobustCovarianceResult
    exact_fit_result(exact::KeepExactFit, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample,
                     idx::AbstractVector{<:Integer}, reg::Union{Number, SubsetShrinkage}, a::Number,
                     rho::Option{<:Number}, raw::Option{<:RobustCovarianceResult}) -> RobustCovarianceResult

Returns the fit of [`mcd_fit`](@ref) when the observations `idx` are an exact fit under the rule `exact`.

The method of a rule returns the raw fit `raw`. A fit of the raw subset, with `raw = nothing`, has no other fit to keep, so it raises.

Under such a rule, the search keeps a subset that is not an exact fit, and [`mcd_fit`](@ref) reads the subset as the search does. The raw subset is then an exact fit that the search did not read in two cases. It holds every observation, or it holds a value past the bound of [`mcd_standardise`](@ref), which the search reads at the bound. With a shrinkage of the intensity zero, a small-sample factor scales the scatter of the fit apart from the one of the search. The rounding can then also make it singular.

The [`KeepExactFit`](@ref) method returns the exact fit. `StatsAPI.fit` of [`MinimumCovarianceDeterminant`](@ref) warns once of it. Its covariance is singular.

Its `hyperplane` holds the hyperplanes on which the observations lie, and its squared distances are the ones in the pseudo-inverse of the covariance, see [`exact_fit_hyperplane`](@ref). Its outliers have the cut-off of the rank of the covariance, ``p - k`` for `k` normals, see [`exact_fit_rank`](@ref). The distances on the hyperplanes have the degrees of freedom of that rank. The covariance thus takes the factor of [`mcd_consistency`](@ref) at the rank, and at the share of [`exact_fit_share`](@ref). The factor of `reg` reads `p` and `a`.

# Arguments

  - `exact`: The rule for an exact fit.
  - `ce`: The estimator, for its `q` and its test of an exact fit.
  - `smp`: The data of the fit.
  - `idx`: The positions of the observations.
  - `reg`: The factor of the scatter, or its [`SubsetShrinkage`](@ref).
  - `a`: The fraction at which the factor of `reg` reads [`mcd_consistency`](@ref).
  - `rho`: The shrinkage intensity, or `nothing`.
  - `raw`: The raw fit that a rule keeps, or `nothing` for the raw fit itself.

# Validation

  - Under a rule other than [`KeepExactFit`](@ref), `raw` is not `nothing`. Otherwise, the method raises a [`SingularFitError`](@ref).

# Returns

  - `fit::RobustCovarianceResult`: The fit.

# Related

  - [`mcd_fit`](@ref)
  - [`AbstractExactFitRule`](@ref)
  - [`exact_fit_stop`](@ref)
"""
function exact_fit_result(::AbstractExactFitRule, ::MinimumCovarianceDeterminant,
                          ::MinimumCovarianceDeterminantSample, ::AbstractVector{<:Integer},
                          ::Union{Number, SubsetShrinkage}, ::Number, ::Option{<:Number},
                          raw::Option{<:RobustCovarianceResult})
    @argcheck(!isnothing(raw),
              SingularFitError("the observations of the raw fit of the MCD lie on a hyperplane, so the scatter matrix is singular. A subset of every observation, `alpha = 1`, of data on a hyperplane gives this. A robust covariance needs data in general position. Use `exact_fit = KeepExactFit()` to find the hyperplane"))
    return raw
end
function exact_fit_result(::KeepExactFit, ce::MinimumCovarianceDeterminant,
                          smp::MinimumCovarianceDeterminantSample,
                          idx::AbstractVector{<:Integer},
                          reg::Union{Number, SubsetShrinkage}, a::Number,
                          rho::Option{<:Number}, raw::Option{<:RobustCovarianceResult})
    o, m, S, D = mcd_fit_frame(smp.X, idx, smp.centre)
    mu = o .+ m
    sigma = shrink_scatter!(copy(S), reg)
    # The rows of `S`: the deviations over the root of the divisor of `mcd_subset_fit`.
    D ./= sqrt(oftype(real(one(eltype(S))), length(idx) - isnothing(smp.centre)))
    hp, d2 = exact_fit_hyperplane(ce.exact_fit_test, smp.X, idx, o, m, S, D, sigma)
    leave_one_out!(d2, idx, reg, !isnothing(smp.centre))
    # The consistency factor of the rank `r` of the fit. An exact fit has no shrinkage or the
    # intensity zero, so `sigma` is the factor times `S`, and the distances scale by its inverse.
    p = length(mu)
    r = exact_fit_rank(hp, p)
    w = zeros(eltype(sigma), size(smp.X, 1))
    w[idx] .= one(eltype(w))
    f = mcd_consistency(r, exact_fit_share(raw, a, w, d2)) / mcd_consistency(p, a)
    sigma .*= f
    d2 ./= f
    out = robust_outliers(rho, d2, r, ce.q)
    return RobustCovarianceResult(mu, sigma, d2, w, out, rho, hp)
end
"""
    exact_fit_rank(hp::Nothing, p::Integer) -> Integer
    exact_fit_rank(hp::ExactFitHyperplane, p::Integer) -> Integer

Returns the number of degrees of freedom of the squared distances of a fit of `p` assets, which the cut-off of its outliers reads.

A regular fit has the rank `p`. The observations of an exact fit on `k` hyperplanes lie in `p - k` dimensions. Their squared distances in the pseudo-inverse of its covariance have the degrees of freedom `p - k`, see [`exact_fit_hyperplane`](@ref). At the rank zero, every observation on the hyperplanes has the squared distance zero, so the rank one flags the same observations.

# Arguments

  - `hp`: The hyperplanes of the fit, or `nothing` for a regular fit.
  - `p`: The number of assets.

# Returns

  - `r::Integer`: `p`, or `max(p - k, 1)`.

# Related

  - [`exact_fit_result`](@ref)
  - [`mcd_reweight`](@ref)
  - [`robust_outliers`](@ref)
"""
function exact_fit_rank(::Nothing, p::Integer)
    return p
end
function exact_fit_rank(hp::ExactFitHyperplane, p::Integer)
    return max(p - size(hp.normal, 2), 1)
end
"""
    exact_fit_share(raw::Nothing, a::Number, w::VecNum, d2::VecNum) -> Number
    exact_fit_share(raw::RobustCovarianceResult, a::Number, w::VecNum, d2::VecNum) -> Number

Returns the share of its population that an exact fit reads.

The covariance of the fit takes the factor of [`mcd_consistency`](@ref) at that share.

The method of `nothing` serves the raw fit, whose subset holds the `h` observations nearest to the centre. An observation off the hyperplanes has the distance `Inf`. The subset is thus a share `h / m` of the `m` observations on the hyperplanes, and not of all `n`. It is one when the subset holds each observation on the hyperplanes.

The method of a raw fit serves the reweighting step, and returns `a`. The step keeps the observations inside a quantile of the distances. The share is thus the probability of that quantile, or one when the step keeps every observation.

!!! note

    A simulation of 60 samples gives the bias. Each sample has 2000 observations of 4 assets, and 1501 of them are normal on a hyperplane. The mean raw covariance on the hyperplane is 1.000 times the true one at `h / m`, and 1.335 times at `h / n`. When every observation lies on the hyperplanes, the two shares are equal. Far outliers off the hyperplanes shape the last regular subset of the search. The ratio at `h / m` is then 1.094.

    These ratios are for [`DetMCD`](@ref). A start of [`FastMCD`](@ref) can reach an exact fit after few steps from a random draw. The metric of its last regular subset then follows that draw. With 100 observations and 76 or 90 of them on the hyperplane, the ratio at `h / m` is 1.10 or 1.14. It is 1.45 or 1.26 at `h / n`.

# Arguments

  - `raw`: The raw fit that the reweighting step reads, or `nothing` for the raw fit itself.
  - `a`: The fraction at which the factor of a regular fit reads [`mcd_consistency`](@ref).
  - `w`: The weight of each observation, one in the subset of the fit and zero otherwise.
  - `d2`: The squared distance of each observation, from [`exact_fit_hyperplane`](@ref).

# Returns

  - `share::Number`: The share, above zero and at most one.

# Related

  - [`exact_fit_result`](@ref)
  - [`exact_fit_rank`](@ref)
  - [`mcd_consistency`](@ref)
"""
function exact_fit_share(::Nothing, ::Number, w::VecNum, d2::VecNum)
    # Each observation of the subset is on the hyperplanes, so the share is at most one.
    return count(!iszero, w) / count(isfinite, d2)
end
function exact_fit_share(::RobustCovarianceResult, a::Number, ::VecNum, ::VecNum)
    return a
end
"""
    leave_one_out!(d2::VecNum, idx::AbstractVector{<:Integer}, c::Number, fixed::Bool) -> VecNum
    leave_one_out!(d2::VecNum, idx::AbstractVector{<:Integer}, reg::SubsetShrinkage, fixed::Bool) -> VecNum

Replaces the squared distance of each observation of the subset with its distance from the fit that leaves the observation out.

A scatter of few observations follows each observation that it holds. So the distance of such an observation is too small, and the distance of every other observation looks large beside it. With fewer observations than assets, the two sets do not overlap, and half of the clean observations look like outliers. The distance from the fit that leaves the observation out compares with the distance of an observation outside the subset. The method of a number, the fit with no shrinkage, changes nothing.

# Mathematical definition

```math
\\begin{align}
\\tilde{d}_t^2 &= \\frac{g^2 d_t^2}{1 - g b \\, d_t^2}\\,, & g &= \\frac{k}{k - 1}\\,, & b &= \\frac{(1 - \\rho) c}{k - 1}\\,.
\\end{align}
```

Where:

  - ``d_t^2``: The squared distance of an observation of the subset.
  - ``k``: The number of observations of the subset.
  - ``\\rho``: The shrinkage intensity.
  - ``c``: The factor of the scatter.

The formula keeps the divisor of the scatter. With a fixed centre, ``g = 1`` and the divisor is ``k``.

# Arguments

  - `d2`: The squared distance of each observation.
  - `idx`: The positions of the subset.
  - `c`, `reg`: The factor, or the shrinkage.
  - `fixed`: Whether the centre is fixed.

# Returns

  - `d2::VecNum`: The input vector.

# Related

  - [`mcd_fit`](@ref)
  - [`robust_outliers`](@ref)
"""
function leave_one_out!(d2::VecNum, ::AbstractVector{<:Integer}, ::Number, ::Bool)
    return d2
end
function leave_one_out!(d2::VecNum, idx::AbstractVector{<:Integer}, reg::SubsetShrinkage,
                        fixed::Bool)
    k = length(idx)
    g = fixed ? one(eltype(d2)) : oftype(one(eltype(d2)), k / (k - 1))
    b = (1 - reg.rho) * reg.c / (k - !fixed)
    for i in idx
        d2[i] = abs2(g) * d2[i] / max(1 - g * b * d2[i], eps(eltype(d2)))
    end
    return d2
end
"""
    mcd_fit_rows(X::MatNum, idx::AbstractVector{<:Integer}, centre::Nothing) -> Tuple{VecNum, MatNum}
    mcd_fit_rows(X::MatNum, idx::AbstractVector{<:Integer}, centre::VecNum) -> Tuple{VecNum, MatNum}

Returns the location and the scatter of the observations `idx` of `X`, in the units of the data.

With no fixed centre, these are the mean and the covariance with the divisor ``k - 1`` of the ``k`` observations. With a fixed centre, the location is the centre and the scatter has the divisor ``k``, see [`mcd_subset_fit`](@ref).

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `idx`: The positions of the observations.
  - `centre`: The fixed centre, or `nothing`.

# Returns

  - `(mu, sigma)`: The location and the scatter.

# Related

  - [`mcd_subset_fit`](@ref)
  - [`mcd_fit`](@ref)
"""
function mcd_fit_rows(X::MatNum, idx::AbstractVector{<:Integer}, ::Nothing)
    mu, S = mcd_subset_fit(X, idx, false)
    return mu, S
end
function mcd_fit_rows(X::MatNum, idx::AbstractVector{<:Integer}, centre::VecNum)
    return centre, mcd_subset_fit(X .- transpose(centre), idx, true)[2]
end
"""
    mcd_fit_frame(X::MatNum, idx::AbstractVector{<:Integer}, centre::Nothing)
        -> Tuple{VecNum, VecNum, MatNum, MatNum}
    mcd_fit_frame(X::MatNum, idx::AbstractVector{<:Integer}, centre::VecNum)
        -> Tuple{VecNum, VecNum, MatNum, MatNum}

Returns the origin of the deviations of the observations `idx` of `X`, their location less the origin, their scatter and their deviations.

The origin is the first observation of `idx`, or the fixed centre. The deviations from the origin of near observations subtract exactly. [`mcd_subset_fit`](@ref) takes the location and the scatter of these deviations. The location is then the origin plus the location in this frame, and the deviations carry no rounding of the location. Each value is in the units of the data. The location and the scatter are the ones of [`mcd_fit_rows`](@ref).

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `idx`: The positions of the observations.
  - `centre`: The fixed centre, or `nothing`.

# Returns

  - `(o, m, S, D)`: The origin, the location less the origin, the scatter, and the deviations of the observations, so `S` is `D' * D` over the divisor of [`mcd_subset_fit`](@ref).

# Related

  - [`exact_fit_result`](@ref)
  - [`exact_fit_hyperplane`](@ref)
"""
function mcd_fit_frame(X::MatNum, idx::AbstractVector{<:Integer}, ::Nothing)
    o = X[first(idx), :]
    m, S, D = mcd_subset_fit(view(X, idx, :) .- transpose(o), axes(idx, 1), false)
    return o, m, S, D
end
function mcd_fit_frame(X::MatNum, idx::AbstractVector{<:Integer}, centre::VecNum)
    m, S, D = mcd_subset_fit(view(X, idx, :) .- transpose(centre), axes(idx, 1), true)
    return centre, m, S, D
end
"""
    mcd_reweight(rw::Nothing, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult,
                 C::Option{<:LinearAlgebra.Cholesky}) -> RobustCovarianceResult
    mcd_reweight(rw::MinimumCovarianceDeterminantReweighting, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult,
                 C::Option{<:LinearAlgebra.Cholesky}) -> RobustCovarianceResult

Applies the reweighting step of a [`MinimumCovarianceDeterminant`](@ref) to the raw fit.

The `nothing` method returns the raw fit. The [`MinimumCovarianceDeterminantReweighting`](@ref) method keeps the observations that [`robust_outliers`](@ref) does not flag at `rw.q`, and fits them with [`mcd_fit`](@ref). The cut-off reads the rank of the raw fit with [`exact_fit_rank`](@ref): `p`, or `p - k` after a raw exact fit of [`KeepExactFit`](@ref) on `k` hyperplanes. When the kept observations lie on a hyperplane, the rule `ce.exact_fit` gives the fit, see [`exact_fit_result`](@ref). [`DropExactFit`](@ref) keeps the raw fit, and [`KeepExactFit`](@ref) returns the exact fit of the kept observations.

When it does not keep every observation, it multiplies the scatter by [`mcd_consistency`](@ref) at `rw.q` and the rank of the fit. It also multiplies it by the reweighted factor of [`mcd_correction`](@ref). With a shrinkage, it finds the intensity of the kept observations with [`mcd_intensity`](@ref).

# Arguments

  - `rw`: The reweighting step, or `nothing`.
  - `ce`: The estimator, for its subset fraction, its small-sample correction and its rule for an exact fit.
  - `smp`: The data of the fit.
  - `raw`: The raw fit.
  - `C`: The factor of the raw scatter in the coordinates of `smp.Y`, or `nothing` at an exact fit, see [`mcd_fit`](@ref). These two methods do not read it.

# Returns

  - `fit::RobustCovarianceResult`: The fit.

# Related

  - [`MinimumCovarianceDeterminantReweighting`](@ref)
  - [`mcd_fit`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Section 4, step 7.
"""
function mcd_reweight(::Nothing, ::MinimumCovarianceDeterminant,
                      ::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult,
                      ::Option{<:LinearAlgebra.Cholesky})
    return raw
end
function mcd_reweight(rw::MinimumCovarianceDeterminantReweighting,
                      ce::MinimumCovarianceDeterminant,
                      smp::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult,
                      ::Option{<:LinearAlgebra.Cholesky})
    n, p = size(smp.X)
    # The factor depends on the shape of the sample alone, so a sample that is too small for it
    # raises whether or not every observation is kept.
    c = mcd_consistency(p, rw.q) * mcd_correction(ce.ssc, p, n, ce.alpha, :rew)
    # After an exact fit, the cut-off reads the rank of the fit, as the flags of the raw fit do.
    out = robust_outliers(raw.intensity, raw.d2, exact_fit_rank(raw.hyperplane, p), rw.q)
    c, a = any(out) ? (c, rw.q) : (one(c), one(rw.q))
    idx = findall(.!out)
    rho = mcd_intensity(smp.intensity, smp.Y, idx, c, !isnothing(smp.centre))
    # The kept observations can be an exact fit. The rule then gives the fit. This step does not
    # read the factor, and the inlined call makes no pair of the two.
    return first(@inline mcd_fit(ce, smp, idx, c, a, rho, ce.exact_fit, raw))
end
"""
    mcd_reweight_message(rw, ce::MinimumCovarianceDeterminant, n::Integer, p::Integer) -> Option{String}
    mcd_reweight_message(rw::MinimumCovarianceDeterminantReweighting, ce::MinimumCovarianceDeterminant, n::Integer, p::Integer)
        -> Option{String}

Return the cause when the reweighting step `rw` of a [`MinimumCovarianceDeterminant`](@ref) cannot fit a sample of `n` observations of `p` assets, and `nothing` otherwise.

The [`MinimumCovarianceDeterminantReweighting`](@ref) method gives the cause of the reweighted small-sample factor, see [`mcd_correction_message`](@ref), which [`mcd_reweight`](@ref) raises whether or not every observation is kept. Each other step, `nothing` included, reads no such factor and gives `nothing`.

# Arguments

  - `rw`: The reweighting step, or `nothing`.
  - `ce`: The estimator, for its subset fraction and its small-sample correction.
  - `n`: The number of observations.
  - `p`: The number of assets.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`mcd_fit_message`](@ref)
  - [`mcd_reweight`](@ref)
"""
function mcd_reweight_message(::Any, ::MinimumCovarianceDeterminant, ::Integer, ::Integer)
    return nothing
end
function mcd_reweight_message(::MinimumCovarianceDeterminantReweighting,
                              ce::MinimumCovarianceDeterminant, n::Integer, p::Integer)
    return mcd_correction_message(ce.ssc, p, n, ce.alpha, :rew)
end

export MinimumCovarianceDeterminantReweighting, MinimumCovarianceDeterminant
public AbstractRobustReweighting, MinimumCovarianceDeterminantSample, mcd_fit,
       mcd_intensity, mcd_reweight
