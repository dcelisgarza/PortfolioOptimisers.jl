"""
$(DocStringExtensions.TYPEDEF)

Estimates the covariance of the returns from the shape matrix of Tyler's M-estimator, which resists heavy tails.

The shape ``\\mathbf{V}`` of [tyler1987](@cite) solves a fixed-point equation in which each observation has the weight ``p / d^2``, where ``d^2`` is its squared distance from the centre in the metric of ``\\mathbf{V}``. So an observation far from the centre has a small weight, and its direction alone enters the shape. The estimator is distribution-free over the elliptical distributions, and about a fixed centre it exists when the data are in general position with ``n > p``. It does not exist when a subspace of dimension ``r`` through the centre holds a share of the observations of ``r/p`` or more, for example when half of the returns of one of two assets are zero. The fixed point then does not converge, and the fit warns, or it converges to a shape that is almost singular. About a fixed centre, `share_test` refuses such a window, see [`AbstractSubspaceShareTest`](@ref). A cluster of outliers at one place can hold such a share when ``p`` is large, so this estimator and its shrunk form resist heavy tails and scattered outliers, and [`MinimumCovarianceDeterminant`](@ref) resists a cluster. The equation fixes the shape and not the scale.

No copy of [tyler1987](@cite) or of [hettmansperger2002](@cite) was found, so the two equations below follow the code of the R package `ICSNP`, version 1.2-0.

  - `me = nothing` gives the joint location of [hettmansperger2002](@cite): the spatial median in the coordinates that the shape makes spherical, solved with the shape. A given `me`, or a `mean` keyword, fixes the centre. That is the classical estimator of [tyler1987](@cite).
  - `ve = nothing` gives the scale ``\\mathbf{\\Sigma} = \\mathbf{V} \\, \\mathrm{med}(d^2) / \\chi^2_{p, 1/2}``, which is robust and consistent at the normal model. A given `ve` keeps the correlation of ``\\mathbf{V}`` and takes the standard deviations from `std(ve, X)`, as [`GerberCovariance`](@ref) does.
  - `shr` shrinks the shape to a target, see [`TylerShrinkage`](@ref). The estimate is then the shrunk Tyler shape of [chen2011](@cite) or of [ollila2014](@cite), and it exists with fewer observations than assets. With `ve = nothing`, the scale makes the trace of the covariance the sum of the robust variances of the assets, because the median of the distances is far below the one of the ``\\chi^2_p`` distribution when ``p > n``. The cut-off of the outliers does not assume that distribution, see [`robust_outliers`](@ref).
  - `w` gives the weighted fixed point ``\\sum_t w_t \\boldsymbol{x}_t \\boldsymbol{x}_t^\\intercal / d_t^2 \\, / \\sum_t w_t``, a weighted spatial median and a weighted median for the scale. A `StatsBase.FrequencyWeights` gives the fit of the data with each observation repeated by its weight. Another weight type gives the weighted median of `StatsBase` for that type, which interpolates between the observations.

`StatsAPI.fit` returns the location, the covariance, and the squared distance, the weight and the outlier flag of each observation in a [`RobustCovarianceResult`](@ref). The weight is ``p / d^2`` in the metric of the covariance, and it does not include the observation weight. An observation at the centre has no direction, so it leaves the fixed point and has the weight zero. With a given `ve`, the covariance has other distances than the shape, so the weight is not the weight of the fixed point. `cov` returns the covariance of that fit.

!!! warning

    A fixed centre that is not robust moves with the outliers, and a variance estimator that is not robust gives the outliers a large weight in the scale. `SimpleExpectedReturns` and `SimpleVariance` are such estimators. Use `me = nothing` or a [`MedianExpectedReturns`](@ref) or a [`RobustExpectedReturns`](@ref), and `ve = nothing`.

!!! warning

    With `me = nothing`, the fit solves the location with the shape. On a window that is short against the number of assets, the location can approach an observation. The shape then becomes singular. The fit raises a [`SingularFitError`](@ref) that names this cause. An example is 5 observations of 3 assets with [`PenalisedShrinkage`](@ref) at a small intensity. A fixed centre, such as `me = MedianExpectedReturns()`, a larger shrinkage intensity or a longer window avoids the raise.

    With no shrinkage, `p + 1` observations of `p` assets do not fix one location and one shape. With `p + 2` observations, they do so only when the location lies on one of them. The fit raises on the other samples, because their result depends on the start of the iterations. With unequal weights, it can raise on `p + 2` observations that have a fit too.

    A longer window can also have more than one joint fit, in rare cases. The fit is then the one that the iterations reach from the coordinatewise median. Use `shr = TylerShrinkage()` or a fixed centre on a short window.

    A prior over such a window catches the error and returns the `NaN` estimate with a warning, so a solve over the prior falls back.

    [`ConditionNumberIntensity`](@ref) takes the smallest larger intensity at which the fit converges and meets its `max_cond`, under its default `joint_fit = ClimbJointFit()`. Its field `joint_fit` holds the other rules, see [`AbstractJointFitRule`](@ref). Every other rule of the intensity takes the smallest larger intensity at which the fit converges. An intensity that is a number stays as it is.

The estimator has no exact update, so an [`Online`](@ref) wrapper refits it over the rows of its Sample Buffer, see [`SampleBufferState`](@ref).

# Mathematical definition

```math
\\begin{align}
\\mathbf{V} &= \\frac{p}{\\sum_t w_t} \\sum_{t=1}^{T} w_t \\frac{(\\boldsymbol{x}_t - \\boldsymbol{\\mu})(\\boldsymbol{x}_t - \\boldsymbol{\\mu})^\\intercal}{d_t^2}\\,, \\qquad d_t^2 = (\\boldsymbol{x}_t - \\boldsymbol{\\mu})^\\intercal \\mathbf{V}^{-1} (\\boldsymbol{x}_t - \\boldsymbol{\\mu})\\,, \\\\
\\boldsymbol{0} &= \\sum_{t=1}^{T} w_t \\frac{\\boldsymbol{x}_t - \\boldsymbol{\\mu}}{d_t}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{V}``: The shape matrix, normalised to the trace ``p``.
  - ``\\boldsymbol{\\mu}``: The location. The second equation holds for the joint location alone.
  - ``w_t``: The observation weight, one when `w` is `nothing`.
  - $(math_dict[:T])

An observation at the location has no direction. It leaves the sums and the total weight, so the shape about a fixed centre is the one of the other observations.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TylerCovariance(;
        me::TD_Option{<:AbstractExpectedReturnsEstimator} = nothing,
        ve::TD_Option{<:StatsBase.CovarianceEstimator} = nothing,
        shr::TD_Option{<:TylerShrinkage} = nothing,
        share_test::TD_Option{<:AbstractSubspaceShareTest} = nothing,
        max_iters::TD{<:Integer} = 1000,
        w::Option{<:ObsWeights} = nothing,
        q::TD{<:Number} = 0.975,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> TylerCovariance

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `w` takes no schedule, because [`factory`](@ref) replaces it with the weights of the observations of each fit. `cache` holds the state of an incremental fit, so it takes no schedule either.

## Validation

  - `max_iters` is positive.
  - $(val_dict[:oow])
  - `0 < q < 1`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `me`: Recursively updated through [`factory`](@ref).
  - `ve`: Recursively updated through [`factory`](@ref).
  - `w`: Replaced with the incoming [`ObsWeights`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `me`: Recursively viewed through [`port_opt_view`](@ref).
  - `ve`: Recursively viewed through [`port_opt_view`](@ref).
  - `shr`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> TylerCovariance()
TylerCovariance
          me ┼ nothing
          ve ┼ nothing
         shr ┼ nothing
  share_test ┼ nothing
   max_iters ┼ Int64: 1000
           w ┼ nothing
           q ┴ Float64: 0.975
```

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`TylerShrinkage`](@ref)
  - [`RobustExpectedReturns`](@ref)

# References

  - $(ref_dict[:tyler1987])
  - $(ref_dict[:hettmansperger2002])
  - $(ref_dict[:chen2011]) Section III.
  - $(ref_dict[:ollila2014]) Section V.
"""
@propagatable @concrete struct TylerCovariance <: AbstractRobustCovarianceEstimator
    """
    $(field_dict[:rob_me])
    """
    @fprop @vprop me
    """
    $(field_dict[:tyler_ve])
    """
    @fprop @vprop ve
    """
    $(field_dict[:tyler_shr])
    """
    @vprop shr
    """
    $(field_dict[:tyler_share_test])
    """
    share_test
    """
    $(field_dict[:tyler_iters])
    """
    max_iters
    """
    $(field_dict[:oow])
    """
    @wprop w
    """
    $(field_dict[:rob_q])
    """
    q
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function TylerCovariance(me::TD_Option{<:AbstractExpectedReturnsEstimator},
                             ve::TD_Option{<:StatsBase.CovarianceEstimator},
                             shr::TD_Option{<:TylerShrinkage},
                             share_test::TD_Option{<:AbstractSubspaceShareTest},
                             max_iters::TD{<:Integer}, w::Option{<:ObsWeights},
                             q::TD{<:Number}, cache::Option{<:AbstractPartialFitState})
        assert_nonempty_gt0_finite_val(max_iters, :max_iters)
        assert_nonempty_nonneg_finite_val(w, :w)
        assert_open_probability(q, :q)
        assert_time_dependent_substitution(TylerCovariance,
                                           (; me, ve, shr, share_test, max_iters, w, q,
                                            cache),
                                           time_dependent_field_defaults(TylerCovariance))
        return new{typeof(me), typeof(ve), typeof(shr), typeof(share_test),
                   typeof(max_iters), typeof(w), typeof(q), typeof(cache)}(me, ve, shr,
                                                                           share_test,
                                                                           max_iters, w, q,
                                                                           cache)
    end
end
function TylerCovariance(; me::TD_Option{<:AbstractExpectedReturnsEstimator} = nothing,
                         ve::TD_Option{<:StatsBase.CovarianceEstimator} = nothing,
                         shr::TD_Option{<:TylerShrinkage} = nothing,
                         share_test::TD_Option{<:AbstractSubspaceShareTest} = nothing,
                         max_iters::TD{<:Integer} = 1000, w::Option{<:ObsWeights} = nothing,
                         q::TD{<:Number} = 0.975,
                         cache::Option{<:AbstractPartialFitState} = nothing)::TylerCovariance
    return TylerCovariance(me, ve, shr, share_test, max_iters, w, q, cache)
end
function time_dependent_field_defaults(::Type{<:TylerCovariance})::NamedTuple
    return (; max_iters = 1000, q = 0.975)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`TylerCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit, not a part of the configuration. Set `set_show_nothing_fields!(:TylerCovariance, true)` to render it.

# Arguments

  - `::TylerCovariance`: The estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The names of the fields to render, `(:me, :ve, :shr, :share_test, :max_iters, :w, :q)`.

# Related

  - [`TylerCovariance`](@ref)
  - [`show_fields`](@ref)
"""
show_fields(::TylerCovariance) = (:me, :ve, :shr, :share_test, :max_iters, :w, :q)
"""
    StatsAPI.fit(ce::TylerCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
        -> RobustCovarianceResult

Fits the location and the covariance of [`TylerCovariance`](@ref) to the data.

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule. An estimator with no schedule passes unchanged.
 2. Orient `X` with [`dims_oriented`](@ref) and the keywords with [`dims_oriented_keywords`](@ref), and refuse a gapped sample with [`assert_finite_sample`](@ref).
 3. Resolve the observation weights with [`get_observation_weights`](@ref), and refuse a vector of another length.
 4. Refuse a sample with too few observations of positive weight, or a fixed intensity below its bound, with the cause of [`tyler_fit_message`](@ref). The fit reads each limit of the rows before the centre, in the order of [`fit_rows_message`](@ref). Take the fixed centre with [`robust_centre`](@ref), or `nothing` for the joint location.
 5. Make the observations at one point equal with [`merge_majority`](@ref), when they are more than half of the sample and a rounding error alone separates them. Find the location and the covariance with [`tyler_fit`](@ref).
 6. Compute the squared distance of each observation in the metric of the covariance with [`squared_distances`](@ref). The weight of an observation is `p / d2`, and zero for an observation that [`away_from_centre`](@ref) excludes.
 7. Flag the outliers with [`robust_outliers`](@ref).

# Arguments

  - `ce`: The Tyler covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - `kwargs...`: More keyword arguments for `ce.me` and `ce.ve`.

# Validation

  - $(val_dict[:dims])
  - `all(isfinite, X)`.
  - The observation weights have one entry for each observation.
  - A fixed centre is finite. Otherwise, the method raises the [`SingularFitError`](@ref) of [`robust_centre`](@ref), as for a `mean` keyword with a `NaN` entry.
  - With `shr = nothing`, more than `p` observations of positive weight about a fixed centre, and more than `p + 1` with the joint location. Otherwise, the method raises a `DomainError` that names `n`, `p` and the limit.
  - With a `shr`, two observations of positive weight or more, and an intensity above the one at which the shape exists, see [`assert_tyler_intensity`](@ref).
  - With `shr = nothing`, the observations away from the centre meet the condition of [`away_shape_exists`](@ref). In general position, this is more than `p` observations, none of which holds `1/p` of their weight. Otherwise, the method raises a [`SingularFitError`](@ref).
  - With `shr = nothing` and the joint location, `p + 3` different observations or more, or `p + 1` others when the location lies on an observation, see [`joint_rows_suffice`](@ref). Otherwise, the method raises a [`SingularFitError`](@ref).
  - With the joint location, no observation takes too large a share of the weight, see [`joint_weights_suffice`](@ref). An observation at the location can take more. Otherwise, the method raises a [`SingularFitError`](@ref). When no location on observations can leave one, it raises a `DomainError` before the fit, see [`least_intensity_bound`](@ref).
  - With `shr = nothing` and `ve = nothing`, the scale is positive, see [`tyler_scale`](@ref). Otherwise, the method raises a [`SingularFitError`](@ref).
  - With a `share_test` and a fixed centre, no subspace that the test reads holds too much weight. Otherwise, the method raises a [`SingularFitError`](@ref), see [`assert_tyler_share`](@ref).

# Returns

  - `res::RobustCovarianceResult`: The fit.

# Related

  - [`TylerCovariance`](@ref)
  - [`tyler_fit`](@ref)
"""
function StatsAPI.fit(ce::TylerCovariance, X::MatNum; dims::Int = 1, mean = nothing,
                      kwargs...)
    ce = reset_time_dependent_fit(ce)
    X = dims_oriented(dims, X)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    assert_finite_sample(X)
    n, p = size(X)
    w = get_observation_weights(ce.w, X)
    @argcheck(isnothing(w) || length(w) == n,
              DimensionMismatch("the observation weights must have one entry for each of the $n observations. Got $(length(w))"))
    # The limits of the rows come before the centre, in the order of `fit_rows_message` (#2705).
    off_hull = centre_off_hull(ce.me, mean)
    wt = observation_weight_vector(X, w)
    msg = tyler_fit_message(ce.shr, w, wt, p, off_hull)
    if !isnothing(msg)
        throw(DomainError((n, p), msg))
    end
    centre = robust_centre(ce.me, X; mean = mean, kwargs...)
    # A rounding error of the data has no direction and no scale (#3135).
    X = merge_majority(X, X, rounding_share(X))
    mu, sigma, rho = tyler_fit(ce.shr, ce.ve, X, w, wt, centre, off_hull, ce.share_test,
                               ce.max_iters; kwargs...)
    d2 = squared_distances(X, mu, sigma)
    return RobustCovarianceResult(mu, sigma, d2,
                                  ifelse.(away_from_centre(d2), p ./ d2, zero(eltype(d2))),
                                  robust_outliers(rho, d2, p, ce.q), rho)
end
# The fit gives no `mean` to `ce.ve`, which then fits its own `me`. `parts_fit` documents every
# method.
function parts_fit(ce::TylerCovariance, X::MatNum, dims::Int; mean = nothing,
                   kwargs...)::Bool
    return (!isnothing(mean) || part_fits(covers_an_asset, ce.me, X, dims; kwargs...)) &&
           part_fits(fits_a_variance, ce.ve, X, dims; kwargs...)
end
function effective_observation_count(ce::TylerCovariance, X::MatNum; kwargs...)
    return observation_weight_count(get_observation_weights(ce.w, X), size(X, 1))
end
# The shape reads the observation weights, as the fit does (#2604, #2612). A schedule takes its
# value outside every fold loop first, as in the fit. `fit_rows_message` documents every method.
function fit_rows_message(ce::TylerCovariance, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    ce = reset_time_dependent_fit(ce)
    w = get_observation_weights(ce.w, X)
    wt = observation_weight_vector(X, w)
    off_hull = centre_off_hull(ce.me, nothing)
    return leaf_rows_message(p -> tyler_fit_message(ce.shr, w, wt, p, off_hull), ce, X, pnl,
                             amsk)
end
# A start fits the estimator with the `mean` keyword, so the centre is fixed (#2672), and the
# fit does not read `me` (#2706). A schedule takes its value outside every fold loop first, as
# in the fit.
function fixed_centre_rows_message(ce::TylerCovariance, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   amsk::Option{<:AbstractMatrix{<:Bool}}, off_hull::Bool)
    ce = reset_time_dependent_fit(ce)
    w = get_observation_weights(ce.w, X)
    wt = observation_weight_vector(X, w)
    return leaf_rows_message(p -> tyler_fit_message(ce.shr, w, wt, p, off_hull), ce, X, pnl,
                             amsk, (:me,))
end
"""
    tyler_fit_message(shr::Nothing, w::Nothing, wt::VecNum, p::Integer,
                      off_hull::Option{Bool}) -> Option{String}
    tyler_fit_message(shr::Nothing, w::StatsBase.AbstractWeights, wt::VecNum, p::Integer,
                      off_hull::Option{Bool}) -> Option{String}
    tyler_fit_message(shr::TylerShrinkage, w::Option{<:StatsBase.AbstractWeights}, wt::VecNum,
                      p::Integer, off_hull::Option{Bool}) -> Option{String}

Return the first cause that stops the fit of a [`TylerCovariance`](@ref) over observations of weights `wt` and `p` assets, and `nothing` when no limit does.

The fit reads the number of observations of positive weight, see [`tyler_rows_message`](@ref). With a shrinkage, it also reads the bound of [`tyler_intensity_bound`](@ref), which a fixed intensity must meet, see [`tyler_intensity_message`](@ref). Both depend on the weights, on `p` and on whether the centre can lie off the affine hull of the observations. A fit with no fixed centre solves the location too, which lies in the hull. A fixed centre such as the sample mean lies in the hull too, see [`centre_in_affine_hull`](@ref). With no more observations than assets its bound is then higher.

With no shrinkage, the shape exists only where that bound is negative. About a fixed centre, the total weight ``W`` must be above ``p`` times the largest weight ``w_{\\max}``. About a joint location on no observation, ``W - w_{\\max}`` must be at least ``p \\, w_{\\max}``, over more than ``p + 1`` observations. With equal weights both conditions are the limit of the rows. Only unequal weights thus give this cause.

An observation at the centre leaves the fit, and its weight with it. The joint location can lie on an observation too. The weights alone do not state which observations lie there. The method thus gives a cause only when no centre on the heaviest observations admits a shape, see [`least_intensity_bound`](@ref). When the centre does not lie on them, the fit raises a [`SingularFitError`](@ref) after it.

With no observation weights, the method reads the rows alone. A fit with no weights thus reads no sum of its weights.

The bound of the weights assumes general position. Centred observations that span fewer dimensions need a higher intensity. That bound depends on the values of the data, so the fit reads it and raises a [`SingularFitError`](@ref), which a prior catches, see [`assert_tyler_intensity`](@ref).

# Arguments

  - `shr`: The shrinkage, or `nothing`.
  - `w`: The observation weights of the estimator, or `nothing` for equal weights.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `p`: The number of assets.
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref). The `me` field or the `mean` keyword of a caller fixes it, see [`fixed_centre_rows_message`](@ref).

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`fit_rows_message`](@ref)
  - [`tyler_rows_message`](@ref)
  - [`tyler_intensity_message`](@ref)
  - [`tyler_weights_message`](@ref)
"""
function tyler_fit_message(::Nothing, ::Nothing, wt::VecNum, p::Integer,
                           off_hull::Option{Bool})
    # Equal weights: the share of the largest weight is the limit of the rows. The method reads
    # no sum of `wt`, so the fit does not build the vector of its weights (32 bytes, #2746).
    return tyler_rows_message(nothing, count(!iszero, wt), p, off_hull)
end
function tyler_fit_message(::Nothing, ::StatsBase.AbstractWeights, wt::VecNum, p::Integer,
                           off_hull::Option{Bool})
    msg = tyler_rows_message(nothing, count(!iszero, wt), p, off_hull)
    if !isnothing(msg)
        return msg
    end
    # The bound of the weights at the intensity zero (#2632). With equal weights it is
    # negative whenever the rows suffice, so it adds a cause only with unequal weights.
    if tyler_intensity_bound(wt, p, off_hull) < 0 ||
       least_intensity_bound(wt, p, off_hull) < 0
        return nothing
    end
    W, wmax = sum(wt), maximum(wt)
    return if isnothing(off_hull)
        "the Tyler fit with no shrinkage and the joint location needs the total weight W of the observations, less the largest weight w_max, to be at least p w_max, got W - w_max = $(W - wmax) and p w_max = $(p * widen_if_integer(wmax)). The observation of the largest weight takes too large a share. A location on the heaviest observations leaves them out, and the largest weight of the others then takes too large a share too. Use a shrinkage, such as `shr = TylerShrinkage()`, a fixed centre with `me` when W is above p w_max, flatter observation weights or a longer window"
    else
        "the Tyler shape with no shrinkage needs the total weight W of the observations to be larger than p w_max, where w_max is the largest weight, got W = $W and p w_max = $(p * widen_if_integer(wmax)). The observation of the largest weight takes too large a share, and so does the largest weight of the others when the heaviest observations lie at the centre. Use a shrinkage, such as `shr = TylerShrinkage()`, flatter observation weights or a longer window"
    end
end
function tyler_fit_message(shr::TylerShrinkage, ::Option{<:StatsBase.AbstractWeights},
                           wt::VecNum, p::Integer, off_hull::Option{Bool})
    msg = tyler_rows_message(shr, count(!iszero, wt), p, off_hull)
    return if isnothing(msg)
        tyler_weights_message(shr.form, shr.intensity, wt, p, off_hull)
    else
        msg
    end
end
"""
    tyler_weights_message(alg::AbstractTylerShrinkageAlgorithm,
                          rho::Union{Number, AbstractRobustShrinkageIntensity}, wt::VecNum,
                          p::Integer, off_hull::Option{Bool}) -> Option{String}

Return the cause when the weights alone refuse the intensity `rho` of a [`TylerShrinkage`](@ref), and `nothing` otherwise.

The function reads the message of [`tyler_intensity_message`](@ref) at the bound of all the weights, the method of [`tyler_intensity_bound`](@ref) with no data. The heaviest observations can lie at a fixed centre or at the joint location, and a lower bound can then hold. The function thus gives a cause only when the intensity is refused at [`least_intensity_bound`](@ref) too. The cause names both bounds when they differ. It reads that bound only on an intensity that the first bound refuses.

# Arguments

  - `alg`: The form of the shrinkage.
  - `rho`: The intensity, or the rule that gives it.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `p`: The number of assets.
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref).

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`tyler_fit_message`](@ref)
  - [`assert_tyler_intensity`](@ref)
"""
function tyler_weights_message(alg::AbstractTylerShrinkageAlgorithm,
                               rho::Union{Number, AbstractRobustShrinkageIntensity},
                               wt::VecNum, p::Integer, off_hull::Option{Bool})
    hi = tyler_intensity_bound(wt, p, off_hull)
    msg = tyler_intensity_message(alg, rho, hi, off_hull)
    return if isnothing(msg)
        msg
    else
        tyler_intensity_message(alg, rho, least_intensity_bound(wt, p, off_hull), off_hull,
                                hi)
    end
end
"""
    least_intensity_bound(wt::VecNum, p::Integer, off_hull::Option{Bool}) -> Number

Returns the smallest bound of the intensity that a centre can give over observations of the weights `wt`.

An observation at the centre leaves the fit, see [`tyler_intensity_bound`](@ref). The weights alone do not state which observations lie there. For a given largest weight of the others, a larger total weight lowers the bound. The smallest bound thus leaves out the heaviest observations alone. A fit at or below it has no shape about any such centre.

A fixed centre can also lie on no observation. With equal weights, and with exponential weights, a smaller set has a higher bound. The value is then the one of [`tyler_intensity_bound`](@ref).

With `off_hull = nothing`, the function reads the joint location. On no observation, it needs the higher bound ``\\rho_J`` of [`tyler_intensity_bound`](@ref). The smallest bound is thus the one of a location on one observation or more. When the heaviest observations stay in the fit, the lightest one alone lies at the location. With equal weights the value is ``1 - (n - 1)/p``, the bound ``\\rho_J`` to the bit.

# Mathematical definition

```math
\\begin{align}
\\rho_{\\min} &= 1 - \\frac{1}{p} \\max_{t} \\frac{1}{w_t} \\left(\\sum_{s \\colon w_s \\le w_t} w_s - e_t\\right)\\,.
\\end{align}
```

Where:

  - ``\\rho_{\\min}``: The smallest bound.
  - ``w_t``: The positive weight of observation ``t``.
  - ``e_t``: The smallest positive weight for the joint location, when ``w_t`` is the largest weight. Otherwise, zero.
  - ``p``: The number of assets.

# Arguments

  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `p`: The number of assets.
  - `off_hull`: `true` for a centre that can lie off the affine hull of the observations, and `false` for a centre in it. `nothing` reads the joint location, which lies in the hull. With `n` observations of positive weight and ``n \\le p``, a centre in the hull gives a bound of at least ``1 - (n - 1)/p``.

# Returns

  - `lo::Number`: The bound.

# Related

  - [`tyler_intensity_bound`](@ref)
  - [`joint_intensity_bound`](@ref)
  - [`tyler_weights_message`](@ref)
  - [`tyler_fit_message`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V, Theorem 3.
"""
function least_intensity_bound(wt::VecNum, p::Integer, off_hull::Option{Bool})
    n, wmax = count(!iszero, wt), maximum(wt)
    light = sort!(filter(x -> !iszero(x) && x < wmax, wt))
    lo = if isnothing(off_hull)
        # The lightest observation leaves the fit. In units of the largest weight, as `lj` of
        # `tyler_intensity_bound`, so equal weights give that bound to the bit (#3051).
        e = isempty(light) ? wmax : first(light)
        1 - (sum(x -> x / wmax, wt) - e / wmax) / p
    else
        tyler_intensity_bound(wt, p)
    end
    # In the order of the weights, the last of a run of equal weights has the largest ratio.
    # The heaviest observations are the bound of all the weights above.
    s = zero(widen_if_integer(eltype(wt)))
    for x in light
        s += x
        lo = min(lo, one(lo) - s / (p * widen_if_integer(x)))
    end
    return isequal(off_hull, true) || n > p ? lo : max(lo, one(lo) - (n - 1) * one(lo) / p)
end
"""
    joint_intensity_bound(alg::AbstractTylerShrinkageAlgorithm, rho::Number, W::MatNum,
                          wt::VecNum) -> Number

Returns the bound that refuses the intensity `rho` of a fit with the joint location before its iterations.

A joint location on no observation needs the bound of [`tyler_intensity_bound`](@ref) with `off_hull = nothing`. The location can also lie on observations, such as one of a large frequency weight. The others then need the lower bound of a fixed centre. The iterations find the location, so only the smallest bound of the two cases refuses an intensity before them. The end of the iterations then refuses the rest, see [`vertex_fit`](@ref).

# Algorithm

 1. Read the bound of a location on no observation. When it admits `rho`, or when the weights are equal, return it. A fit at such an intensity pays for no other bound.
 2. Otherwise, return the larger of two bounds. The first is the one of [`least_intensity_bound`](@ref) over the weights. The second is the one of the dimensions that the observations span about a location in their hull. It is the bound of step 1 with equal weights, and it is negative with more than `p + 1` observations.

The search of [`ConditionNumberIntensity`](@ref) starts at this bound too, see [`joint_rule_fit`](@ref). The rule thus finds a fit on a heavy observation below the bound of a location on no observation.

# Arguments

  - `alg`: The form of the shrinkage.
  - `rho`: The intensity.
  - `W`: The centred data, `observations × assets`.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).

# Returns

  - `lo::Number`: The bound.

# Related

  - [`assert_tyler_intensity`](@ref)
  - [`least_intensity_bound`](@ref)
  - [`joint_weights_suffice`](@ref)
  - [`joint_rule_fit`](@ref)
"""
function joint_intensity_bound(alg::AbstractTylerShrinkageAlgorithm, rho::Number, W::MatNum,
                               wt::VecNum)
    lo = tyler_intensity_bound(W, wt, nothing)
    wmax = maximum(wt)
    # With equal weights, the two bounds below are `lo` to the bit.
    if isnothing(tyler_intensity_message(alg, rho, lo, nothing)) ||
       all(x -> iszero(x) || x == wmax, wt)
        return lo
    end
    eq = ifelse.(iszero.(wt), zero(eltype(W)), one(eltype(W)))
    return max(least_intensity_bound(wt, size(W, 2), nothing),
               tyler_intensity_bound(W, eq, nothing))
end
"""
    away_from_centre(d2::VecNum, m::Number = Statistics.median(d2)) -> BitVector

Marks the observations that have a direction from the centre in a fit of [`TylerCovariance`](@ref).

An observation at the centre has the squared distance zero, so its term in the equations of the fixed point is not defined. The function reads a distance of at most `eps` times the median of the distances as zero.

# Arguments

  - `d2`: The squared distance of each observation.
  - `m`: The median of `d2`. A caller that reads the median too passes it, so it is not computed again.

# Returns

  - `pos::BitVector`: The observations away from the centre.

# Related

  - [`tyler_fixed_point`](@ref)
  - [`vertex_fit`](@ref)
"""
function away_from_centre(d2::VecNum, m::Number = Statistics.median(d2))
    return d2 .> eps(eltype(d2)) * m
end
"""
    away_shape_exists(d2::VecNum, wt::VecNum, m::Number, p::Integer) -> Bool

Answer whether the observations away from a fixed centre can fix a Tyler shape with no shrinkage.

An observation at the centre leaves the fit, and its weight with it. The others fix a shape only when their total weight ``W'`` is above ``p`` times their largest weight ``w'_{\\max}``. This is the condition of [`tyler_intensity_bound`](@ref) at the intensity zero. With equal weights, more than ``p`` observations must lie away from the centre. With exactly ``p`` of them, the fixed point gives a shape for each start, so the shape is not unique. Without the condition, the iterations can also converge to a shape that is almost singular.

The condition is necessary, and it is sufficient in general position. A test of [`AbstractSubspaceShareTest`](@ref) reads the subspaces too. With one asset, the shape is one for every sample with an observation away from the centre.

The function reads the distances that the iterations hold, and it allocates nothing. The sum and the product of integer weights are exact, see [`widen_if_integer`](@ref).

# Arguments

  - `d2`: The squared distance of each observation from the centre.
  - `wt`: The weight of each observation.
  - `m`: The median of `d2`.
  - `p`: The number of assets.

# Returns

  - `flag::Bool`: `true` when the condition holds.

# Related

  - [`converged_steps`](@ref)
  - [`stalled_steps`](@ref)
  - [`away_from_centre`](@ref)
"""
function away_shape_exists(d2::VecNum, wt::VecNum, m::Number, p::Integer)
    # The rule of `away_from_centre`, with no vector.
    tol = eps(eltype(d2)) * m
    n, s, wmax = 0, zero(widen_if_integer(eltype(wt))), zero(eltype(wt))
    for i in eachindex(d2, wt)
        if d2[i] > tol && !iszero(wt[i])
            n += 1
            s += wt[i]
            wmax = max(wmax, wt[i])
        end
    end
    # The sum of equal weights can round above `p` of them, so the count is a condition too.
    return isone(p) ? n > 0 : n > p && s > p * widen_if_integer(wmax)
end
"""
    away_weights(W::MatNum, wt::VecNum) -> VecNum

Returns the weights `wt` with a zero at each observation at the centre.

An observation at the centre has no direction, so the fit about a fixed centre leaves it out, and its weight with it. The rule is the one of [`away_from_centre`](@ref) on the squared lengths of the rows, as in [`spatial_sign_scatter`](@ref). A row that a rounding error alone separates from the centre is thus at the centre.

The median of the squared lengths is at most twice their mean. When each row has an entry whose square is above that limit times `eps`, no row is at the centre. The function then reads no median and allocates nothing.

# Arguments

  - `W`: The centred data, `observations × assets`, with the fixed centre at zero.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).

# Returns

  - `v::VecNum`: The weights. With no observation of positive weight at the centre, it is `wt` itself.

# Related

  - [`tyler_intensity_bound`](@ref)
  - [`away_observation_count`](@ref)
  - [`away_from_centre`](@ref)
"""
function away_weights(W::MatNum, wt::VecNum)
    lim = 2 * eps(eltype(W)) * sum(abs2, W) / size(W, 1)
    if !any(i -> !iszero(wt[i]) && all(j -> abs2(W[i, j]) <= lim, axes(W, 2)), axes(W, 1))
        return wt
    end
    pos = away_from_centre(vec(sum(abs2, W; dims = 2)))
    return if all(i -> pos[i] || iszero(wt[i]), eachindex(wt))
        wt
    else
        ifelse.(pos, wt, zero(eltype(wt)))
    end
end
"""
    away_observation_count(W::MatNum, w::Option{<:StatsBase.AbstractWeights}, wt::VecNum)
        -> Number

Returns the number of observations away from the centre, or the effective count of their weights.

The [`spatial_sign_scatter`](@ref) of the centred data leaves out the observations at the centre. A rule of the intensity that reads that scatter thus reads the sample size of the other observations. An observation that leaves the fit takes its weight with it, and the other weights keep their type, see [`observed_weights`](@ref). The count of these weights is the one of [`observation_weight_count`](@ref).

# Arguments

  - `W`: The centred data, `observations × assets`, with the centre at zero.
  - `w`: The observation weights, or `nothing`.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).

# Returns

  - `n::Number`: The count.

# Related

  - [`away_weights`](@ref)
  - [`observation_weight_count`](@ref)
  - [`tyler_intensity`](@ref)
  - [`mcd_intensity`](@ref)
"""
function away_observation_count(W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                                wt::VecNum)
    v = away_weights(W, wt)
    if v === wt
        return observation_weight_count(w, size(W, 1))
    end
    obs = .!iszero.(v)
    return observation_weight_count(observed_weights(w, obs), count(obs))
end
"""
    converged_steps(X::MatNum, mu::VecNum, V::MatNum, centre::VecNum, d2::VecNum, wt::VecNum,
                    m::Number, reg::ShapeShrinkage, max_iters::Integer)
        -> Tuple{VecNum, MatNum, Bool}
    converged_steps(X::MatNum, mu::VecNum, V::MatNum, centre::VecNum, d2::VecNum, wt::VecNum,
                    m::Number, reg::Nothing, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum, Bool}}
    converged_steps(X::MatNum, mu::VecNum, V::MatNum, centre::Nothing, d2::VecNum, wt::VecNum,
                    m::Number, reg::Option{<:ShapeShrinkage}, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the result of [`tyler_steps`](@ref) when its iterations converge.

With a fixed centre, the result is the last iterate and the flag `true`. With no shrinkage, the iterations also converge on a sample that fixes no shape, or that fixes more than one. The function then returns `nothing`, see [`away_shape_exists`](@ref).

With no fixed centre, a joint location on observations where the data do not put it is a failed fit, see [`vertex_fit`](@ref). The function returns `nothing`, as for a singular shape. With a location on no observation, it returns the fit and the flag `true`. A location on observations that the others hold in balance takes the shape fitted with these observations left out, the shape of the fixed point. Its flag is the one of that fit.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location of the last iterate.
  - `V`: The shape of the last iterate.
  - `centre`: The fixed centre, or `nothing`.
  - `d2`: The squared distance of each observation at the iterate before.
  - `wt`: The weight of each observation.
  - `m`: The median of `d2`.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations of the shape about the location.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: `(mu, V, true)` with a fixed centre, or `nothing` when the sample fixes no shape. With no fixed centre, the result of [`vertex_fit`](@ref).

# Related

  - [`tyler_steps`](@ref)
  - [`vertex_fit`](@ref)
"""
@inline function converged_steps(::MatNum, mu::VecNum, V::MatNum, ::VecNum, ::VecNum,
                                 ::VecNum, ::Number, ::ShapeShrinkage, ::Integer)
    return mu, V, true
end
@inline function converged_steps(::MatNum, mu::VecNum, V::MatNum, ::VecNum, d2::VecNum,
                                 wt::VecNum, m::Number, ::Nothing, ::Integer)
    return away_shape_exists(d2, wt, m, size(V, 1)) ? (mu, V, true) : nothing
end
@inline function converged_steps(X::MatNum, mu::VecNum, V::MatNum, ::Nothing, d2::VecNum,
                                 wt::VecNum, m::Number, reg::Option{<:ShapeShrinkage},
                                 max_iters::Integer)
    return vertex_fit(X, mu, V, d2, wt, m, reg, max_iters, true)
end
"""
    tyler_start(X::MatNum, w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum})
        -> Tuple{VecNum, MatNum, MatNum, Number}

Returns the iterate from which [`tyler_steps`](@ref) starts, and the scale of its test of convergence.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The fixed centre, or `nothing`.

# Returns

  - `mu::VecNum`: The coordinatewise weighted median, or `centre`.
  - `D::MatNum`: The observations less `mu`.
  - `V::MatNum`: The diagonal matrix of the squares of the robust scales of the columns of `D`, with the trace `p`.
  - `s0::Number`: The mean of the squared robust scales, weighted when `w` is.

# Related

  - [`robust_column_scale`](@ref)
  - [`quantile_scale`](@ref)
  - [`shape_converged`](@ref)
"""
function tyler_start(X::MatNum, w::Option{<:StatsBase.AbstractWeights},
                     centre::Option{<:VecNum})
    mu = if isnothing(centre)
        [observation_median(view(X, :, j), w) for j in axes(X, 2)]
    else
        centre
    end
    D = X .- transpose(mu)
    s = map(robust_column_scale, eachcol(D), mu)
    V = trace_normalise!(Matrix(LinearAlgebra.Diagonal(abs2.(s))))
    # The start scatter is the diagonal of the robust variances, `s0` times the start shape.
    # With weights, the scales of the weighted observations, which `tyler_fit` whitens with.
    sw = isnothing(w) ? s : map((x, m) -> quantile_scale(x, w, m), eachcol(D), mu)
    return mu, D, V, sum(abs2, sw) / size(X, 2)
end
"""
    tyler_steps(X::MatNum, w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                reg::Option{<:ShapeShrinkage}, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum, Bool}}

Iterates the fixed-point equations of [`TylerCovariance`](@ref) for the shape and, with no fixed centre, for the location.

A search over the shrinkage intensity reads the result, so the function does not raise on a singular shape and does not warn.

# Algorithm

 1. When more than half of the observations are equal, take them as one observation of their total weight, see [`merged_row_steps`](@ref). Start the location at the coordinatewise weighted median, or at `centre`. Start the shape at the diagonal matrix of the squares of the robust scales of the centred columns, from [`robust_column_scale`](@ref), scaled to the trace `p`. The start does not move the fixed point, and an outlier of any size does not make it singular.
 2. Repeat at most `max_iters` times:
     1. Factor the shape with [`scatter_cholesky`](@ref). When the shape is not positive definite, return `nothing`. Compute the squared distances `d2` in the metric of the shape, as [`squared_distances`](@ref) does. An observation that [`away_from_centre`](@ref) does not mark leaves both sums.
     2. Update the shape with [`tyler_shape_step`](@ref), and scale it to the trace `p`, or shrink it with [`shrink_shape!`](@ref).
     3. With no fixed centre, update the location with [`spatial_median_step`](@ref).
     4. Stop when the relative change of the shape and the change of the location are both below `sqrt(eps)`. [`shape_converged`](@ref) measures the change of the location in the metric of the scatter ``s_0 \\mathbf{V}``. ``s_0`` is the mean of the squared robust scales of step 1, so ``s_0`` times the start shape is the start scatter. With observation weights, ``s_0`` reads the weighted scales of [`quantile_scale`](@ref) instead. These are the scales of the observations that carry the weight. The test does not change when the data are multiplied by a constant. ``s_0`` stays fixed, so a shape that becomes singular does not loosen the test.
     5. When the iterations stop, read the result with [`converged_steps`](@ref). With no fixed centre, a location on observations that the others do not hold in balance gives `nothing`. With no shrinkage, a sample that does not fix one shape gives `nothing` too. The test reads the distances of step 2.1.
 3. Read the last iterate with [`stalled_steps`](@ref), which reads a location on observations in the same way.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The fixed centre, or `nothing`.
  - `reg`: The shrinkage to the identity matrix, or `nothing`.
  - `max_iters`: The largest number of iterations.

# Returns

  - `(mu, V, done)`: The location, the shape, and whether the iterations converged. The shape has the trace `p`, unless the form of `reg` is [`PenalisedShrinkage`](@ref).
  - `nothing`: The shape of an iterate is singular, or step 2.5 finds a failed fit. The observations lie on a hyperplane, or, with no fixed centre, the location approaches an observation. A short window, or weights that give one observation a large share, can give either.

# Related

  - [`tyler_fixed_point`](@ref)
  - [`tyler_shape_step`](@ref)
  - [`spatial_median_step`](@ref)

# References

  - $(ref_dict[:tyler1987])
  - $(ref_dict[:hettmansperger2002])
"""
@inline function tyler_steps(X::MatNum, w::Option{<:StatsBase.AbstractWeights},
                             centre::Option{<:VecNum}, reg::Option{<:ShapeShrinkage},
                             max_iters::Integer)
    # Inlined, so that the `nothing` or the tuple of the result is not boxed on the path of
    # `tyler_fixed_point`, which is the path of every fit (32 bytes a fit, measured).
    wt = observation_weight_vector(X, w)
    k = majority_row(X, 0)
    if !isnothing(k)
        # The median distance would be the one of these equal observations alone (#3135).
        return @noinline merged_row_steps(X, w, wt, k, centre, reg, max_iters)
    end
    mu, D, V, s0 = tyler_start(X, w, centre)
    tol = sqrt(eps(real(eltype(V))))
    for _ in 1:max_iters
        C = scatter_cholesky(V, size(X, 1))
        if isnothing(C)
            return nothing
        end
        d2 = vec(sum(abs2, D / C.U; dims = 2))
        m = Statistics.median(d2)
        pos = away_from_centre(d2, m)
        Vs = tyler_shape_step(D, d2, wt, pos)
        Vn = isnothing(reg) ? trace_normalise!(Vs) : shrink_shape!(reg.form, Vs, reg.rho)
        mun = isnothing(centre) ? spatial_median_step(X, mu, C, d2, wt, pos) : mu
        done = shape_converged(mu, V, mun, Vn, s0, tol)
        mu, V = mun, Vn
        D = X .- transpose(mu)
        if done
            return converged_steps(X, mu, V, centre, d2, wt, m, reg, max_iters)
        end
    end
    return stalled_steps(X, mu, V, centre, wt, reg, max_iters)
end
"""
    stalled_steps(X::MatNum, mu::VecNum, V::MatNum, centre::VecNum, wt::VecNum,
                  reg::ShapeShrinkage, max_iters::Integer) -> Tuple{VecNum, MatNum, Bool}
    stalled_steps(X::MatNum, mu::VecNum, V::MatNum, centre::VecNum, wt::VecNum, reg::Nothing,
                  max_iters::Integer) -> Option{Tuple{VecNum, MatNum, Bool}}
    stalled_steps(X::MatNum, mu::VecNum, V::MatNum, centre::Nothing, wt::VecNum,
                  reg::Option{<:ShapeShrinkage}, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the result of [`tyler_steps`](@ref) when its iterations do not converge.

With a fixed centre, the result is the last iterate and the flag `false`. With no shrinkage, the function returns `nothing` on a sample that fixes no shape, see [`away_shape_exists`](@ref).

With no fixed centre, the location can reach an observation, and its squared distance then stays near `eps` times the median. [`away_from_centre`](@ref) then keeps the term of the observation at one step and leaves it out at the next, so the shape does not converge.

The function reads the location as [`converged_steps`](@ref) does, in the metric of the last shape, see [`vertex_fit`](@ref). A shape that does not converge can tend to a singular matrix, and its metric can then hide an observation near the location. An observation that is near it in the distances of [`unit_free_distances`](@ref) thus counts as one at the location too. Neither reading depends on the unit of an asset.

The metric of the last shape can also read an observation away from the location as near it. [`settled_iterate`](@ref) then goes on from the last shape, and refuses it when a flat collapses it. A last shape that [`scatter_cholesky`](@ref) reads as singular gives `nothing`.

The method of a fixed centre reads the squared distances of [`unit_free_distances`](@ref), and not the metric of that shape. It counts the observations away from the centre, and a shape that is almost singular hides some of them.

A location on observations that the others do not hold in balance is a failed fit, and the function returns `nothing`. A location that they hold in balance is the fixed point. The function then returns the shape fitted without these observations, and the flag of that fit. Otherwise, it returns the last iterate and the flag `false`.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location of the last iterate.
  - `V`: The shape of the last iterate.
  - `centre`: The fixed centre, or `nothing`.
  - `wt`: The weight of each observation.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations of the shape about the location.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: The result of [`vertex_fit`](@ref), or the last iterate with `false` at a location on no observation. A fixed centre gives the last iterate with `false`, or `nothing` when the sample fixes no shape.

# Related

  - [`tyler_steps`](@ref)
  - [`converged_steps`](@ref)
  - [`near_scale`](@ref)
  - [`unit_free_distances`](@ref)
"""
@inline function stalled_steps(::MatNum, mu::VecNum, V::MatNum, ::VecNum, ::VecNum,
                               ::ShapeShrinkage, ::Integer)
    return mu, V, false
end
@inline function stalled_steps(X::MatNum, mu::VecNum, V::MatNum, ::VecNum, wt::VecNum,
                               ::Nothing, ::Integer)
    # Not the metric of the shape: when it is almost singular, an observation away from the
    # centre reads as at it.
    d2 = first(unit_free_distances(X, mu))
    return if away_shape_exists(d2, wt, Statistics.median(d2), size(V, 1))
        mu, V, false
    else
        nothing
    end
end
@inline function stalled_steps(X::MatNum, mu::VecNum, V::MatNum, ::Nothing, wt::VecNum,
                               reg::Option{<:ShapeShrinkage}, max_iters::Integer)
    # Inlined, as `tyler_steps` is, so that its result is not boxed.
    C = scatter_cholesky(V, size(X, 1))
    if isnothing(C)
        return nothing
    end
    d2 = squared_distances(X, mu, C)
    # The metric of a shape that is almost singular can hide an observation near the location.
    e2 = first(unit_free_distances(X, mu))
    tol = sqrt(eps(eltype(e2))) * near_scale(e2, wt, Statistics.median(e2))
    d2 .= ifelse.(e2 .<= tol, zero(eltype(d2)), d2)
    return vertex_fit(X, mu, V, d2, wt, Statistics.median(d2), reg, max_iters, false)
end
"""
    tyler_fixed_point(X::MatNum, w::Option{<:StatsBase.AbstractWeights},
                      centre::Option{<:VecNum}, reg::Option{<:ShapeShrinkage},
                      max_iters::Integer) -> Tuple{VecNum, MatNum}

Solves the fixed-point equations of [`TylerCovariance`](@ref) for the shape and, with no fixed centre, for the location.

The function iterates with [`tyler_steps`](@ref), and warns when `max_iters` iterations do not converge. It then returns the last iterate.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The fixed centre, or `nothing`.
  - `reg`: The shrinkage to the identity matrix, or `nothing`.
  - `max_iters`: The largest number of iterations.

# Validation

  - The shape of each iterate is positive definite, as [`scatter_cholesky`](@ref) reads it. Otherwise, the function raises a [`SingularFitError`](@ref). With no fixed centre and a short window, the location can approach an observation. The shape then becomes singular.
  - With no shrinkage, the sample fixes one shape about a fixed centre, see [`away_shape_exists`](@ref). With no fixed centre, it holds enough different observations, and its weights admit the location, see [`joint_rows_suffice`](@ref) and [`joint_weights_suffice`](@ref). Otherwise, the function raises a [`SingularFitError`](@ref) too.
  - With no fixed centre, the iterations do not converge on observations that the others do not hold in balance, see [`vertex_fit`](@ref). Otherwise, the function raises a [`SingularFitError`](@ref) too. An intensity below the one at which the joint fit exists gives such a location, see [`tyler_intensity_bound`](@ref). The text of the error names a fixed centre (`me`) as a remedy only when the centre is not fixed.

# Returns

  - `(mu, V)`: The location and the shape. The shape has the trace `p`, unless the form of `reg` is [`PenalisedShrinkage`](@ref).

# Related

  - [`TylerCovariance`](@ref)
  - [`tyler_steps`](@ref)
"""
function tyler_fixed_point(X::MatNum, w::Option{<:StatsBase.AbstractWeights},
                           centre::Option{<:VecNum}, reg::Option{<:ShapeShrinkage},
                           max_iters::Integer)
    fit = tyler_steps(X, w, centre, reg, max_iters)
    @argcheck(!isnothing(fit),
              SingularFitError(if isnothing(centre)
                                   "the Tyler shape became singular in its fixed point, or the joint location converged on one observation, or the sample does not fix one location and one shape. The observations lie on a hyperplane, or the location approaches an observation, or the different observations are too few. A window short against the number of assets p, equal observations, or observation weights that give one observation a large share, can give each cause. With no shrinkage, the fit needs p + 3 different observations or more, none of them with more than 1/(p + 1) of the weight. When the location lies on an observation, p + 1 others are enough, and none of them can hold 1/p of their weight. Use a shrinkage, such as `shr = TylerShrinkage()`, with a larger intensity, or a longer window. Fix the centre with `me` when more than p observations lie away from it. Too few iterations can also be the cause, so raise the field `max_iters` of `TylerCovariance` when it is small, got $(max_iters)"
                               else
                                   "the Tyler shape became singular in its fixed point, or it does not exist or is not unique on this sample. The observations, centred at the fixed centre, lie on a hyperplane, which a window short against the number of assets can give, or one heavy observation holds too much of the weight. Observations at the centre leave the fit, and the others can then be too few. Use a shrinkage, such as `shr = TylerShrinkage()`, with a larger intensity, flatter observation weights or a longer window"
                               end))
    mu, V, done = fit
    if !done
        @warn("The fixed point of Tyler's M-estimator did not converge in $(max_iters) iterations, the field `max_iters` of `TylerCovariance`. The last iterate is returned.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return mu, V
end
"""
    observation_median(x::VecNum, w::Option{<:StatsBase.AbstractWeights}) -> Number

Returns the median of `x`, weighted by the observation weights `w` when they are not `nothing`.

The weighted median is the one of `StatsBase`. Under `StatsBase.FrequencyWeights` it is the median of the data with each value repeated by its weight.

# Arguments

  - `x`: The values.
  - `w`: The observation weights, or `nothing`.

# Returns

  - `m::Number`: The median.

# Related

  - [`tyler_fixed_point`](@ref)
  - [`tyler_scale`](@ref)
"""
function observation_median(x::VecNum, ::Nothing)
    return Statistics.median(x)
end
function observation_median(x::VecNum, w::StatsBase.AbstractWeights)
    return Statistics.median(x, w)
end
"""
    trace_normalise!(V::MatNum) -> MatNum

Scales the shape matrix `V` in place to the trace `p`, its number of rows.

# Arguments

  - `V`: The shape matrix.

# Returns

  - `V::MatNum`: The input matrix, scaled.

# Related

  - [`tyler_fixed_point`](@ref)
"""
function trace_normalise!(V::MatNum)
    V .*= size(V, 1) / LinearAlgebra.tr(V)
    return V
end
"""
    tyler_shape_step(D::MatNum, d2::VecNum, wt::VecNum, pos::AbstractVector{Bool}) -> Matrix

Returns one step of the shape equation of [`TylerCovariance`](@ref): ``p \\sum_t w_t \\boldsymbol{x}_t \\boldsymbol{x}_t^\\intercal / d_t^2 \\, / \\sum_t w_t`` over the observations of `pos`.

The step multiplies each row by the square root of its weight and takes one product of the result with itself, so the matrix is exactly symmetric.

# Arguments

  - `D`: The data minus the location, `observations × assets`.
  - `d2`: The squared distance of each observation.
  - `wt`: The weight of each observation.
  - `pos`: The observations away from the centre.

# Returns

  - `V::Matrix`: The new shape, before the normalisation.

# Related

  - [`tyler_fixed_point`](@ref)
"""
function tyler_shape_step(D::MatNum, d2::VecNum, wt::VecNum, pos::AbstractVector{Bool})
    A = ifelse.(pos, sqrt.(wt ./ d2), zero(eltype(d2))) .* D
    return size(D, 2) * (transpose(A) * A) / sum(wt[pos])
end
"""
    spatial_median_step(X::MatNum, mu::VecNum, C::LinearAlgebra.Cholesky, d2::VecNum,
                        wt::VecNum, pos::AbstractVector{Bool}) -> Vector

Returns one step of the weighted spatial median in the metric of the shape with the Cholesky factorisation `C`, the location equation of [`TylerCovariance`](@ref).

The step is the Weiszfeld step ``\\tilde{\\boldsymbol{\\mu}} = \\sum_t (w_t/d_t) \\boldsymbol{x}_t / \\sum_t (w_t/d_t)`` over the observations away from the centre. When some observations are at the centre, with the total weight ``\\eta``, the step is the modification of Vardi and Zhang: ``\\max(0, 1 - \\eta/r) \\tilde{\\boldsymbol{\\mu}} + \\min(1, \\eta/r) \\boldsymbol{\\mu}``, where ``r`` is the length of ``\\sum_t w_t (\\boldsymbol{x}_t - \\boldsymbol{\\mu})/d_t`` in the metric of the shape. The function reads ``r`` with the factor of `C`, which [`scatter_cholesky`](@ref) accepted, so it solves no other factorisation of the shape. The R package `ICSNP`, version 1.2-0, takes the same step in its spatial median.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `mu`: The location.
  - `C`: The Cholesky factorisation of the shape.
  - `d2`: The squared distance of each observation.
  - `wt`: The weight of each observation.
  - `pos`: The observations away from the centre.

# Returns

  - `mu::Vector`: The new location.

# Related

  - [`tyler_fixed_point`](@ref)

# References

  - $(ref_dict[:hettmansperger2002])
"""
function spatial_median_step(X::MatNum, mu::VecNum, C::LinearAlgebra.Cholesky, d2::VecNum,
                             wt::VecNum, pos::AbstractVector{Bool})
    a = ifelse.(pos, wt ./ sqrt.(d2), zero(eltype(d2)))
    mt = vec(transpose(X) * a) / sum(a)
    eta = sum(wt[.!pos])
    if iszero(eta)
        return mt
    end
    R = vec(transpose(X .- transpose(mu)) * a)
    r = LinearAlgebra.norm(C.L \ R)
    return max(zero(r), 1 - eta / r) * mt + min(one(r), eta / r) * mu
end
"""
    tyler_scale(ve::Nothing, X::MatNum, mu::VecNum, V::MatNum, w::Option{<:StatsBase.AbstractWeights},
                v::Nothing, centre::Option{<:VecNum}; kwargs...) -> Matrix
    tyler_scale(ve::Nothing, X::MatNum, mu::VecNum, V::MatNum, w::Option{<:StatsBase.AbstractWeights},
                v::VecNum, centre::Option{<:VecNum}; kwargs...) -> Matrix
    tyler_scale(ve::StatsBase.CovarianceEstimator, X::MatNum, mu::VecNum, V::MatNum,
                w::Option{<:StatsBase.AbstractWeights}, v::Option{<:VecNum},
                centre::Option{<:VecNum}; kwargs...) -> Matrix

Scales the shape of [`TylerCovariance`](@ref) to a covariance matrix.

The first `nothing` method multiplies the shape by the weighted median of the squared distances in its metric, divided by the median of the ``\\chi^2_p`` distribution. At the normal model, half of the squared distances in the metric of the covariance are below that median, so the scale is consistent. The second `nothing` method is the one of a shrunk shape. It scales the trace to the sum of the robust variances `v`. The estimator method keeps the correlation of the shape and takes the standard deviations from `std(ve, X)`, through [`library_covariance_estimator`](@ref) for an estimator of another package.

# Arguments

  - `ve`: The variance estimator, or `nothing`.
  - `X`: The data matrix, `observations × assets`.
  - `mu`: The location.
  - `V`: The shape.
  - `w`: The observation weights, or `nothing`.
  - `v`: The robust variance of each asset for a shrunk shape, or `nothing`.
  - `centre`: The fixed centre, or `nothing` for the joint location. The first method reads it alone.
  - `kwargs...`: More keyword arguments for `std(ve, X)`.

# Validation

  - The weighted median of the squared distances is positive, in the first method. An observation at the centre has the distance zero and counts in the median. The median is zero when about half of the weight or more lies at the centre. The function then raises a [`SingularFitError`](@ref). It does so too when that weight lies nearer to the centre than the fit resolves, see [`scale_at_location`](@ref). Below that share, the observations at the centre lower the median, and the covariance with it.

# Returns

  - `sigma::Matrix`: The covariance matrix.

# Related

  - [`TylerCovariance`](@ref)
  - [`scale_at_location`](@ref)
"""
function tyler_scale(::Nothing, X::MatNum, mu::VecNum, V::MatNum,
                     w::Option{<:StatsBase.AbstractWeights}, ::Nothing,
                     centre::Option{<:VecNum}; kwargs...)
    d2 = squared_distances(X, mu, V)
    md = observation_median(d2, w)
    @argcheck(!scale_at_location(md, d2, X, mu, w, centre),
              SingularFitError("the scale of the Tyler covariance is zero, because about half of the weight of the observations or more lies at the centre. The scale is the median of the squared distances of all the observations, and an observation at the centre has the distance zero, to the resolution of the fit. Use a variance estimator, such as `ve = SimpleVariance()`, a shrinkage, such as `shr = TylerShrinkage()`, less weight on the observations at the centre, or a longer window"))
    med = Distributions.quantile(Distributions.Chisq(size(X, 2)), 0.5)
    return V .* (md / convert(typeof(md), med))
end
function tyler_scale(::Nothing, ::MatNum, ::VecNum, V::MatNum,
                     ::Option{<:StatsBase.AbstractWeights}, v::VecNum, ::Option{<:VecNum};
                     kwargs...)
    return V .* (sum(v) / LinearAlgebra.tr(V))
end
function tyler_scale(ve::StatsBase.CovarianceEstimator, X::MatNum, ::VecNum, V::MatNum,
                     ::Option{<:StatsBase.AbstractWeights}, ::Option{<:VecNum},
                     ::Option{<:VecNum}; kwargs...)
    sd = vec(Statistics.std(library_covariance_estimator(ve), X; dims = 1, kwargs...))
    return StatsBase.cor2cov!(StatsBase.cov2cor(V), sd)
end
"""
    scale_at_location(md::Number, d2::VecNum, X::MatNum, mu::VecNum,
                      w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum}) -> Bool

Answer whether the scale of [`tyler_scale`](@ref) is the distance of observations at the location, and thus zero.

The median `md` of the squared distances is zero when half of the weight lies on the location to the bit. Two more cases give a value near zero that is no scale:

 1. The nearer half of the weight differs from the location by a rounding error alone, see [`rounding_share`](@ref). That error has the size of the entries of the nearer half, so an outlier of any size does not enter it.
 2. The nearer half of the weight lies on `p` different observations or fewer, and they are at the location by the rule of the fit. That rule reads a squared distance to `sqrt(eps)` times the median for the joint location, see [`vertex_fit`](@ref). It reads a squared distance to `eps` times the median for a fixed centre, see [`away_from_centre`](@ref). The median here is over the different observations, because a heavy one does not add a direction.

With more than `p` different observations there, the data hold a cluster with a shape of its own, and `md` is its scale.

# Arguments

  - `md`: The weighted median of `d2`.
  - `d2`: The squared distance of each observation.
  - `X`: The data matrix, `observations × assets`.
  - `mu`: The location.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The fixed centre, or `nothing` for the joint location.

# Returns

  - `flag::Bool`: `true` when the scale is zero, to the resolution of the fit.

# Related

  - [`tyler_scale`](@ref)
  - [`rounding_share`](@ref)
  - [`run_weights`](@ref)
"""
function scale_at_location(md::Number, d2::VecNum, X::MatNum, mu::VecNum,
                           w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum})
    tol = isnothing(centre) ? sqrt(eps(eltype(d2))) : eps(eltype(d2))
    # The common path allocates nothing.
    if iszero(md) || md > tol * maximum(d2)
        return iszero(md)
    end
    # The nearer half of the weight differs from the location by a rounding error alone.
    # An outlier is not in that half, so it does not set the size of the error.
    half = d2 .<= md
    rnd = rounding_share(X) * maximum(abs, view(X, half, :))
    if all(i -> !half[i] || all(j -> abs(X[i, j] - mu[j]) <= rnd, axes(X, 2)), axes(X, 1))
        return true
    end
    e2 = d2[.!iszero.(run_weights(X, observation_weight_vector(X, w)))]
    lim = tol * Statistics.median(e2)
    return md <= lim && count(<=(lim), e2) <= size(X, 2)
end
"""
    data_location(X::MatNum, W::MatNum, m::VecNum, root::MatNum, mw::VecNum) -> VecNum

Returns the joint location of a shrunk [`TylerCovariance`](@ref) in the coordinates of the data.

A location on an observation is that observation to the bit. The product with `root` adds a rounding error to it. The distance of the observation is then that error, and its weight in the result is the inverse of the error. With half of the observations there, that weight was `1e34`.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `W`: The data less `m`, multiplied by the inverse of `root`.
  - `m`: The pilot centre.
  - `root`: The symmetric root of the target.
  - `mw`: The location in the coordinates of `W`.

# Returns

  - `mu::VecNum`: The observation of `X` when `mw` is one of `W`, and `m + root * mw` otherwise.

# Related

  - [`tyler_fit`](@ref)
  - [`vertex_run_fit`](@ref)
"""
function data_location(X::MatNum, W::MatNum, m::VecNum, root::MatNum, mw::VecNum)
    i = findfirst(t -> view(W, t, :) == mw, axes(W, 1))
    mu = m + root * mw
    return isnothing(i) ? mu : convert(typeof(mu), X[i, :])
end

export TylerCovariance
