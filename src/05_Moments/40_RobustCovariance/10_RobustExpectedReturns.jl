"""
$(DocStringExtensions.TYPEDEF)

Reads the robust location of a robust covariance fit as an expected-returns vector, so that any `me` slot can hold it.

The adapter fits `ce` on the returns that it receives, and keeps the `mu` of the [`RobustCovarianceResult`](@ref). An outlier moves the sample mean in proportion to its size, and it moves the location of a robust fit little. A prior can take the adapter as its `me` and a robust covariance estimator as its `ce`. With one estimator in both slots, [`prior`](@ref) fits it twice, and [`covariance_forecast_evaluation`](@ref) fits it once at each step.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RobustExpectedReturns(;
        ce::TD{<:AbstractRobustCovarianceEstimator} = MinimumCovarianceDeterminant()
    ) -> RobustExpectedReturns

Keywords correspond to the struct's fields. `ce` can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the adapter resolves the schedule at each fold. A fit with no fold sets it to its `default`, or to `MinimumCovarianceDeterminant()`, see [`reset_time_dependent_fields`](@ref).

## Validation

  - Each entry of a schedule in `ce` is a robust covariance estimator, see [`assert_time_dependent_substitution`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> RobustExpectedReturns(; ce = TylerCovariance())
RobustExpectedReturns
  ce ┼ TylerCovariance
     │           me ┼ nothing
     │           ve ┼ nothing
     │          shr ┼ nothing
     │   share_test ┼ nothing
     │        iters ┼ Int64: 1000
     │            w ┼ nothing
     │            q ┴ Float64: 0.975
```

# Related

  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`TylerCovariance`](@ref)
  - [`PriorExpectedReturns`](@ref)
"""
@propagatable @concrete struct RobustExpectedReturns <: AbstractExpectedReturnsEstimator
    """
    $(field_dict[:rob_ce])
    """
    @fprop @vprop ce
    function RobustExpectedReturns(ce::TD{<:AbstractRobustCovarianceEstimator})
        assert_time_dependent_substitution(RobustExpectedReturns, (; ce),
                                           time_dependent_field_defaults(RobustExpectedReturns))
        return new{typeof(ce)}(ce)
    end
end
function RobustExpectedReturns(;
                               ce::TD{<:AbstractRobustCovarianceEstimator} = MinimumCovarianceDeterminant())::RobustExpectedReturns
    return RobustExpectedReturns(ce)
end
function time_dependent_field_defaults(::Type{<:RobustExpectedReturns})::NamedTuple
    return (; ce = MinimumCovarianceDeterminant())
end
"""
    Statistics.mean(me::RobustExpectedReturns, X::MatNum; dims::Int = 1,
                    robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)

Fits the robust covariance estimator of the adapter on `X`, and returns the robust location as a matrix.

# Algorithm

 1. Check `dims`.
 2. Set a [`TimeDependent`](@ref) schedule in `me.ce` that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule.
 3. Fit `me.ce` on `X` with [`robust_moments`](@ref), or read the fit from the record `robust_fits`.
 4. Reshape the `mu` of the fit to `(1, N)` when `dims == 1`, and to `(N, 1)` when `dims == 2`.

# Arguments

  - `me`: The adapter.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:robust_fits])
  - `kwargs...`: More keyword arguments for the fit.

# Validation

  - $(val_dict[:dims])
  - Everything the fit of `me.ce` refuses.

# Returns

  - `mu::Matrix{<:Number}`: The robust location, shaped `(1, N)` when `dims == 1` and `(N, 1)` when `dims == 2`.

# Related

  - [`RobustExpectedReturns`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`robust_moments`](@ref)
"""
function Statistics.mean(me::RobustExpectedReturns, X::MatNum; dims::Int = 1,
                         robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)
    assert_dims(dims)
    me = reset_time_dependent_fit(me)
    mu = last(robust_moments(robust_fits, me.ce, X; dims = dims, kwargs...))
    return isone(dims) ? reshape(mu, 1, :) : reshape(mu, :, 1)
end
# An estimator that centres on a robust location fits it for its matrix and for its location, so
# the two reads share the fit (#3187). `robust_fit_keywords` documents every method.
function robust_fit_keywords(me::RobustExpectedReturns)
    return robust_fit_keywords(me.ce)
end
function robust_fit_keywords(est::Union{Covariance, SimpleVariance, ExcessExpectedReturns,
                                        WindowedExpectedReturns})
    return robust_fit_keywords(est.me)
end
function robust_fit_keywords(ve::WindowedVariance)
    return robust_fit_keywords(ve.ve)
end
function robust_fit_keywords(me::Union{EquilibriumExpectedReturns,
                                       StandardDeviationExpectedReturns,
                                       VarianceExpectedReturns})
    return robust_fit_keywords(me.ce)
end
function robust_fit_keywords(me::ShrunkExpectedReturns)
    return robust_fit_keywords(me.me, me.ce)
end
# The location of a robust fit is worth the count of the fit. A given `me` fixes the centre, so
# the location is then the mean of `me`, and it is worth the count of that mean.
function effective_observation_count(me::RobustExpectedReturns, X::MatNum; kwargs...)
    return effective_observation_count(me.ce, X; kwargs...)
end
function effective_observation_count(me::RobustExpectedReturns{<:Union{MinimumCovarianceDeterminant{<:AbstractExpectedReturnsEstimator},
                                                                       TylerCovariance{<:AbstractExpectedReturnsEstimator}}},
                                     X::MatNum; kwargs...)
    return effective_observation_count(me.ce.me, X; kwargs...)
end
# The location of an MCD is a mean of the observations that it keeps, or a weighted mean with
# the bisquare weights, which are not negative; a given `me` fixes it (#2672).
# `centre_in_affine_hull` documents every method.
function centre_in_affine_hull(me::RobustExpectedReturns{<:MinimumCovarianceDeterminant})
    return isnothing(me.ce.me) || centre_in_affine_hull(me.ce.me)
end
# The joint location of a Tyler fit is a weighted mean of the observations at its fixed point,
# unless the pilot centre stands for it. The weights `w`, static or a `DynamicAbstractWeights`,
# make it a weighted mean whose weights sum to a nonzero value, as for `SimpleExpectedReturns`; a
# given `me` fixes the location (#2672, ruling J-R3 j4).
function centre_in_affine_hull(me::RobustExpectedReturns{<:TylerCovariance{Nothing}})
    return keeps_joint_location(me.ce.shr)
end
function centre_in_affine_hull(me::RobustExpectedReturns{<:TylerCovariance{<:AbstractExpectedReturnsEstimator}})
    return centre_in_affine_hull(me.ce.me)
end
# A schedule that no fold loop resolved takes its value outside every fold loop first, so the
# count reads the estimator that the fit reads. Inside a fold, the reset refuses it as the fit does.
function effective_observation_count(me::RobustExpectedReturns{<:Union{TimeDependent,
                                                                       MinimumCovarianceDeterminant{<:TimeDependent},
                                                                       TylerCovariance{<:TimeDependent}}},
                                     X::MatNum; kwargs...)
    return effective_observation_count(reset_time_dependent_fit(me), X; kwargs...)
end
# The adapter fits a robust scatter, also when `ce` is a schedule whose entries the field walk of
# `needs_general_position` does not read. `needs_general_position` documents every method.
function needs_general_position(::RobustExpectedReturns)
    return true
end
# The limit of the fit reads the estimator that the fit reads, so a schedule takes its value
# outside every fold loop first, and a fit inside a fold refuses it. `fit_rows_message`
# documents every method.
function fit_rows_message(me::RobustExpectedReturns, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fields_rows_message(reset_time_dependent_fit(me), X, pnl, active_mask)
end

export RobustExpectedReturns
