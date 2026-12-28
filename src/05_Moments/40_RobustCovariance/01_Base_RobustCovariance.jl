"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the covariance estimators that resist outliers in the returns.

A bad tick, a split that the data source does not record, or one extreme day moves the sample covariance much. A robust estimator gives each observation a weight that falls with its distance from the centre of the data, so a few bad rows cannot control the estimate. [`MinimumCovarianceDeterminant`](@ref), [`TylerCovariance`](@ref), [`SCovariance`](@ref) and [`MMCovariance`](@ref) are its subtypes.

# Interfaces

A subtype implements one method:

  - `StatsAPI.fit(ce, X::MatNum; dims::Int = 1, mean = nothing, kwargs...) -> RobustCovarianceResult`: Fits the robust location and scatter, and returns them with the distance, the weight and the outlier flag of each observation in a [`RobustCovarianceResult`](@ref).

The family then gives `Statistics.cov(ce, X; dims, mean)`, which returns the `sigma` of the fit, and `Statistics.cor(ce, X; dims, mean)`, which rescales it to a correlation matrix. The fallbacks of `var` and `std` read the diagonal of `cov`. So every consumer of a covariance estimator, such as a prior, a distance or an uncertainty set, reads the robust covariance with no change. [`RobustExpectedReturns`](@ref) reads the `mu` of the fit. [`forecast_location`](@ref) reads it too, because the scatter is about that location and not about the sample mean. A subtype needs no method of `forecast_location` or of [`robust_fit_keywords`](@ref).

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`TylerCovariance`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`RobustExpectedReturns`](@ref)
  - [`forecast_location`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
"""
abstract type AbstractRobustCovarianceEstimator <: AbstractCovarianceEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Holds the hyperplanes of an exact fit: the observations of the fit lie on each of them.

An exact fit is a subset of observations whose covariance matrix is singular, see [`AbstractExactFitRule`](@ref). Its observations lie in the affine subspace of the points `x` with `transpose(normal) * x == offset`. A column of `normal` spans one direction of the null space of the covariance. The covariance gives the variance zero to the combination of the assets in that column. An asset whose return is zero on each observation of the subset gives the column of that asset, with the offset zero.

[`KeepExactFit`](@ref) returns it in the field `hyperplane` of a [`RobustCovarianceResult`](@ref), see [`exact_fit_hyperplane`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExactFitHyperplane(;
        normal::MatNum,
        offset::VecNum
    ) -> ExactFitHyperplane

Keywords correspond to the struct's fields.

## Validation

  - `normal` has one column for each entry of `offset`.

# Examples

```jldoctest
julia> hp = ExactFitHyperplane(; normal = reshape([0.0, 1.0], 2, 1), offset = [0.0]);

julia> transpose(hp.normal) * [0.3, 0.0] == hp.offset
true
```

# Related

  - [`RobustCovarianceResult`](@ref)
  - [`KeepExactFit`](@ref)
  - [`exact_fit_hyperplane`](@ref)
"""
@concrete struct ExactFitHyperplane <: AbstractResult
    """
    $(field_dict[:efh_normal])
    """
    normal
    """
    $(field_dict[:efh_offset])
    """
    offset
    function ExactFitHyperplane(normal::MatNum, offset::VecNum)
        @argcheck(size(normal, 2) == length(offset),
                  DimensionMismatch("normal must have one column for each entry of offset. Got size(normal, 2) => $(size(normal, 2)) and length(offset) => $(length(offset))"))
        return new{typeof(normal), typeof(offset)}(normal, offset)
    end
end
function ExactFitHyperplane(; normal::MatNum, offset::VecNum)::ExactFitHyperplane
    return ExactFitHyperplane(normal, offset)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the fit of a robust covariance estimator: the location, the scatter, and the squared distance, the weight and the outlier flag of each observation.

`StatsAPI.fit` of an [`AbstractRobustCovarianceEstimator`](@ref) returns it. The weight of an observation is the weight that it has in the estimate of `sigma`. The flag marks an observation whose squared distance is above a cut-off of the probability `q`, the field of the estimator. With no shrinkage, the cut-off is the quantile of the ``\\chi^2_p`` distribution, see [`robust_outliers`](@ref).

The fit of [`KeepExactFit`](@ref) is an exact fit: its `sigma` is singular, and `hyperplane` holds the hyperplanes of its observations, see [`ExactFitHyperplane`](@ref). Every other fit has `hyperplane = nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RobustCovarianceResult(;
        mu::VecNum,
        sigma::MatNum,
        d2::VecNum,
        w::VecNum,
        outlier::AbstractVector{Bool},
        intensity::Option{<:Number} = nothing,
        hyperplane::Option{<:ExactFitHyperplane} = nothing
    ) -> RobustCovarianceResult

Keywords correspond to the struct's fields. The positional constructor takes `hyperplane` last, with the default `nothing`.

## Validation

  - `sigma` is square, and its size is the length of `mu`.
  - `d2`, `w` and `outlier` have one length, the number of observations.
  - The `normal` of `hyperplane` has one row for each entry of `mu`.

# Examples

```jldoctest
julia> r = RobustCovarianceResult(; mu = [0.0, 0.0], sigma = [1.0 0.0; 0.0 1.0], d2 = [0.5, 9.0],
                                  w = [1.0, 0.0], outlier = BitVector([0, 1]));

julia> r.outlier
2-element BitVector:
 0
 1
```

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`TylerCovariance`](@ref)
  - [`ExactFitHyperplane`](@ref)
"""
@concrete struct RobustCovarianceResult <: AbstractResult
    """
    $(field_dict[:rob_mu])
    """
    mu
    """
    $(field_dict[:rob_sigma])
    """
    sigma
    """
    $(field_dict[:rob_d2])
    """
    d2
    """
    $(field_dict[:rob_w])
    """
    w
    """
    $(field_dict[:rob_outlier])
    """
    outlier
    """
    $(field_dict[:rob_rho])
    """
    intensity
    """
    $(field_dict[:rob_hyperplane])
    """
    hyperplane
    function RobustCovarianceResult(mu::VecNum, sigma::MatNum, d2::VecNum, w::VecNum,
                                    outlier::AbstractVector{Bool},
                                    intensity::Option{<:Number},
                                    hyperplane::Option{<:ExactFitHyperplane} = nothing)
        @argcheck(size(sigma) == (length(mu), length(mu)),
                  DimensionMismatch("sigma must be square, with the size of mu. Got size(sigma) => $(size(sigma)) and length(mu) => $(length(mu))"))
        @argcheck(length(d2) == length(w) == length(outlier),
                  DimensionMismatch("d2, w and outlier must have one length. Got $(length(d2)), $(length(w)) and $(length(outlier))"))
        @argcheck(isnothing(hyperplane) || size(hyperplane.normal, 1) == length(mu),
                  DimensionMismatch("the normal of hyperplane must have one row for each entry of mu. Got size(hyperplane.normal, 1) => $(size(hyperplane.normal, 1)) and length(mu) => $(length(mu))"))
        return new{typeof(mu), typeof(sigma), typeof(d2), typeof(w), typeof(outlier),
                   typeof(intensity), typeof(hyperplane)}(mu, sigma, d2, w, outlier,
                                                          intensity, hyperplane)
    end
end
function RobustCovarianceResult(; mu::VecNum, sigma::MatNum, d2::VecNum, w::VecNum,
                                outlier::AbstractVector{Bool},
                                intensity::Option{<:Number} = nothing,
                                hyperplane::Option{<:ExactFitHyperplane} = nothing)::RobustCovarianceResult
    return RobustCovarianceResult(mu, sigma, d2, w, outlier, intensity, hyperplane)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds one fit of a robust covariance estimator, with the sample that it read.

[`robust_moments`](@ref) builds it and keeps it in a [`RobustFitRecord`](@ref). The arrays are copies, so a caller that writes into a matrix that it got does not change the record.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`RobustFitRecord`](@ref)
  - [`robust_moments`](@ref)
"""
@concrete struct RobustFitEntry
    """
    `ce`: The robust covariance estimator.
    """
    ce
    """
    `mean`: The given centre of the fit, or `nothing`.
    """
    mean
    """
    `X`: The sample, `observations × assets`.
    """
    X
    """
    `sigma`: The scatter of the fit.
    """
    sigma
    """
    `mu`: The location of the fit.
    """
    mu
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the robust fits of one read of a covariance matrix and of the location that it is about.

A robust estimator solves for the two moments in one fit. The two verbs `cov` and [`forecast_location`](@ref) each fit it, so a caller of both pays for two fits. A search with an unseeded random generator then gives a matrix and a location of two different fits. A caller of both verbs makes one record and passes it to each of them as the keyword `robust_fits`. The first verb writes the fit into the record, and the second verb reads it there.

A wrapper or a prior passes the keyword to the estimator that it holds, as it passes every keyword that it does not read. The record belongs to one read. The next step of an evaluation makes a new one.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RobustFitRecord() -> RobustFitRecord

The record starts with no fit.

# Related

  - [`RobustFitEntry`](@ref)
  - [`robust_fit_keywords`](@ref)
  - [`robust_moments`](@ref)
  - [`covariance_and_location`](@ref)
"""
struct RobustFitRecord
    """
    `fits`: The fits of the read, in the order of the calls.
    """
    fits::Vector{RobustFitEntry}
    function RobustFitRecord()
        return new(RobustFitEntry[])
    end
end
"""
    robust_moments(robust_fits::Nothing, ce::AbstractRobustCovarianceEstimator, X::MatNum;
                   kwargs...) -> Tuple{MatNum, VecNum}
    robust_moments(robust_fits::RobustFitRecord, ce::AbstractRobustCovarianceEstimator,
                   X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
        -> Tuple{MatNum, VecNum}

Returns the scatter and the location of one robust fit.

# Algorithm

The method that Julia selects by `robust_fits` is the algorithm.

 1. With no record, fit `ce` on `X` with `StatsAPI.fit`, and return the `sigma` and the `mu` of the fit.
 2. With a record, look for a fit of the same configuration, the same centre and the same sample. Return copies of its two moments when the record holds one.
 3. Otherwise fit `ce`, write the fit into the record, and return its two moments.

# Arguments

  - `ce`: The robust covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:robust_fits])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - `kwargs...`: More keyword arguments for the fit. The calls that share a record pass the same ones.

# Returns

  - `sigma::MatNum`: The scatter, `assets × assets`.
  - `mu::VecNum`: The location, `assets × 1`.

# Related

  - [`RobustFitRecord`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`same_configuration`](@ref)
"""
function robust_moments(::Nothing, ce::AbstractRobustCovarianceEstimator, X::MatNum;
                        kwargs...)
    fit = StatsAPI.fit(ce, X; kwargs...)
    return fit.sigma, fit.mu
end
function robust_moments(rec::RobustFitRecord, ce::AbstractRobustCovarianceEstimator,
                        X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
    Xo = dims_oriented(dims, X)
    fit() = robust_moments(nothing, ce, X; dims = dims, mean = mean, kwargs...)
    copies() = map(copy, fit())
    i = findfirst(rec.fits) do e
        return isequal(e.X, Xo) && isequal(e.mean, mean) && same_configuration(e.ce, ce)
    end
    if !isnothing(i)
        # The entries have an abstract type, so the read states the type of a copy of the fit.
        # The call for the type makes no copy.
        return map(copy, (rec.fits[i].sigma, rec.fits[i].mu))::Base.promote_op(copies)
    end
    sigma, mu = fit()
    push!(rec.fits, RobustFitEntry(ce, mean, copy(Xo), copy(sigma), copy(mu)))
    return sigma, mu
end
"""
    robust_fit_keywords(ce::AbstractRobustCovarianceEstimator) -> NamedTuple
    robust_fit_keywords(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                                  CorrelationCovariance, GeodesicShrinkageCovariance,
                                  ImpliedVolatility, WindowedCovariance}) -> NamedTuple
    robust_fit_keywords(ce::Union{RankCovarianceEstimator, GerberCovariance,
                                  SmythBrobyCovariance, GerberIQCovariance,
                                  LowerTailDependenceCovariance,
                                  MutualInformationCovariance}) -> NamedTuple
    robust_fit_keywords(ce::Union{ThresholdedCovariance, GraphicalLassoCovariance,
                                  BlockDiagonalCovariance}) -> NamedTuple
    robust_fit_keywords(ce::Union{Covariance, SimpleVariance}) -> NamedTuple
    robust_fit_keywords(ve::WindowedVariance) -> NamedTuple
    robust_fit_keywords(me::RobustExpectedReturns) -> NamedTuple
    robust_fit_keywords(me::Union{ExcessExpectedReturns, WindowedExpectedReturns}) -> NamedTuple
    robust_fit_keywords(me::Union{EquilibriumExpectedReturns, StandardDeviationExpectedReturns,
                                  VarianceExpectedReturns}) -> NamedTuple
    robust_fit_keywords(me::ShrunkExpectedReturns) -> NamedTuple
    robust_fit_keywords(me::PriorExpectedReturns) -> NamedTuple
    robust_fit_keywords(pe::EmpiricalPrior) -> NamedTuple
    robust_fit_keywords(pe::Union{FactorPrior, HighOrderPriorEstimator,
                                  HighOrderFactorPriorEstimator, BlackLittermanPrior,
                                  EntropyPoolingPrior,
                                  MeucciEntropyPoolingPrior}) -> NamedTuple
    robust_fit_keywords(rec::RobustFitRecord) -> NamedTuple
    robust_fit_keywords(est) -> NamedTuple
    robust_fit_keywords(a, b) -> NamedTuple

Returns the keywords that make one read of a matrix and of its location share one robust fit.

A robust estimator gives a new [`RobustFitRecord`](@ref) as `robust_fits`. A wrapper gives the answer of the estimator that its location comes from. A prior gives the answer of the parts that its two moments read.

An estimator that centres on its `me` gives the answer of `me`, because a [`RobustExpectedReturns`](@ref) there is a robust fit too. The form with two arguments gives the answer of `a`, or the answer of `b` when `a` gives no keyword. An estimator with two parts that can hold a robust fit calls it. A [`PriorExpectedReturns`](@ref) gives the answer of its prior.

An [`EmpiricalPrior`](@ref) gives the answer of the form with two arguments for its `me` and its `ce`. Under a `horizon` its mean reads the variances of `ce` too, see [`horizon_moments`](@ref). A prior of the `Union` above gives the answer of the prior in `pe`.

Every other prior of the library gives no keyword. A [`CrossSectionalFactorPrior`](@ref) and an [`OpinionPoolingPrior`](@ref) can hold a robust part. An estimator that centres on their mean fits that part twice. The first prior passes no keyword of its caller to its factor prior. The second can fit its opinions in parallel, and a [`RobustFitRecord`](@ref) takes one writer. So it does not pass the record of its caller to an opinion.

A record gives itself, so a prior passes on the record that it got. Every other estimator gives no keyword, and so does `nothing`, so their calls do not change and cost nothing.

# Interfaces

An estimator of your own with no method gives no keyword. Each of the two verbs then fits a robust part for itself. A random search with no seed can then give a matrix and a location of two different fits. A subtype of [`AbstractRobustCovarianceEstimator`](@ref) needs no method, because the method of the family gives the keyword.

A wrapper of your own around another estimator adds one method:

  - `robust_fit_keywords(ce::MyWrapper) -> NamedTuple`: Returns the answer of the estimator that the wrapper holds, without change. A wrapper with two parts returns the answer of the form with two arguments.

The library calls the method one time for each read of a matrix and of its location. It then passes the keyword `robust_fits` to `cov` and to [`forecast_location`](@ref) of the wrapper: with data, with an Asset Panel, and with no data. Those methods of the wrapper take `kwargs...` and pass them to the estimator that the wrapper holds. A method that does not pass them on fits the robust part again.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:me])
  - $(arg_dict[:pe])
  - `ve`: The windowed variance estimator.
  - `a`, `b`: Two parts of one estimator.
  - `rec`: The record that a caller passed as `robust_fits`.

# Returns

  - `kw::NamedTuple`: `(; robust_fits)`, or an empty `NamedTuple`.

# Related

  - [`RobustFitRecord`](@ref)
  - [`robust_moments`](@ref)
  - [`covariance_and_location`](@ref)
"""
function robust_fit_keywords(::Any)
    return (;)
end
function robust_fit_keywords(::AbstractRobustCovarianceEstimator)
    return (; robust_fits = RobustFitRecord())
end
function robust_fit_keywords(a, b)
    kw = robust_fit_keywords(a)
    return isempty(kw) ? robust_fit_keywords(b) : kw
end
function robust_fit_keywords(rec::RobustFitRecord)
    return (; robust_fits = rec)
end
function robust_fit_keywords(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                                       CorrelationCovariance, GeodesicShrinkageCovariance,
                                       ImpliedVolatility, WindowedCovariance})
    return robust_fit_keywords(ce.ce)
end
function robust_fit_keywords(ce::Union{RankCovarianceEstimator, GerberCovariance,
                                       SmythBrobyCovariance, GerberIQCovariance,
                                       LowerTailDependenceCovariance,
                                       MutualInformationCovariance})
    return robust_fit_keywords(ce.ve)
end
"""
    Statistics.cov(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1,
                   mean = nothing, robust_fits::Option{<:RobustFitRecord} = nothing,
                   kwargs...) -> Matrix

Returns the robust covariance matrix, the `sigma` of `StatsAPI.fit(ce, X; dims, mean, kwargs...)`.

# Arguments

  - `ce`: The robust covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - $(arg_dict[:robust_fits])
  - `kwargs...`: More keyword arguments for the fit.

# Returns

  - $(ret_dict[:sigma])

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`cor(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cov(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1,
                        mean = nothing, robust_fits::Option{<:RobustFitRecord} = nothing,
                        kwargs...)
    return first(robust_moments(robust_fits, ce, X; dims = dims, mean = mean, kwargs...))
end
"""
    Statistics.cor(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1,
                   mean = nothing, kwargs...) -> Matrix

Returns the robust correlation matrix, the robust covariance matrix rescaled with [`cov2cor_nan!`](@ref).

# Arguments

  - `ce`: The robust covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - `kwargs...`: More keyword arguments for the fit.

# Returns

  - $(ret_dict[:rho])

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`cov(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cor(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1,
                        mean = nothing, kwargs...)
    return cov2cor_nan!(Statistics.cov(ce, X; dims = dims, mean = mean, kwargs...))
end
# The fit solves for the location that its scatter is about. `forecast_location` documents every
# method.
function forecast_location(ce::AbstractRobustCovarianceEstimator, X::MatNum;
                           robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)
    return last(robust_moments(robust_fits, ce, X; kwargs...))
end
"""
    robust_centre(me::Option{<:AbstractExpectedReturnsEstimator}, X::MatNum; mean = nothing,
                  kwargs...) -> Option{<:VecNum}

Returns the fixed centre of a robust fit, or `nothing` for a joint location.

The `mean` keyword wins over `me`, as for [`Covariance`](@ref). With neither, the fit estimates its own location. A number as `mean` is the centre of each asset, as `StatsBase` reads it. The [`SemiMoment`](@ref) arm of a [`Covariance`](@ref) passes its inner estimator the centre zero in that form.

A centre that is not finite has no fit. A `mean` keyword can hold a `NaN` entry, and so can the answer of an expected returns estimator. Such a centre is a value of the window, so the method raises a [`SingularFitError`](@ref), and a prior falls back on it. Observation weights with no entry above zero over the window raise the [`SingularFitError`](@ref) of [`fit_observation_weights`](@ref) before the centre.

# Arguments

  - `me`: The expected returns estimator of the robust estimator, or `nothing`.
  - `X`: The data matrix, `observations × assets`.
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for the expected returns estimator.

# Validation

  - Every entry of the centre is finite. Otherwise the method raises a [`SingularFitError`](@ref). The robust scale of a column about a `NaN` centre has no value, see [`qn_scale`](@ref).

# Returns

  - `mu::Option{<:VecNum}`: The fixed centre, or `nothing`.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`TylerCovariance`](@ref)
"""
function robust_centre(me::Option{<:AbstractExpectedReturnsEstimator}, X::MatNum;
                       mean = nothing, kwargs...)
    centre = if isa(mean, Number)
        fill(mean, size(X, 2))
    elseif !isnothing(mean)
        vec(mean)
    elseif isnothing(me)
        nothing
    else
        vec(Statistics.mean(me, X; dims = 1, kwargs...))
    end
    # A centre that is not finite has no fit, and the scale of its column loops (#2704).
    @argcheck(isnothing(centre) || all(isfinite, centre),
              SingularFitError("the centre of the robust fit is not finite, got $(count(!isfinite, centre)) of its $(length(centre)) entries that are `NaN` or infinite. Give a finite `mean`, or an expected returns estimator with a finite answer over the window."))
    return centre
end
"""
    centre_in_affine_hull(me::SimpleExpectedReturns) -> Bool
    centre_in_affine_hull(me::RobustExpectedReturns) -> Bool
    centre_in_affine_hull(me) -> Bool

Answer whether the centre that `me` estimates from a window lies in the affine hull of the observations of that window, whatever their values.

The scatter of `n` observations about a centre in their affine hull has rank at most ``n - 1``, as the scatter about their own mean has. A robust scatter about such a centre then needs ``n > p``, also when the centre is fixed. About a centre off the hull it has rank at most ``n``, and it needs ``n \\ge p``.

A sample mean and a weighted mean lie in the hull. After the division by their sum, the weights sum to one. The mean is thus an affine combination of the observations, whatever the sign of a weight.

The location of a [`MinimumCovarianceDeterminant`](@ref) is a mean of a subset, and lies in it too. The free locations of [`SCovariance`](@ref), [`MMCovariance`](@ref) and [`TylerCovariance`](@ref) solve M-estimating equations. Each is a weighted mean of the observations. A vector of the user, a shrunk mean or a median does not lie in the hull in general. The row limit of a robust scatter with a fixed centre reads this answer, see [`centre_off_hull`](@ref).

The answer reads the type of `me` alone, so the compiler folds it. `false` means that the type does not decide it. The limit then stays the one of a centre off the hull, ``n \\ge p``. A fit over a centre that lies in the hull at ``n = p`` then raises a [`SingularFitError`](@ref).

# Interfaces

An expected returns estimator of your own answers `false` with no method. One whose centre lies in the affine hull of the observations for every value of the data adds a method that returns `true`. Answer from the type alone. Answer `false` when a value of a field decides it, such as a weight that can be negative, a shrinkage intensity or a target.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a [`SimpleExpectedReturns`](@ref) with no [`CoveragePolicy`](@ref) and no weights, a `StatsBase.AbstractWeights` or a [`DynamicAbstractWeights`](@ref), return `true`. A dynamic weight gives its weights only at the fit. A weighted mean divides by the sum of its weights. It is thus an affine combination of the observations when it is finite. A policy centres each asset on its own observations and answers `false`.
 2. On a [`RobustExpectedReturns`](@ref) of a [`MinimumCovarianceDeterminant`](@ref) or of an [`SCovariance`](@ref), return `true` when the estimator fits its own location. The MCD location is a mean of the observations that it keeps. The search of the S estimate keeps only a start that takes an I-step. Each I-step makes the location a mean with the weights of the rho function, see [`s_isteps`](@ref). Otherwise, return the answer of its field `me`, which fixes the location.
 3. On a [`RobustExpectedReturns`](@ref) of an [`MMCovariance`](@ref), return the answer for its S estimate. The M-step starts at the S location, and each step is a mean with the bisquare weights, or keeps a fixed centre.
 4. On a [`RobustExpectedReturns`](@ref) of a [`TylerCovariance`](@ref) with no `me`, return `true` when the fit keeps its joint location, see [`keeps_joint_location`](@ref). The weights `w` do not matter, because each fixed-point iteration is a weighted mean of the observations, whether the weights are static or dynamic. Under [`FixPilotCentre`](@ref), the location can be the pilot centre, a coordinatewise median. With a `me`, return the answer of `me`.
 5. On every other value, a vector included, return `false`.

# Arguments

  - `me`: The expected returns estimator, or another value that gives a centre.

# Returns

  - `flag::Bool`: `true` when the centre lies in the affine hull of the observations whatever their values.

# Related

  - [`centre_off_hull`](@ref)
  - [`robust_rows_message`](@ref)
  - [`SimpleExpectedReturns`](@ref)
  - [`RobustExpectedReturns`](@ref)
  - [`keeps_joint_location`](@ref)
  - [`needs_general_position`](@ref)
"""
function centre_in_affine_hull(::SimpleExpectedReturns{<:Option{<:ObsWeights}, Nothing})
    return true
end
function centre_in_affine_hull(::Any)
    return false
end
"""
    centre_off_hull(me::Option{<:AbstractExpectedReturnsEstimator}, mean) -> Option{Bool}

Answer where the centre of a robust fit lies with respect to the affine hull of its observations.

The `mean` keyword wins over `me`, as in [`robust_centre`](@ref). A given `mean` is a value, whose place the types cannot decide, so the answer is `true`. With no `mean`, a fixed centre from `me` answers the negation of [`centre_in_affine_hull`](@ref). A free centre, `me = nothing`, is the location of the fit, which lies in the hull. No centre is given, so the answer is `nothing`.

A fixed centre off the hull lowers the row limit of a robust scatter from ``n > p`` to ``n \\ge p``, see [`robust_rows_message`](@ref).

# Arguments

  - `me`: The expected returns estimator of the robust estimator, or `nothing`.
  - $(arg_dict[:omean])

# Returns

  - `flag::Option{Bool}`: `nothing` when no centre is given and the fit solves the location. `false` when the given centre lies in the hull. `true` when it can lie off the hull.

# Related

  - [`centre_in_affine_hull`](@ref)
  - [`robust_centre`](@ref)
  - [`robust_rows_message`](@ref)
"""
function centre_off_hull(me::Option{<:AbstractExpectedReturnsEstimator}, mean)
    return if !isnothing(mean)
        true
    elseif isnothing(me)
        nothing
    else
        !centre_in_affine_hull(me)
    end
end
"""
    robust_rows_message(n::Integer, p::Integer, what::AbstractString,
                        off_hull::Option{Bool} = nothing) -> Option{String}

Return the cause when a sample has too few observations for a robust scatter, and `nothing` otherwise.

The scatter of `n` observations about a centre in their affine hull, such as their own mean, has rank at most ``n - 1``, so it needs ``n > p``. About a fixed centre off the hull it has rank at most ``n``, so with `off_hull = true` it needs ``n \\ge p``. Otherwise the matrix is singular whatever the values.

[`MinimumCovarianceDeterminant`](@ref) and [`SCovariance`](@ref) pass whether the centre can lie off the hull, see [`centre_off_hull`](@ref), [`mcd_rows_message`](@ref) and [`s_rows_message`](@ref). [`TylerCovariance`](@ref) reads the cause through [`tyler_rows_message`](@ref), for the number of observations with a weight that is not zero. It passes no `off_hull`, so it reads ``n > p`` with either centre. The shape of Tyler does not exist at ``n = p``, see [`tyler_intensity_bound`](@ref). With unequal weights, its fit with no shrinkage also reads the share of the largest weight, see [`tyler_fit_message`](@ref).

The fit of each robust scatter raises the cause as a `DomainError` that names `n`, `p` and the limit. The methods of [`fit_rows_message`](@ref) of the robust scatters give it to a prior, which returns the `NaN` estimate in place of the raise.

# Arguments

  - `n`: The number of observations that define the scatter.
  - `p`: The number of assets.
  - `what`: The name of `n` in the message.
  - `off_hull`: Where the centre of the scatter lies, as [`centre_off_hull`](@ref) answers. `nothing` means that no centre is given and the scatter fits its own. `false` means that the given centre lies in the affine hull of the observations. Both need ``n > p``. `true` means that the given centre can lie off the hull.

# Returns

  - `msg::Option{String}`: The cause, or `nothing` when `n > p`, or when `n == p` with a centre off the hull.

# Related

  - [`fit_rows_message`](@ref)
  - [`mcd_rows_message`](@ref)
  - [`s_rows_message`](@ref)
  - [`tyler_rows_message`](@ref)
"""
function robust_rows_message(n::Integer, p::Integer, what::AbstractString,
                             off_hull::Option{Bool} = nothing)
    # A centre in the affine hull needs one observation more than a centre off it.
    off = isequal(off_hull, true)
    if n >= p + !off
        return nothing
    end
    need = if off
        "about a fixed centre off the affine hull of the observations needs $(what) to be at least p"
    else
        "needs $(what) to be larger than p"
    end
    return "a robust scatter of p assets $(need), got $(what) = $n and p = $p. Use a longer window or fewer assets, or shrink the scatter: `MinimumCovarianceDeterminant(; shr = MinimumCovarianceDeterminantShrinkage())` or `TylerCovariance(; shr = TylerShrinkage())`"
end

"""
    fixed_centre_rows_message(est, X::MatNum, pnl::Option{<:AssetPanel},
                              active_mask::Option{<:AbstractMatrix{<:Bool}}, off_hull::Bool)
        -> Option{String}

Return the cause of [`fit_rows_message`](@ref) for an estimator that its caller fits with a `mean` keyword, and `nothing` when no limit stops that fit.

Two callers fit an estimator with the `mean` keyword at a centre of their own. The start [`RobustStartS`](@ref) of an [`SCovariance`](@ref) fits its estimator at the fixed centre of the S estimate. A [`Covariance`](@ref) fits its inner estimator `ce` at the centre of its field `me`. The `mean` keyword fixes the centre of a robust fit whatever its field `me` holds, see [`robust_centre`](@ref).

A fixed centre off the affine hull of the observations lowers the row limit of [`MinimumCovarianceDeterminant`](@ref) and of [`SCovariance`](@ref), and the intensity bound of [`TylerCovariance`](@ref). The method of each of these reads its limit with a fixed centre and with `off_hull`, and skips the field `me`. The flag `off_hull` is the answer of [`centre_off_hull`](@ref) for the centre of the caller. The method of [`MMCovariance`](@ref) reads the limit of its S estimate. [`GeneralCovariance`](@ref), [`PortfolioOptimisersCovariance`](@ref), [`CorrelationCovariance`](@ref), [`GeodesicShrinkageCovariance`](@ref), [`GraphicalLassoCovariance`](@ref) and [`BlockDiagonalCovariance`](@ref) pass the `mean` keyword to their estimator `ce`, so their methods read the limit of `ce`. Each other estimator gives its cause of [`fit_rows_message`](@ref).

A [`Covariance`](@ref) inside a caller fits its estimator `ce` at the centre of the caller. That centre wins over its `me`. The fit reads `ce` with the weights `w`, see [`library_covariance_estimator`](@ref). Under [`FullMoment`](@ref) the method reads the limit of `ce` with `off_hull`. Under [`SemiMoment`](@ref) the centre zero of the clipped returns can lie off their hull, so the method passes `off_hull = true`.

# Arguments

  - `est`: The estimator.
  - `X`, `pnl`, `active_mask`: As in [`fit_rows_message`](@ref).
  - `off_hull`: Whether the centre of the caller can lie off the affine hull of the observations.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`fit_rows_message`](@ref)
  - [`robust_rows_message`](@ref)
  - [`centre_off_hull`](@ref)
  - [`RobustStartS`](@ref)
  - [`assert_centre_rows`](@ref)
"""
function fixed_centre_rows_message(est, X::MatNum, pnl::Option{<:AssetPanel},
                                   active_mask::Option{<:AbstractMatrix{<:Bool}}, ::Bool)
    return fit_rows_message(est, X, pnl; active_mask = active_mask)
end
"""
    assert_centre_rows(ce::AbstractRobustCovarianceEstimator, X::MatNum, dims::Int,
                       off_hull::Bool)
    assert_centre_rows(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                                 CorrelationCovariance, GeodesicShrinkageCovariance,
                                 ThresholdedCovariance, GraphicalLassoCovariance,
                                 BlockDiagonalCovariance},
                       X::MatNum, dims::Int, off_hull::Bool)
    assert_centre_rows(ce::Covariance{<:Any, <:Any, <:FullMoment}, X::MatNum, dims::Int,
                       off_hull::Bool)
    assert_centre_rows(ce, X::MatNum, dims::Int, off_hull::Bool)

Refuse a window that a robust estimator cannot fit about the centre of a [`Covariance`](@ref).

A [`Covariance`](@ref) fits its inner estimator with the `mean` keyword at the centre of its field `me`. The inner fit sees a vector, and the types cannot decide where a vector lies. The inner fit then reads the limit of a centre off the affine hull of the observations.

The default sample mean lies in the hull. When the centre of `me` lies in the hull, this function raises the limit of a centre in the hull. [`fit_rows_message`](@ref) of the [`Covariance`](@ref) gives the same limit to a prior. A fit of the estimator itself with that `me` raises the same `DomainError`.

# Algorithm

The method that Julia selects is the algorithm.

 1. On an [`AbstractRobustCovarianceEstimator`](@ref) about a centre in the hull, raise the cause of [`fixed_centre_rows_message`](@ref) as a `DomainError`. About a centre off the hull, the fit reads the same limit, so the method checks nothing.
 2. On a [`GeneralCovariance`](@ref), a [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref), a [`GraphicalLassoCovariance`](@ref) or a [`BlockDiagonalCovariance`](@ref), check `ce`. Each of them passes the `mean` keyword to it. A [`Covariance`](@ref) of [`FullMoment`](@ref) does the same, and the `mean` keyword wins over its `me`. Its fit reads `ce` with the weights `w`, see [`library_covariance_estimator`](@ref). A [`Covariance`](@ref) of [`SemiMoment`](@ref) fits `ce` at the centre zero, which can lie off the hull, so step 3 holds for it.
 3. On every other estimator, check nothing. The compiler removes the call.

# Arguments

  - `ce`: The inner estimator of the [`Covariance`](@ref).
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `off_hull`: Whether the centre can lie off the affine hull of the observations, see [`covariance_centre_off_hull`](@ref).

# Returns

  - `nothing`.

# Related

  - [`fixed_centre_rows_message`](@ref)
  - [`covariance_centre_off_hull`](@ref)
  - [`coverage_covariance`](@ref)
"""
function assert_centre_rows(ce::AbstractRobustCovarianceEstimator, X::MatNum, dims::Int,
                            off_hull::Bool)
    if off_hull
        return nothing
    end
    Xo = dims_oriented(dims, X)
    msg = fixed_centre_rows_message(ce, Xo, nothing, nothing, false)
    if !isnothing(msg)
        throw(DomainError(size(Xo), msg))
    end
    return nothing
end
function assert_centre_rows(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                                      CorrelationCovariance, GeodesicShrinkageCovariance},
                            X::MatNum, dims::Int, off_hull::Bool)
    return assert_centre_rows(ce.ce, X, dims, off_hull)
end
function assert_centre_rows(ce::Covariance{<:Any, <:Any, <:FullMoment}, X::MatNum,
                            dims::Int, off_hull::Bool)
    return assert_centre_rows(library_covariance_estimator(ce.ce, ce.w), X, dims, off_hull)
end
function assert_centre_rows(::Any, ::MatNum, ::Int, ::Bool)
    return nothing
end
"""
    covariance_centre_off_hull(ce::Covariance{<:Any, <:Any, <:FullMoment}, mean) -> Bool
    covariance_centre_off_hull(ce::Covariance, mean) -> Bool

Answer whether the centre at which a [`Covariance`](@ref) fits its inner estimator can lie off the affine hull of the observations.

[`coverage_covariance`](@ref) passes the inner estimator the centre of [`covariance_centre_and_estimator`](@ref) as the `mean` keyword. Under [`FullMoment`](@ref) that centre is the `mean` of the caller, or the mean of `me` with the weights `w`, which replace the weights of `me`. It lies in the hull when the caller gives no `mean`, and `me` answers `true` to [`centre_in_affine_hull`](@ref). A mean with weights `w`, static or dynamic, divides by their sum. It is thus an affine combination of the observations when it is finite. Under [`SemiMoment`](@ref) the inner estimator fits the clipped returns at the centre zero, so the method of every other moment algorithm answers `true`.

The answer reads the types alone, so the compiler folds it.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:omean])

# Returns

  - `flag::Bool`: `true` when the centre can lie off the hull.

# Related

  - [`centre_in_affine_hull`](@ref)
  - [`centre_off_hull`](@ref)
  - [`assert_centre_rows`](@ref)
"""
function covariance_centre_off_hull(ce::Covariance{<:Any, <:Any, <:FullMoment}, mean)
    return !(isnothing(mean) && centre_in_affine_hull(ce.me))
end
function covariance_centre_off_hull(::Covariance, ::Any)
    return true
end
# The fit reads the centre of `me`, then fits `ce` at that centre with the `mean` keyword, so
# `ce` reads the limit of that centre and not of its own `me`; the other fields state no limit
# (#2672). The weights `w` replace those of `me` and `ce`, as in the fit, see
# `weighted_centre` and `library_covariance_estimator`. `fit_rows_message` documents every method.
function fit_rows_message(ce::Covariance, X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    me = isnothing(ce.w) ? ce.me : factory(ce.me, ce.w)
    msg = fit_rows_message(me, X, pnl; active_mask = active_mask)
    return if isnothing(msg)
        fixed_centre_rows_message(library_covariance_estimator(ce.ce, ce.w), X, pnl,
                                  active_mask, covariance_centre_off_hull(ce, nothing))
    else
        msg
    end
end
# These pass the `mean` keyword to `ce`, and their other fields state no limit (#2672).
# `fixed_centre_rows_message` documents every method.
function fixed_centre_rows_message(ce::Union{GeneralCovariance,
                                             PortfolioOptimisersCovariance,
                                             CorrelationCovariance,
                                             GeodesicShrinkageCovariance}, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   active_mask::Option{<:AbstractMatrix{<:Bool}},
                                   off_hull::Bool)
    return fixed_centre_rows_message(ce.ce, X, pnl, active_mask, off_hull)
end
# The `mean` keyword wins over `me`, so a `Covariance` that a caller fits at a centre fits its
# inner estimator at that centre under `FullMoment`, and at zero under `SemiMoment`, a centre
# off the hull of the clipped returns (#2672). `fixed_centre_rows_message` documents every method.
function fixed_centre_rows_message(ce::Covariance{<:Any, <:Any, <:FullMoment}, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   active_mask::Option{<:AbstractMatrix{<:Bool}},
                                   off_hull::Bool)
    return fixed_centre_rows_message(library_covariance_estimator(ce.ce, ce.w), X, pnl,
                                     active_mask, off_hull)
end
function fixed_centre_rows_message(ce::Covariance, X::MatNum, pnl::Option{<:AssetPanel},
                                   active_mask::Option{<:AbstractMatrix{<:Bool}}, ::Bool)
    return fixed_centre_rows_message(library_covariance_estimator(ce.ce, ce.w), X, pnl,
                                     active_mask, true)
end
"""
    needs_general_position(est::AbstractRobustCovarianceEstimator) -> Bool
    needs_general_position(est::RobustExpectedReturns) -> Bool
    needs_general_position(est::Union{AbstractCovarianceEstimator,
                                      AbstractExpectedReturnsEstimator}) -> Bool
    needs_general_position(est) -> Bool

Answer whether the fit of `est` needs data in general position.

A robust scatter raises when a large share of its observations lies on a hyperplane. A column that holds one value over a block of rows puts those rows on a hyperplane. A value that a consumer writes into the gaps of a sample can then make the fit raise. A plain moment estimator, such as [`Covariance`](@ref), fits such a sample. [`cross_sectional_correlation_rows`](@ref) fills the gaps of a sample. It gives an estimator that answers `true` only the assets that the active mask keeps at every row.

# Interfaces

A covariance or an expected returns estimator of your own reads the answer of its fields with no method. An estimator of your own that needs data in general position, and that is not an [`AbstractRobustCovarianceEstimator`](@ref), adds a method that returns `true`.

# Algorithm

The method that Julia selects is the algorithm.

 1. On an [`AbstractRobustCovarianceEstimator`](@ref) or a [`RobustExpectedReturns`](@ref), return `true`. The adapter fits a robust scatter, also when its `ce` is a [`TimeDependent`](@ref) schedule.
 2. On another covariance or expected returns estimator, return `true` when a field of `est` answers `true`. A wrapper such as [`PortfolioOptimisersCovariance`](@ref) then answers for the estimator that it holds. A [`Covariance`](@ref) whose `me` is a [`RobustExpectedReturns`](@ref) answers `true` too.
 3. On every other value, return `false`.

# Arguments

  - `est`: The estimator, or one field of an estimator.

# Returns

  - `flag::Bool`: `true` when the fit of `est` needs data in general position.

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`gap_fill_value`](@ref)
  - [`cross_sectional_correlation_rows`](@ref)
  - [`fit_rows_message`](@ref)
"""
function needs_general_position(::AbstractRobustCovarianceEstimator)
    return true
end
function needs_general_position(est::Union{AbstractCovarianceEstimator,
                                           AbstractExpectedReturnsEstimator})
    fields = ntuple(i -> getfield(est, i), Val(fieldcount(typeof(est))))
    return foldl(|, map(needs_general_position, fields); init = false)
end
function needs_general_position(::Any)
    return false
end

export RobustCovarianceResult, ExactFitHyperplane
public AbstractRobustCovarianceEstimator, needs_general_position, centre_in_affine_hull,
       robust_fit_keywords
