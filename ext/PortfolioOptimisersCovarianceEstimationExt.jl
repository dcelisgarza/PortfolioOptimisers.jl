"""
Reads the centre that a [`Covariance`](@ref) fits as an estimated mean, for the estimators of CovarianceEstimation.jl.
"""
module PortfolioOptimisersCovarianceEstimationExt

# `AnalyticalNonlinearShrinkage` is the one estimator of the package that reads
# `mean === nothing` as a count. `LinearShrinkage` and `WoodburyEstimator` read it as the sample
# mean and count nothing by it, so a given sample mean gives their own result.
# `BiweightMidcovariance` reads it as the median and has no count. It takes a given centre as it
# is, so the default mean centre of a `Covariance` costs it its robustness, and a median restores
# it. That is the choice of `me`, and not a count, so no estimator but the first has a form here.
using PortfolioOptimisers: PortfolioOptimisers, DocStringExtensions
using CovarianceEstimation: AnalyticalNonlinearShrinkage
using LinearAlgebra, Statistics, StatsBase

"""
$(DocStringExtensions.TYPEDEF)

Adapts an `AnalyticalNonlinearShrinkage` to a `mean` keyword that holds a fitted centre.

[`PortfolioOptimisers.fitted_centre_estimator`](@ref) builds it, and states its algorithm.

# Fields

  - `ce`: The estimator of CovarianceEstimation.jl.
  - `ddof`: The number of degrees of freedom that the fitted centre takes.

# Related

  - [`PortfolioOptimisers.fitted_centre_estimator`](@ref)
"""
struct FittedCentreShrinkage{T <: AnalyticalNonlinearShrinkage, D <: Integer} <:
       StatsBase.CovarianceEstimator
    ce::T
    ddof::D
end
function PortfolioOptimisers.fitted_centre_estimator(ce::AnalyticalNonlinearShrinkage,
                                                     ddof::Integer)
    return FittedCentreShrinkage(ce, ddof)
end
function Statistics.cov(ce::FittedCentreShrinkage, X::AbstractMatrix,
                        w::StatsBase.FrequencyWeights...; dims::Int = 1, mean = nothing)
    est, ddof = ce.ce, ce.ddof
    n = isempty(w) ? size(X, dims) : floor(Int, sum(only(w)))
    p = size(X, 3 - dims)
    # A centre that takes no degree of freedom is a known mean. With at most `n - ddof` assets the
    # package counts `n` observations for an estimated mean too. Fewer than two observations can
    # give `S` no finite entry, and the package refuses them and names its limit.
    if isnothing(mean) || iszero(ddof) || n < 2 || p <= n - ddof
        return cov(est, X, w...; dims = dims, mean = mean)
    end
    if ddof >= n
        throw(DomainError(ddof,
                          "the degrees of freedom `ddof` that the fitted centre of a `Covariance` takes must be fewer than its $n observations."))
    end
    F = if isnothing(est.decomp)
        S = cov(StatsBase.SimpleCovariance(; corrected = est.corrected), X, w...;
                dims = dims, mean = mean)
        eigen(S)
    else
        est.decomp
    end
    # The decomposition holds the sample and the centre, so the package reads the count and the
    # number of assets alone from its other arguments. One row with a frequency weight states a
    # count, and `mean = nothing` lowers it by one.
    return cov(AnalyticalNonlinearShrinkage(F; alpha = est.alpha,
                                            warn_if_small_eigenvalue = est.warn_if_small_eigenvalue),
               zeros(eltype(F), 1, p), StatsBase.fweights([n - ddof + 1]); mean = nothing)
end
# The package takes frequency weights alone, and its own estimator names the refusal.
function Statistics.cov(ce::FittedCentreShrinkage, X::AbstractMatrix,
                        w::StatsBase.AbstractWeights; kwargs...)
    return cov(ce.ce, X, w; kwargs...)
end

end
