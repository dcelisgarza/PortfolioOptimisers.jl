"""
Reads the centre that a [`Covariance`](@ref) fits as an estimated mean, for the estimators of CovarianceEstimation.jl.
"""
module PortfolioOptimisersCovarianceEstimationExt

# `AnalyticalNonlinearShrinkage` is the one estimator of the package that reads
# `mean === nothing` as a count. `LinearShrinkage` and `WoodburyEstimator` read it as the sample
# mean, and `BiweightMidcovariance` as the median, so a given centre is exact for them.
using PortfolioOptimisers: PortfolioOptimisers, DocStringExtensions
using CovarianceEstimation: AnalyticalNonlinearShrinkage
using LinearAlgebra, Statistics, StatsBase

"""
$(DocStringExtensions.TYPEDEF)

Adapts an `AnalyticalNonlinearShrinkage` to a `mean` keyword that holds a fitted centre.

[`PortfolioOptimisers.fitted_centre_estimator`](@ref) builds it, and states its algorithm.

# Fields

  - `ce`: The estimator of CovarianceEstimation.jl.

# Related

  - [`PortfolioOptimisers.fitted_centre_estimator`](@ref)
"""
struct FittedCentreShrinkage{T <: AnalyticalNonlinearShrinkage} <:
       StatsBase.CovarianceEstimator
    ce::T
end
function PortfolioOptimisers.fitted_centre_estimator(ce::AnalyticalNonlinearShrinkage)
    return FittedCentreShrinkage(ce)
end
function Statistics.cov(ce::FittedCentreShrinkage, X::AbstractMatrix,
                        w::StatsBase.FrequencyWeights...; dims::Int = 1, mean = nothing)
    est = ce.ce
    n = isempty(w) ? size(X, dims) : floor(Int, sum(only(w)))
    # The package reads whether the mean is estimated only with at least `n` assets. It refuses a
    # short sample, and names the limit. Fewer than two observations can give `S` no finite entry,
    # so the package gets that call before the decomposition reads `S`.
    if isnothing(mean) || n < 2 || size(X, 3 - dims) < n
        return cov(est, X, w...; dims = dims, mean = mean)
    end
    # The decomposition holds the centre, so `mean = nothing` sets the count alone.
    F = if isnothing(est.decomp)
        S = cov(StatsBase.SimpleCovariance(; corrected = est.corrected), X, w...;
                dims = dims, mean = mean)
        eigen(S)
    else
        est.decomp
    end
    return cov(AnalyticalNonlinearShrinkage(F; corrected = est.corrected, alpha = est.alpha,
                                            warn_if_small_eigenvalue = est.warn_if_small_eigenvalue),
               X, w...; dims = dims, mean = nothing)
end
# The package takes frequency weights alone, and its own estimator names the refusal.
function Statistics.cov(ce::FittedCentreShrinkage, X::AbstractMatrix,
                        w::StatsBase.AbstractWeights; kwargs...)
    return cov(ce.ce, X, w; kwargs...)
end

end
