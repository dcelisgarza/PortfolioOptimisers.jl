"""
Gives the estimators of CovarianceEstimation.jl the centre that a [`Covariance`](@ref) fits as an estimated mean, and the observation weights as counts.
"""
module PortfolioOptimisersCovarianceEstimationExt

# `AnalyticalNonlinearShrinkage` is the one estimator of the package that reads
# `mean === nothing` as a count. `LinearShrinkage` and `WoodburyEstimator` read it as the sample
# mean and count nothing by it, so a given sample mean gives their own result.
# `BiweightMidcovariance` reads it as the median and has no count. It takes a given centre as it
# is, so the default mean centre of a `Covariance` costs it its robustness, and a median restores
# it. That is the choice of `me`, and not a count, so no estimator but the first has a form here.
using PortfolioOptimisers: PortfolioOptimisers, DocStringExtensions, @concrete
using CovarianceEstimation: AnalyticalNonlinearShrinkage, BiweightMidcovariance,
                            LinearShrinkage, WoodburyEstimator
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
@concrete struct FittedCentreShrinkage <: StatsBase.CovarianceEstimator
    ce
    ddof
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
        eigen(Symmetric(S))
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
"""
    shrinkage_weights(w::StatsBase.FrequencyWeights) -> StatsBase.FrequencyWeights
    shrinkage_weights(w::StatsBase.AbstractWeights) -> StatsBase.FrequencyWeights

Return the observation weights `w` as the frequency weights that the shrinkage estimators of CovarianceEstimation.jl read.

[`PortfolioOptimisers.covariance_fit_weights`](@ref) states the rule of the count.

# Algorithm

 1. Return frequency weights without change.
 2. Scale the other weights to sum to their Kish count `n`, with [`PortfolioOptimisers.kish_frequency_weights`](@ref).
 3. When `n` is a whole number but for its rounding, scale the weights to sum to that number, and store the number as their sum.

# Arguments

  - `w`: The resolved observation weights, one for each row that the fit reads.

# Returns

  - `w::StatsBase.FrequencyWeights`: The weights, whose sum is a count of observations.

# Related

  - [`PortfolioOptimisers.covariance_fit_weights`](@ref)
  - [`PortfolioOptimisers.kish_frequency_weights`](@ref)
"""
function shrinkage_weights(w::StatsBase.FrequencyWeights)
    return w
end
function shrinkage_weights(w::StatsBase.AbstractWeights)
    v = PortfolioOptimisers.kish_frequency_weights(w)
    n = sum(v)
    r = round(n)
    # `AnalyticalNonlinearShrinkage` reads the floor of the stored sum. About half of all equal
    # weights have a rounded count just below their number, in each floating-point type.
    return isapprox(n, r) ? StatsBase.FrequencyWeights(v .* (r / n), r) : v
end
function PortfolioOptimisers.covariance_fit_weights(::Union{LinearShrinkage,
                                                            AnalyticalNonlinearShrinkage,
                                                            FittedCentreShrinkage},
                                                    w::StatsBase.AbstractWeights)
    return shrinkage_weights(w)
end
function PortfolioOptimisers.covariance_fit_weights(ce::WoodburyEstimator,
                                                    w::StatsBase.AbstractWeights)
    v = shrinkage_weights(w)
    n = sum(v)
    if isnothing(ce.σ²) && n < ce.rank + 1
        throw(PortfolioOptimisers.SingularFitError("the observation weights are worth $n observations, and a `WoodburyEstimator` of rank $(ce.rank) needs at least $(ce.rank + 1) to estimate its common variance `σ²` from the residuals. Give weights that are closer to equal, a longer window, a smaller `rank` or a value of `σ²`."))
    end
    return v
end
function PortfolioOptimisers.covariance_fit_weights(::BiweightMidcovariance,
                                                    ::StatsBase.AbstractWeights)
    return throw(ArgumentError("`BiweightMidcovariance` of CovarianceEstimation.jl has no weighted form, so it cannot read the observation weights. Use `TylerCovariance`, a robust estimator that takes them, or remove the weights."))
end

end
