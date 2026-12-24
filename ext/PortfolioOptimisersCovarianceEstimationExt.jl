"""
Gives the estimators of CovarianceEstimation.jl the centre that a [`Covariance`](@ref) fits as an estimated mean, and the observation weights as counts.
"""
module PortfolioOptimisersCovarianceEstimationExt

# `AnalyticalNonlinearShrinkage` is the one estimator of the package that reads
# `mean === nothing` as a count. `LinearShrinkage` and `WoodburyEstimator` read it as the sample
# mean and count nothing by it, so a given sample mean gives their own result. The check of the
# rows of a `WoodburyEstimator` reads whether the centre is fitted, so it has a form here too.
# `BiweightMidcovariance` reads it as the median and has no count. It takes a given centre as it
# is, so the default mean centre of a `Covariance` costs it its robustness, and a median restores
# it. That is the choice of `me`, and not a count, so it has no form here.
using PortfolioOptimisers: PortfolioOptimisers, DocStringExtensions, Option, @concrete
using CovarianceEstimation: AnalyticalNonlinearShrinkage, BiweightMidcovariance,
                            LinearShrinkage, WoodburyEstimator
using LinearAlgebra, Statistics, StatsBase

"""
$(DocStringExtensions.TYPEDEF)

Adapts an `AnalyticalNonlinearShrinkage` or a `WoodburyEstimator` to a `mean` keyword that holds a fitted centre.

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
function PortfolioOptimisers.fitted_centre_estimator(ce::Union{AnalyticalNonlinearShrinkage,
                                                               WoodburyEstimator},
                                                     ddof::Integer)
    return FittedCentreShrinkage(ce, ddof)
end
"""
    fitted_centre_count(ce::FittedCentreShrinkage, n::Integer) -> Integer

Return the count of observations that `n` observations leave beside the fitted centre of `ce`.

# Arguments

  - `ce`: The adapter that holds the degrees of freedom of the centre.
  - `n`: The count of observations.

# Returns

  - `m::Integer`: `n` less the degrees of freedom of the centre.

# Related

  - [`assert_fitted_centre_count`](@ref)
"""
function fitted_centre_count(ce::FittedCentreShrinkage, n::Integer)
    return n - ce.ddof
end
"""
    assert_fitted_centre_count(ce::FittedCentreShrinkage, n::Integer) -> Integer

Refuse a count of observations that the fitted centre of `ce` leaves too small for `AnalyticalNonlinearShrinkage`, and return the count beside the centre.

# Arguments

  - `ce`: The adapter that holds the degrees of freedom of the centre.
  - `n`: The count of observations.

# Validation

  - The degrees of freedom of the centre are fewer than `n`. Otherwise, the function raises a `DomainError`.
  - The count beside the centre passes [`assert_shrinkage_count`](@ref).

# Returns

  - `m::Integer`: The count of [`fitted_centre_count`](@ref).

# Related

  - [`fitted_centre_count`](@ref)
  - [`assert_shrinkage_count`](@ref)
"""
function assert_fitted_centre_count(ce::FittedCentreShrinkage, n::Integer)
    if ce.ddof >= n
        throw(DomainError(ce.ddof,
                          "the degrees of freedom `ddof` that the fitted centre of a `Covariance` takes must be fewer than its $n observations."))
    end
    m = fitted_centre_count(ce, n)
    assert_shrinkage_count(m)
    return m
end
# `assert_covariance_rows` alone reads the centre of this one.
function Statistics.cov(ce::FittedCentreShrinkage{<:WoodburyEstimator}, X::AbstractMatrix,
                        w::StatsBase.FrequencyWeights...; dims::Int = 1, mean = nothing)
    return cov(ce.ce, X, w...; dims = dims, mean = mean)
end
function Statistics.cov(ce::FittedCentreShrinkage{<:AnalyticalNonlinearShrinkage},
                        X::AbstractMatrix, w::StatsBase.FrequencyWeights...; dims::Int = 1,
                        mean = nothing)
    est = ce.ce
    n = isempty(w) ? size(X, dims) : floor(Int, sum(only(w)))
    p = size(X, 3 - dims)
    m = fitted_centre_count(ce, n)
    # A centre that takes no degree of freedom is a known mean. With at most `m` assets the
    # package counts `n` observations for an estimated mean too. Fewer than two observations can
    # give `S` no finite entry, and the package refuses them and names its limit.
    if isnothing(mean) || m == n || n < 2 || p <= m
        return cov(est, X, w...; dims = dims, mean = mean)
    end
    assert_fitted_centre_count(ce, n)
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
               zeros(eltype(F), 1, p), StatsBase.fweights([m + 1]); mean = nothing)
end
"""
    sum_with_rounding(a, b) -> Tuple

Return the rounded sum of `a` and `b`, and the part that the rounding lost.

# Arguments

  - `a`: The first number.
  - `b`: The second number.

# Returns

  - `s`: The sum `a + b` in its type.
  - `e`: The lost part. In floating point, `s + e` is exactly `a + b`.

# Related

  - [`compensated_sum`](@ref)
"""
function sum_with_rounding(a, b)
    s = a + b
    return s, abs(a) >= abs(b) ? (a - s) + b : (b - s) + a
end
"""
    compensated_sum(f, x) -> Number

Return the sum of `f` over the elements of `x`, and add the rounding of each step back at the end.

The rounding of `sum` grows with the number of terms, and it follows the order of the additions. Julia adds in another order when the process checks each bound, as the tests of a package do. A tolerance on the result of `sum` then holds on some computers alone. The sum of the lost parts is a sum with a rounding of its own, which equal terms push in one direction. A second correction holds it. A million equal `Float32` terms then have a rounding of a few units.

# Algorithm

 1. Start the sum `s` and the corrections `c` and `d` at zero, in the type of the first element.
 2. For each element, add `f(xi)` to `s` with [`sum_with_rounding`](@ref). Add the lost part to `c` in the same way, and the part that this second addition loses to `d`.
 3. Return `s + (c + d)`.

# Arguments

  - `f`: The function of one element.
  - `x`: The elements.

# Returns

  - `s::Number`: The sum.

# Related

  - [`sum_with_rounding`](@ref)
  - [`shrinkage_weights`](@ref)
"""
function compensated_sum(f, x)
    s = f(zero(isempty(x) ? eltype(x) : typeof(first(x))))
    c = d = zero(s)
    for xi in x
        s, e = sum_with_rounding(s, f(xi))
        c, e = sum_with_rounding(c, e)
        d += e
    end
    return s + (c + d)
end
"""
    shrinkage_weights(w::StatsBase.FrequencyWeights) -> StatsBase.FrequencyWeights
    shrinkage_weights(w::StatsBase.AbstractWeights) -> StatsBase.FrequencyWeights

Return the observation weights `w` as the frequency weights that the shrinkage estimators of CovarianceEstimation.jl read.

[`PortfolioOptimisers.covariance_fit_weights`](@ref) states the rule of the count.

# Algorithm

 1. Return frequency weights without change.
 2. Scale the other weights to sum to their Kish count `n`, with [`PortfolioOptimisers.kish_frequency_weights`](@ref).
 3. Compute the Kish count again with [`compensated_sum`](@ref). When it differs from a whole number by rounding alone, scale the weights to sum to that number. Store the number as their sum. [`PortfolioOptimisers.covariance_fit_weights`](@ref) states the tolerance.

# Arguments

  - `w`: The resolved observation weights, one for each row that the fit reads.

# Returns

  - `w::StatsBase.FrequencyWeights`: The weights, whose sum is a count of observations.

# Related

  - [`PortfolioOptimisers.covariance_fit_weights`](@ref)
  - [`PortfolioOptimisers.kish_frequency_weights`](@ref)
  - [`compensated_sum`](@ref)
"""
function shrinkage_weights(w::StatsBase.FrequencyWeights)
    return w
end
function shrinkage_weights(w::StatsBase.AbstractWeights)
    v = PortfolioOptimisers.kish_frequency_weights(w)
    n = sum(v)
    # `AnalyticalNonlinearShrinkage` reads the floor of the stored sum. About half of all equal
    # weights have a rounded count just below their number, in each floating-point type. The
    # rounding of `n` grows with the rows, and it follows the order in which Julia adds. That of
    # `k` was at most 3.7 units for 60 to 1000000 weights in `Float32` and `Float64`. The square
    # of the sum can leave the type where the count does not, so the product takes the quotient.
    # The default tolerance of `isapprox` is the square root of one unit, which is 0.35 at a
    # `Float32` count of 1000. A `Rational` count is exact.
    x = PortfolioOptimisers.widen_if_integer(w)
    s = compensated_sum(identity, x)
    k = convert(typeof(n), s * (s / compensated_sum(abs2, x)))
    r = round(k)
    rtol = isa(r, Rational) ? zero(r) : 8 * eps(typeof(r))
    return if isapprox(k, r; rtol = rtol)
        StatsBase.FrequencyWeights(v .* (r / n), r)
    else
        v
    end
end
function PortfolioOptimisers.covariance_fit_weights(::Union{LinearShrinkage,
                                                            AnalyticalNonlinearShrinkage,
                                                            WoodburyEstimator,
                                                            FittedCentreShrinkage},
                                                    w::StatsBase.AbstractWeights)
    return shrinkage_weights(w)
end
function PortfolioOptimisers.covariance_fit_weights(::BiweightMidcovariance,
                                                    ::StatsBase.AbstractWeights)
    return throw(ArgumentError("`BiweightMidcovariance` of CovarianceEstimation.jl has no weighted form, so it cannot read the observation weights. Use `TylerCovariance`, a robust estimator that takes them, or remove the weights."))
end
"""
    assert_shrinkage_count(n::Integer) -> nothing

Refuse a count of observations that `AnalyticalNonlinearShrinkage` cannot read.

The kernel of the package has the bandwidth ``n^{-1/3}``. With more assets than ``n``, the package takes the logarithm of ``1 - \\sqrt{5} n^{-1/3}``, which is negative below ``n = 5^{3/2} \\approx 11.2``. The package refuses fewer than 12 observations with an `ArgumentError`. It takes the degree of freedom of a fitted centre after that check, so 12 observations about one raise a `DomainError`. No prior catches either error.

# Arguments

  - `n`: The count that the formula reads, a whole number. It is less the degrees of freedom of a fitted centre when there are more assets than that.

# Validation

  - `n >= 12`. Otherwise, the function raises a [`PortfolioOptimisers.SingularFitError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`PortfolioOptimisers.assert_covariance_rows`](@ref)
"""
function assert_shrinkage_count(n::Integer)
    if n < 12
        throw(PortfolioOptimisers.SingularFitError("the number of observations that `AnalyticalNonlinearShrinkage` reads must be at least 12, got $n. With observation weights it is the number that they are worth, rounded down. A fitted centre takes its `ddof` from it when there are more assets than the observations that then remain. Give a longer window, or weights that are closer to equal."))
    end
    return nothing
end
function PortfolioOptimisers.assert_covariance_rows(::AnalyticalNonlinearShrinkage,
                                                    X::AbstractMatrix,
                                                    w::Option{<:StatsBase.AbstractWeights},
                                                    mean; dims::Int = 1)
    n = floor(Int, PortfolioOptimisers.observation_weight_count(w, size(X, dims)))
    return assert_shrinkage_count(n - (isnothing(mean) && size(X, 3 - dims) >= n))
end
function PortfolioOptimisers.assert_covariance_rows(ce::FittedCentreShrinkage{<:AnalyticalNonlinearShrinkage},
                                                    X::AbstractMatrix,
                                                    w::Option{<:StatsBase.AbstractWeights},
                                                    mean; dims::Int = 1)
    return PortfolioOptimisers.assert_covariance_rows(ce.ce, X, w, mean; dims = dims)
end
"""
    assert_residual_rows(ce::WoodburyEstimator, X::AbstractMatrix,
                         w::Option{<:StatsBase.AbstractWeights}, fitted::Bool;
                         dims::Int = 1) -> nothing

Refuse a sample whose residuals cannot give the common variance of a `WoodburyEstimator`.

[`PortfolioOptimisers.assert_covariance_rows`](@ref) states the two limits and their reasons. A given `σ²` needs no residuals, so the function then checks nothing.

# Arguments

  - `ce`: The estimator of CovarianceEstimation.jl.
  - `X`: The observations.
  - `w`: The weights that [`PortfolioOptimisers.covariance_fit_weights`](@ref) returned, or `nothing`.
  - `fitted`: `true` when the centre is estimated from the observations.
  - `dims`: The dimension of the observations.

# Validation

  - The rows of positive weight are at least `rank + 1`, or at least `rank + 2` with a fitted centre.
  - The sum of `w` is at least `rank + 1`.

Otherwise, the function raises a [`PortfolioOptimisers.SingularFitError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`PortfolioOptimisers.assert_covariance_rows`](@ref)
"""
function assert_residual_rows(ce::WoodburyEstimator, X::AbstractMatrix,
                              w::Option{<:StatsBase.AbstractWeights}, fitted::Bool;
                              dims::Int = 1)
    if !isnothing(ce.σ²)
        return nothing
    end
    least = ce.rank + 1
    T = size(X, dims)
    rows = isnothing(w) ? T : count(>(zero(eltype(w))), w)
    if rows < least + fitted
        throw(PortfolioOptimisers.SingularFitError("the sample has $rows observations of positive weight, and a `WoodburyEstimator` of rank $(ce.rank) needs at least $(least + fitted) here: its rank, one for a residual, and one for the centre when the centre is fitted. With fewer, no residual is left for its common variance `σ²`. Give a longer window, a smaller `rank` or a value of `σ²`."))
    end
    n = PortfolioOptimisers.observation_weight_count(w, T)
    if n < least
        throw(PortfolioOptimisers.SingularFitError("the observation weights are worth $n observations, and a `WoodburyEstimator` of rank $(ce.rank) needs at least $least to estimate its common variance `σ²` from the residuals. Give weights that are closer to equal, a longer window, a smaller `rank` or a value of `σ²`."))
    end
    return nothing
end
function PortfolioOptimisers.assert_covariance_rows(ce::WoodburyEstimator,
                                                    X::AbstractMatrix,
                                                    w::Option{<:StatsBase.AbstractWeights},
                                                    mean; dims::Int = 1)
    return assert_residual_rows(ce, X, w, isnothing(mean); dims = dims)
end
function PortfolioOptimisers.assert_covariance_rows(ce::FittedCentreShrinkage{<:WoodburyEstimator},
                                                    X::AbstractMatrix,
                                                    w::Option{<:StatsBase.AbstractWeights},
                                                    ::Any; dims::Int = 1)
    # A fitted centre takes one from the rank of the rows, whatever `ddof` states.
    return assert_residual_rows(ce.ce, X, w, true; dims = dims)
end

end
