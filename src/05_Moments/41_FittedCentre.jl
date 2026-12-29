"""
    centre_is_fitted(me::CustomValueExpectedReturns) -> Bool
    centre_is_fitted(me::Union{ExcessExpectedReturns, WindowedExpectedReturns}) -> Bool
    centre_is_fitted(me) -> Bool

Answer whether `me` estimates its centre from the observations of the window.

A fitted centre takes degrees of freedom from the sample, and a stated centre takes none. The field `ddof` of a [`Covariance`](@ref) holds their number. An estimator that reads the difference gets it through [`fitted_centre_estimator`](@ref).

An [`ExcessExpectedReturns`](@ref) and a [`WindowedExpectedReturns`](@ref) give the centre of their field `me`, moved by a stated rate or read on a window. They answer as that field does. Each other wrapper answers `true`, also over an estimator that states its value. A [`ShrunkExpectedReturns`](@ref) is one, because its target and its intensity read the observations. A count that is one too low changes the matrix little. A count that is one too high can make it singular.

# Interfaces

An expected returns estimator of your own answers `true` with no method. One that returns a stated value, and does not read the observations, adds a method that returns `false`. Answer from the type alone.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a [`CustomValueExpectedReturns`](@ref) that holds a number or a vector, return `false`. A callable gets the observations, so it takes step 3.
 2. On an [`ExcessExpectedReturns`](@ref) or a [`WindowedExpectedReturns`](@ref), return the answer of its field `me`.
 3. On every other value, return `true`.

# Arguments

  - `me`: The expected returns estimator.

# Returns

  - `flag::Bool`: `true` when the centre is fitted.

# Related

  - [`fitted_centre_estimator`](@ref)
  - [`centre_in_affine_hull`](@ref)
  - [`Covariance`](@ref)
"""
function centre_is_fitted(::CustomValueExpectedReturns{<:Num_VecNum})
    return false
end
function centre_is_fitted(me::Union{ExcessExpectedReturns, WindowedExpectedReturns})
    return centre_is_fitted(me.me)
end
function centre_is_fitted(::Any)
    return true
end
"""
    fitted_centre_estimator(cel, ce::Covariance, mean) -> StatsBase.CovarianceEstimator
    fitted_centre_estimator(ce::StatsBase.CovarianceEstimator, ddof::Integer) -> StatsBase.CovarianceEstimator

Return the form of an inner covariance estimator that reads its `mean` keyword as a fitted centre.

[`Covariance`](@ref) fits the centre of its field `me`, and passes it to its inner estimator as the `mean` keyword. An estimator of another package can read a given `mean` as a known one, and only `mean = nothing` as an estimated one. It then counts one observation too many. `AnalyticalNonlinearShrinkage` of CovarianceEstimation.jl does so. With at least as many assets as observations, it keeps an eigenvalue that is zero or very small. Its matrix is then singular or almost singular.

A `WoodburyEstimator` of the package counts nothing by its centre. It needs one row more about a fitted centre, see [`assert_covariance_rows`](@ref).

`mean = nothing` alone does not cure it, because the estimator then takes a centre of its own, and the field `me` has no effect.

# Interfaces

Some estimators read `mean === nothing` as an estimated mean, and use the answer for more than the centre. Such an estimator of your own adds a method of two arguments. The method returns an estimator that subtracts `mean`, and that counts `ddof` observations less. An estimator with no method does not change.

# Algorithm

 1. A `mean` of the caller is a known centre, and so is the centre of a `ce.me` for which [`centre_is_fitted`](@ref) answers `false`. The method of three arguments then returns `cel` without change, and nothing reads `ce.ddof`. Otherwise it calls the method of two arguments on `cel` and `ce.ddof`.
 2. On an estimator that passes its `mean` keyword to its field `ce`, apply the method of two arguments to that field. Rebuild the estimator only when the type of the field changed. The outer [`Covariance`](@ref) fits the centre, so its `ddof` counts. The `ddof` of an inner one is not read.
 3. On an `AnalyticalNonlinearShrinkage`, return the form that the extension for CovarianceEstimation.jl declares. It takes the sample covariance about `mean`, and gives its eigendecomposition to the estimator with a count of `n - ddof`. Here `n` is the number of observations, or the count of the weights that [`covariance_fit_weights`](@ref) states, rounded down. With at most `n - ddof` assets, the sample keeps its full rank. The estimator then gets the call without change, and counts `n`, as the package does for a mean of its own.
 4. On a `WoodburyEstimator`, return the form of the extension, which fits it without change. [`assert_covariance_rows`](@ref) reads from the form that the centre is fitted.
 5. On every other estimator, return it without change.

# Arguments

  - `cel`: The inner estimator of `ce`, from [`covariance_centre_and_estimator`](@ref).
  - `ce`: The [`Covariance`](@ref) that fits the centre. In the method of two arguments, the estimator that gets it.
  - $(arg_dict[:omean])
  - `ddof`: The number of degrees of freedom that the fitted centre takes, from the field of the [`Covariance`](@ref).

# Validation

  - On an `AnalyticalNonlinearShrinkage`, `ddof < n` at the fit, when there are more than `n - ddof` assets. A `DomainError` is thrown otherwise. A count that is too small for the formula of the package raises a [`SingularFitError`](@ref).

# Returns

  - `cel::StatsBase.CovarianceEstimator`: The estimator that reads `mean` as a fitted centre.

# Related

  - [`centre_is_fitted`](@ref)
  - [`covariance_centre_and_estimator`](@ref)
  - [`coverage_covariance`](@ref)
  - [`assert_covariance_rows`](@ref)
"""
function fitted_centre_estimator(cel, ce::Covariance, mean)
    return if isnothing(mean) && centre_is_fitted(ce.me)
        fitted_centre_estimator(cel, ce.ddof)
    else
        cel
    end
end
# A `DownsideDeviation` fits its inner estimator about zero, which is a known centre, so it has no
# method here.
function fitted_centre_estimator(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                                           Covariance{<:Any, <:Any, <:FullDeviation},
                                           CorrelationCovariance, ImpliedVolatility,
                                           WindowedCovariance, GeodesicShrinkageCovariance},
                                 ddof::Integer)
    inner = fitted_centre_estimator(ce.ce, ddof)
    # The types alone decide it, so an estimator with no form of its own costs nothing.
    return typeof(inner) === typeof(ce.ce) ? ce : rebuild_struct(ce, (; ce = inner))
end
function fitted_centre_estimator(ce::StatsBase.CovarianceEstimator, ::Integer)
    return ce
end

public centre_is_fitted, fitted_centre_estimator
