"""
    Statistics.var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Compute the variance vector from the diagonal of the covariance matrix.

This method is the fallback that gives a marginal variance to each [`AbstractCovarianceEstimator`](@ref). A caller does not need a separate variance estimator to read the diagonal of the covariance matrix.

# Mathematical definition

```math
\\begin{align}
\\hat{\\sigma}_i^2 &= \\hat{\\mathbf{\\Sigma}}_{ii}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\sigma}_i^2``: The variance of asset ``i``.
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:Sigma_hat_ii])

# Algorithm

 1. Compute the covariance matrix with `Statistics.cov(ce, X; dims = dims, kwargs...)`.
 2. Read its diagonal into `val`, the variance of each asset.
 3. Shape `val` with [`asset_axis_moment`](@ref): a `1 × N` row vector when `dims == 1`, and an `N × 1` column vector when `dims == 2`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the covariance estimator.

# Returns

  - `var::Matrix{<:Number}`: The variance vector. Its shape is `(1, N)` if `dims == 1`, or `(N, 1)` if `dims == 2`.

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> var(Covariance(), X)
1×2 Matrix{Float64}:
 0.0001  0.0001
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`std(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1,
                        kwargs...)
    val = LinearAlgebra.diag(Statistics.cov(own_row_estimator(ce), X; dims = dims,
                                            kwargs...))
    return asset_axis_moment(val, dims)
end
"""
    Statistics.std(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Compute the standard deviation vector from the diagonal of the covariance matrix.

This method is the fallback that gives a marginal standard deviation to each [`AbstractCovarianceEstimator`](@ref). A caller does not need a separate variance estimator to read the diagonal of the covariance matrix.

# Mathematical definition

```math
\\begin{align}
\\hat{\\sigma}_i &= \\sqrt{\\hat{\\mathbf{\\Sigma}}_{ii}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:sigma_hat_i])
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:Sigma_hat_ii])

# Algorithm

 1. Compute the covariance matrix with `Statistics.cov(ce, X; dims = dims, kwargs...)`.
 2. Read its diagonal, take the element-wise square root, and store the result in `val`.
 3. Shape `val` with [`asset_axis_moment`](@ref): a `1 × N` row vector when `dims == 1`, and an `N × 1` column vector when `dims == 2`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the covariance estimator.

# Returns

  - `sd::Matrix{<:Number}`: The standard deviation vector. Its shape is `(1, N)` if `dims == 1`, or `(N, 1)` if `dims == 2`.

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> std(Covariance(), X)
1×2 Matrix{Float64}:
 0.01  0.01
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.std(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1,
                        kwargs...)
    val = sqrt.(LinearAlgebra.diag(Statistics.cov(own_row_estimator(ce), X; dims = dims,
                                                  kwargs...)))
    return asset_axis_moment(val, dims)
end
"""
    Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Always throw a `MethodError`. An [`AbstractVarianceEstimator`](@ref) estimates one marginal variance for each asset. It has no structure across assets, so it has no covariance matrix to return.

This method stops a recursion. Without it, `cov` falls through to [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref), which calls `cor`. A variance estimator has no `cor` method of its own, so a generic fallback of `cor` calls `cov` again. The two calls then recurse without end. This method throws before that fallback runs.

Use a covariance estimator, for example [`Covariance`](@ref), for a covariance matrix.

# Examples

```jldoctest
julia> try
           Statistics.cov(SimpleVariance(), [0.01 0.02; 0.03 0.04])
       catch e
           e isa MethodError
       end
true
```

# Related

  - [`AbstractVarianceEstimator`](@ref)
  - [`Statistics.cor(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
    return throw(MethodError(Statistics.cov, (ve, X)))
end
"""
    Statistics.cor(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Always throw a `MethodError`. An [`AbstractVarianceEstimator`](@ref) estimates one marginal variance for each asset. It has no structure across assets, so it has no correlation matrix to return.

Without this method, `cor` falls through to a generic fallback that calls [`Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref), and that method throws a `MethodError`. This method throws the same kind of error one call before. The error names `cor`, which is the verb that the caller used.

Use a covariance estimator, for example [`Covariance`](@ref), for a correlation matrix.

# Examples

```jldoctest
julia> try
           Statistics.cor(SimpleVariance(), [0.01 0.02; 0.03 0.04])
       catch e
           e isa MethodError
       end
true
```

# Related

  - [`AbstractVarianceEstimator`](@ref)
  - [`Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cor(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
    return throw(MethodError(Statistics.cor, (ve, X)))
end
"""
    Statistics.std(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Compute the standard deviation vector as the element-wise square root of the variance vector.

This method is the fallback for an [`AbstractVarianceEstimator`](@ref) that defines only [`Statistics.var`](@ref). It computes `std` from `var`, so it does not call [`Statistics.cov`](@ref), which throws for an [`AbstractVarianceEstimator`](@ref). A member that computes its own standard deviation overrides this method. [`SimpleVariance`](@ref) is an example.

# Mathematical definition

```math
\\begin{align}
\\hat{\\sigma}_i &= \\sqrt{\\hat{\\sigma}_i^2}\\,.
\\end{align}
```

Where:

  - $(math_dict[:sigma_hat_i])

# Algorithm

 1. Compute the variance vector with `Statistics.var(ve, X; dims = dims, kwargs...)`.
 2. Take the element-wise square root.

# Arguments

  - $(arg_dict[:ve])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the variance estimator.

# Returns

  - $(ret_dict[:stdvar])

# Related

  - [`AbstractVarianceEstimator`](@ref)
  - [`Statistics.var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.std(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
    return sqrt.(Statistics.var(ve, X; dims = dims, kwargs...))
end
"""
    variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
    variance_series(ce::StatsBase.CovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Compute the point-in-time variance series, with one row for each observation.

Row `t` holds the variance of each asset, as estimated from observations `1` to `t` only, so row `t - 1` holds a variance that does not contain observation `t`. A weight for observation `t` needs this variance. A variance that contains the squared residual of date `t` gives less weight to an asset for its own shock, and it correlates the weights with the residuals.

This method is the fallback that gives a series to each [`AbstractCovarianceEstimator`](@ref), so a member does not need a method of its own. It fits the estimator again on an expanding window, which costs one fit for each observation. A member whose estimate is a recursion overrides this method with one forward pass. An estimator of another package takes the series of the [`GeneralCovariance`](@ref) that [`library_covariance_estimator`](@ref) wraps it in.

Each fit reads only the observations `1` to `t`, so every input with one entry for each observation is cut to those rows with the returns. These inputs are the observation weights that `ce` holds, the implied volatility `iv`, the active mask and the estimation mask. Row `t` under observation weights is the weighted variance of the first `t` observations. The weights of these observations keep the values that the full sample gives them. A moment estimator of the library normalises its weights over the rows that it fits, so each row is a weighted variance with weights that sum to one over its window.

The expanding window is the windowed series with no window and no weights of its own. So this method calls the windowed method [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref), and the two series share one definition of row `t`.

# Mathematical definition

```math
\\begin{align}
\\mathbf{V}_{tj} &= \\hat{\\sigma}^2_j\\left(\\mathbf{X}_{1:t};\\, \\boldsymbol{w}_{1:t}\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:V_tj_series])
  - $(math_dict[:sigma2_hat_j]) Here `ce` estimates it.
  - ``\\mathbf{X}_{1:t}``: The first ``t`` observations of the data matrix.
  - ``\\boldsymbol{w}_{1:t}``: The observation weights of `ce` at the first ``t`` observations, or no weights if `ce` holds none.
  - $(math_dict[:T])

# Algorithm

 1. Call the windowed method with no window and no wrapper weights. For each observation `t`, it cuts `X`, the observation weights of `ce`, `iv` and the two universe masks to the rows `1` to `t`, and it writes the variance of that fit into row `t`.
 2. Return the series of the windowed method, which it transposes when `dims == 2`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the variance estimator. The method cuts `iv`, `active_mask`, `estimation_mask` and a matrix `groups` to the rows of each fit. A call with `groups` gives a `NaN` row where the fit has no Known Group to read, with no message. It passes every other keyword unchanged, so an estimator that takes another keyword with one entry for each observation must override this method.

# Validation

  - $(val_dict[:dims])

# Returns

  - `val::Matrix{<:Number}`: The variance series. Its shape is `(T, N)` if `dims == 1`, or `(N, T)` if `dims == 2`.

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> PortfolioOptimisers.variance_series(SimpleVariance(), X)
3×2 Matrix{Float64}:
 NaN       NaN
   0.0002    0.0002
   0.0001    0.0001
```

Row `1` is a fit on one observation. An estimator that needs two observations returns `NaN` in that row.

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
  - [`windowed_inner`](@ref)
"""
function variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1,
                         kwargs...)
    return variance_series(ce, nothing, nothing, X, nothing; dims = dims, kwargs...)
end
function variance_series(ce::StatsBase.CovarianceEstimator, X::MatNum; dims::Int = 1,
                         kwargs...)
    return variance_series(library_covariance_estimator(ce), X; dims = dims, kwargs...)
end
"""
    reads_active_mask(est::Union{StatsBase.CovarianceEstimator,
                                 AbstractExpectedReturnsEstimator, CoskewnessEstimator,
                                 CokurtosisEstimator}) -> Bool
    reads_active_mask(est::Union{SimpleExpectedReturns{<:Any, <:CoveragePolicy},
                                 Coskewness{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy},
                                 Cokurtosis{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy}}) -> Bool
    reads_active_mask(me::Union{ExpWeightedExpectedReturns, PriorExpectedReturns}) -> Bool
    reads_active_mask(me::PriceLevelExpectedReturns) -> Bool
    reads_active_mask(ce::Union{Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy},
                                SimpleVariance{<:Any, <:Any, <:Any, <:CoveragePolicy}}) -> Bool
    reads_active_mask(ce::Union{ExpWeightedVariance, ExpWeightedCovariance}) -> Bool
    reads_active_mask(ce::Union{RegimeAdjustedExpWeightedVariance,
                                RegimeAdjustedExpWeightedCovariance}) -> Bool
    reads_active_mask(est::Union{WindowedVariance, WindowedCovariance,
                                 WindowedExpectedReturns, WindowedCoskewness,
                                 WindowedCokurtosis}) -> Bool
    reads_active_mask(ce::PortfolioOptimisersCovariance) -> Bool
    reads_active_mask(ce::CorrelationCovariance) -> Bool
    reads_active_mask(ce::GeodesicShrinkageCovariance) -> Bool
    reads_active_mask(ce::BlockDiagonalCovariance) -> Bool
    reads_active_mask(ce::ThresholdedCovariance) -> Bool
    reads_active_mask(ce::GraphicalLassoCovariance) -> Bool
    reads_active_mask(re::AbstractTimeSeriesRegressionEstimator) -> Bool
    reads_active_mask(re::Union{StepwiseRegression, DimensionReductionRegression,
                                TargetRegression}) -> Bool

Answer whether `est` is a mask-aware estimator: whether the Asset Panel method of its verb reads the active mask itself, and not the Coverage Universe of the window. The verb of a covariance or a variance estimator is the variance. The verb of an expected returns estimator is the mean, and that of a co-moment estimator is the co-moment.

An expected returns estimator or a co-moment estimator with a [`CoveragePolicy`](@ref) answers `true`. An [`ExpWeightedExpectedReturns`](@ref) answers `true`, and so does a [`PriceLevelExpectedReturns`](@ref) whose statistic folds. A [`PriorExpectedReturns`](@ref) gives the whole window to its prior, which reduces it where a member needs that, so it answers `true` too. The read of a folded prior asks them through [`refuses_empty_coverage`](@ref).

A time-series regression estimator answers whether its method `regression(re, X, F)` takes the keyword `active_mask`. [`regression(re::AbstractTimeSeriesRegressionEstimator, rd::ReturnsResult)`](@ref) gives the active mask of the Asset Panel of `rd` only to such an estimator. The fallback answers `false`, so a regression of your own with no keyword fits a panel with a mask as before. [`StepwiseRegression`](@ref), [`DimensionReductionRegression`](@ref) and [`TargetRegression`](@ref) answer `true`. They fit each asset on the cells that [`asset_fit_rows`](@ref) gives.

A plain estimator takes the reduce-and-expand root of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), so it answers `false`, which is the fallback. Each mask-aware family overrides the panel method and answers `true` with a method in its own file: a [`Covariance`](@ref) or a [`SimpleVariance`](@ref) with a [`CoveragePolicy`](@ref), the exponentially weighted family and the regime-adjusted family. The other methods of the list are those of wrappers, which give the panel to their inner estimator and answer for it.

[`panel_series_row`](@ref), [`covers_an_asset`](@ref), [`assert_mask_aware_variance`](@ref) and [`cross_sectional_fold_variance`](@ref) read the answer. A variance estimator of your own whose panel method of `var` and whose [`variance_series`](@ref) over an Asset Panel read the active mask adds a method that returns `true`. Then an [`ExpWeightedResidualVolatility`](@ref) admits it as its `ce`, and a windowed series and a [`PortfolioOptimisersCovariance`](@ref) give it the whole window.

# Arguments

  - `est`, `ce`, `me`: The moment estimator.
  - `re`: The time-series regression estimator.

# Returns

  - `flag::Bool`: `true` for a mask-aware estimator.

# Related

  - [`covers_an_asset`](@ref)
  - [`assert_mask_aware_variance`](@ref)
  - [`cross_sectional_fold_variance`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`asset_fit_rows`](@ref)
"""
function reads_active_mask(::Union{StatsBase.CovarianceEstimator,
                                   AbstractExpectedReturnsEstimator, CoskewnessEstimator,
                                   CokurtosisEstimator})
    return false
end
function reads_active_mask(::Union{SimpleExpectedReturns{<:Any, <:CoveragePolicy},
                                   Coskewness{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy},
                                   Cokurtosis{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy}})
    return true
end
"""
    fit_rows_message(est, X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                     active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
        -> Option{String}
    fit_rows_message(pe::EmpiricalPrior, X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                     active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
        -> Option{String}

Return the cause when a moment estimator cannot fit the observations of a window, and `nothing` when it can.

Some estimators need more observations than the window holds. A robust scatter of `p` assets needs more than `p` observations, see [`robust_rows_message`](@ref). The Bodnar-Okhrin-Parolya shrunk mean needs more observations than assets, where all the constant assets count as one. A direct call of such an estimator raises a named error.

A prior that holds the estimator reads this function before its fit. Over such a window, it returns the `NaN` estimate with a warning that states the cause, through [`warned_no_asset_prior`](@ref). A solve over the prior then fails, and its fallback chain runs. An [`EmpiricalPrior`](@ref) reads it over its members, in the batch fit and in the read of its fold, so the two agree. A [`HighOrderPriorEstimator`](@ref) and a [`HighOrderFactorPriorEstimator`](@ref) read it over their coskewness and cokurtosis estimators, see [`high_order_rows_message`](@ref).

An optimiser reads it over its graph readers at the entry of its fit, see [`graph_reader_rows_message`](@ref). A risk measure reads it over the moment estimator of a Deferred Quantity before the fit of that estimator, see [`checked_deferred_estimator`](@ref). A reader with a cause fails the solve, and its fallback chain runs.

A robust scatter can also fail on the values of a window that holds enough observations, as when they lie on a hyperplane. No row limit states that cause, so this function does not read it. The fit raises a [`SingularFitError`](@ref), and the prior and the solve catch it with the same outcome.

The limit reads the assets that the fit reads. A plain estimator fits the Coverage Universe of the window, so a method counts the assets of that universe with [`covered_asset_count`](@ref).

# Algorithm

Each step is one method, and Julia selects the method from the type of `est`.

 1. An estimator with a limit of its own returns its cause, through [`leaf_rows_message`](@ref). The robust scatters [`MinimumCovarianceDeterminant`](@ref), [`TylerCovariance`](@ref) and [`SCovariance`](@ref), the [`BodnarOkhrinParolya`](@ref) form of [`ShrunkExpectedReturns`](@ref), [`RankOneCovariance`](@ref), [`DistanceCovariance`](@ref) and the algorithm [`ImpliedVolatilityRegression`](@ref) take such a method.
 2. Each other covariance, expected returns, coskewness or cokurtosis estimator returns the first cause of its fields, through [`fields_rows_message`](@ref). A [`Coskewness`](@ref) and a [`Cokurtosis`](@ref) answer for their mean estimator `me`. A windowed estimator answers for its inner estimator over the rows of its window, with the observation weights of those rows. A wrapper, such as [`PortfolioOptimisersCovariance`](@ref) or [`MMCovariance`](@ref), answers for the estimator that it holds, and an [`ImpliedVolatility`](@ref) answers for its algorithm. An [`SCovariance`](@ref) answers for the estimator of its start [`RobustStartS`](@ref), which it fits at its own centre, see [`s_start_rows_message`](@ref). A [`Covariance`](@ref) answers for its `me`, and then for its inner estimator `ce`, which it fits at the centre of `me`, see [`fixed_centre_rows_message`](@ref). An [`EmpiricalPrior`](@ref) and a clustering, network, seriation, centrality or phylogeny estimator answer for their fields the same way.
 3. Each other value returns `nothing`.

# Interfaces

An estimator of your own that needs a number of observations adds a method that returns its cause. It calls [`leaf_rows_message`](@ref) with the function of the covered asset count that gives the cause, so that its fields are read too. The kernel of the estimator raises the same cause, so the two agree.

# Arguments

  - `est`: The estimator, or one field of an estimator.
  - $(arg_dict[:X]) It holds one observation per row.
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:cvg_active_mask])
  - `kwargs...`: The keywords of the fit. The method of an [`EmpiricalPrior`](@ref) takes them and reads none.

# Returns

  - `msg::Option{String}`: The cause, a sentence that names the limit and how to meet it, or `nothing`.

# Related

  - [`warned_no_asset_prior`](@ref)
  - [`leaf_rows_message`](@ref)
  - [`fields_rows_message`](@ref)
  - [`no_asset_prior`](@ref)
  - [`SingularFitError`](@ref)
"""
function fit_rows_message(est::Union{AbstractCovarianceEstimator,
                                     AbstractExpectedReturnsEstimator, CoskewnessEstimator,
                                     CokurtosisEstimator}, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fields_rows_message(est, X, pnl, active_mask)
end
function fit_rows_message(::Any, ::MatNum, ::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return nothing
end
"""
    fields_rows_message(est, X::MatNum, pnl::Option{<:AssetPanel},
                        active_mask::Option{<:AbstractMatrix{<:Bool}},
                        skip::Tuple{Vararg{Symbol}} = ()) -> Option{String}

Return the first cause that [`fit_rows_message`](@ref) gives for a field of `est`, or `nothing`.

A tuple of the fields, unrolled at a constant count, reads each field at its own type. The walk then allocates nothing when no field has a limit. A field that `skip` names reads as `nothing`.

# Arguments

  - `est`: The estimator.
  - `X`, `pnl`, `active_mask`: As in [`fit_rows_message`](@ref).
  - `skip`: The names of the fields that the fit does not read. A fit at the `mean` keyword of its caller does not fit its `me`, so [`fixed_centre_rows_message`](@ref) skips `:me`.

# Returns

  - `msg::Option{String}`: The first cause, or `nothing`.

# Related

  - [`fit_rows_message`](@ref)
  - [`leaf_rows_message`](@ref)
"""
function fields_rows_message(est, X::MatNum, pnl::Option{<:AssetPanel},
                             active_mask::Option{<:AbstractMatrix{<:Bool}},
                             skip::Tuple{Vararg{Symbol}} = ())
    T = typeof(est)
    fields = ntuple(i -> fieldname(T, i) in skip ? nothing : getfield(est, i),
                    Val(fieldcount(T)))
    msgs = map(f -> fit_rows_message(f, X, pnl; active_mask = active_mask), fields)
    return foldl((a, b) -> isnothing(a) ? b : a, msgs; init = nothing)
end
"""
    leaf_rows_message(f, est, X::MatNum, pnl::Option{<:AssetPanel},
                      active_mask::Option{<:AbstractMatrix{<:Bool}},
                      skip::Tuple{Vararg{Symbol}} = ()) -> Option{String}

Return the cause of an estimator with a limit of its own, or the first cause of its fields.

The method of [`fit_rows_message`](@ref) of such an estimator calls this function. It counts the assets that a plain fit reads with [`covered_asset_count`](@ref). When the window covers no asset, the moment verb refuses the window itself, so the function gives no cause of its own. Otherwise it gives `f(p)`, the cause of the estimator for `p` covered assets. When that is `nothing`, it reads the fields of `est` with [`fields_rows_message`](@ref).

# Arguments

  - `f`: The function of the covered asset count `p` that gives the cause of `est`, or `nothing`.
  - `est`: The estimator.
  - `X`, `pnl`, `active_mask`: As in [`fit_rows_message`](@ref).
  - `skip`: The names of the fields that the fit does not read, see [`fields_rows_message`](@ref).

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`fit_rows_message`](@ref)
  - [`covered_asset_count`](@ref)
"""
function leaf_rows_message(f, est, X::MatNum, pnl::Option{<:AssetPanel},
                           active_mask::Option{<:AbstractMatrix{<:Bool}},
                           skip::Tuple{Vararg{Symbol}} = ())
    p = covered_asset_count(X, pnl, active_mask)
    msg = iszero(p) ? nothing : f(p)
    return isnothing(msg) ? fields_rows_message(est, X, pnl, active_mask, skip) : msg
end
"""
    covered_asset_count(X::MatNum, pnl::Option{<:AssetPanel},
                        active_mask::Option{<:AbstractMatrix{<:Bool}}) -> Int

Return the number of assets in the Coverage Universe of a window, `0` when it covers none.

The count reads the flags of [`coverage_flags`](@ref), which refuse no window, from the mask that [`coverage_mask_source`](@ref) chooses. A plain moment estimator fits these assets, so the limit of [`fit_rows_message`](@ref) reads this count.

# Arguments

  - $(arg_dict[:X]) It holds one observation per row.
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:cvg_active_mask])

# Returns

  - `p::Int`: The number of covered assets.

# Related

  - [`coverage_flags`](@ref)
  - [`leaf_rows_message`](@ref)
"""
function covered_asset_count(X::MatNum, pnl::Option{<:AssetPanel},
                             active_mask::Option{<:AbstractMatrix{<:Bool}})
    return count(coverage_flags(X, coverage_mask_source(pnl, active_mask, 1)))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the effective count and the divisor of a variance, for one column or for each column of the data.

This type is an implementation detail and is not intended for direct use. [`variance_count`](@ref) and [`simple_variance_count`](@ref) make it. [`residual_variance_counts`](@ref) and [`cross_sectional_variance_counts`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`variance_count`](@ref)
  - [`simple_variance_count`](@ref)
"""
@concrete struct VarianceCount
    """
    `n`: The effective count of the observations, a number for one column or a vector with one entry for each column.
    """
    n
    """
    `m`: The divisor of the variance for that count, of the shape of `n`.
    """
    m
end
"""
    variance_count(ve::AbstractCovarianceEstimator, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::StatsBase.CovarianceEstimator, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::SimpleVariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::ExpWeightedVariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::RegimeAdjustedExpWeightedVariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::WindowedVariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::GeneralCovariance{<:StatsBase.SimpleCovariance}, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::Covariance{<:Any, <:Any, <:FullMoment}, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::ExpWeightedCovariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::RegimeAdjustedExpWeightedCovariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::WindowedCovariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::PortfolioOptimisersCovariance{<:Any,
                                                     <:MatrixProcessing{<:Any, <:Any, <:Any,
                                                                        Nothing}}, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::ThresholdedCovariance, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    variance_count(ve::GraphicalLassoCovariance{<:Any, <:Any, <:Any, <:Any,
                                                <:OffDiagonalPenalty}, X::MatNum,
                   amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)

Return the effective count and the divisor of the variance that `ve` measures on each column of `X`.

A variance that reads an active mask restarts an asset where the mask turns `false`, so the count of that variance reads the same rows. Pass the mask that the variance read as `amsk`. An estimator whose fit reads no mask ignores it.

A consumer that prices the sampling error of a variance needs two facts that only the estimator knows. The first fact is the number of observations that the estimate is worth. The second fact is the divisor of the sum of squares. This function returns both. A prior that writes the idiosyncratic variances of a loadings block calls this function on the residuals. The prior writes the result next to the variances, so that [`ResidualInflation`](@ref) reads it from the block.

The method for [`AbstractCovarianceEstimator`](@ref) returns `nothing`, which means that the estimator states no count. `nothing` is not a default count. A consumer that needs a count refuses a block that has none, and its error names the fix. The fallback is on the covariance family and not on the variance family alone, because [`CrossSectionalFactorPrior`](@ref) takes any covariance estimator as its variance estimator, and it asks each one for its count. A covariance estimator whose diagonal weights the squares as a variance estimator with a count does states that count, so the two estimators give one count.

# Mathematical definition

Let the estimate of asset ``i`` be a weighted sum of squares, ``\\hat{d}_{i} = \\sum_{t} a_{t} e_{t,i}^{2}``, of residuals with variance ``d_{i}``. A scaled chi-squared law with the same mean and the same variance approximates the law of the estimate:

```math
\\begin{align}
\\dfrac{m_{i} \\hat{d}_{i}}{d_{i}} &\\sim \\chi^{2}_{n_{i}}\\,, \\\\
n_{i} &= \\dfrac{\\left(\\sum_{t} a_{t}\\right)^{2}}{\\sum_{t} a_{t}^{2}}\\,, \\\\
m_{i} &= \\dfrac{n_{i}}{\\sum_{t} a_{t}}\\,.
\\end{align}
```

Where:

  - ``n_{i}``: The effective count of the observations of asset ``i``. It is the Kish count of the weights ``a_{t}``.
  - ``m_{i}``: The divisor of the variance of asset ``i`` for that count. The estimate ``\\hat{d}_{i}`` equals the sum of squares of ``n_{i}`` observations of equal weight, divided by ``m_{i}``.
  - ``a_{t}``: The weight of observation ``t`` in the estimate.
  - ``e_{t,i}``: The residual of asset ``i`` at observation ``t``.
  - ``d_{i}``: The true variance of asset ``i``.

On an unweighted sample of ``T`` observations, ``n_{i} = T``. Then ``m_{i}`` is `T - 1` if the estimator corrects the bias, and `T` if it does not. For Gaussian residuals the relation is then exact. For all other weights it is an approximation.

# Algorithm

 1. On [`AbstractCovarianceEstimator`](@ref), return `nothing`. An estimator of another package takes the count of the [`GeneralCovariance`](@ref) that [`library_covariance_estimator`](@ref) wraps it in, by step 5.
 2. On [`SimpleVariance`](@ref), take the finite rows of each column with their weights, through [`observed_sample`](@ref), and read the count from those weights with [`simple_variance_count`](@ref). A dynamic weight resolves on the rows of the column.
 3. On [`ExpWeightedVariance`](@ref) and [`RegimeAdjustedExpWeightedVariance`](@ref), take the Kish count of the exponential weights over the finite rows of each column after its last inactive row of `amsk`, with [`variance_count(decay::Number, X::MatNum, centring::AbstractCentring, amsk::Option{<:AbstractMatrix{<:Bool}})`](@ref). The weights sum to one after the correction of the cold start, so the divisor equals the count. The count ignores the regime multiplier and the lags of a Heteroskedasticity and Autocorrelation Consistent (HAC) adjustment.
 4. On [`WindowedVariance`](@ref) and [`WindowedCovariance`](@ref), apply the window and the weights of the wrapper with [`windowed_preamble`](@ref), which cuts `amsk` to the window too. Then return the count of the inner estimator.
 5. On a [`GeneralCovariance`](@ref) over a `StatsBase.SimpleCovariance`, return the count of a [`SimpleVariance`](@ref) with the weights of the estimator and the `corrected` flag of `StatsBase.SimpleCovariance`. The diagonal of the covariance is that variance.
 6. On a [`Covariance`](@ref) with [`FullMoment`](@ref), return the count of its inner estimator, with the weights of `ve`, from [`library_covariance_estimator`](@ref). An inner estimator with no count of its own, such as a shrinkage estimator, gives `nothing`. A [`SemiMoment`](@ref) variance is not a sum of squares of every residual, so it states no count.
 7. On [`ExpWeightedCovariance`](@ref) and [`RegimeAdjustedExpWeightedCovariance`](@ref), take the count of step 3 at the `decay` and the `centring` of the estimator. The diagonal of the covariance weights the squares as the matching variance estimator does. The regime multiplier of the covariance can differ from the one of [`RegimeAdjustedExpWeightedVariance`](@ref), and the count ignores it, as step 3 states.
 8. On a [`PortfolioOptimisersCovariance`](@ref) whose [`MatrixProcessing`](@ref) has an `alg` step that reads no value of the sample, as [`reads_sample_values`](@ref) states, return the count of its `ce`. `nothing` and the default [`LoGo`](@ref) are such steps. The repair, the denoising, the detoning and such a step act on the fitted matrix and drop no observation, so the variance rests on the observations that `ce` counts. An `alg` step that reads the values of the sample can give a matrix that does not rest on those observations, so the composite then states no count.
 9. On a [`GraphicalLassoCovariance`](@ref) with an [`OffDiagonalPenalty`](@ref), return the count of its `ce`, because the penalty leaves the variances as they are. Under another penalty the variance is not that sum of squares, so step 1 gives `nothing`.
10. On a [`ThresholdedCovariance`](@ref), return the count of its `ce`, because the threshold and the repair leave the variances as they are.

# Arguments

  - $(arg_dict[:ve])
  - `X`: The data matrix, of shape `observations × assets`.
  - `amsk`: The active mask that the variance read, of the shape of `X`, or `nothing` for a variance that read no mask.

# Validation

  - An exponentially weighted estimator checks that `amsk` has the size of `X`, through [`variance_count(decay::Number, X::MatNum, centring::AbstractCentring, amsk::Option{<:AbstractMatrix{<:Bool}})`](@ref). Raises a `DimensionMismatch`.

# Returns

  - `cnt::Option{<:VarianceCount}`: The count of two vectors, with one entry for each column of `X`. `n` is the effective count and `m` is the divisor. The value is `nothing` if the estimator states no count.

# Related

  - [`VarianceCount`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`AbstractVarianceEstimator`](@ref)
  - [`factor_lift`](@ref)
  - [`ResidualInflation`](@ref)
  - [`Regression`](@ref)
"""
function variance_count(::AbstractCovarianceEstimator, ::MatNum,
                        ::Option{<:AbstractMatrix{<:Bool}} = nothing)::Nothing
    return nothing
end
function variance_count(ve::StatsBase.CovarianceEstimator, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(library_covariance_estimator(ve), X, amsk)
end
# The diagonal of a full-moment `Covariance` is the variance of its inner estimator, centred on
# the centre of `ce.me`. The count ignores the centre, as the count of `SimpleVariance` does.
function variance_count(ce::Covariance{<:Any, <:Any, <:FullMoment}, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(library_covariance_estimator(ce.ce, ce.w), X, amsk)
end
# The diagonal of a `GeneralCovariance` over a `StatsBase.SimpleCovariance` is the variance of a
# `SimpleVariance` with the same weights and the same bias correction.
function variance_count(ce::GeneralCovariance{<:StatsBase.SimpleCovariance}, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(SimpleVariance(; me = nothing, w = ce.w,
                                         corrected = ce.ce.corrected), X, amsk)
end
"""
    restarts_history(ce::StatsBase.CovarianceEstimator) -> Bool
    restarts_history(ce::Union{Covariance, SimpleVariance}) -> Bool
    restarts_history(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                               CorrelationCovariance, ImpliedVolatility}) -> Bool
    restarts_history(ce::Union{WindowedVariance, WindowedCovariance}) -> Bool
    restarts_history(ce::Union{GeodesicShrinkageCovariance, ThresholdedCovariance,
                               GraphicalLassoCovariance}) -> Bool
    restarts_history(ce::BlockDiagonalCovariance) -> Bool
    restarts_history(cvg::Nothing) -> Bool
    restarts_history(cvg::CoveragePolicy) -> Bool
    restarts_history(alg::AbstractCoverageAlgorithm) -> Bool
    restarts_history(alg::Union{DecayCoverage, ExpireCoverage}) -> Bool

Answer whether `ce` reads the observations of an asset after its last inactive row alone.

A caller that counts or refits the observations of an estimator must take the rows that the estimator itself reads. An estimator that restarts the history of an asset at an inactive row reads no return from before it. An estimator that keeps the history reads each finite return at an active row, on the two sides of an inactive stretch.

# Interfaces

The fallback answers `true`, the safe answer. The rows after the last inactive one are in the fit of each of the two kinds of estimator. A caller with a wrong `true` thus leaves out observations that the estimator reads. No number of the estimator changes.

A wrong `false` is the worse error. It counts observations that the estimator dropped. A caller can then take a placeholder for an estimate, or fit a pair on the returns of an earlier listing.

Add a method that returns `false` for an estimator of your own that keeps the history of an asset over an inactive stretch. Do the same for an [`AbstractCoverageAlgorithm`](@ref) of your own.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator: `true`. It is the answer of [`ExpWeightedCovariance`](@ref) and [`RegimeAdjustedExpWeightedCovariance`](@ref), whose recursion restarts at an inactive row. An estimator that reads no active mask can refuse a sample with an inactive cell, or reduce an Asset Panel to its Coverage Universe. Each of its assets is then active at each row, and the two answers name the same rows. It can also ignore the keyword `active_mask`, as [`DistanceCovariance`](@ref) does, and read every row. The answer `true` then leaves out rows that it reads.
 2. [`Covariance`](@ref) or [`SimpleVariance`](@ref): the answer of its field `cvg`. `nothing` is an estimator that reads no active mask, as in step 1. A [`CoveragePolicy`](@ref) gives the answer of its field `alg`. It is `false` for [`DecayCoverage`](@ref) and [`ExpireCoverage`](@ref), which keep the history. It is `true` for [`ResetCoverage`](@ref) and for an algorithm of the caller.
 3. A wrapper: the answer of its inner estimator, which reads the rows.

# Arguments

  - $(arg_dict[:ce])
  - `cvg`: The coverage policy of the estimator, or `nothing`.
  - `alg`: The coverage algorithm of the policy.

# Returns

  - `flag::Bool`: `true` when the estimator reads no row up to the last inactive one of an asset.

# Related

  - [`variance_count`](@ref)
  - [`reads_active_mask`](@ref)
  - [`shared_row_sample`](@ref)
  - [`coverage_inactive_block!`](@ref)
"""
function restarts_history(::Union{StatsBase.CovarianceEstimator, AbstractCoverageAlgorithm,
                                  Nothing})
    return true
end
function restarts_history(::Union{DecayCoverage, ExpireCoverage})
    return false
end
function restarts_history(cvg::CoveragePolicy)
    return restarts_history(cvg.alg)
end
function restarts_history(ce::Union{Covariance, SimpleVariance})
    return restarts_history(ce.cvg)
end
function restarts_history(ce::Union{GeneralCovariance, PortfolioOptimisersCovariance,
                                    CorrelationCovariance, ImpliedVolatility})
    return restarts_history(ce.ce)
end
"""
    effective_observation_count(ce::StatsBase.CovarianceEstimator, X::MatNum; kwargs...) -> Real
    effective_observation_count(me::AbstractExpectedReturnsEstimator, X::MatNum; kwargs...) -> Real
    effective_observation_count(ce, state::AbstractPartialFitState = partial_fit_cache(ce);
                                kwargs...) -> Real
    effective_observation_count(ce, state::SampleBufferState; kwargs...) -> Real

Return the number of observations that the moment of `ce` or of `me` is worth, as one number for the whole moment. The moment is a covariance, a mean, a coskewness or a cokurtosis.

The denoising step of [`MatrixProcessing`](@ref) reads the ratio `T / N` of the sample. An unweighted moment reads every row of `X` with the same weight, so `T` is `size(X, 1)`. A weighted moment is worth fewer observations than `X` has rows. A denoiser that reads `size(X, 1)` then gets a ratio that is too large, and it removes too little noise. So [`PortfolioOptimisersCovariance`](@ref) reads `T` from this function.

[`EmpiricalPrior`](@ref) reads the count of its mean estimator and of its covariance estimator, and states them in the field `eoc` of its result. A normal uncertainty set, a calibration rule and the denoiser of a matrix that a prior assembles read that field.

The form with `X` is the batch fit. Its default is `size(X, 1)`, so an unweighted estimator pays nothing. It takes the keywords of the fit, such as the `mean` of a covariance, so a count that reads the data reads the same values as the fit. A method passes them where its fit passes them: to its inner estimator, to [`get_observation_weights`](@ref), or to the centring. The form with no data is the fit from a fold. It reads the state of `ce` with [`partial_fit_cache`](@ref), and the form with a state reads the count from it. The default of a state is the folded row count of [`observation_count`](@ref). A [`SampleBufferState`](@ref) holds the observations, so it reads the batch form over the rows of the buffer, with the masks and the implied volatilities of the buffer, as the read of the moment does. The form with no data takes the keywords of the read of the moment too.

The count covers every row of `X`, the rows with a `NaN` too, as `size(X, 1)` does. It does not count the rows of each asset.

# Interfaces

An estimator that weights its observations adds a method of the batch form. That method takes `kwargs...`, because a caller passes the keywords of the fit to it. A method of the state form takes `kwargs...` for the same reason. A method with no keywords raises a `MethodError` when the caller passes a keyword, so a method that a user wrote for an earlier version of the library must add `kwargs...`. A method of the state form is necessary when the estimator folds into a state that holds no observations.

# Mathematical definition

```math
\\begin{align}
T_{e} &= \\dfrac{\\left(\\sum_{t} w_{t}\\right)^{2}}{\\sum_{t} w_{t}^{2}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_T_e])
  - $(math_dict[:w_t_obs])

The count is ``T`` under equal weights. Frequency weights count replicated observations, so their count is ``\\sum_{t} w_{t}``.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a covariance, mean, coskewness or cokurtosis estimator with no method of its own, return `size(X, 1)`.
 2. On [`Covariance`](@ref), [`GeneralCovariance`](@ref), [`DistanceCovariance`](@ref) and [`TylerCovariance`](@ref), return the count of the observation weights with [`observation_weight_count`](@ref). A [`Covariance`](@ref) with no weights reads the count of its inner estimator, because the inner estimator can hold weights of its own. [`SimpleExpectedReturns`](@ref), [`MedianExpectedReturns`](@ref), [`Coskewness`](@ref) and [`Cokurtosis`](@ref) do the same with their weights. [`GerberCovariance`](@ref), [`SmythBrobyCovariance`](@ref), [`LowerTailDependenceCovariance`](@ref), [`KendallCovariance`](@ref), [`SpearmanCovariance`](@ref) and [`MutualInformationCovariance`](@ref) do the same with the weights of their variance estimator, from [`variance_observation_weights`](@ref), because their statistic reads those weights. [`ExpWeightedExpectedReturns`](@ref) returns the Kish count of its weights over the rows of `X`, from [`exp_weighted_kish_count`](@ref).
 3. On [`GerberIQCovariance`](@ref), return the count that the rule `ce.oc` states for the temporal weights of the decay, with one method for each form of `ce.oc`. The temporal weights are multiplied by the observation weights of the variance estimator. The keywords go to the centring, so a `mean` of the caller centres the returns that a rule of the decay reads. `ce.oc = nothing` gives the count of the observation weights, as in step 2.
 4. On [`ExpWeightedCovariance`](@ref), return the count of [`exp_weighted_covariance_count`](@ref) over the rows of `X`. On [`RegimeAdjustedExpWeightedCovariance`](@ref), do the same with the decay and the centring of its correlation. The denoising step processes the correlation, so it reads the count of the correlation.
 5. On [`WindowedCovariance`](@ref), [`WindowedExpectedReturns`](@ref), [`WindowedCoskewness`](@ref) and [`WindowedCokurtosis`](@ref), apply the window and the weights of the wrapper with [`windowed_preamble`](@ref). Then return the count of the inner estimator over the rows that the window keeps.
 6. On [`PortfolioOptimisersCovariance`](@ref), [`CorrelationCovariance`](@ref), [`GeodesicShrinkageCovariance`](@ref), [`ThresholdedCovariance`](@ref), [`GraphicalLassoCovariance`](@ref) and [`ImpliedVolatility`](@ref), return the count of the inner estimator, because these estimators pass `X` to it without change. [`ExcessExpectedReturns`](@ref) and [`ShrunkExpectedReturns`](@ref) return the count of their mean estimator `me.me`, and [`EquilibriumExpectedReturns`](@ref), [`StandardDeviationExpectedReturns`](@ref) and [`VarianceExpectedReturns`](@ref) return the count of their covariance estimator `me.ce`. [`RobustExpectedReturns`](@ref) does the same, and reads the count of `me.ce.me` when that estimator fixes the location of the fit. [`PriorExpectedReturns`](@ref) fits its prior, and returns the count of the mean of the prior result from [`moment_observation_count`](@ref). The form with no data reads the folded prior.
 7. With no data, read the state of `ce`, and return the count of the state. A composite that keeps no state of its own reads its inner estimator, as [`observation_count`](@ref) does. A windowed estimator under a [`SeedWindow`](@ref) reads its inner estimator too. The two exponentially weighted states return the count of step 4 over the folded rows.

# Arguments

  - $(arg_dict[:ce])
  - `me`: The expected returns estimator.
  - `X`: The data matrix, of shape `observations × assets`.
  - `kwargs...`: The keywords of the batch fit, or of the read of the folded moment. A method that reads no data ignores them.
  - `state`: The partial-fit state of `ce`.

# Returns

  - `T::Real`: The effective number of observations. It is an `Integer` for an unweighted estimator.

# Related

  - [`sample_matrix_processing!`](@ref)
  - [`observation_count`](@ref)
  - [`variance_count`](@ref)
  - [`PortfolioOptimisersCovariance`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book. $(ref_dict[:no_original_source])
"""
function effective_observation_count(::StatsBase.CovarianceEstimator, X::MatNum; kwargs...)
    return size(X, 1)
end
function effective_observation_count(::AbstractExpectedReturnsEstimator, X::MatNum;
                                     kwargs...)
    return size(X, 1)
end
# The form with no data reads the state of `ce`, and the method that the type of the state
# selects returns its count.
function effective_observation_count(ce::Union{AbstractEstimator,
                                               StatsBase.CovarianceEstimator},
                                     state::AbstractPartialFitState = partial_fit_cache(ce);
                                     kwargs...)
    return observation_count(state)
end
# The read of a buffer refits over its rows with the masks and the implied volatilities that it
# holds, as `cov(ce, state::SampleBufferState)` does, so the count reads the same keywords.
function effective_observation_count(ce::Union{AbstractEstimator,
                                               StatsBase.CovarianceEstimator},
                                     state::SampleBufferState; kwargs...)
    return effective_observation_count(ce, sample_buffer(state);
                                       sample_buffer_kwargs(state)...,
                                       implied_volatility_buffer_kwargs(state)...,
                                       kwargs...)
end
# The read of a mean over a buffer passes the masks alone, as `mean(me, state)` does.
function effective_observation_count(me::AbstractExpectedReturnsEstimator,
                                     state::SampleBufferState; kwargs...)
    return effective_observation_count(me, sample_buffer(state);
                                       sample_buffer_kwargs(state)..., kwargs...)
end
"""
    Statistics.cov(ce::AbstractCovarianceEstimator; kwargs...)
    Statistics.cor(ce::AbstractCovarianceEstimator; kwargs...)
    Statistics.var(ce::AbstractCovarianceEstimator; kwargs...)
    Statistics.std(ce::AbstractCovarianceEstimator; kwargs...)
    Statistics.var(ve::AbstractVarianceEstimator)
    Statistics.std(ve::AbstractVarianceEstimator)

Reads a moment from the partial-fit state that a covariance or variance estimator holds.

This method is the call with no data for an estimator that has no such call of its own. It reads the state from the `cache` field with [`partial_fit_cache`](@ref). Then it gives the state to the method of the same verb that takes a state. For a [`SampleBufferState`](@ref), which [`Online`](@ref) seeds, that method runs the batch verb over the rows of the buffer. A family that folds exactly has its own call with no data, so this method serves the estimators that fold only through a buffer, for example [`GerberCovariance`](@ref) and [`WindowedCovariance`](@ref).

The variance of a covariance estimator is the diagonal of its covariance, as the matrix method of `var` states. So `var(ce)` and `std(ce)` read the call `cov(ce)` with no data of the family, and give the diagonal as one row, the shape of `var(ce, X)`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:ve])
  - `kwargs...`: The keyword arguments for the method that reads the state, for example `strict`.

# Validation

  - The estimator holds a state. An `ArgumentError` is thrown otherwise.

# Returns

  - `sigma::MatNum`: The covariance matrix for `cov`, or the correlation matrix `rho` for `cor`.
  - `sigma::ArrNum`: The variance for `var`, or the standard deviation for `std`, `1 × assets`.

# Related

  - [`partial_fit_cache`](@ref)
  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.cov(ce::AbstractCovarianceEstimator; kwargs...)
    return Statistics.cov(ce, partial_fit_cache(ce); kwargs...)
end
function Statistics.cor(ce::AbstractCovarianceEstimator; kwargs...)
    return Statistics.cor(ce, partial_fit_cache(ce); kwargs...)
end
function Statistics.var(ce::AbstractCovarianceEstimator; kwargs...)
    return asset_axis_moment(LinearAlgebra.diag(Statistics.cov(own_row_estimator(ce);
                                                               kwargs...)), 1)
end
function Statistics.std(ce::AbstractCovarianceEstimator; kwargs...)
    return sqrt.(Statistics.var(ce; kwargs...))
end
function Statistics.var(ve::AbstractVarianceEstimator)
    return Statistics.var(ve, partial_fit_cache(ve))
end
function Statistics.std(ve::AbstractVarianceEstimator)
    return Statistics.std(ve, partial_fit_cache(ve))
end
"""
    covariance_and_location(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                            dims::Int = 1, kwargs...) -> Tuple
    covariance_and_location(ce::AbstractCovarianceEstimator; kwargs...) -> Tuple

Returns the covariance matrix of a window and the location that it is about.

The two values are those of `cov` and of [`forecast_location`](@ref). A robust estimator solves for both in one fit, and that fit is its whole cost. The keywords of [`robust_fit_keywords`](@ref) make the two verbs read one fit, also when a wrapper holds the robust estimator. A random search with no seed therefore gives a matrix and a location of the same fit.

The form with no data reads the state that `ce` holds.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the fit.

# Returns

  - `sigma::MatNum`: The covariance matrix, `assets × assets`.
  - `c::VecNum`: The location, `assets × 1`.

# Related

  - [`forecast_location`](@ref)
  - [`forecast_moments`](@ref)
  - [`robust_fit_keywords`](@ref)
  - [`prior_and_location`](@ref)
"""
function covariance_and_location(ce::AbstractCovarianceEstimator, X::MatNum,
                                 pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    kw = robust_fit_keywords(ce)
    return Statistics.cov(ce, X, pnl; dims = dims, kw..., kwargs...),
           forecast_location(ce, X, pnl; dims = dims, kw..., kwargs...)
end
function covariance_and_location(ce::AbstractCovarianceEstimator; kwargs...)
    kw = robust_fit_keywords(ce)
    return Statistics.cov(ce; kw..., kwargs...), forecast_location(ce; kw..., kwargs...)
end
# These estimators scale a correlation by the deviations of `ve`. So the diagonal of their matrix
# is the variance of `ve`, and it is about the centre of `ve`.
# `forecast_location` documents every method.
function forecast_location(ce::Union{RankCovarianceEstimator, GerberCovariance,
                                     SmythBrobyCovariance, GerberIQCovariance,
                                     LowerTailDependenceCovariance,
                                     MutualInformationCovariance}, X::MatNum; kwargs...)
    return forecast_location(library_covariance_estimator(ce.ve), X; kwargs...)
end
public effective_observation_count, reads_active_mask, restarts_history, fit_rows_message
