"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the realised quantities that the evaluation judges a covariance forecast against.

The evaluation forms a covariance forecast ``\\hat{\\mathbf{\\Sigma}}_t`` at a step and judges it on the ``h`` returns that follow the step. A member of this family chooses the statistic of those returns that stands in for the covariance they were drawn from. The two members the library defines take the realised covariance of the returns and the outer product of their sum. When the returns are serially uncorrelated, both statistics have the expectation ``h\\, \\mathbf{\\Sigma}_t``, and at ``h = 1`` they are equal. So the member changes the variance of the per-step diagnostic and the question that it answers, but not its target.

All concrete subtypes should subtype `AbstractRealisedTarget`.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype
`AbstractRealisedTarget` and implement the following methods:

## Required method name

  - `realised_target(target::AbstractRealisedTarget, Zc::MatNum) -> Tuple{MatNum, AbstractMatrix{<:Integer}}`: Return the realised matrix of the centred test rows, and the count of rows over which each of its cells was formed.
  - `target_dof(target::AbstractRealisedTarget, n::Integer, h::Integer) -> Integer`: Return the degrees of freedom of the step's Mahalanobis statistic under a Gaussian null, for `n` active assets and a horizon of `h`.
  - `target_step_dof(target::AbstractRealisedTarget, h::Integer) -> Integer`: Return the degrees of freedom of one asset's, or one portfolio's, step ratio under a Gaussian null.

### Arguments

  - `target`: The concrete subtype instance.
  - `Zc`: The centred test rows, `observations × assets`. A cell that an asset did not trade is non-finite.
  - `n`: The number of active assets at the step.
  - `h`: The horizon of the step.

### Returns

  - `S::MatNum`: The realised matrix, `assets × assets`.
  - `H::AbstractMatrix{<:Integer}`: The count of rows at which both assets of each cell are finite.
  - `dof::Integer`: The degrees of freedom.

# Examples

```jldoctest
julia> RealisedCovariance()
RealisedCovariance()
```

# Related

  - [`RealisedCovariance`](@ref)
  - [`HorizonReturn`](@ref)
  - [`realised_target`](@ref)
  - [`covariance_forecast_step`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
"""
abstract type AbstractRealisedTarget <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Judges a covariance forecast against the realised covariance of the returns that follow it.

This is the default target. It sums the outer products of the centred returns of the step, one per row. Under a Gaussian null the Mahalanobis ratio of the step then has variance ``2 / (N h)``, smaller by a factor of ``h`` than under [`HorizonReturn`](@ref). The two targets cost the same to compute, so the default is the one with the smaller variance. It asks whether the forecast describes the dispersion of each observation.

# Mathematical definition

```math
\\begin{align}
\\mathbf{S}_t &= \\sum_{s=1}^{h} \\boldsymbol{z}_{t+s} \\boldsymbol{z}_{t+s}^\\intercal\\,, \\\\
\\mathbb{E}\\left[\\mathbf{S}_t \\mid \\mathcal{F}_t\\right] &= h\\, \\mathbf{\\Sigma}_t\\,.
\\end{align}
```

Where:

  - $(math_dict[:S_t_realised])
  - $(math_dict[:h_step])
  - ``\\boldsymbol{z}_{t+s}``: Centred return of observation ``t + s``, the return less the location the forecast is about.
  - ``\\mathbf{\\Sigma}_t``: True conditional covariance of the returns that follow step ``t``.
  - ``\\mathcal{F}_t``: Information available at step ``t``.

The expectation holds when the ``h`` returns are serially uncorrelated. It makes ``\\mathbf{S}_t / h`` a conditionally unbiased proxy of ``\\mathbf{\\Sigma}_t`` for every distribution of the returns. At ``h = 1`` the proxy has rank one and equals the proxy of [`HorizonReturn`](@ref). A cell whose two assets share no finite row is zero, and its count is zero.

# Examples

```jldoctest
julia> RealisedCovariance()
RealisedCovariance()
```

# Related

  - [`AbstractRealisedTarget`](@ref)
  - [`HorizonReturn`](@ref)
  - [`realised_target`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
"""
struct RealisedCovariance <: AbstractRealisedTarget end
"""
$(DocStringExtensions.TYPEDEF)

Judges a covariance forecast against the outer product of the return earned over the horizon.

It asks the question of a holder over the ``h`` observations of the step. The return summed over the step is what a book held for the whole horizon earns, and its outer product is a rank-one proxy of ``h\\, \\mathbf{\\Sigma}_t``. Under a Gaussian null the Mahalanobis ratio of the step has variance ``2 / N`` at every ``h``, so this target is the noisier of the two at every horizon above one.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{R}_t &= \\sum_{s=1}^{h} \\boldsymbol{z}_{t+s}\\,, \\\\
\\mathbf{S}_t &= \\boldsymbol{R}_t \\boldsymbol{R}_t^\\intercal\\,, \\\\
\\mathbb{E}\\left[\\mathbf{S}_t \\mid \\mathcal{F}_t\\right] &= h\\, \\mathbf{\\Sigma}_t\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{R}_t``: Return earned over the horizon of step ``t``, summed over the finite observations of each asset.
  - $(math_dict[:S_t_realised])
  - $(math_dict[:h_step])
  - ``\\boldsymbol{z}_{t+s}``: Centred return of observation ``t + s``, the return less the location the forecast is about.
  - ``\\mathbf{\\Sigma}_t``: True conditional covariance of the returns that follow step ``t``.
  - ``\\mathcal{F}_t``: Information available at step ``t``.

The expectation holds when the ``h`` returns are serially uncorrelated. At ``h = 1`` the proxy equals the proxy of [`RealisedCovariance`](@ref). A non-finite cell adds nothing to the sum, and the count of a cell is the number of rows at which both of its assets are finite.

# Examples

```jldoctest
julia> HorizonReturn()
HorizonReturn()
```

# Related

  - [`AbstractRealisedTarget`](@ref)
  - [`RealisedCovariance`](@ref)
  - [`realised_target`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
"""
struct HorizonReturn <: AbstractRealisedTarget end
"""
    realised_target(target::RealisedCovariance, Zc::MatNum)
    realised_target(target::HorizonReturn, Zc::MatNum)

Form the realised matrix of a step and the count of rows behind each of its cells.

These are the two methods of the [`AbstractRealisedTarget`](@ref) interface that the library defines. A non-finite cell of `Zc` is an observation that the asset did not trade. It adds nothing to the sum, and the count leaves it out. The count `H` holds, for each pair of assets, the number of rows at which both are finite. The kernel scales the forecast by it cell by cell, `H ⊙ Σ̂`, so a gap in the test window changes the target and not the reading.

# Algorithm

 1. Mark the finite cells of `Zc`, giving `fin`.
 2. Replace each non-finite cell of `Zc` with zero, giving `Zf`.
 3. Under [`RealisedCovariance`](@ref), form the realised matrix `S = Zf' Zf`. Under [`HorizonReturn`](@ref), sum each column of `Zf`, giving `R`, and form `S = R R'`.
 4. Count the rows at which both assets of each pair are finite, giving `H = fin' fin`.

# Arguments

  - `target`: The realised quantity.
  - `Zc`: The centred test rows, `observations × assets`.

# Returns

  - `S::MatNum`: The realised matrix, `assets × assets`.
  - `H::AbstractMatrix{<:Integer}`: The pairwise count of finite rows.

# Related

  - [`AbstractRealisedTarget`](@ref)
  - [`RealisedCovariance`](@ref)
  - [`HorizonReturn`](@ref)
  - [`covariance_forecast_step`](@ref)
"""
function realised_target(::RealisedCovariance, Zc::MatNum)
    fin = isfinite.(Zc)
    Zf = ifelse.(fin, Zc, zero(eltype(Zc)))
    return transpose(Zf) * Zf, transpose(fin) * fin
end
function realised_target(::HorizonReturn, Zc::MatNum)
    fin = isfinite.(Zc)
    Zf = ifelse.(fin, Zc, zero(eltype(Zc)))
    R = vec(sum(Zf; dims = 1))
    return R * transpose(R), transpose(fin) * fin
end
"""
    target_dof(target::RealisedCovariance, n::Integer, h::Integer)
    target_dof(target::HorizonReturn, n::Integer, h::Integer)

Degrees of freedom of a step's Mahalanobis statistic under a Gaussian null, by realised quantity.

The statistic is the trace of the whitened realised matrix. Under [`RealisedCovariance`](@ref) it has `n * h` degrees of freedom, because each of the `h` returns adds `n` whitened coordinates. Under [`HorizonReturn`](@ref) it has `n`, because the horizon return is one draw at every `h`. The summary reads the count to weight the steps of a run and to set the width of the band on the mean ratio. The exceedance rate reads it for its chi-squared threshold. Under a Gaussian null the statistic is chi-squared on this count when the test window has no gap, and only then.

# Arguments

  - `target`: The realised quantity.
  - `n`: The number of active assets at the step.
  - `h`: The horizon of the step.

# Returns

  - `dof::Integer`: The degrees of freedom.

# Related

  - [`AbstractRealisedTarget`](@ref)
  - [`target_step_dof`](@ref)
  - [`covariance_forecast_summary`](@ref)
"""
function target_dof(::RealisedCovariance, n::Integer, h::Integer)
    return n * h
end
function target_dof(::HorizonReturn, n::Integer, ::Integer)
    return n
end
"""
    target_step_dof(target::RealisedCovariance, h::Integer)
    target_step_dof(target::HorizonReturn, h::Integer)

Degrees of freedom of one asset's, or one portfolio's, step ratio under a Gaussian null, by realised quantity.

The count is `h` under [`RealisedCovariance`](@ref), one squared whitened coordinate per return. It is `1` under [`HorizonReturn`](@ref), one draw at every `h`. The summary reads it to weight the steps of the diagonal ratio and to set the width of its band.

# Arguments

  - `target`: The realised quantity.
  - `h`: The horizon of the step.

# Returns

  - `dof::Integer`: The degrees of freedom.

# Related

  - [`AbstractRealisedTarget`](@ref)
  - [`target_dof`](@ref)
  - [`covariance_forecast_summary`](@ref)
"""
function target_step_dof(::RealisedCovariance, h::Integer)
    return h
end
function target_step_dof(::HorizonReturn, ::Integer)
    return one(Int)
end
"""
    forecast_location(ce::Covariance, X::MatNum; dims::Int = 1, active_mask = nothing, kwargs...)
    forecast_location(ce::GeneralCovariance, X::MatNum; dims::Int = 1, kwargs...)
    forecast_location(ce::Union{ExpWeightedCovariance, RegimeAdjustedExpWeightedCovariance}, X::MatNum; dims::Int = 1, active_mask = nothing, kwargs...)
    forecast_location(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance, GeodesicShrinkageCovariance, ThresholdedCovariance, GraphicalLassoCovariance, ImpliedVolatility, GeneralCovariance{<:AbstractCovarianceEstimator}}, X::MatNum; kwargs...)
    forecast_location(ce::WindowedCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
    forecast_location(ce::BlockDiagonalCovariance, X::MatNum; groups = nothing, kwargs...)
    forecast_location(ce::AbstractRobustCovarianceEstimator, X::MatNum; kwargs...)
    forecast_location(ce::Union{RankCovarianceEstimator, GerberCovariance, SmythBrobyCovariance, GerberIQCovariance, LowerTailDependenceCovariance, MutualInformationCovariance}, X::MatNum; kwargs...)
    forecast_location(ve::SimpleVariance, X::MatNum; kwargs...)
    forecast_location(ve::Union{ExpWeightedVariance, RegimeAdjustedExpWeightedVariance}, X::MatNum; dims::Int = 1, kwargs...)
    forecast_location(ve::WindowedVariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
    forecast_location(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
    forecast_location(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    forecast_location(ce::Union{ExpWeightedCovariance, RegimeAdjustedExpWeightedCovariance}, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    forecast_location(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance, GeodesicShrinkageCovariance, ThresholdedCovariance, GraphicalLassoCovariance}, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    forecast_location(ce::WindowedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, mean = nothing, kwargs...)
    forecast_location(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, groups = nothing, kwargs...)
    forecast_location(ce::Union{Covariance, GeneralCovariance}; kwargs...)
    forecast_location(ce::Union{ExpWeightedCovariance, RegimeAdjustedExpWeightedCovariance})
    forecast_location(ve::Union{ExpWeightedVariance, RegimeAdjustedExpWeightedVariance})
    forecast_location(ce::Union{PortfolioOptimisersCovariance, GeodesicShrinkageCovariance, ThresholdedCovariance, GraphicalLassoCovariance}; kwargs...)
    forecast_location(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow}; kwargs...)
    forecast_location(ce::CorrelationCovariance{<:Any, Nothing}; kwargs...)
    forecast_location(ce::AbstractCovarianceEstimator; kwargs...)
    forecast_location(pe::AbstractPriorEstimator, rd::ReturnsResult; kwargs...)
    forecast_location(pe::AbstractPriorEstimator; kwargs...)

Read the location that a covariance forecast is about, off the estimator that formed it.

A second moment is always taken about some centre, ``\\mathbb{E}[(\\boldsymbol{z} - \\boldsymbol{c})(\\boldsymbol{z} - \\boldsymbol{c})^\\intercal] = \\hat{\\mathbf{\\Sigma}}``, and the centre belongs to the estimator. It is the mean that its centring estimator fitted, the weighted sample mean that it subtracted, the exponentially weighted location that its state carries, or zero for an estimator that assumes a zero mean. An evaluation against the raw outer product ``\\boldsymbol{z}\\boldsymbol{z}^\\intercal`` would judge the forecast against a proxy of ``\\mathbf{\\Sigma} + (\\boldsymbol{\\mu} - \\boldsymbol{c})(\\boldsymbol{\\mu} - \\boldsymbol{c})^\\intercal``. It would then read a bias of ``\\boldsymbol{c}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{c} / N`` into a forecast that has none. So the evaluation centres the test rows on this location. No flag turns the centring off, because the location belongs to the estimator and not to the caller.

Each family has two arities. The data form answers for a batch fit over `X`. The data-less form answers for the state that the estimator carries after [`partial_fit!`](@ref), so a refit fold and a stepped fold centre on the same quantity. For a family state, the data-less form returns the vector of the state itself, which the next fold writes in place.

  - [`Covariance`](@ref) answers the centre that [`weighted_centre`](@ref) resolves from `ce.me` and `ce.w`, or `state.mu`. Under a [`CoveragePolicy`](@ref) the batch fit and the fold are one computation, so the data form folds the window and reads the same `state.mu`. That fold runs under [`FullMoment`](@ref) whatever `ce.alg` is, because the centre does not depend on the moment algorithm, and the fold refuses every other algorithm. A weighted estimator does not fold, so it answers the weighted available-case mean of each asset, [`weighted_coverage_centres`](@ref). That vector is the diagonal of the per-pair centre, the available-case mean of each asset. The forecast centres each off-diagonal product on the mean of the observations that the pair shares, and one vector cannot carry that centre. The per-asset ratios read the diagonal only.
  - [`GeneralCovariance`](@ref) answers the sample mean, weighted by `ce.w` when it carries observation weights, or `state.mu`.
  - [`ExpWeightedCovariance`](@ref) and [`RegimeAdjustedExpWeightedCovariance`](@ref) answer `state.location` under [`EstimatedCentring`](@ref), or zero for every asset under [`PreCentred`](@ref), because the estimator then assumes a zero mean. The data form runs over the window the same pass that the batch fit runs, and reads the location at the end of the pass.
  - [`PortfolioOptimisersCovariance`](@ref), [`CorrelationCovariance`](@ref), [`GeodesicShrinkageCovariance`](@ref), [`ThresholdedCovariance`](@ref), [`GraphicalLassoCovariance`](@ref) and [`ImpliedVolatility`](@ref) answer what the estimator that they hold answers. A matrix transform moves no centre. A [`GeneralCovariance`](@ref) that holds an estimator of the library does the same. A `StatsBase.CovarianceEstimator` that they hold is read as a [`GeneralCovariance`](@ref), as `cov` reads it.
  - [`WindowedCovariance`](@ref) cuts the sample, the panel, the masks and the observation weights to its window, as its `cov` does. It answers what its inner estimator answers over those rows. Under a [`SeedWindow`](@ref) the inner estimator holds the state of the fold, so the data-less form reads it there.
  - [`BlockDiagonalCovariance`](@ref) answers what its inner estimator answers, because the blocks move no variance and no centre. It drops the keyword `groups`.
  - An [`AbstractRobustCovarianceEstimator`](@ref) answers the `mu` of its fit, the location that its scatter is about. A caller that reads the matrix too gets the two moments of one fit from [`covariance_and_location`](@ref) or from [`prior_and_location`](@ref).
  - The rank, Gerber, Smyth-Broby, Gerber IQ, lower tail dependence and mutual information estimators answer the location of their `ve`. They scale a correlation by the deviations of `ve`, so each variance of their matrix is the one of `ve`.
  - [`SimpleVariance`](@ref), [`ExpWeightedVariance`](@ref), [`RegimeAdjustedExpWeightedVariance`](@ref) and [`WindowedVariance`](@ref) answer as the covariance estimators of the same rule do.
  - Any other [`AbstractCovarianceEstimator`](@ref) answers the sample mean of the window, over the finite rows of each column. Its data-less form reads the state through the state methods of this function, which refuse a state of a shape that they do not know.
  - Under [`Online`](@ref), every family answers its data form over the rows and masks of the buffer, because a buffer means the batch verb over its rows each time the estimate is made from the state.
  - An [`AbstractPriorEstimator`](@ref) answers the centre of its `sigma` through [`prior_forecast_location`](@ref). That is the `mu` it publishes for a family that forms both moments about one mean. An [`EmpiricalPrior`](@ref) whose `me` shrinks the mean publishes the shrunk `mu`, but its `ce` centres the covariance on its own estimate of the mean, so it answers the location of its `ce`. A factor prior and a high-order prior answer the centre of the prior that they lift or wrap. The keyword `strict` reaches [`prior`](@ref) alone. The location reads the returns in the frame that the prior fits on, the source that `pe` states through [`returns_source`](@ref). Before the fit and before the location, [`shared_series_fit`](@ref) drops the observations of a gap in a vector benchmark under [`ExcessSource`](@ref), and the observations at which a factor return is not finite when the tree of the prior reads the factor returns. It drops the fixed observation weights of the same observations from the tree of the prior. So the fit and the location read the same observations.

The Asset Panel form follows the Asset Panel method of the estimator's own `cov`. It reads the policy with [`coverage_policy`](@ref), which answers `nothing` for an estimator that holds no policy. Under no policy it reduces the window to its Coverage Universe and frames the answer with `NaN` outside it. Under a policy, and for the two mask-aware exponentially weighted families, it hands the active mask of the panel to the estimator. A [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref), a [`GraphicalLassoCovariance`](@ref) and a [`WindowedCovariance`](@ref) hand the panel to the estimator that they hold. Their `cov` does the same.

# Interfaces

An estimator of your own that centres on the sample mean needs no method. A subtype of [`AbstractRobustCovarianceEstimator`](@ref) needs none either, because the method of the family reads the `mu` of its fit. Any other [`AbstractCovarianceEstimator`](@ref) of your own adds the first method below:

  - `forecast_location(ce::MyCovariance, X::MatNum; dims::Int = 1, kwargs...) -> VecNum`: The location of a batch fit over `X`.
  - `forecast_location(ce::MyCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> VecNum`: The location over an Asset Panel. Add it only when `cov` of the estimator has a method for a panel. The default reduces the window to its Coverage Universe and calls the first method, as the default of `cov` does.
  - `forecast_location(ce::MyCovariance; kwargs...) -> VecNum`: The location of the state that `ce` holds after [`partial_fit!`](@ref). Add it only when the estimator has a state type of its own, because the default raises an `ArgumentError` there. Over a [`SampleBufferState`](@ref), which [`Online`](@ref) gives, the default calls the first method on the rows of the buffer.

Each method returns one entry for each asset, and `NaN` for an asset with no location. The evaluation does not score such an asset.

The library passes to each method the keywords that it passes to `cov` in the same form. They can be `dims`, `iv`, `ivpa`, `active_mask`, `estimation_mask`, and the `robust_fits` of [`robust_fit_keywords`](@ref). A method takes `kwargs...` and ignores the keywords that it does not read. It states `X::PortfolioOptimisers.MatNum`, because a wider type makes the call ambiguous with the default. The method of a wrapper passes `kwargs...` to the estimator that the wrapper holds.

A `StatsBase.CovarianceEstimator` that is not an [`AbstractCovarianceEstimator`](@ref) is read as a [`GeneralCovariance`](@ref). The library calls no method of this function for it, and its location is the sample mean.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:pe])
  - $(arg_dict[:X])
  - $(arg_dict[:rd])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `active_mask`: The active mask of the window, `observations × assets`, or `nothing`.
  - `kwargs...`: Additional keyword arguments passed to the centring estimator. The data-less form passes them to the read of a buffer.

# Validation

  - The data-less form requires a state. An `ArgumentError` is thrown otherwise.
  - The data-less form requires a state of a shape that a state method reads: a [`CovarianceState`](@ref), an exponentially weighted state or a [`SampleBufferState`](@ref). An `ArgumentError` is thrown otherwise.
  - The data form of a [`Covariance`](@ref) or a [`GeneralCovariance`](@ref) reads the observation weights that its fit reads. $(val_dict[:ofw])

# Returns

  - `c::VecNum`: The location, `assets × 1`.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
  - [`weighted_centre`](@ref)
  - [`partial_fit!`](@ref)
  - [`prior_forecast_location`](@ref)
"""
function forecast_location(ce::Covariance, X::MatNum; dims::Int = 1,
                           active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           kwargs...)
    return forecast_location(ce, ce.cvg, X; dims = dims, active_mask = active_mask,
                             kwargs...)
end
function forecast_location(ce::Covariance, ::Nothing, X::MatNum; dims::Int = 1,
                           active_mask = nothing, estimation_mask = nothing, kwargs...)
    return vec(weighted_centre(X, ce.me, ce.w; dims = dims, kwargs...))
end
function forecast_location(ce::Covariance, cvg::CoveragePolicy, X::MatNum; dims::Int = 1,
                           active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           estimation_mask = nothing, kwargs...)
    # The centre does not depend on the moment algorithm, and the fold refuses every algorithm
    # but `FullMoment`, so the location of a `SemiMoment` estimator is read from a full one.
    # It does not depend on the variances of the pairs either.
    ce = own_row_estimator(Covariance(; me = ce.me, ce = ce.ce, alg = FullMoment(),
                                      w = ce.w, cvg = cvg))
    return forecast_location(partial_fit!(ce, X; dims = dims, active_mask = active_mask))
end
function forecast_location(ce::GeneralCovariance, X::MatNum; dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    return vec(sample_mean(X, fit_observation_weights(ce.w, X; dims = 1, kwargs...)))
end
function forecast_location(ce::Union{ExpWeightedCovariance,
                                     RegimeAdjustedExpWeightedCovariance}, X::MatNum;
                           dims::Int = 1,
                           active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           kwargs...)
    ce = rebuild_struct(ce, (; cache = nothing))
    return forecast_location(partial_fit!(ce, X; dims = dims, active_mask = active_mask,
                                          kwargs...))
end
function forecast_location(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance,
                                     GeodesicShrinkageCovariance, ThresholdedCovariance,
                                     GraphicalLassoCovariance, ImpliedVolatility,
                                     GeneralCovariance{<:AbstractCovarianceEstimator}},
                           X::MatNum; kwargs...)
    return forecast_location(library_covariance_estimator(ce.ce), X; kwargs...)
end
function forecast_location(ce::BlockDiagonalCovariance, X::MatNum; groups = nothing,
                           kwargs...)
    return forecast_location(library_covariance_estimator(ce.ce), X; kwargs...)
end
function forecast_location(::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1,
                           kwargs...)
    return finite_column_mean(dims_oriented(dims, X))
end
function forecast_location(ce::AbstractCovarianceEstimator, X::MatNum,
                           pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return coverage_panel_moment(forecast_location, ce, coverage_policy(ce), X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, 1); dims = dims,
                                 kwargs...)
end
function forecast_location(ce::Union{ExpWeightedCovariance,
                                     RegimeAdjustedExpWeightedCovariance}, X::MatNum,
                           pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    amsk, _ = dims_oriented(dims, panel_moment_masks(pnl)...)
    return forecast_location(ce, X; dims = dims, active_mask = amsk, kwargs...)
end
function forecast_location(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance,
                                     GeodesicShrinkageCovariance, ThresholdedCovariance,
                                     GraphicalLassoCovariance}, X::MatNum,
                           pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return forecast_location(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                             kwargs...)
end
function forecast_location(ce::BlockDiagonalCovariance, X::MatNum,
                           pnl::Option{<:AssetPanel}; dims::Int = 1, groups = nothing,
                           kwargs...)
    return forecast_location(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                             kwargs...)
end
function forecast_location(ce::Union{Covariance, GeneralCovariance}; kwargs...)
    return forecast_location(ce, ce.cache; kwargs...)
end
function forecast_location(ce::Union{ExpWeightedCovariance,
                                     RegimeAdjustedExpWeightedCovariance})
    return centring_report_location(ce.centring, forecast_location(ce, ce.cache))
end
function forecast_location(ce::Union{PortfolioOptimisersCovariance,
                                     GeodesicShrinkageCovariance, ThresholdedCovariance,
                                     GraphicalLassoCovariance}; kwargs...)
    return forecast_location(ce, ce.cache; kwargs...)
end
function forecast_location(ce::CorrelationCovariance{<:Any, Nothing}; kwargs...)
    return forecast_location(ce.ce; kwargs...)
end
function forecast_location(pe::AbstractPriorEstimator, rd::ReturnsResult; kwargs...)
    return last(prior_and_location(pe, rd; kwargs...))
end
function forecast_location(pe::AbstractPriorEstimator; kwargs...)
    return last(prior_and_location(pe; kwargs...))
end
"""
    prior_forecast_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult, rd::ReturnsResult; kwargs...)
    prior_forecast_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_forecast_location(pe::EmpiricalPrior, pr::AbstractPriorResult, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_forecast_location(pe::FactorPrior, pr::AbstractPriorResult, X::MatNum, F::MatNum, pnl::Option{<:AssetPanel}; kwargs...)
    prior_forecast_location(pe::Union{HighOrderPriorEstimator, HighOrderFactorPriorEstimator}, pr::HighOrderPrior, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_forecast_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult; kwargs...)
    prior_forecast_location(pe::HighOrderPriorEstimator, pr::HighOrderPrior; kwargs...)

Read the location that the `sigma` of a prior is about, from the estimator and the result `pr` that it fitted.

The rule is the same for every family. The location is the `mu` that the prior would publish if its mean estimator were the centring estimator of its covariance estimator. Only a family that takes its two moments from two independent estimators, or that lifts the moments of such a prior, answers something other than `pr.mu`:

  - [`EmpiricalPrior`](@ref) answers [`forecast_location`](@ref) of its `ce` over the rows that `ce` saw. The horizon arm fits `ce` on the log-returns, so it maps that log location through the map that `mu` takes, ``c_i = \\exp(h c_{\\log, i} + \\tfrac{1}{2} h \\sigma_{\\log, ii}) - 1``. It reads ``h \\sigma_{\\log, ii} = \\log(1 + \\sigma_{ii} / (\\mu_i + 1)^2)`` back off the published pair. Its `NaN` estimate, see [`prices_no_asset`](@ref), answers `pr.mu`, because the fit of `ce` that it stands for can raise over those rows, as over observation weights with no entry above zero.
  - [`FactorPrior`](@ref) answers the lift of the location of its factor prior, ``\\mathbf{M} \\boldsymbol{c}_f + \\boldsymbol{b}``, which it writes as ``\\boldsymbol{\\mu} + \\mathbf{M} (\\boldsymbol{c}_f - \\boldsymbol{\\mu}_f)``. Its `NaN` estimate, see [`factor_no_asset_prior`](@ref), holds no factor block, and answers `pr.mu`.
  - [`HighOrderPriorEstimator`](@ref) and [`HighOrderFactorPriorEstimator`](@ref) answer the location of the prior that they wrap, because they publish its `mu` and `sigma` unchanged.
  - Every other family answers `pr.mu`. The Black–Litterman and entropy pooling families and [`OpinionPoolingPrior`](@ref) form `sigma` about their posterior or pooled `mu`. [`CrossSectionalFactorPrior`](@ref) and [`LowDimensionEnsemblePrior`](@ref) publish a forecast of the next return as `mu`.

For the default [`EmpiricalPrior`](@ref), the mean estimator is the centring estimator of `ce`, so every family answers `pr.mu`. The returns data form reads the asset returns in the frame that `pe` fits on, through [`benchmark_relative_returns`](@ref) under the source of `pe`, as [`prior`](@ref) reads them. The data-less form answers `pr.mu` for a `NaN` estimate of every family. Otherwise it reads the state as [`prior`](@ref) does, through [`prior_state_location`](@ref).

# Arguments

  - $(arg_dict[:pe])
  - $(arg_dict[:pr]) It is the result that `pe` fitted over the same rows.
  - $(arg_dict[:rd])
  - `X`: Asset returns matrix, `observations × assets`.
  - `F`: Factor returns matrix, `observations × factors`, or `nothing`.
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:robust_fits])
  - `kwargs...`: Additional keyword arguments, passed to the centring estimator as [`prior`](@ref) passes them to `ce`.

# Returns

  - `c::VecNum`: The location, `assets × 1`.

# Related

  - [`forecast_location`](@ref)
  - [`forecast_moments`](@ref)
  - [`prior_state_location`](@ref)
  - [`prior`](@ref)
"""
function prior_forecast_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult,
                                 rd::ReturnsResult; kwargs...)
    return prior_forecast_location(pe, pr,
                                   benchmark_relative_returns(rd, returns_source(pe)), rd.F,
                                   rd.pnl; iv = rd.iv, ivpa = rd.ivpa, kwargs..., dims = 1)
end
function prior_forecast_location(::AbstractPriorEstimator, pr::AbstractPriorResult,
                                 ::MatNum, ::Option{<:MatNum}, ::Option{<:AssetPanel};
                                 kwargs...)
    return pr.mu
end
function prior_forecast_location(pe::EmpiricalPrior{<:Any, <:Any, Nothing},
                                 pr::AbstractPriorResult, X::MatNum, ::Option{<:MatNum},
                                 pnl::Option{<:AssetPanel}; kwargs...)
    # The `NaN` estimate is about its own `mu`: the fit of `ce` that it stands for can raise
    # over these rows, as over observation weights with no entry above zero (#2707).
    if prices_no_asset(pr)
        return pr.mu
    end
    return forecast_location(library_covariance_estimator(pe.ce), X, pnl; dims = 1,
                             kwargs...)
end
function prior_forecast_location(pe::EmpiricalPrior{<:Any, <:Any, <:Number},
                                 pr::AbstractPriorResult, X::MatNum, ::Option{<:MatNum},
                                 pnl::Option{<:AssetPanel}; kwargs...)
    if prices_no_asset(pr)
        return pr.mu
    end
    c = forecast_location(library_covariance_estimator(pe.ce), log1p.(X), pnl; dims = 1,
                          kwargs...)
    return horizon_location(c, pr, pe.horizon)
end
function prior_forecast_location(pe::FactorPrior, pr::AbstractPriorResult, ::MatNum,
                                 F::MatNum, ::Option{<:AssetPanel};
                                 robust_fits::Option{<:RobustFitRecord} = nothing,
                                 kwargs...)
    # The factor prior is fitted on `F` alone, so its location is read over `F` alone.
    fpr = pr.fpr
    # The `NaN` estimate of a factor prior that prices no factor holds no factor block, and
    # it is about its own `mu` (#2587).
    if isnothing(fpr)
        return pr.mu
    end
    c = prior_forecast_location(pe.pe, fpr, F, nothing, nothing;
                                robust_fit_keywords(robust_fits)...)
    return c === fpr.mu ? pr.mu : pr.mu + pr.rr.M * (c - fpr.mu)
end
function prior_forecast_location(pe::Union{HighOrderPriorEstimator,
                                           HighOrderFactorPriorEstimator},
                                 pr::HighOrderPrior, X::MatNum, F::Option{<:MatNum},
                                 pnl::Option{<:AssetPanel}; kwargs...)
    return prior_forecast_location(pe.pe, pr.pr, X, F, pnl; kwargs...)
end
function prior_forecast_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult;
                                 kwargs...)
    # As in the data form, the `NaN` estimate is about its own `mu`, whatever the state is.
    cache = hasfield(typeof(pe), :cache) ? getfield(pe, :cache) : nothing
    return prices_no_asset(pr) ? pr.mu : prior_state_location(pe, pr, cache; kwargs...)
end
function prior_forecast_location(pe::HighOrderPriorEstimator, pr::HighOrderPrior; kwargs...)
    # `pe` owns no buffer, and `prior(pe)` reads the prior that it wraps.
    return prior_forecast_location(pe.pe, pr.pr; kwargs...)
end
"""
    prior_state_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult, state; kwargs...)
    prior_state_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult, state::SampleBufferState; kwargs...)
    prior_state_location(pe::EmpiricalPrior, pr::AbstractPriorResult, state::PriorCarryState; kwargs...)

Read the location of a prior out of the state that its estimator carries, by the type of the state.

This is the data-less arm of [`prior_forecast_location`](@ref) for a `pr` that prices an asset, and it takes the routes that the data-less [`prior`](@ref) takes. Each route reads the rows of [`shared_series_buffer`](@ref), which drops the observations of a Shared Series gap, as the data-less [`prior`](@ref) does:

  - A [`SampleBufferState`](@ref) is a refit, so the method answers the data form over the rows, the factor rows and the masks of the buffer.
  - The [`PriorCarryState`](@ref) of an [`EmpiricalPrior`](@ref) answers the location of `ce`. A `ce` that folds answers [`forecast_location`](@ref) of its state. A `ce` that does not fold answers the data form over the carried rows, as [`read_member`](@ref) refits it. The horizon arm reads the log-returns of the rows, and maps the location as the data form does.
  - Every other state, and `nothing`, answers `pr.mu`.

# Arguments

  - $(arg_dict[:pe])
  - $(arg_dict[:pr])
  - `state`: The state that `pe` carries, or `nothing`.
  - `kwargs...`: Additional keyword arguments, passed to the data form or to the refit.

# Returns

  - `c::VecNum`: The location, `assets × 1`.

# Related

  - [`prior_forecast_location`](@ref)
  - [`prior`](@ref)
  - [`read_member`](@ref)
"""
function prior_state_location(::AbstractPriorEstimator, pr::AbstractPriorResult, ::Any;
                              kwargs...)
    return pr.mu
end
function prior_state_location(pe::AbstractPriorEstimator, pr::AbstractPriorResult,
                              state::SampleBufferState; kwargs...)
    pe, state = shared_series_buffer_fit(pe, state)
    return prior_forecast_location(pe, pr, sample_buffer(state), factor_buffer(state),
                                   nothing; sample_buffer_kwargs(state)..., kwargs...)
end
function prior_state_location(pe::EmpiricalPrior{<:Any, <:Any, Nothing},
                              ::AbstractPriorResult, state::PriorCarryState; kwargs...)
    buf = shared_series_buffer(state.buf)
    return carried_location(buffer_refit_member(pe.ce, state.buf), sample_buffer(buf),
                            buffer_asset_panel(buf);
                            implied_volatility_buffer_kwargs(buf)..., kwargs...)
end
function prior_state_location(pe::EmpiricalPrior{<:Any, <:Any, <:Number},
                              pr::AbstractPriorResult, state::PriorCarryState; kwargs...)
    buf = shared_series_buffer(state.buf)
    c = carried_location(buffer_refit_member(pe.ce, state.buf), log1p.(sample_buffer(buf)),
                         buffer_asset_panel(buf); implied_volatility_buffer_kwargs(buf)...,
                         kwargs...)
    return horizon_location(c, pr, pe.horizon)
end
"""
    carried_location(ce, X::MatNum, pnl::Option{<:AssetPanel}; kwargs...)

Read the location of a covariance estimator that a fold-and-carry prior holds, out of its state or over the rows that the prior carries.

This is [`read_member`](@ref) for [`forecast_location`](@ref). A `StatsBase.CovarianceEstimator` does not fold, and it is read as a [`GeneralCovariance`](@ref) over the rows, as `cov` reads it. The refit calls the panel form over `pnl`, as the data form of [`prior_forecast_location`](@ref) does over `rd.pnl`, so it answers a gapped sample and reads the active mask that the carried buffer records.

# Arguments

  - $(arg_dict[:ce])
  - `X`: The rows that the prior carries, `observations × assets`.
  - `pnl`: The Asset Panel that [`buffer_asset_panel`](@ref) rebuilds from the carried buffer, or `nothing`.
  - `kwargs...`: Additional keyword arguments, passed to the refit alone. A `ce` that folds reads its state, so it gets no `robust_fits` either.

# Returns

  - `c::VecNum`: The location, `assets × 1`.

# Related

  - [`read_member`](@ref)
  - [`prior_state_location`](@ref)
"""
function carried_location(ce, X::MatNum, pnl::Option{<:AssetPanel}; kwargs...)
    return if supports_partial_fit(ce)
        forecast_location(ce)
    else
        forecast_location(library_covariance_estimator(ce), X, pnl; dims = 1, kwargs...)
    end
end
"""
    horizon_location(c::VecNum, pr::AbstractPriorResult, horizon::Number)

Map the log location of a covariance estimator to the arithmetic location at an investment horizon, as [`horizon_moments`](@ref) maps the log mean.

# Mathematical definition

```math
\\begin{align}
h \\sigma_{\\log, ii} &= \\log\\!\\left(1 + \\frac{\\sigma_{ii}}{(\\mu_i + 1)^2}\\right)\\,, \\\\
c_i &= \\exp\\!\\left(h c_{\\log, i} + \\tfrac{1}{2} h \\sigma_{\\log, ii}\\right) - 1\\,.
\\end{align}
```

Where:

  - ``h``: Investment horizon.
  - ``\\mu_i``, ``\\sigma_{ii}``: The arithmetic mean and variance that the prior publishes.
  - ``\\sigma_{\\log, ii}``: The log-return variance that the prior fitted. The first line inverts the second closed form of [`horizon_moments`](@ref) on the diagonal.
  - ``c_{\\log, i}``: The log location of the covariance estimator.

When `c` is the log mean of the prior, ``c_i = \\mu_i``.

# Arguments

  - `c`: The log location, `assets × 1`.
  - $(arg_dict[:pr])
  - `horizon`: The investment horizon.

# Returns

  - `c::VecNum`: The arithmetic location, `assets × 1`.

# Related

  - [`horizon_moments`](@ref)
  - [`prior_forecast_location`](@ref)
"""
function horizon_location(c::VecNum, pr::AbstractPriorResult, horizon::Number)
    hs = log1p.(LinearAlgebra.diag(pr.sigma) ./ abs2.(pr.mu .+ one(eltype(pr.mu))))
    return expm1.(horizon * c + hs / 2)
end
"""
    forecast_location(ce, state::CovarianceState)
    forecast_location(ce, state::Union{ExpWeightedCovarianceState, RegimeAdjustedCovarianceState})
    forecast_location(ce, state::SampleBufferState)
    forecast_location(ce::Union{PortfolioOptimisersCovariance, GeodesicShrinkageCovariance, ThresholdedCovariance, GraphicalLassoCovariance}, state::Nothing)
    forecast_location(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow}, state::Nothing)
    forecast_location(ce, state::Nothing)
    forecast_location(ce, state::AbstractPartialFitState = partial_fit_cache(ce))

Read the location out of the state that a covariance estimator carries, by the type of the state.

These are the state methods of [`forecast_location`](@ref). The data-less form calls them with the state of the estimator, one method per shape of state. An estimator that has no data-less method of its own reads its state with [`partial_fit_cache`](@ref), the default of the last method:

  - A [`CovarianceState`](@ref) carries `mu`.
  - The two exponentially weighted states carry `location`.
  - A [`SampleBufferState`](@ref) carries the rows, the masks and the implied volatilities that it folded. The method answers the data form of the estimator over them with [`buffer_refit`](@ref), as `cov` does, because a buffer means the batch verb over its rows each time the estimate is made from the state.
  - A [`PortfolioOptimisersCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref), a [`GraphicalLassoCovariance`](@ref) or a [`WindowedCovariance`](@ref) under a [`SeedWindow`](@ref) forwards to its inner estimator when its own `cache` is `nothing`. That estimator carries the state.

The first two methods return the vector of the state itself, and the next fold writes that vector in place. A caller that keeps the location across a fold must copy it, as [`covariance_forecast_evaluation`](@ref) does when it stores the forecasts.

# Validation

  - `state` is not `nothing`. An `ArgumentError` is thrown otherwise, because there is nothing to read.
  - `state` has one of the shapes above. An `ArgumentError` is thrown otherwise.

# Related

  - [`forecast_location`](@ref)
  - [`partial_fit_cache`](@ref)
"""
function forecast_location(::Any, state::CovarianceState)
    return state.mu
end
function forecast_location(::Any,
                           state::Union{ExpWeightedCovarianceState,
                                        RegimeAdjustedCovarianceState})
    return state.location
end
function forecast_location(ce, state::SampleBufferState; kwargs...)
    return buffer_refit(forecast_location, ce, state, sample_buffer_panel(state); kwargs...)
end
function forecast_location(ce::Union{PortfolioOptimisersCovariance,
                                     GeodesicShrinkageCovariance, ThresholdedCovariance,
                                     GraphicalLassoCovariance}, ::Nothing; kwargs...)
    return forecast_location(ce.ce; kwargs...)
end
function forecast_location(ce, ::Nothing; kwargs...)
    return throw(ArgumentError("`$(typeof(ce).name.name)` holds no partial-fit state, so there is no location to read. Call `partial_fit!(ce, X)` first, or `forecast_location(ce, X)` for a fit over a whole sample."))
end
function forecast_location(ce, state::AbstractPartialFitState = partial_fit_cache(ce);
                           kwargs...)
    return throw(ArgumentError("`$(typeof(ce).name.name)` carries a `$(typeof(state).name.name)`, and `forecast_location` has no method that reads a location out of it. Add `forecast_location(ce::$(typeof(ce).name.name))`, or wrap the estimator in `Online`, whose state is a buffer of rows that `forecast_location(ce, X)` reads."))
end
"""
    finite_column_mean(X::MatNum)

Mean of each column of `X` over its finite entries, and `NaN` for a column that has none.

# Related

  - [`forecast_location`](@ref)
"""
function finite_column_mean(X::MatNum)
    fin = isfinite.(X)
    Xf = ifelse.(fin, X, zero(eltype(X)))
    mu = vec(sum(Xf; dims = 1)) ./ vec(count(fin; dims = 1))
    return constant_column_means!(mu, X, fin)
end
"""
$(DocStringExtensions.TYPEDEF)

The diagnostics of one step of a covariance forecast evaluation, from [`covariance_forecast_step`](@ref).

[`covariance_forecast_evaluation`](@ref) collects one Result for each step into a [`CovarianceForecastEvaluationResult`](@ref), and [`covariance_forecast_portfolio`](@ref) reads the two portfolio fields of each step. A caller who holds forecasts of their own reads the same fields. A step with no active asset is unscored: `n_valid` is `0` and every diagnostic is `NaN`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CovarianceForecastStepResult(n_valid::Integer, mahalanobis_ratio::Number, diagonal_ratio::VecNum,
                                 qlike::Number, frobenius::Number, standardised_return::VecNum,
                                 portfolio_qlike::VecNum)
    CovarianceForecastStepResult(; n_valid::Integer, mahalanobis_ratio::Number,
                                 diagonal_ratio::VecNum, qlike::Number, frobenius::Number,
                                 standardised_return::VecNum, portfolio_qlike::VecNum)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - `n_valid` is not negative. Otherwise, the constructor raises a `DomainError`.
  - `n_valid` is at most `length(diagonal_ratio)`, the count of assets. Otherwise, the constructor raises a `DimensionMismatch`.
  - `standardised_return` and `portfolio_qlike` hold one entry for each test portfolio, so they have the same length. Otherwise, the constructor raises a `DimensionMismatch`.
  - The keyword constructor refuses a value of another type than its signature states with a `TypeError`. The positional constructor checks only the types of its signature: the generic positional method that `@concrete` adds takes values of any other type, such as a `Float64` count, with no check.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`CovarianceForecastPortfolioResult`](@ref)
"""
@concrete struct CovarianceForecastStepResult <: AbstractResult
    """
    Count of the active assets of the step, the assets with a finite forecast variance, a finite location and at least one finite test return. `0` for an unscored step.
    """
    n_valid
    """
    Mahalanobis ratio of the step. The target is one.
    """
    mahalanobis_ratio
    """
    Diagonal ratio of each asset, `assets × 1`, and `NaN` outside the active assets. The target is one.
    """
    diagonal_ratio
    """
    QLIKE loss of the step. Only a difference between two forecasts says which forecast is better.
    """
    qlike
    """
    Frobenius loss of the step, over the cells with a positive count. Only a difference between two forecasts says which forecast is better.
    """
    frobenius
    """
    Standardised return of each test portfolio, one entry per portfolio. `NaN` for a portfolio that holds no active asset.
    """
    standardised_return
    """
    QLIKE loss of the variance of each test portfolio at a gross exposure of one, one entry per portfolio. `NaN` for a portfolio that holds no active asset.
    """
    portfolio_qlike
    function CovarianceForecastStepResult(n_valid::Integer, mahalanobis_ratio::Number,
                                          diagonal_ratio::VecNum, qlike::Number,
                                          frobenius::Number, standardised_return::VecNum,
                                          portfolio_qlike::VecNum)
        @argcheck(n_valid >= 0,
                  DomainError(n_valid,
                              "n_valid is a count of assets, so it cannot be negative"))
        @argcheck(n_valid <= length(diagonal_ratio),
                  DimensionMismatch("n_valid => $n_valid counts more assets than diagonal_ratio holds, length(diagonal_ratio) => $(length(diagonal_ratio))"))
        @argcheck(length(standardised_return) == length(portfolio_qlike),
                  DimensionMismatch("standardised_return and portfolio_qlike hold one entry for each test portfolio, so `length(standardised_return) == length(portfolio_qlike)` must hold.\nlength(standardised_return) => $(length(standardised_return))\nlength(portfolio_qlike) => $(length(portfolio_qlike))"))
        return new{typeof(n_valid), typeof(mahalanobis_ratio), typeof(diagonal_ratio),
                   typeof(qlike), typeof(frobenius), typeof(standardised_return),
                   typeof(portfolio_qlike)}(n_valid, mahalanobis_ratio, diagonal_ratio,
                                            qlike, frobenius, standardised_return,
                                            portfolio_qlike)
    end
end
function CovarianceForecastStepResult(; n_valid::Integer, mahalanobis_ratio::Number,
                                      diagonal_ratio::VecNum, qlike::Number,
                                      frobenius::Number, standardised_return::VecNum,
                                      portfolio_qlike::VecNum)::CovarianceForecastStepResult
    return CovarianceForecastStepResult(n_valid, mahalanobis_ratio, diagonal_ratio, qlike,
                                        frobenius, standardised_return, portfolio_qlike)
end
"""
    covariance_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum, w::Option{<:VecNum_VecVecNum}, target::AbstractRealisedTarget) -> CovarianceForecastStepResult

Score one covariance forecast against the returns realised after it.

This is the per-step kernel of [`covariance_forecast_evaluation`](@ref). It takes bare arrays, so a caller who holds forecasts of their own can build the same Result by hand. The kernel reads the forecast on the assets that are active at the step, and centres the test rows on the location of the forecast. It then forms the realised matrix through the target and returns the diagnostics of the step in a [`CovarianceForecastStepResult`](@ref). Four diagnostics read the forecast without a portfolio, and two more come once per test portfolio.

# Mathematical definition

```math
\\begin{align}
\\mathbf{H}_{ij} &= \\left\\lvert \\{ s : z_{t+s,i},\\, z_{t+s,j} \\text{ finite} \\} \\right\\rvert\\,, \\\\
m_t &= \\frac{\\operatorname{tr}\\left(\\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right)^{-1} \\mathbf{S}_t\\right)}{N}\\,, \\\\
d_{t,i} &= \\frac{(\\mathbf{S}_t)_{ii}}{\\mathbf{H}_{ii}\\, (\\hat{\\mathbf{\\Sigma}}_t)_{ii}}\\,, \\\\
L^{\\mathrm{QLIKE}}_t &= h \\log\\left|\\hat{\\mathbf{\\Sigma}}_t\\right| + N h\\, m_t\\,, \\\\
L^{\\mathrm{F}}_t &= \\sum_{i,j : \\mathbf{H}_{ij} > 0} \\left(\\frac{(\\mathbf{S}_t)_{ij}}{\\mathbf{H}_{ij}} - (\\hat{\\mathbf{\\Sigma}}_t)_{ij}\\right)^2\\,, \\\\
b_t &= \\frac{\\boldsymbol{w}^\\intercal \\boldsymbol{R}_t}{\\sqrt{\\boldsymbol{w}^\\intercal \\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right) \\boldsymbol{w}}}\\,, \\\\
L^{\\mathrm{P}}_t &= \\log\\left(\\boldsymbol{w}^\\intercal \\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right) \\boldsymbol{w}\\right) + \\frac{\\sum_{s=1}^{h} (\\boldsymbol{w}^\\intercal \\boldsymbol{z}_{t+s})^2}{\\boldsymbol{w}^\\intercal \\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right) \\boldsymbol{w}}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{H}``: Pairwise count of the finite test observations of each pair of assets.
  - $(math_dict[:Sigma_hat_t])
  - $(math_dict[:S_t_realised])
  - $(math_dict[:h_step])
  - $(math_dict[:N])
  - ``m_t``: Mahalanobis ratio of step ``t``.
  - ``d_{t,i}``: Diagonal ratio of asset ``i`` at step ``t``.
  - ``L^{\\mathrm{QLIKE}}_t``: QLIKE loss of step ``t``.
  - ``L^{\\mathrm{F}}_t``: Frobenius loss of step ``t``.
  - ``b_t``: Standardised return of the test portfolio at step ``t``.
  - ``L^{\\mathrm{P}}_t``: QLIKE loss of the test portfolio's variance at step ``t``.
  - ``\\boldsymbol{R}_t``: Return earned over the horizon of step ``t``, summed over the finite observations of each asset.
  - ``\\boldsymbol{z}_{t+s}``: Centred return of observation ``t + s``, zero at a cell the asset did not trade.
  - $(math_dict[:w_port])

With no gap in the test window ``\\mathbf{H} = h \\mathbf{1}\\mathbf{1}^\\intercal``, and the forms reduce to ``m_t = \\operatorname{tr}(\\hat{\\mathbf{\\Sigma}}_t^{-1} \\mathbf{S}_t) / (N h)``, ``d_{t,i} = (\\mathbf{S}_t)_{ii} / (h (\\hat{\\mathbf{\\Sigma}}_t)_{ii})``, ``L^{\\mathrm{QLIKE}}_t = h \\log|\\hat{\\mathbf{\\Sigma}}_t| + \\operatorname{tr}(\\hat{\\mathbf{\\Sigma}}_t^{-1} \\mathbf{S}_t)``, ``L^{\\mathrm{F}}_t = \\lVert \\mathbf{S}_t / h - \\hat{\\mathbf{\\Sigma}}_t \\rVert_F^2`` and ``b_t = \\boldsymbol{w}^\\intercal \\boldsymbol{R}_t / \\sqrt{h\\, \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}}_t \\boldsymbol{w}}``.

When the forecast is the true covariance, ``\\mathbb{E}[m_t] = \\mathbb{E}[d_{t,i}] = 1``, and ``b_t`` has mean zero and variance one, for every distribution of the returns. These moments hold under a gap too, because the count scales each cell of the forecast. With no gap and under Gaussian returns, ``m_t`` times its degrees of freedom is chi-squared on them ([`target_dof`](@ref)). A ratio above one means that the forecast under-predicts the dispersion, in the metric of the forecast, and a ratio below one means that it over-predicts it.

Under [`RealisedCovariance`](@ref), ``L^{\\mathrm{QLIKE}}_t`` is ``-2`` times the Gaussian log-likelihood of the returns of the step under the forecast, up to a constant. Under [`HorizonReturn`](@ref) at ``h > 1`` it is not a log-likelihood, but it has the same expectation. ``L^{\\mathrm{F}}_t`` is the squared distance of the forecast from the per-cell proxy. With no gap, the true covariance minimises the expected value of each loss under any conditionally unbiased proxy. So either loss ranks two forecasts on the proxy as it would rank them on the truth. Under a gap this holds for ``L^{\\mathrm{F}}_t`` only, and the expected ``L^{\\mathrm{QLIKE}}_t`` can be lower at a forecast that is not the truth. The level of neither loss is a calibration reading on its own.

``L^{\\mathrm{P}}_t`` is the univariate QLIKE of the variance of the portfolio. It reads the per-row portfolio returns, whichever target formed ``\\mathbf{S}_t``.

The weights ``\\boldsymbol{w}`` are those of a test portfolio over the active assets, divided by their gross exposure ``\\sum_i \\lvert w_i \\rvert``. A positive scale ``s`` does not change ``b_t``, and it adds ``2 \\log s`` to ``L^{\\mathrm{P}}_t``. A test portfolio that holds no active asset has no scale, so its ``b_t`` and ``L^{\\mathrm{P}}_t`` are `NaN` at that step, and the step stays scored.

A step with no active asset has nothing to score: no asset has both a forecast and a realised return. That is valid input, for example a test window on a market holiday or a forecast still in its warm-up, so the kernel does not refuse it. It returns the step unscored, with `n_valid = 0` and every diagnostic `NaN`. A forecast that is not positive definite has no factor, so it has no score either, and the step is unscored with a warning. The step keeps its place, so each step of an evaluation stays the step of its fold, and the summary and the comparison read the scored steps only.

# Algorithm

 1. Find the active subset `a`, the assets whose forecast variance and location are finite and which have at least one finite test return. For an empty subset, return the unscored step of [`unscored_forecast_step`](@ref).
 2. Take the forecast on the active subset, giving `sa = sigma[a, a]`.
 3. Centre the test rows of `a` on `c[a]`, giving `Zc`. A non-finite cell stays non-finite.
 4. Form `(S, H)` through [`realised_target`](@ref), and the effective forecast `seff = H .* sa`.
 5. Factor `sa` by Cholesky, giving `ch`, and compute `trace`, the trace of `seff⁻¹ S`, through [`forecast_factor_trace`](@ref).
 6. When a factorisation fails, return the unscored step of [`unscored_forecast_step`](@ref).
 7. Read the Mahalanobis ratio `m` and the QLIKE loss `qlike` from `ch` and `trace`, the Frobenius loss `frob` over the cells with a positive count, and the diagonal ratio `d` of each active asset. `d` is `NaN` outside `a`.
 8. Replace each non-finite cell of `Zc` with zero, giving `Zf`, and sum each column of `Zf`, giving `R`.
 9. Resolve the test portfolios over `a` through [`resolve_forecast_weights`](@ref), giving `ws`.
10. For each portfolio, read the standardised return `b` from `R`, and the portfolio QLIKE `pq` from the per-row portfolio returns `Zf * wk`.

# Arguments

  - `sigma`: The forecast, `assets × assets`. A `NaN` diagonal marks an inactive asset.
  - `Z`: The test rows, `observations × assets`. A non-finite cell is an observation that the asset did not trade.
  - `c`: The location the forecast is about, `assets × 1`.
  - `w`: The test portfolios on the full universe: `nothing` for inverse volatility over the active subset, a vector for one portfolio, a vector of vectors for several. Each is divided by its gross exposure over the active subset.
  - `target`: The realised quantity.

# Validation

  - `sigma` is square and `Z`, `c` and every portfolio of `w` have its width. A `DimensionMismatch` is thrown otherwise.
  - The forecast on the active subset is not refused when it is not positive definite. A covariance estimator need not give a positive semidefinite matrix, such as a `DistanceCovariance` on a short window. The step is then unscored, with a warning that names the smallest eigenvalue, as for a fit that cannot fit the window.

# Returns

  - `step::CovarianceForecastStepResult`: The diagnostics of the step. `n_valid` is the count of active assets. `mahalanobis_ratio`, `qlike` and `frobenius` are scalars, `diagonal_ratio` is `assets × 1`, and `standardised_return` and `portfolio_qlike` hold one entry per portfolio. A step with no active asset is unscored: `n_valid` is `0` and every diagnostic is `NaN`.

# Related

  - [`covariance_forecast_evaluation`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`realised_target`](@ref)
  - [`resolve_forecast_weights`](@ref)
  - [`forecast_factor_trace`](@ref)
  - [`unscored_forecast_step`](@ref)
  - [`forecast_location`](@ref)
"""
function covariance_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum,
                                  w::Option{<:VecNum_VecVecNum},
                                  target::AbstractRealisedTarget)
    N = size(sigma, 1)
    @argcheck(size(sigma, 2) == N && size(Z, 2) == N && length(c) == N,
              DimensionMismatch("the forecast is $(size(sigma, 1)) × $(size(sigma, 2)), the test rows have $(size(Z, 2)) columns and the location $(length(c)) entries; all three must share one asset axis."))
    a = findall(isfinite.(LinearAlgebra.diag(sigma)) .& isfinite.(c) .&
                vec(any(isfinite, Z; dims = 1)))
    if isempty(a)
        return unscored_forecast_step(sigma, Z, c, w, a)
    end
    h = size(Z, 1)
    na = length(a)
    sa = sigma[a, a]
    Zc = Z[:, a] .- transpose(c[a])
    S, H = realised_target(target, Zc)
    seff = H .* sa
    ft = forecast_factor_trace(sa, seff, S, H)
    if isnothing(ft)
        return unscored_forecast_step(sigma, Z, c, w, a)
    end
    ch, trace = ft
    m = trace / na
    qlike = h * LinearAlgebra.logdet(ch) + h * trace
    frob = zero(m)
    for j in axes(S, 2), i in axes(S, 1)
        if H[i, j] > 0
            frob += abs2(S[i, j] / H[i, j] - sa[i, j])
        end
    end
    d = fill(convert(typeof(m), NaN), N)
    d[a] .= LinearAlgebra.diag(S) ./ (LinearAlgebra.diag(H) .* LinearAlgebra.diag(sa))
    fin = isfinite.(Zc)
    Zf = ifelse.(fin, Zc, zero(eltype(Zc)))
    R = vec(sum(Zf; dims = 1))
    ws = resolve_forecast_weights(w, a, sa, N)
    b = Vector{typeof(m)}(undef, length(ws))
    pq = Vector{typeof(m)}(undef, length(ws))
    for (k, wk) in enumerate(ws)
        v = LinearAlgebra.dot(wk, seff, wk)
        b[k] = LinearAlgebra.dot(wk, R) / sqrt(v)
        pq[k] = log(v) + sum(abs2, Zf * wk) / v
    end
    return CovarianceForecastStepResult(na, m, d, qlike, frob, b, pq)
end
"""
    forecast_factor_trace(sa::MatNum, seff::MatNum, S::MatNum, H::MatNum)
        -> Option{Tuple{LinearAlgebra.Cholesky, Number}}

Factors the forecast of a step, and returns the factor with the trace of ``(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t)^{-1} \\mathbf{S}_t``.

This function is an implementation detail and is not intended for direct use. When every entry of `H` is equal, the factor of `sa` also gives the trace. Otherwise the function factors `seff` too. A forecast that is not positive definite has no factor and no score, as a fit that cannot fit the window has none. The function then warns with the smallest eigenvalue of `sa`, and returns `nothing`, so [`covariance_forecast_step`](@ref) leaves the step unscored.

# Arguments

  - `sa`: The forecast on the active assets, `na × na`.
  - `seff`: `H .* sa`, the forecast weighted by the pairwise counts.
  - `S`: The realised matrix of the target, `na × na`.
  - `H`: The pairwise count of the finite test observations, `na × na`.

# Returns

  - `(ch, trace)::Tuple`: The Cholesky factor of `sa`, and the trace.
  - `nothing`: The forecast, or the weighted forecast, has no Cholesky factor.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`unscored_forecast_step`](@ref)
"""
function forecast_factor_trace(sa::MatNum, seff::MatNum, S::MatNum, H::MatNum)
    ch = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(sa); check = false)
    h11 = H[1, 1]
    even = all(==(h11), H)
    che = even ? ch : LinearAlgebra.cholesky(LinearAlgebra.Symmetric(seff); check = false)
    # `H` is a Gram matrix with a positive diagonal, so `seff` is positive definite when `sa`
    # is, up to rounding (#2748).
    if !all(LinearAlgebra.issuccess, (ch, che))
        @warn("The forecast of the step is not positive definite, so the step is unscored: the smallest eigenvalue of the $(size(sa, 1)) × $(size(sa, 2)) forecast on the active assets is $(LinearAlgebra.eigmin(LinearAlgebra.Symmetric(sa))). A covariance estimator need not give a positive semidefinite matrix, such as a `DistanceCovariance` on a short window. Give the estimator a step that makes the matrix positive definite, such as a `PortfolioOptimisersCovariance` wrapper with its default matrix processing.",
              maxlog = log_limit(:warn), _id = @log_id())
        return nothing
    end
    trace = even ? LinearAlgebra.tr(ch \ S) / h11 : LinearAlgebra.tr(che \ S)
    return ch, trace
end
"""
    unscored_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum,
                           w::Option{<:VecNum_VecVecNum}, a::VecInt)
        -> CovarianceForecastStepResult

Returns the step that [`covariance_forecast_step`](@ref) leaves unscored.

This function is an implementation detail and is not intended for direct use. A step has no score when no asset is active, or when the forecast on the active assets is not positive definite. The step keeps its place, so each step of an evaluation stays the step of its fold, and the summary reads the scored steps alone. `n_valid` is `0`, and every diagnostic is `NaN`. A stated portfolio still passes through [`resolve_forecast_weights`](@ref), so a portfolio of the wrong width is refused at every step. Inverse volatility is one portfolio, and the count does not read the forecast, which can hold a negative variance.

# Arguments

  - `sigma`: The forecast, `assets × assets`.
  - `Z`: The test rows, `observations × assets`.
  - `c`: The location of the forecast, `assets × 1`.
  - `w`: The test portfolios on the full universe, as [`covariance_forecast_step`](@ref) takes them.
  - `a`: The active subset.

# Returns

  - `step::CovarianceForecastStepResult`: The unscored step.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`CovarianceForecastStepResult`](@ref)
  - [`resolve_forecast_weights`](@ref)
"""
function unscored_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum,
                                w::Option{<:VecNum_VecVecNum}, a::VecInt)
    N = size(sigma, 1)
    # Inverse volatility is one portfolio, and an indefinite forecast can hold a negative
    # variance, so the count does not read the forecast.
    P = isnothing(w) ? 1 : length(resolve_forecast_weights(w, a, sigma[a, a], N))
    nan = promote_type(real(eltype(sigma)), real(eltype(Z)), real(eltype(c)))(NaN)
    return CovarianceForecastStepResult(0, nan, fill(nan, N), nan, nan, fill(nan, P),
                                        fill(nan, P))
end
"""
    resolve_forecast_weights(w::Nothing, a::VecInt, sa::MatNum, N::Integer)
    resolve_forecast_weights(w::VecNum, a::VecInt, sa::MatNum, N::Integer,
                             k::Option{<:Integer} = nothing)
    resolve_forecast_weights(w::VecVecNum, a::VecInt, sa::MatNum, N::Integer)

Resolve the test portfolios of a step over its active subset.

`nothing` means inverse volatility, recomputed from the forecast of the step over the active assets, ``w_i \\propto 1 / \\sqrt{(\\hat{\\mathbf{\\Sigma}}_t)_{ii}}``. It keeps the most volatile asset from dominating the reading. A vector is one static portfolio, and a vector of vectors is several. The method cuts each portfolio to the active subset and divides it by its gross exposure there, ``\\sum_i \\lvert w_i \\rvert``. So the weight of a delisted asset moves to the remaining assets, in proportion to their weights. The gross exposure is positive for each portfolio that is not all zeros. With it, a dollar-neutral portfolio has a scale, and a net short portfolio keeps its sign. A portfolio that holds no active asset has a gross exposure of zero. Its weights are then `NaN`, and so are its two diagnostics.

# Arguments

  - `w`: The test portfolios on the full universe, or `nothing`.
  - `a`: The active subset.
  - `sa`: The forecast on the active subset.
  - `N`: The width of the universe.
  - `k`: The position of the portfolio in a vector of portfolios, or `nothing` for a portfolio that stands alone. Only the error messages read it.

# Validation

  - Every portfolio has `N` entries. A `DimensionMismatch` that names the portfolio is thrown otherwise.
  - Every entry of a portfolio is finite, also at an asset that is not active. An [`IsNonFiniteError`](@ref) that names the portfolio and its first bad asset is thrown otherwise. A `NaN` diagnostic at a scored step then means that the portfolio holds no active asset.

# Returns

  - `ws::Vector{<:VecNum}`: One weights vector per portfolio, each over `a`, with a gross exposure of one.

# Related

  - [`covariance_forecast_step`](@ref)
"""
function resolve_forecast_weights(::Nothing, ::VecInt, sa::MatNum, ::Integer)
    iv = inv.(sqrt.(LinearAlgebra.diag(sa)))
    return [iv ./ sum(iv)]
end
function resolve_forecast_weights(w::VecNum, a::VecInt, ::MatNum, N::Integer,
                                  k::Option{<:Integer} = nothing)
    # A message is built on a failure alone, so the name of the portfolio costs a valid one
    # nothing.
    @argcheck(length(w) == N,
              DimensionMismatch("the test portfolio `$(isnothing(k) ? "w" : "w[$k]")` has $(length(w)) weights and the universe $(N) assets; a portfolio is given on the full universe and cut to the active subset per step."))
    @argcheck(all(isfinite, w),
              IsNonFiniteError("every weight of the test portfolio `$(isnothing(k) ? "w" : "w[$k]")` must be finite, and the weight of asset $(findfirst(!isfinite, w)) is not. Give a weight of zero to an asset that the portfolio does not hold."))
    wa = w[a]
    return [wa ./ sum(abs, wa)]
end
function resolve_forecast_weights(w::VecVecNum, a::VecInt, sa::MatNum, N::Integer)
    return [only(resolve_forecast_weights(w[k], a, sa, N, k)) for k in eachindex(w)]
end
"""
    partial_fit!(ce::AbstractCovarianceEstimator, rd::ReturnsResult)

Fold the observations of the returns data `rd` into a covariance estimator.

This is the `ReturnsResult` arity that [`online_folds`](@ref), the online arm of the fold loop, calls for the two kinds of estimator that [`covariance_forecast_evaluation`](@ref) threads through it. A prior has a `ReturnsResult` arity of its own, [`partial_fit!`](@ref) over a `ReturnsResult`, which is the fold of every prior and the forward that the step of an optimiser makes. A covariance estimator folds `rd.X` in its own arity. When the Asset Panel varies in time, the method reads what the fold carries of it through [`step_panel_kwargs`](@ref). That verb also refuses a part that the step cannot carry.

An estimator that carries a [`SampleBufferState`](@ref) also takes `rd.iv` and `rd.ivpa`, and the buffer records them beside the rows. The call with no data gives them back to the batch verb, so a buffered [`ImpliedVolatility`](@ref) answers what a batch fit over the same rows answers. An exact fold keeps numbers alone, and no exact fold reads an implied volatility, so it does not take them. The batch fit of such an estimator ignores them too.

# Algorithm

 1. Check that `rd.X` is not `nothing`.
 2. Read the masks and the Panel Fields of the step through [`step_panel_kwargs`](@ref).
 3. Read the implied-volatility keywords of the state through [`step_implied_volatility_kwargs`](@ref).
 4. Fold `rd.X` into `ce` through `partial_fit!(ce, rd.X)`, with the keywords of steps 2 and 3.

# Arguments

  - $(arg_dict[:ce])
  - `rd`: The returns data to fold, `observations × assets`.

# Validation

  - `rd.X` is not `nothing`. An `IsNothingError` is thrown otherwise.
  - Everything [`step_panel_kwargs`](@ref) refuses.

# Returns

  - `ce`: The estimator, with the observations folded into its state.

# Related

  - [`step_panel_kwargs`](@ref)
  - [`step_implied_volatility_kwargs`](@ref)
  - [`online_folds`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
"""
function partial_fit!(ce::AbstractCovarianceEstimator, rd::ReturnsResult)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    # The first fold meets `nothing`, so the state is read without the refusal of
    # `partial_fit_cache`.
    cache = hasfield(typeof(ce), :cache) ? getfield(ce, :cache) : nothing
    return partial_fit!(ce, rd.X; step_panel_kwargs(ce, cache, rd)...,
                        step_implied_volatility_kwargs(cache, rd)...)
end
"""
    step_implied_volatility_kwargs(state::SampleBufferState, rd::ReturnsResult)
    step_implied_volatility_kwargs(state, rd::ReturnsResult)

Give the implied volatilities of a step to the state that records them, as keywords of [`partial_fit!`](@ref).

A [`SampleBufferState`](@ref) records `iv` and `ivpa` beside its rows, so it takes `rd.iv` and `rd.ivpa`. Any other state is an exact fold, which keeps numbers alone, and it takes nothing. The type of the state selects the method.

# Arguments

  - `state`: The state that the estimator carries.
  - `rd`: The returns data of the step.

# Returns

  - `kwargs::NamedTuple`: `iv` and `ivpa` for a buffer, or an empty `NamedTuple`.

# Related

  - [`partial_fit!`](@ref)
  - [`implied_volatility_buffer_kwargs`](@ref)
  - [`ImpliedVolatility`](@ref)
"""
function step_implied_volatility_kwargs(::SampleBufferState, rd::ReturnsResult)
    return (; iv = rd.iv, ivpa = rd.ivpa)
end
function step_implied_volatility_kwargs(::Any, ::ReturnsResult)
    return (;)
end
"""
    online_entry_state(o::Online)

Name the state that a wrapped estimator carries at the entry of the online arm of the fold loop, or answer `nothing`.

This is the [`Online`](@ref) method of [`online_entry_state`](@ref), for a wrapper at the root of [`covariance_forecast_evaluation`](@ref). A wrapper holds no `cache` of its own, so the walk enters the estimator that it wraps and puts `est.` before the path that it finds there. For a covariance estimator that the caller folded before the call, the path is `est.cache`. The generic walk through [`estimator_fields`](@ref) would give the same answer. This method gives it without a request for a field that the wrapper does not have.

# Related

  - [`online_entry_state`](@ref)
  - [`assert_online_entry`](@ref)
  - [`Online`](@ref)
"""
function online_entry_state(o::Online)
    path = online_entry_state(o.est)
    return isnothing(path) ? nothing : string("est.", path)
end
"""
    advance_previous_fold(pws, prev, fold::Tuple{CovarianceForecastStepResult, Option{<:MatNum}, Option{<:VecNum}})

Hand the next fold what the last fold held, when the result of the fold is a step of a covariance forecast evaluation and not a prediction.

The fold of [`covariance_forecast_evaluation`](@ref) answers the tuple of its [`CovarianceForecastStepResult`](@ref), its stored forecast and its stored location. The step carries no weights, so the method threads nothing and returns `prev` unchanged. [`online_folds`](@ref) reaches this method under [`covariance_forecast_evaluation`](@ref).

# Related

  - [`threads_weights`](@ref)
  - [`online_folds`](@ref)
  - [`CovarianceForecastStepResult`](@ref)
"""
function advance_previous_fold(::Any, prev,
                               ::Tuple{CovarianceForecastStepResult, Option{<:MatNum},
                                       Option{<:VecNum}})
    return prev
end
"""
    forecast_moments(ce::AbstractCovarianceEstimator, rd::ReturnsResult, train_idx::VecInt)
    forecast_moments(ce::AbstractCovarianceEstimator, rd::ReturnsResult, ::Nothing)
    forecast_moments(pe::AbstractPriorEstimator, rd::ReturnsResult, train_idx::VecInt)
    forecast_moments(pe::AbstractPriorEstimator, rd::ReturnsResult, ::Nothing)

Read the forecast of a fold and the location that it is about, by whether the fold carries a training window.

These are the two arms of the callback of [`covariance_forecast_evaluation`](@ref). Dispatch on the `train` of the fold chooses the arm, as it does for the optimiser in [`fit_fold_result`](@ref). A training window means a refit, which every batch fold runs. `nothing` means that the estimator holds its window, so the fold reads the moments out of the state. The method fits an estimator or a prior once for both moments.

# Algorithm

 1. With a training window, take the view of `rd` on its rows. Fit a covariance estimator with [`covariance_and_location`](@ref), which gives its Asset Panel moments. The call takes the `iv` and the `ivpa` of the view, as [`prior`](@ref) gives them to its members. An [`ImpliedVolatility`](@ref) then reads its surface, and every other estimator ignores it. Fit a prior with [`prior_and_location`](@ref) over the view, giving `pr` and the location.
 2. With `nothing`, call the form of the same function with no data, which reads the state of the estimator or of the prior.
 3. Return the forecast and the location. The forecast of a prior is `pr.sigma`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:pe])
  - `rd`: The returns data.
  - `train_idx`: The fold's training window, or `nothing` for a stepped estimator.

# Returns

  - `sigma::MatNum`: The forecast, `assets × assets`.
  - `c::VecNum`: The location the forecast is about, `assets × 1`.

# Related

  - [`covariance_forecast_evaluation`](@ref)
  - [`forecast_location`](@ref)
  - [`covariance_and_location`](@ref)
  - [`prior_and_location`](@ref)
  - [`fit_fold_result`](@ref)
  - [`Fold`](@ref)
"""
function forecast_moments(ce::AbstractCovarianceEstimator, rd::ReturnsResult,
                          train_idx::VecInt)
    rdt = port_opt_view(rd, train_idx, :)
    # A fit that cannot fit the values of the window forecasts nothing, so the step is
    # unscored, as over the `NaN` estimate of a prior (#2647, #2707).
    return try
        covariance_and_location(ce, rdt.X, rdt.pnl; dims = 1, iv = rdt.iv, ivpa = rdt.ivpa)
    catch err
        if !isa(err, SingularFitError)
            rethrow()
        end
        singular_fit_forecast(ce, err, rd.X)
    end
end
function forecast_moments(ce::AbstractCovarianceEstimator, rd::ReturnsResult, ::Nothing)
    return try
        covariance_and_location(ce)
    catch err
        if !isa(err, SingularFitError)
            rethrow()
        end
        singular_fit_forecast(ce, err, rd.X)
    end
end
"""
    singular_fit_forecast(ce::AbstractCovarianceEstimator, err::SingularFitError, X::MatNum)
        -> Tuple{Matrix, Vector}

Warn that a covariance estimator cannot fit the window of a fold, and return the forecast of no asset.

A covariance estimator raises a [`SingularFitError`](@ref) when it cannot fit the values of its window, such as a robust scatter over a hyperplane or observation weights with no entry above zero. A prior over the same window gives its `NaN` estimate, and [`covariance_forecast_step`](@ref) leaves a step with no active asset unscored. So [`forecast_moments`](@ref) gives a bare estimator the same outcome: the step keeps its place, and the summary reads the scored steps alone. The warning names the estimator and the cause. It logs at most `log_limit(:warn)` times.

# Arguments

  - $(arg_dict[:ce])
  - `err`: The error of the fit.
  - `X`: The returns of the evaluation, `observations × assets`. Its columns give the size of the forecast, and its element type the type of `NaN`.

# Returns

  - `sigma::Matrix`: The forecast, `assets × assets`, all `NaN`.
  - `c::Vector`: The location, `assets × 1`, all `NaN`.

# Related

  - [`forecast_moments`](@ref)
  - [`covariance_forecast_step`](@ref)
  - [`SingularFitError`](@ref)
"""
function singular_fit_forecast(ce::AbstractCovarianceEstimator, err::SingularFitError,
                               X::MatNum)
    @warn("$(nameof(typeof(ce))) cannot fit the window of the fold, so the step is unscored: $(rstrip(err.msg, '.')).",
          maxlog = log_limit(:warn), _id = @log_id())
    N = size(X, 2)
    nan = convert(eltype(X), NaN)
    return fill(nan, N, N), fill(nan, N)
end
function forecast_moments(pe::AbstractPriorEstimator, rd::ReturnsResult, train_idx::VecInt)
    pr, c = prior_and_location(pe, port_opt_view(rd, train_idx, :))
    return pr.sigma, c
end
function forecast_moments(pe::AbstractPriorEstimator, ::ReturnsResult, ::Nothing)
    pr, c = prior_and_location(pe)
    return pr.sigma, c
end
"""
$(DocStringExtensions.TYPEDEF)

The per-step diagnostics of a covariance forecast over a walk-forward, and its forecasts on request.

`CovarianceForecastEvaluationResult` is what [`covariance_forecast_evaluation`](@ref) returns. It keeps every diagnostic per step, four that read the forecast on its own and two per test portfolio. The summary, the comparison and the plots are verbs over it. It keeps the forecasts themselves only on request. A run of `M` steps over `N` assets holds `N² × M` numbers of forecasts against `N × M` diagonal ratios, and the online form is meant for a step at every observation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CovarianceForecastEvaluationResult(
        dates, test_idx, horizon, target, x_src, n_valid, mahalanobis_ratio, diagonal_ratio,
        qlike, frobenius, standardised_return, portfolio_qlike, w, sigma, location
    ) -> CovarianceForecastEvaluationResult

The arguments correspond to the fields of the struct, in the order of their declaration. The type is a Result, which [`covariance_forecast_evaluation`](@ref) builds and a caller reads. It has no keyword constructor, and it validates nothing of its own. The bound of `x_src` admits an [`AbstractReturnsSource`](@ref) alone, so a positional `Bool` builds no Result.

# Related

  - [`covariance_forecast_evaluation`](@ref)
  - [`covariance_forecast_step`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`covariance_forecast_compare`](@ref)
  - [`covariance_forecast_portfolio`](@ref)
"""
@concrete struct CovarianceForecastEvaluationResult <: AbstractResult
    """
    Label of each step, one entry per step. It is the timestamp of the first test row of the step when the returns data holds timestamps, and the index of that row otherwise.
    """
    dates
    """
    Test rows of each step, one window per step, in the order of the split.
    """
    test_idx
    """
    Horizon of each step, the number of test rows that the evaluation judged the forecast on, one entry per step. Every entry is the `test_size` of the scheme under an index walk-forward, and the length of the calendar period under a date walk-forward.
    """
    horizon
    """
    Realised quantity that the evaluation judged the forecasts against.
    """
    target
    """
    $(field_dict[:x_src_cfer])
    """
    x_src <: AbstractReturnsSource
    """
    Number of active assets at each step, one entry per step. An active asset has a finite forecast variance, a finite location and at least one finite test return. A step with no active asset is unscored: its count is `0` and every diagnostic of the step is `NaN`.
    """
    n_valid
    """
    Mahalanobis ratio of each step, one entry per step. Its target value is one.
    """
    mahalanobis_ratio
    """
    Diagonal ratio of each asset at each step, `steps × assets`, and `NaN` where the asset was not active. Its target value is one.
    """
    diagonal_ratio
    """
    QLIKE loss of each step, one entry per step. Lower is better, and only the difference between two forecasts is a reading.
    """
    qlike
    """
    Frobenius loss of each step, one entry per step. Lower is better, and only the difference between two forecasts is a reading.
    """
    frobenius
    """
    Standardised return of each test portfolio at each step, `steps × portfolios`. Mean zero and standard deviation one under a calibrated forecast.
    """
    standardised_return
    """
    QLIKE loss of the variance of each test portfolio at each step, `steps × portfolios`. Lower is better.
    """
    portfolio_qlike
    """
    Test portfolios as the caller gave them to the evaluation. `nothing` means inverse volatility per step, a vector is one portfolio, and a vector of vectors is several.
    """
    w
    """
    Forecast of each step, one `assets × assets` matrix per step, or `nothing` unless `store_forecasts = true`.
    """
    sigma
    """
    Location that the evaluation centred each forecast on, one `assets × 1` vector per step, or `nothing` unless `store_forecasts = true`.
    """
    location
end
"""
    covariance_forecast_evaluation(est::Union{AbstractCovarianceEstimator, AbstractPriorEstimator, Online},
                                   rd::ReturnsResult, cv::WFCVER; w::Option{<:VecNum_VecVecNum} = nothing,
                                   target::AbstractRealisedTarget = RealisedCovariance(),
                                   store_forecasts::Bool = false,
                                   x_src::Option{<:AbstractReturnsSource} = nothing) -> CovarianceForecastEvaluationResult
    covariance_forecast_evaluation(est::StatsBase.CovarianceEstimator, rd::ReturnsResult, cv::WFCVER; kwargs...) -> CovarianceForecastEvaluationResult

Evaluate a covariance forecast out of sample over a walk-forward, in batch or online.

The verb runs through the one fold loop of the library. At each fold the callback reads the forecast and its location off the estimator of the fold, and scores them on the test rows through [`covariance_forecast_step`](@ref). That estimator is a refit over the training window when the fold carries one, and the threaded state under an Online Scheme. The four forms of the evaluation are compositions that the walk-forward and the [`Online`](@ref) wrapper already express:

  - `expand_train = true` gives the batch expanding form.
  - `expand_train = false` gives the batch rolling form.
  - `OnlineIndexWalkForward(…)` gives the online expanding form.
  - `OnlineIndexWalkForward(…)` with `Online(est; max_history = w)` gives the online rolling form.

The verb reads none of these settings. So the online run gives the rows of the batch expanding run fold for fold, to the tolerance of the estimator's own fold. The date form, the purge, and a listing or a delisting need no code of their own.

The verb is the outermost reader of the returns in the evaluation, because no estimator in the call receives the returns data of its own. So the verb states the source with `x_src`, and the estimator states none. With `x_src = ExcessSource()` the verb evaluates a forecast of the returns in excess of the benchmark, `X - B`, which is the covariance that a tracking-error portfolio reads. Every reader of the returns in the evaluation reads this one frame: the fit over a training window, the online step, and the test rows. So the verb gives the fold loop the returns data of [`prior_step_returns`](@ref), which holds `X - B` in `X` and keeps `B` and every other field. A vector `B` is one benchmark, which [`benchmark_relative_returns`](@ref) subtracts from every asset. A matrix `B` holds one benchmark per asset. An [`ImpliedVolatility`](@ref) estimator reads the surface `iv` of the assets beside `X - B`, as a prior in the Excess Frame does, because the returns data holds no surface of the excess returns. Under [`ExcessSource`](@ref) a gap in a vector `B` leaves no asset an excess return at its observation, so the verb drops that observation from the returns data before it splits the folds, and the fixed observation weights of the same observation from `est`, with [`shared_series_fit`](@ref), as every fit drops it. The Result records the frame that the verb read: [`DataSource`](@ref) for `x_src = nothing`, so two evaluations of one frame hold one value.

The loop receives the estimator as a configuration only. Under an Online Scheme it warms up one estimator on the first training window and folds the new rows of each fold into it. So the loop refuses an estimator that enters with a state or that cannot fold, with an error that names it. An estimator that cannot fold but has a `cache` field can be wrapped in [`Online`](@ref), which folds it from a buffer. Each estimate made from the state is then a batch fit over the rows of the buffer. An estimator with no `cache` field has nowhere to carry a buffer, and `Online` refuses it.

The verb reads a covariance estimator of another package as the [`GeneralCovariance`](@ref) that [`library_covariance_estimator`](@ref) wraps it in. A `GeneralCovariance` over any estimator but `StatsBase.SimpleCovariance` does not fold. So under an Online Scheme, wrap it as `Online(GeneralCovariance(; ce = ce))`.

# Algorithm

 1. Check `x_src` and the source of `est`, check `rd.X`, and check that an [`Online`](@ref) at the root comes with an Online Scheme.
 2. Take the returns data that every reader reads, `prior_step_returns(rd, x_src)`, giving `rdb`. It is `rd` unless `x_src` is [`ExcessSource`](@ref).
 3. Split `rdb` by `cv`, giving `train_idx` and `test_idx`, and check that the folds are not shuffled.
 4. Run [`fold_loop`](@ref) over the `n` folds of `rdb`, giving `steps`. At each fold, read `(sigma, c)` through [`forecast_moments`](@ref) and score the test rows through [`covariance_forecast_step`](@ref). When `store_forecasts = true`, add copies of `sigma` and `c` to the step record, because an online state writes its location in place.
 5. Stack the diagonal ratios, the standardised returns and the portfolio QLIKE losses of the steps into the matrices `d`, `b` and `pq`, one row per step.
 6. Label each step with the timestamp of its first test row, or with the index of that row when `rd.ts` is `nothing`, giving `dates`.
 7. Build the Result from the columns, the horizons `length.(test_idx)`, `target`, the frame that the verb read and `w`. The frame is `x_src`, or [`DataSource`](@ref) when `x_src` is `nothing`.

# Arguments

  - `est`: The covariance estimator, which can be one of another package, or the prior estimator whose `sigma` is the forecast. Under an Online Scheme either can be wrapped in [`Online`](@ref), to fold from a buffer and, with `max_history`, over a rolling window.
  - $(arg_dict[:rd])
  - `cv`: The walk-forward, in its index or date form, or its split.
  - `w`: The test portfolios on the full universe. `nothing` means inverse volatility recomputed from the forecast of each step, a vector is one static portfolio, and a vector of vectors is several. Each step divides a portfolio by its gross exposure over the active assets, so a portfolio can be long-short or dollar-neutral.
  - `target`: The realised quantity that the evaluation judges the forecasts against.
  - `store_forecasts`: Whether to keep the forecast and the location of every step in the Result, for [`covariance_forecast_portfolio`](@ref).
  - $(arg_dict[:x_src_cfe])

# Validation

  - `x_src` is `nothing`, `DataSource()` or `ExcessSource()`, see [`assert_returns_source`](@ref).
  - The source of `est` is `nothing`, because the verb picks the returns that it reads, see [`assert_inner_reader`](@ref). An `ArgumentError` is thrown otherwise. A prior at `x_src = ExcessSource()` would subtract `B` from the returns that the verb already holds in the Excess Frame.
  - `rd.X` is not `nothing`. An `IsNothingError` is thrown otherwise.
  - The rules of [`benchmark_relative_returns`](@ref).
  - The folds of the scheme are not shuffled, through [`assert_unshuffled_folds`](@ref). An `ArgumentError` is thrown otherwise.
  - An [`Online`](@ref) at the root comes with an Online Scheme. An `ArgumentError` is thrown otherwise, because a batch fold would never seed the buffer.
  - Everything that [`covariance_forecast_step`](@ref) refuses at a step, and everything that the online arm of the fold loop refuses at entry under an Online Scheme.

# Returns

  - `cfer::CovarianceForecastEvaluationResult`: The per-step diagnostics, and the forecasts when asked.

# Related

  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`covariance_forecast_step`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`covariance_forecast_compare`](@ref)
  - [`covariance_forecast_portfolio`](@ref)
  - [`forecast_location`](@ref)
  - [`benchmark_relative_returns`](@ref)
  - [`IndexWalkForward`](@ref)
  - [`DateWalkForward`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`OnlineDateWalkForward`](@ref)
  - [`Online`](@ref)
"""
function covariance_forecast_evaluation(est::Union{AbstractCovarianceEstimator,
                                                   AbstractPriorEstimator, Online},
                                        rd::ReturnsResult, cv::WFCVER;
                                        w::Option{<:VecNum_VecVecNum} = nothing,
                                        target::AbstractRealisedTarget = RealisedCovariance(),
                                        store_forecasts::Bool = false,
                                        x_src::Option{<:AbstractReturnsSource} = nothing)
    assert_returns_source(x_src, DATA_RETURNS_SOURCES, :covariance_forecast_evaluation)
    assert_inner_reader(est, :est, :covariance_forecast_evaluation)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    @argcheck(!isa(est, Online) || folds_are_stepped(cv),
              ArgumentError("`Online($(typeof(est.est).name.name))` declares a refit from a sample buffer, which only the fold loop's online arm seeds and threads, and this scheme is not an Online Scheme, so every fold would refit the estimator from its training window and the buffer would never exist. Run the evaluation under `OnlineIndexWalkForward` or `OnlineDateWalkForward`, or hand it the estimator unwrapped."))
    # Every reader of the evaluation reads the frame of `x_src`, so under `ExcessSource()` the
    # fold loop folds and scores `X - B`, and the estimator, an inner reader, reads it as given.
    # A gap in a vector benchmark drops its observation before the split, as every fit drops
    # it, and every later read of `rd`, the dates included, reads the kept observations. The
    # fixed observation weights of `est` lose the same observations (#1960).
    est, rd = shared_series_fit(est, rd, x_src, false)
    rdb = prior_step_returns(rd, x_src)
    cv_res = split(cv, rdb)
    (; train_idx, test_idx) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    n = length(train_idx)
    folds, _ = fold_loop(est, n, FLoops.SequentialEx(), Tuple; rd = rdb,
                         train_idx = train_idx, test_idx = test_idx, cv = cv) do fold
        sigma, c = forecast_moments(fold.est, fold.rd, fold.train)
        step = covariance_forecast_step(sigma, view(fold.rd.X, fold.test, :), c, w, target)
        # An online state updates its location in place, so a stored step keeps a copy.
        return if store_forecasts
            (step, copy(sigma), copy(c))
        else
            (step, nothing, nothing)
        end
    end
    steps = [f[1] for f in folds]
    X = rd.X
    N = size(X, 2)
    P = length(steps[1].standardised_return)
    d = Matrix{eltype(steps[1].diagonal_ratio)}(undef, n, N)
    b = Matrix{eltype(steps[1].standardised_return)}(undef, n, P)
    pq = Matrix{eltype(steps[1].portfolio_qlike)}(undef, n, P)
    for (i, s) in enumerate(steps)
        d[i, :] .= s.diagonal_ratio
        b[i, :] .= s.standardised_return
        pq[i, :] .= s.portfolio_qlike
    end
    firsts = [first(t) for t in test_idx]
    dates = isnothing(rd.ts) ? firsts : rd.ts[firsts]
    return CovarianceForecastEvaluationResult(dates, test_idx,
                                              [length(t) for t in test_idx], target,
                                              something(x_src, DataSource()),
                                              [s.n_valid for s in steps],
                                              [s.mahalanobis_ratio for s in steps], d,
                                              [s.qlike for s in steps],
                                              [s.frobenius for s in steps], b, pq, w,
                                              if store_forecasts
                                                  [f[2] for f in folds]
                                              else
                                                  nothing
                                              end, if store_forecasts
                                                  [f[3] for f in folds]
                                              else
                                                  nothing
                                              end)
end
function covariance_forecast_evaluation(est::StatsBase.CovarianceEstimator,
                                        rd::ReturnsResult, cv::WFCVER; kwargs...)
    return covariance_forecast_evaluation(library_covariance_estimator(est), rd, cv;
                                          kwargs...)
end

export RealisedCovariance, HorizonReturn, covariance_forecast_step,
       CovarianceForecastStepResult, covariance_forecast_evaluation,
       CovarianceForecastEvaluationResult
# The names that a type of a user extends (ADR 0154).
public AbstractRealisedTarget, realised_target, target_dof, target_step_dof,
       forecast_location
